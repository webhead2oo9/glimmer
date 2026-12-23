#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>

#include "server.h"

#include "chat.h"
#include "common.h"
#include "engine.h"
#include "json.h"
#include "sample.h"
#include "tokenizer.h"
#include "vision.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <mutex>
#include <random>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

namespace glimmer {

namespace {

using clock = std::chrono::steady_clock;

double ms_since(clock::time_point t) {
    return std::chrono::duration<double, std::milli>(clock::now() - t).count();
}

struct HttpRequest {
    std::string                                  method, path;
    std::unordered_map<std::string, std::string> headers;
    std::string                                  body;
};

std::string lower_str(std::string s) {
    for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return s;
}

std::string trim_str(std::string_view s) {
    const char*  ws = " \t\r\n";
    const size_t a  = s.find_first_not_of(ws);
    if (a == std::string_view::npos) return {};
    return std::string(s.substr(a, s.find_last_not_of(ws) + 1 - a));
}

bool send_all(SOCKET sock, std::string_view data) {
    while (!data.empty()) {
        const int n = ::send(sock, data.data(), static_cast<int>(std::min<size_t>(data.size(), 1 << 20)), 0);
        if (n <= 0) return false;
        data.remove_prefix(static_cast<size_t>(n));
    }
    return true;
}

constexpr const char* kCors = "Access-Control-Allow-Origin: *\r\n"
                              "Access-Control-Allow-Headers: *\r\n"
                              "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n";

void send_json(SOCKET sock, int status, const char* status_text, const Json& body) {
    const std::string b = body.dump();
    send_all(sock, strfmt("HTTP/1.1 %d %s\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: %zu\r\n"
                          "%sConnection: close\r\n\r\n",
                          status, status_text, b.size(), kCors) +
                       b);
}

void send_error(SOCKET sock, int status, const char* status_text, const std::string& msg,
                const char* type = "invalid_request_error") {
    Json err = Json::object();
    err.set("message", msg);
    err.set("type", type);
    err.set("param", nullptr);
    err.set("code", nullptr);
    Json root = Json::object();
    root.set("error", std::move(err));
    send_json(sock, status, status_text, root);
}

class EventStream {
public:
    explicit EventStream(SOCKET sock) : sock_(sock) {}
    bool started() const { return started_; }
    bool alive() const { return alive_; }
    bool start() {
        started_ = true;
        alive_   = send_all(sock_, std::string("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\n"
                                               "Cache-Control: no-cache\r\nTransfer-Encoding: chunked\r\n") +
                                       kCors + "Connection: close\r\n\r\n");
        return alive_;
    }
    bool send(const Json& j) { return chunk("data: " + j.dump() + "\n\n"); }
    void end() {
        if (chunk("data: [DONE]\n\n")) send_all(sock_, "0\r\n\r\n");
    }

private:
    bool chunk(const std::string& payload) {
        if (!alive_) return false;
        alive_ = send_all(sock_, strfmt("%zx\r\n", payload.size()) + payload + "\r\n");
        return alive_;
    }

    SOCKET sock_;
    bool   started_ = false, alive_ = false;
};

bool read_request(SOCKET sock, HttpRequest& req) {
    constexpr size_t kMaxHeader = 64 * 1024;
    constexpr size_t kMaxBody   = 256 * 1024 * 1024;

    std::string buf;
    char        tmp[16384];
    auto        more = [&](std::string& into) {
        const int n = ::recv(sock, tmp, sizeof(tmp), 0);
        if (n <= 0) return false;
        into.append(tmp, static_cast<size_t>(n));
        return true;
    };
    size_t hdr_end;
    while ((hdr_end = buf.find("\r\n\r\n")) == std::string::npos) {
        if (buf.size() > kMaxHeader || !more(buf)) return false;
    }
    const std::string_view head(buf.data(), hdr_end);
    std::string            rest = buf.substr(hdr_end + 4);

    size_t line_end = head.find("\r\n");
    {
        const std::string_view line = head.substr(0, line_end);
        const size_t           s1   = line.find(' ');
        const size_t           s2   = line.find(' ', s1 + 1);
        if (s1 == std::string_view::npos || s2 == std::string_view::npos) return false;
        req.method = std::string(line.substr(0, s1));
        req.path   = std::string(line.substr(s1 + 1, s2 - s1 - 1));
        if (const size_t q = req.path.find('?'); q != std::string::npos) req.path.resize(q);
    }
    while (line_end != std::string_view::npos) {
        const size_t           next = head.find("\r\n", line_end + 2);
        const std::string_view line =
            head.substr(line_end + 2, next == std::string_view::npos ? next : next - line_end - 2);
        const size_t colon = line.find(':');
        if (colon != std::string_view::npos) {
            req.headers[lower_str(trim_str(line.substr(0, colon)))] = trim_str(line.substr(colon + 1));
        }
        line_end = next;
    }

    if (const auto te = req.headers.find("transfer-encoding");
        te != req.headers.end() && lower_str(te->second).find("chunked") != std::string::npos) {
        size_t cur = 0;
        for (;;) {
            size_t crlf;
            while ((crlf = rest.find("\r\n", cur)) == std::string::npos) {
                if (rest.size() > kMaxBody || !more(rest)) return false;
            }
            size_t len = 0;
            try {
                len = std::stoull(rest.substr(cur, crlf - cur), nullptr, 16);
            } catch (...) {
                return false;
            }
            cur = crlf + 2;
            if (len == 0) return true;
            if (req.body.size() + len > kMaxBody) return false;
            while (rest.size() < cur + len + 2) {
                if (!more(rest)) return false;
            }
            req.body.append(rest, cur, len);
            cur += len + 2;
        }
    }
    size_t len = 0;
    if (const auto cl = req.headers.find("content-length"); cl != req.headers.end()) {
        try {
            len = std::stoull(cl->second);
        } catch (...) {
            return false;
        }
    }
    if (len > kMaxBody) return false;
    req.body = std::move(rest);
    while (req.body.size() < len) {
        if (!more(req.body)) return false;
    }
    req.body.resize(len);
    return true;
}

const Json* get_field(const Json& o, std::string_view key) {
    if (!o.is_object()) return nullptr;
    for (const auto& [k, v] : o.obj) {
        if (k == key) return &v;
    }
    return nullptr;
}

double get_num(const Json& o, std::string_view key, double def) {
    const Json* v = get_field(o, key);
    if (!v) return def;
    if (v->is_int()) return static_cast<double>(v->ival);
    if (v->is_float()) return v->fval;
    return def;
}

bool get_bool(const Json& o, std::string_view key, bool def) {
    const Json* v = get_field(o, key);
    return (v && v->is_bool()) ? v->bval : def;
}

std::string get_str(const Json& o, std::string_view key, std::string def = {}) {
    const Json* v = get_field(o, key);
    return (v && v->is_string()) ? v->sval : def;
}

std::vector<std::string> parse_stops(const Json& body) {
    std::vector<std::string> stops;
    const Json*              s = get_field(body, "stop");
    if (!s || s->is_null()) return stops;
    if (s->is_string() && !s->sval.empty()) stops.push_back(s->sval);
    else if (s->is_array()) {
        for (const Json& x : s->arr) {
            if (x.is_string() && !x.sval.empty()) stops.push_back(x.sval);
        }
    }
    return stops;
}

SampleParams parse_sample(const Json& body, const ServerConfig& cfg, std::mt19937_64& rng) {
    SampleParams p;
    p.temperature       = static_cast<float>(get_num(body, "temperature", cfg.default_temperature));
    p.top_p             = static_cast<float>(get_num(body, "top_p", cfg.default_top_p));
    p.top_k             = static_cast<int32_t>(get_num(body, "top_k", cfg.default_top_k));
    p.min_p             = static_cast<float>(get_num(body, "min_p", cfg.default_min_p));
    p.repeat_penalty    = static_cast<float>(get_num(body, "repeat_penalty",
                                                     get_num(body, "repetition_penalty", cfg.default_repeat_penalty)));
    p.presence_penalty  = static_cast<float>(get_num(body, "presence_penalty", 0.0));
    p.frequency_penalty = static_cast<float>(get_num(body, "frequency_penalty", 0.0));
    p.penalty_last_n    = static_cast<int32_t>(get_num(body, "penalty_last_n", cfg.default_penalty_last_n));
    const Json* seed_j  = get_field(body, "seed");
    if (seed_j && seed_j->is_int()) p.seed = static_cast<uint64_t>(seed_j->ival);
    else p.seed = rng();
    return p;
}

// Keep valid UTF-8 chunks when streaming byte-level BPE tokens
struct Utf8StreamBuf {
    std::string buf;

    std::string push(std::string_view bytes) {
        buf.append(bytes);
        size_t valid = 0;
        while (valid < buf.size()) {
            const unsigned char c = static_cast<unsigned char>(buf[valid]);
            size_t              n = 1;
            if (c < 0x80) n = 1;
            else if ((c & 0xE0) == 0xC0) n = 2;
            else if ((c & 0xF0) == 0xE0) n = 3;
            else if ((c & 0xF8) == 0xF0) n = 4;
            else {
                ++valid;
                continue;
            }
            if (valid + n > buf.size()) break;
            valid += n;
        }
        std::string out = buf.substr(0, valid);
        buf.erase(0, valid);
        return out;
    }

    std::string flush() {
        std::string out = std::move(buf);
        buf.clear();
        return out;
    }
};

Json make_usage(int prompt_tokens, int cached_tokens, int completion_tokens) {
    Json u = Json::object();
    u.set("prompt_tokens", prompt_tokens);
    u.set("completion_tokens", completion_tokens);
    u.set("total_tokens", prompt_tokens + completion_tokens);
    Json pd = Json::object();
    pd.set("cached_tokens", cached_tokens);
    u.set("prompt_tokens_details", std::move(pd));
    return u;
}

Json tool_calls_to_json(const std::vector<ParsedToolCall>& tcs, bool streaming) {
    Json arr = Json::array();
    for (size_t i = 0; i < tcs.size(); ++i) {
        Json fn = Json::object();
        fn.set("name", tcs[i].name);
        fn.set("arguments", tcs[i].arguments_json);
        Json item = Json::object();
        if (streaming) item.set("index", static_cast<int64_t>(i));
        item.set("id", tcs[i].id);
        item.set("type", "function");
        item.set("function", std::move(fn));
        arr.push(std::move(item));
    }
    return arr;
}

struct ServerState {
    Engine&               engine;
    const Tokenizer&      tok;
    VisionEncoder*        vision = nullptr;
    ServerConfig          cfg;
    std::mutex            mu;
    std::atomic<uint64_t> req_seq{0};
    std::mt19937_64       rng{std::random_device{}()};
};

void handle_health(SOCKET sock, ServerState& st) {
    Json j = Json::object();
    j.set("status", "ok");
    j.set("loaded", true);
    j.set("model", st.cfg.alias);
    j.set("ctx", st.engine.max_ctx());
    j.set("kv", st.engine.kv_q8() ? "q8_0" : "fp16");
    j.set("dual_gpu", st.engine.is_dual_gpu());
    j.set("split_layer", static_cast<int64_t>(st.engine.split_layer()));
    j.set("dflash", st.engine.has_dflash());
    j.set("vision", st.vision != nullptr);
    if (st.vision != nullptr) {
        j.set("vision_device", st.vision->device());
        j.set("vision_max_tokens", st.vision->max_tokens());
    }
    j.set("ram_cache_gb", static_cast<double>(st.engine.ram_cache_cap_bytes()) / kGiB);
    j.set("ram_cache_used_mb", static_cast<double>(st.engine.ram_cache_used_bytes()) / (1024.0 * 1024.0));
    j.set("ram_cache_sessions", static_cast<int64_t>(st.engine.ram_cache_sessions()));
    j.set("ram_cache_hits", static_cast<int64_t>(st.engine.ram_cache_hits()));
    j.set("ram_cache_saves", static_cast<int64_t>(st.engine.ram_cache_saves()));
    j.set("reasoning_effort_default", st.cfg.default_reasoning_effort);
    send_json(sock, 200, "OK", j);
}

void handle_models(SOCKET sock, ServerState& st) {
    Json m = Json::object();
    m.set("id", st.cfg.alias);
    m.set("object", "model");
    m.set("created", static_cast<int64_t>(std::time(nullptr)));
    m.set("owned_by", "local");
    m.set("max_model_len", st.engine.max_ctx());
    Json data = Json::array();
    data.push(std::move(m));
    Json root = Json::object();
    root.set("object", "list");
    root.set("data", std::move(data));
    send_json(sock, 200, "OK", root);
}

void handle_tokenize(SOCKET sock, ServerState& st, const Json& body) {
    const std::string content       = get_str(body, "content", get_str(body, "text", ""));
    const bool        parse_special = get_bool(body, "parse_special", true);
    const bool        with_pieces   = get_bool(body, "with_pieces", false);
    const auto        ids           = st.tok.encode(content, parse_special);
    Json              arr           = Json::array();
    for (int32_t id : ids) {
        if (with_pieces) {
            Json p = Json::object();
            p.set("id", id);
            p.set("piece", st.tok.token_bytes(id));
            arr.push(std::move(p));
        } else {
            arr.push(Json(id));
        }
    }
    Json root = Json::object();
    root.set("tokens", std::move(arr));
    send_json(sock, 200, "OK", root);
}

void handle_detokenize(SOCKET sock, ServerState& st, const Json& body) {
    const Json* tarr = get_field(body, "tokens");
    if (!tarr || !tarr->is_array()) {
        send_error(sock, 400, "Bad Request", "tokens must be an array of integers");
        return;
    }
    std::vector<int32_t> ids;
    ids.reserve(tarr->arr.size());
    for (const Json& x : tarr->arr) {
        if (!x.is_int()) {
            send_error(sock, 400, "Bad Request", "tokens elements must be integers");
            return;
        }
        ids.push_back(static_cast<int32_t>(x.ival));
    }
    Json root = Json::object();
    root.set("content", st.tok.decode(ids));
    send_json(sock, 200, "OK", root);
}

void handle_apply_template(SOCKET sock, ServerState& st, const Json& body) {
    ChatRequest creq;
    creq.messages         = get_field(body, "messages");
    creq.tools            = get_field(body, "tools");
    creq.response_format  = get_field(body, "response_format");
    creq.reasoning_effort = get_str(body, "reasoning_effort", st.cfg.default_reasoning_effort);
    creq.enable_thinking  = get_bool(body, "enable_thinking", true);
    creq.add_generation_prompt = get_bool(body, "add_generation_prompt", true);
    creq.current_date     = get_str(body, "current_date", "");
    const std::string prompt = render_muse_chat(creq);
    Json root = Json::object();
    root.set("prompt", prompt);
    send_json(sock, 200, "OK", root);
}

bool is_stop_token(const GlimmerConfig& c, int32_t tok) {
    return tok == c.eos_token_id || tok == c.eot_token_id;
}

bool is_special_control(const GlimmerConfig& c, int32_t tok, const Tokenizer& tokz) {
    if (tok == c.bos_token_id || tok == c.eos_token_id || tok == c.eom_token_id || tok == c.eot_token_id) return true;
    const std::string& p = tokz.token_bytes(tok);
    return p.size() >= 4 && p.front() == '<' && p[1] == '|' && p[p.size() - 2] == '|' && p.back() == '>';
}

void handle_chat(SOCKET sock, ServerState& st, const Json& body) {
    const Json* msgs = get_field(body, "messages");
    if (!msgs || !msgs->is_array()) {
        send_error(sock, 400, "Bad Request", "messages must be an array");
        return;
    }
    if (const Json* nj = get_field(body, "n"); nj && nj->is_int() && nj->ival != 1) {
        send_error(sock, 400, "Bad Request", "only n=1 is supported");
        return;
    }

    ChatRequest creq;
    creq.messages              = msgs;
    creq.tools                 = get_field(body, "tools");
    creq.response_format       = get_field(body, "response_format");
    creq.reasoning_effort      = get_str(body, "reasoning_effort", st.cfg.default_reasoning_effort);
    creq.enable_thinking       = get_bool(body, "enable_thinking", true);
    creq.add_generation_prompt = true;
    if (lower_str(creq.reasoning_effort) == "off" || lower_str(creq.reasoning_effort) == "none") {
        creq.enable_thinking = false;
    }
    const bool extract_reasoning = get_str(body, "reasoning_format", "auto") != "none";

    const std::string prompt_text = render_muse_chat(creq);
    const auto        raw_ids     = st.tok.encode(prompt_text, true);

    // Extract any OpenAI image parts in exact render_muse_chat order
    std::vector<std::string> image_urls;
    for (const Json& msg : msgs->arr) {
        if (!msg.is_object()) continue;
        const Json* content = get_field(msg, "content");
        if (!content || !content->is_array()) continue;
        for (const Json& part : content->arr) {
            if (!part.is_object()) continue;
            const std::string pt = get_str(part, "type", "");
            if (pt == "image" || pt == "input_image" || pt == "image_url") {
                std::string url;
                if (const Json* iu = get_field(part, "image_url")) {
                    if (iu->is_string()) url = iu->sval;
                    else if (iu->is_object()) url = get_str(*iu, "url", "");
                }
                if (url.empty()) url = get_str(part, "url", "");
                if (url.empty()) {
                    send_error(sock, 400, "Bad Request", "image content part is missing image_url/url");
                    return;
                }
                image_urls.push_back(std::move(url));
            }
        }
    }

    std::vector<int32_t>    prompt_ids;
    std::vector<float>      mm_embd_buf;
    std::vector<int32_t>    mm_idx_buf;
    Engine::MultimodalInput mm_input;
    bool                    has_mm = false;

    if (!image_urls.empty()) {
        if (st.vision == nullptr) {
            send_error(sock, 400, "Bad Request",
                       "vision input received, but server was started without --mmproj");
            return;
        }
        const int32_t img_start_id = st.tok.special_id("<|image_start|>");
        const int32_t patch_id     = st.tok.special_id("<|patch|>");
        const int32_t img_end_id   = st.tok.special_id("<|image_end|>");
        if (patch_id < 0) {
            send_error(sock, 500, "Internal Server Error", "tokenizer missing <|patch|> special token");
            return;
        }
        // Encode images on GPU 1 BEFORE taking st.mu so GPU 1 vision overlaps with GPU 0 text!
        std::vector<EncodedImage> encoded;
        encoded.reserve(image_urls.size());
        try {
            for (const std::string& url : image_urls) {
                encoded.push_back(st.vision->encode_url(url, false));
            }
        } catch (const std::exception& e) {
            send_error(sock, 400, "Bad Request", strfmt("failed to decode/encode image: %s", e.what()));
            return;
        }
        const int E = static_cast<int>(st.engine.config().n_embd);
        size_t    total_vis = 0;
        for (const EncodedImage& im : encoded) {
            if (im.proj_dim != E) {
                send_error(sock, 500, "Internal Server Error",
                           strfmt("vision proj_dim %d != LLM n_embd %d", im.proj_dim, E));
                return;
            }
            total_vis += static_cast<size_t>(im.n_tokens());
        }
        prompt_ids.reserve(raw_ids.size() + total_vis + encoded.size() * 2);
        mm_idx_buf.reserve(raw_ids.size() + total_vis + encoded.size() * 2);
        mm_embd_buf.reserve(total_vis * static_cast<size_t>(E));

        size_t img_cursor = 0;
        for (int32_t tid : raw_ids) {
            if (tid == patch_id && img_cursor < encoded.size()) {
                const EncodedImage& im = encoded[img_cursor++];
                if (img_start_id >= 0) {
                    prompt_ids.push_back(img_start_id);
                    mm_idx_buf.push_back(-1);
                }
                const int start    = static_cast<int>(prompt_ids.size());
                const int n_vis    = im.n_tokens();
                const int base_row = static_cast<int>(mm_embd_buf.size() / static_cast<size_t>(E));
                mm_embd_buf.insert(mm_embd_buf.end(), im.embd.begin(), im.embd.end());
                for (int k = 0; k < n_vis; ++k) {
                    prompt_ids.push_back(patch_id);
                    mm_idx_buf.push_back(base_row + k);
                }
                mm_input.spans.push_back({start, n_vis, im.hash});
                if (img_end_id >= 0) {
                    prompt_ids.push_back(img_end_id);
                    mm_idx_buf.push_back(-1);
                }
            } else {
                prompt_ids.push_back(tid);
                mm_idx_buf.push_back(-1);
            }
        }
        mm_input.img_embd = mm_embd_buf;
        mm_input.img_idx  = mm_idx_buf;
        has_mm            = true;
    } else {
        prompt_ids = raw_ids;
    }

    const int n_prompt = static_cast<int>(prompt_ids.size());
    if (n_prompt >= st.engine.max_ctx()) {
        send_error(sock, 400, "Bad Request",
                   strfmt("prompt has %d tokens, exceeding max_ctx %d", n_prompt, st.engine.max_ctx()));
        return;
    }

    const bool stream = get_bool(body, "stream", false);
    bool       include_usage = false;
    if (const Json* so = get_field(body, "stream_options"); so && so->is_object()) {
        include_usage = get_bool(*so, "include_usage", false);
    }

    int max_tokens = static_cast<int>(get_num(body, "max_completion_tokens", get_num(body, "max_tokens", -1)));
    const int avail = st.engine.max_ctx() - n_prompt;
    if (max_tokens <= 0 || max_tokens > avail) max_tokens = avail;

    const auto        stops   = parse_stops(body);
    const std::string req_id  = strfmt("chatcmpl-glimmer-%llu", ++st.req_seq);
    const int64_t     created = static_cast<int64_t>(std::time(nullptr));
    const std::string model   = get_str(body, "model", st.cfg.alias);

    std::lock_guard<std::mutex> lock(st.mu);
    const SampleParams          sp     = parse_sample(body, st.cfg, st.rng);
    const bool                  greedy = sp.temperature <= 0.0f;

    const auto t_pre0 = clock::now();
    const int  cached = st.engine.prefill(prompt_ids, nullptr, false, nullptr, has_mm ? &mm_input : nullptr);
    const double pre_ms = ms_since(t_pre0);

    EventStream sse(sock);
    if (stream) {
        if (!sse.start()) return;
        Json delta = Json::object();
        delta.set("role", "assistant");
        Json ch = Json::object();
        ch.set("index", 0);
        ch.set("delta", std::move(delta));
        ch.set("finish_reason", nullptr);
        Json choices = Json::array();
        choices.push(std::move(ch));
        Json chunk = Json::object();
        chunk.set("id", req_id);
        chunk.set("object", "chat.completion.chunk");
        chunk.set("created", created);
        chunk.set("model", model);
        chunk.set("choices", std::move(choices));
        sse.send(chunk);
    }

    MuseStreamParser parser(!creq.enable_thinking, extract_reasoning);
    Utf8StreamBuf    u8_reason, u8_content;
    std::string      finish_reason = "length";
    int              n_gen         = 0;
    const auto       t_dec0        = clock::now();

    auto emit_delta = [&](const MuseDelta& d) {
        if (!stream) return;
        const std::string r_txt = d.reasoning.empty() ? std::string() : u8_reason.push(d.reasoning);
        const std::string c_txt = d.content.empty() ? std::string() : u8_content.push(d.content);
        if (r_txt.empty() && c_txt.empty() && d.tool_calls.empty()) return;
        Json delta = Json::object();
        if (!r_txt.empty()) delta.set("reasoning_content", r_txt);
        if (!c_txt.empty()) delta.set("content", c_txt);
        if (!d.tool_calls.empty()) delta.set("tool_calls", tool_calls_to_json(d.tool_calls, true));
        Json ch = Json::object();
        ch.set("index", 0);
        ch.set("delta", std::move(delta));
        ch.set("finish_reason", nullptr);
        Json choices = Json::array();
        choices.push(std::move(ch));
        Json chunk = Json::object();
        chunk.set("id", req_id);
        chunk.set("object", "chat.completion.chunk");
        chunk.set("created", created);
        chunk.set("model", model);
        chunk.set("choices", std::move(choices));
        sse.send(chunk);
    };

    int32_t              tok = st.engine.sample_current(sp, greedy);
    std::vector<int32_t> batch_toks;
    st.engine.reset_dflash_stats();
    auto                 emit_tok = [&](int32_t t) -> bool {
        if (is_stop_token(st.engine.config(), t)) {
            finish_reason = "stop";
            return false;
        }
        ++n_gen;
        const bool         is_sp = is_special_control(st.engine.config(), t, st.tok);
        const std::string& piece = st.tok.token_bytes(t);
        const MuseDelta    delta = parser.feed(piece, is_sp);
        emit_delta(delta);
        for (const std::string& stop_s : stops) {
            if (!stop_s.empty() && parser.full_content().size() >= stop_s.size() &&
                parser.full_content().compare(parser.full_content().size() - stop_s.size(), stop_s.size(), stop_s) == 0) {
                finish_reason = "stop";
                return false;
            }
        }
        if (stream && !sse.alive()) return false;
        return n_gen < max_tokens;
    };

    while (emit_tok(tok)) {
        if (st.engine.has_dflash()) {
            st.engine.step_dflash(tok, sp, greedy, batch_toks);
            bool keep_going = true;
            for (size_t i = 0; i + 1 < batch_toks.size(); ++i) {
                if (!emit_tok(batch_toks[i])) {
                    keep_going = false;
                    break;
                }
            }
            if (!keep_going) break;
            tok = batch_toks.back();
        } else {
            tok = st.engine.step_and_sample(tok, sp, greedy);
        }
    }

    const MuseDelta tail = parser.finish();
    emit_delta(tail);
    if (!parser.tool_calls().empty() && finish_reason == "stop") {
        finish_reason = "tool_calls";
    }

    const double dec_ms  = ms_since(t_dec0);
    const int    new_tok = n_prompt - cached;
    if (st.engine.has_dflash() && st.engine.dflash_steps() > 0) {
        const double avg_tok =
            static_cast<double>(st.engine.dflash_accepted() + st.engine.dflash_steps()) / st.engine.dflash_steps();
        const double acc_pct = st.engine.dflash_drafted() > 0
                                   ? 100.0 * static_cast<double>(st.engine.dflash_accepted()) / st.engine.dflash_drafted()
                                   : 0.0;
        std::fprintf(stderr,
                     "[chat] prompt=%d (cached=%d, new=%d in %.1f ms = %.1f t/s) gen=%d in %.1f ms (%.2f t/s) "
                     "dflash=(%llu steps, %.2f tok/step, %.1f%% acc) finish=%s\n",
                     n_prompt, cached, new_tok, pre_ms, new_tok > 0 && pre_ms > 0 ? new_tok * 1000.0 / pre_ms : 0.0,
                     n_gen, dec_ms, n_gen > 0 && dec_ms > 0 ? n_gen * 1000.0 / dec_ms : 0.0,
                     static_cast<unsigned long long>(st.engine.dflash_steps()), avg_tok, acc_pct,
                     finish_reason.c_str());
    } else {
        std::fprintf(stderr,
                     "[chat] prompt=%d (cached=%d, new=%d in %.1f ms = %.1f t/s) gen=%d in %.1f ms (%.2f t/s) finish=%s\n",
                     n_prompt, cached, new_tok, pre_ms, new_tok > 0 && pre_ms > 0 ? new_tok * 1000.0 / pre_ms : 0.0,
                     n_gen, dec_ms, n_gen > 0 && dec_ms > 0 ? n_gen * 1000.0 / dec_ms : 0.0, finish_reason.c_str());
    }

    if (stream) {
        if (sse.alive()) {
            Json delta = Json::object();
            const std::string rf = u8_reason.flush();
            const std::string cf = u8_content.flush();
            if (!rf.empty()) delta.set("reasoning_content", rf);
            if (!cf.empty()) delta.set("content", cf);
            Json ch = Json::object();
            ch.set("index", 0);
            ch.set("delta", std::move(delta));
            ch.set("finish_reason", finish_reason);
            Json choices = Json::array();
            choices.push(std::move(ch));
            Json chunk = Json::object();
            chunk.set("id", req_id);
            chunk.set("object", "chat.completion.chunk");
            chunk.set("created", created);
            chunk.set("model", model);
            chunk.set("choices", std::move(choices));
            sse.send(chunk);

            if (include_usage) {
                Json uch = Json::object();
                uch.set("id", req_id);
                uch.set("object", "chat.completion.chunk");
                uch.set("created", created);
                uch.set("model", model);
                uch.set("choices", Json::array());
                uch.set("usage", make_usage(n_prompt, cached, n_gen));
                sse.send(uch);
            }
            sse.end();
        }
        return;
    }

    Json msg = Json::object();
    msg.set("role", "assistant");
    msg.set("content", parser.full_content().empty() && !parser.tool_calls().empty() ? Json(nullptr)
                                                                                     : Json(parser.full_content()));
    if (!parser.full_reasoning().empty()) msg.set("reasoning_content", parser.full_reasoning());
    if (!parser.tool_calls().empty()) msg.set("tool_calls", tool_calls_to_json(parser.tool_calls(), false));

    Json ch = Json::object();
    ch.set("index", 0);
    ch.set("message", std::move(msg));
    ch.set("finish_reason", finish_reason);
    Json choices = Json::array();
    choices.push(std::move(ch));

    Json resp = Json::object();
    resp.set("id", req_id);
    resp.set("object", "chat.completion");
    resp.set("created", created);
    resp.set("model", model);
    resp.set("choices", std::move(choices));
    resp.set("usage", make_usage(n_prompt, cached, n_gen));
    send_json(sock, 200, "OK", resp);
}

void handle_completions(SOCKET sock, ServerState& st, const Json& body) {
    const std::string prompt_text = get_str(body, "prompt", "");
    std::vector<int32_t> prompt_ids;
    if (get_bool(body, "add_bos", true)) prompt_ids.push_back(st.engine.config().bos_token_id);
    st.tok.encode_append(prompt_text, true, prompt_ids);
    const int n_prompt = static_cast<int>(prompt_ids.size());
    if (n_prompt <= 0 || n_prompt >= st.engine.max_ctx()) {
        send_error(sock, 400, "Bad Request",
                   strfmt("prompt has %d tokens (max_ctx %d)", n_prompt, st.engine.max_ctx()));
        return;
    }

    const bool stream = get_bool(body, "stream", false);
    int        max_tokens = static_cast<int>(get_num(body, "max_tokens", 256));
    const int  avail      = st.engine.max_ctx() - n_prompt;
    if (max_tokens <= 0 || max_tokens > avail) max_tokens = avail;

    const auto        stops   = parse_stops(body);
    const std::string req_id  = strfmt("cmpl-glimmer-%llu", ++st.req_seq);
    const int64_t     created = static_cast<int64_t>(std::time(nullptr));
    const std::string model   = get_str(body, "model", st.cfg.alias);

    std::lock_guard<std::mutex> lock(st.mu);
    const SampleParams          sp     = parse_sample(body, st.cfg, st.rng);
    const bool                  greedy = sp.temperature <= 0.0f;

    const int cached = st.engine.prefill(prompt_ids);
    EventStream sse(sock);
    if (stream && !sse.start()) return;

    Utf8StreamBuf u8;
    std::string   text;
    std::string   finish_reason = "length";
    int           n_gen         = 0;

    int32_t              tok = st.engine.sample_current(sp, greedy);
    std::vector<int32_t> batch_toks;
    st.engine.reset_dflash_stats();
    auto                 emit_raw = [&](int32_t t) -> bool {
        if (is_stop_token(st.engine.config(), t)) {
            finish_reason = "stop";
            return false;
        }
        ++n_gen;
        const std::string& piece = st.tok.token_bytes(t);
        text += piece;
        if (stream) {
            const std::string out_s = u8.push(piece);
            if (!out_s.empty()) {
                Json ch = Json::object();
                ch.set("index", 0);
                ch.set("text", out_s);
                ch.set("finish_reason", nullptr);
                Json choices = Json::array();
                choices.push(std::move(ch));
                Json chunk = Json::object();
                chunk.set("id", req_id);
                chunk.set("object", "text_completion");
                chunk.set("created", created);
                chunk.set("model", model);
                chunk.set("choices", std::move(choices));
                if (!sse.send(chunk)) return false;
            }
        }
        for (const std::string& stop_s : stops) {
            if (!stop_s.empty() && text.size() >= stop_s.size() &&
                text.compare(text.size() - stop_s.size(), stop_s.size(), stop_s) == 0) {
                finish_reason = "stop";
                return false;
            }
        }
        return n_gen < max_tokens;
    };

    while (emit_raw(tok)) {
        if (st.engine.has_dflash()) {
            st.engine.step_dflash(tok, sp, greedy, batch_toks);
            bool keep_going = true;
            for (size_t i = 0; i + 1 < batch_toks.size(); ++i) {
                if (!emit_raw(batch_toks[i])) {
                    keep_going = false;
                    break;
                }
            }
            if (!keep_going) break;
            tok = batch_toks.back();
        } else {
            tok = st.engine.step_and_sample(tok, sp, greedy);
        }
    }

    if (stream) {
        if (sse.alive()) {
            Json ch = Json::object();
            ch.set("index", 0);
            ch.set("text", u8.flush());
            ch.set("finish_reason", finish_reason);
            Json choices = Json::array();
            choices.push(std::move(ch));
            Json chunk = Json::object();
            chunk.set("id", req_id);
            chunk.set("object", "text_completion");
            chunk.set("created", created);
            chunk.set("model", model);
            chunk.set("choices", std::move(choices));
            sse.send(chunk);
            sse.end();
        }
        return;
    }

    Json ch = Json::object();
    ch.set("index", 0);
    ch.set("text", text);
    ch.set("finish_reason", finish_reason);
    Json choices = Json::array();
    choices.push(std::move(ch));
    Json resp = Json::object();
    resp.set("id", req_id);
    resp.set("object", "text_completion");
    resp.set("created", created);
    resp.set("model", model);
    resp.set("choices", std::move(choices));
    resp.set("usage", make_usage(n_prompt, cached, n_gen));
    send_json(sock, 200, "OK", resp);
}

void handle_client(SOCKET sock, ServerState* st) {
    HttpRequest req;
    if (read_request(sock, req)) {
        try {
            if (req.method == "OPTIONS") {
                send_all(sock, std::string("HTTP/1.1 204 No Content\r\n") + kCors + "Connection: close\r\n\r\n");
            } else if (req.method == "GET" && req.path == "/health") {
                handle_health(sock, *st);
            } else if (req.method == "GET" && (req.path == "/v1/models" || req.path == "/models")) {
                handle_models(sock, *st);
            } else if (req.method == "POST") {
                const Json body = req.body.empty() ? Json::object() : Json::parse(req.body);
                if (req.path == "/v1/chat/completions" || req.path == "/chat/completions") {
                    handle_chat(sock, *st, body);
                } else if (req.path == "/v1/completions" || req.path == "/completions") {
                    handle_completions(sock, *st, body);
                } else if (req.path == "/tokenize") {
                    handle_tokenize(sock, *st, body);
                } else if (req.path == "/detokenize") {
                    handle_detokenize(sock, *st, body);
                } else if (req.path == "/apply-template") {
                    handle_apply_template(sock, *st, body);
                } else {
                    send_error(sock, 404, "Not Found", "unknown endpoint " + req.path);
                }
            } else {
                send_error(sock, 404, "Not Found", "unknown route");
            }
        } catch (const std::exception& e) {
            send_error(sock, 400, "Bad Request", e.what());
        }
    }
    ::closesocket(sock);
}

} // namespace

int run_server(Engine& engine, const Tokenizer& tok, const ServerConfig& cfg, VisionEncoder* vision) {
    WSADATA wsa{};
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        throw std::runtime_error("WSAStartup failed");
    }
    SOCKET listen_sock = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (listen_sock == INVALID_SOCKET) {
        WSACleanup();
        throw std::runtime_error("socket() failed");
    }
    int one = 1;
    ::setsockopt(listen_sock, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&one), sizeof(one));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port   = htons(cfg.port);
    if (::inet_pton(AF_INET, cfg.host.c_str(), &addr.sin_addr) != 1) {
        addr.sin_addr.s_addr = INADDR_ANY;
    }
    if (::bind(listen_sock, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 ||
        ::listen(listen_sock, SOMAXCONN) != 0) {
        ::closesocket(listen_sock);
        WSACleanup();
        throw std::runtime_error(strfmt("failed to bind/listen on %s:%u", cfg.host.c_str(), cfg.port));
    }

    ServerState st{engine, tok, vision, cfg};
    std::fprintf(stderr, "glimmer server listening on http://%s:%u (model=%s, ctx=%d, kv=%s, split=%u, vision=%s)\n",
                 cfg.host.c_str(), cfg.port, cfg.alias.c_str(), engine.max_ctx(), engine.kv_q8() ? "q8_0" : "fp16",
                 engine.split_layer(), vision ? strfmt("GPU%d", vision->device()).c_str() : "off");
    std::fflush(stderr);

    for (;;) {
        SOCKET client = ::accept(listen_sock, nullptr, nullptr);
        if (client == INVALID_SOCKET) continue;
        ::setsockopt(client, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&one), sizeof(one));
        std::thread(handle_client, client, &st).detach();
    }
}

} // namespace glimmer
