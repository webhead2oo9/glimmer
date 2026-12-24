#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>

#include "server.h"

#include "chat.h"
#include "common.h"
#include "engine.h"
#include "gguf.h"
#include "json.h"
#include "sample.h"
#include "tokenizer.h"
#include "vision.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <memory>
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

struct ServerRuntimeError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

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

Json tool_calls_to_json(const std::vector<ParsedToolCall>& tcs, bool streaming, size_t index_offset = 0) {
    Json arr = Json::array();
    for (size_t i = 0; i < tcs.size(); ++i) {
        Json fn = Json::object();
        fn.set("name", tcs[i].name);
        fn.set("arguments", tcs[i].arguments_json);
        Json item = Json::object();
        if (streaming) item.set("index", static_cast<int64_t>(index_offset + i));
        item.set("id", tcs[i].id);
        item.set("type", "function");
        item.set("function", std::move(fn));
        arr.push(std::move(item));
    }
    return arr;
}

struct ServerState {
    const GgufFile&        gguf;
    const GlimmerConfig&   model_cfg;
    const Tokenizer&       tok;
    Engine::Options        base_eopt;
    std::string            mmproj_path;
    VisionEncoder::Options vopt;
    ServerConfig           cfg;

    std::unique_ptr<Engine>        engine;
    std::unique_ptr<VisionEncoder> vision;
    std::mutex                     mu;        // guards engine load/switch/unload/inference
    std::mutex                     vision_mu; // guards vision load/unload/encode

    std::atomic<uint64_t> req_seq{0};
    std::mt19937_64       rng{std::random_device{}()};

    std::atomic<uint32_t> used_dev_mask{0};
    std::atomic<int>      active_requests{0};
    std::atomic<int64_t>  last_activity_ms{0};

    // Lock-free telemetry snapshots so GET /health responds immediately even during hot-load or decode.
    std::atomic<bool>     engine_loaded{false};
    std::atomic<bool>     engine_loading{false};
    std::atomic<bool>     vision_loaded{false};
    std::atomic<int>      active_ctx{262144};
    std::atomic<bool>     active_kv_q8{false};
    std::atomic<bool>     active_dual_gpu{false};
    std::atomic<uint32_t> active_split_layer{0};
    std::atomic<bool>     active_dflash{false};
    std::atomic<bool>     active_ram_cache_fp8{false};
    std::atomic<int>      active_vision_dev{-1};
    std::atomic<int>      active_vision_max_tokens{4096};
    std::atomic<uint64_t> ram_cache_cap_bytes{0};
    std::atomic<uint64_t> ram_cache_used_bytes{0};
    std::atomic<uint64_t> ram_cache_sessions{0};
    std::atomic<uint64_t> ram_cache_hits{0};
    std::atomic<uint64_t> ram_cache_saves{0};

    ServerState(const GgufFile& g, const GlimmerConfig& mc, const Tokenizer& t, const Engine::Options& eo,
                const std::string& mp, const VisionEncoder::Options& vo, const ServerConfig& sc)
        : gguf(g), model_cfg(mc), tok(t), base_eopt(eo), mmproj_path(mp), vopt(vo), cfg(sc) {
        active_ctx.store(eo.max_ctx);
        active_kv_q8.store(eo.kv_q8);
        active_dflash.store(!eo.dflash_path.empty());
        active_ram_cache_fp8.store(eo.ram_cache_fp8 && !eo.kv_q8);
        active_vision_max_tokens.store(vo.max_tokens);
        ram_cache_cap_bytes.store(eo.ram_cache_gb > 0.0 ? static_cast<uint64_t>(eo.ram_cache_gb * kGiB) : 0ull);
    }
};

int64_t now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(clock::now().time_since_epoch()).count();
}

void touch_activity(ServerState& st) {
    st.last_activity_ms.store(now_ms(), std::memory_order_relaxed);
}

struct ActiveRequestGuard {
    ServerState& st;
    explicit ActiveRequestGuard(ServerState& s) : st(s) {
        st.active_requests.fetch_add(1, std::memory_order_acq_rel);
        touch_activity(st);
    }
    ~ActiveRequestGuard() {
        touch_activity(st);
        st.active_requests.fetch_sub(1, std::memory_order_acq_rel);
    }
};

void sync_engine_telemetry_locked(ServerState& st) {
    if (st.engine) {
        st.engine_loaded.store(true);
        st.active_ctx.store(st.engine->max_ctx());
        st.active_kv_q8.store(st.engine->kv_q8());
        st.active_dual_gpu.store(st.engine->is_dual_gpu());
        st.active_split_layer.store(st.engine->split_layer());
        st.active_dflash.store(st.engine->has_dflash());
        st.active_ram_cache_fp8.store(st.engine->ram_cache_fp8());
        st.ram_cache_cap_bytes.store(st.engine->ram_cache_cap_bytes());
        st.ram_cache_used_bytes.store(st.engine->ram_cache_used_bytes());
        st.ram_cache_sessions.store(st.engine->ram_cache_sessions());
        st.ram_cache_hits.store(st.engine->ram_cache_hits());
        st.ram_cache_saves.store(st.engine->ram_cache_saves());
    } else {
        st.engine_loaded.store(false);
        st.active_ctx.store(st.base_eopt.max_ctx);
        st.active_kv_q8.store(st.base_eopt.kv_q8);
        st.active_dual_gpu.store(false);
        st.active_split_layer.store(0);
        st.active_dflash.store(!st.base_eopt.dflash_path.empty());
        st.active_ram_cache_fp8.store(st.base_eopt.ram_cache_fp8 && !st.base_eopt.kv_q8);
        st.ram_cache_used_bytes.store(0);
        st.ram_cache_sessions.store(0);
    }
}

void sync_vision_telemetry_locked(ServerState& st) {
    if (st.vision) {
        st.vision_loaded.store(true);
        st.active_vision_dev.store(st.vision->device());
        st.active_vision_max_tokens.store(st.vision->max_tokens());
    } else {
        st.vision_loaded.store(false);
        st.active_vision_dev.store(-1);
        st.active_vision_max_tokens.store(st.vopt.max_tokens);
    }
}

struct EngineProfile {
    int  max_ctx = 262144;
    bool kv_q8   = false;
};

struct AutoCtxModelIds {
    std::string id_256k;
    std::string id_512k;
};

AutoCtxModelIds resolve_auto_ctx_ids(const ServerState& st) {
    const std::string& alias = st.cfg.alias;
    const std::string  lo    = lower_str(alias);
    if (lo.size() > 5 && lo.compare(lo.size() - 5, 5, "-512k") == 0) {
        return {alias.substr(0, alias.size() - 5), alias};
    }
    if (lo.size() > 5 && lo.compare(lo.size() - 5, 5, "-256k") == 0) {
        return {alias, alias.substr(0, alias.size() - 5) + "-512K"};
    }
    if (st.base_eopt.max_ctx >= 524288) {
        return {alias + "-256K", alias};
    }
    return {alias, alias + "-512K"};
}

EngineProfile resolve_engine_profile(const ServerState& st, const std::string& req_model) {
    EngineProfile p{st.base_eopt.max_ctx, st.base_eopt.kv_q8};
    if (!st.cfg.auto_switch_ctx || req_model.empty()) return p;
    const AutoCtxModelIds ids = resolve_auto_ctx_ids(st);
    const std::string     lo  = lower_str(req_model);
    if (lo == lower_str(ids.id_256k) || lo == "muse-glimmer-1.5-30b") {
        p.max_ctx = 262144;
        p.kv_q8   = false;
    } else if (lo == lower_str(ids.id_512k) || lo == "muse-glimmer-1.5-30b-512k") {
        p.max_ctx = 524288;
        p.kv_q8   = true;
    } else {
        const size_t p256 = lo.rfind("256k");
        const size_t p512 = lo.rfind("512k");
        if (p512 != std::string::npos && (p256 == std::string::npos || p512 > p256)) {
            p.max_ctx = 524288;
            p.kv_q8   = true;
        } else if (p256 != std::string::npos) {
            p.max_ctx = 262144;
            p.kv_q8   = false;
        }
    }
    return p;
}

void reset_cuda_mask(uint32_t mask) {
    for (int dev = 0; dev < 32; ++dev) {
        if ((mask & (1u << dev)) != 0) {
            if (cudaSetDevice(dev) == cudaSuccess) {
                cudaDeviceSynchronize();
                cudaDeviceReset();
            }
        }
    }
}

Engine& ensure_engine_locked(ServerState& st, const std::string& req_model = {}) {
    const EngineProfile want = resolve_engine_profile(st, req_model);
    if (st.engine && st.engine->max_ctx() == want.max_ctx && st.engine->kv_q8() == want.kv_q8) {
        return *st.engine;
    }

    const bool switching = (st.engine != nullptr);
    if (switching) {
        std::fprintf(stderr, "[server] switching engine profile (%dK %s -> %dK %s)...\n",
                     st.engine->max_ctx() / 1024, st.engine->kv_q8() ? "q8_0" : "fp16", want.max_ctx / 1024,
                     want.kv_q8 ? "q8_0" : "fp16");
        std::fflush(stderr);
        st.engine.reset();
        sync_engine_telemetry_locked(st);
    }

    Engine::Options opts = st.base_eopt;
    opts.max_ctx         = want.max_ctx;
    opts.kv_q8           = want.kv_q8;

    uint32_t touch_bits = (opts.dev_main >= 0 && opts.dev_main < 32) ? (1u << opts.dev_main) : 0u;
    int      n_dev      = 0;
    if (opts.split != 0 && cudaGetDeviceCount(&n_dev) == cudaSuccess && n_dev > 1 && opts.dev_early >= 0 &&
        opts.dev_early < 32) {
        touch_bits |= (1u << opts.dev_early);
    }
    st.used_dev_mask.fetch_or(touch_bits);

    st.engine_loading.store(true);
    const auto t0 = clock::now();
    try {
        st.engine = std::make_unique<Engine>(st.gguf, st.model_cfg, opts);
    } catch (const std::exception& e) {
        st.engine_loading.store(false);
        sync_engine_telemetry_locked(st);
        std::unique_lock<std::mutex> vlk(st.vision_mu, std::try_to_lock);
        if (vlk.owns_lock()) {
            const uint32_t keep = (st.vision && st.vision->device() >= 0 && st.vision->device() < 32)
                                      ? (1u << st.vision->device())
                                      : 0u;
            const uint32_t prev = st.used_dev_mask.exchange(keep);
            reset_cuda_mask(prev & ~keep);
        }
        throw ServerRuntimeError(e.what());
    } catch (...) {
        st.engine_loading.store(false);
        sync_engine_telemetry_locked(st);
        std::unique_lock<std::mutex> vlk(st.vision_mu, std::try_to_lock);
        if (vlk.owns_lock()) {
            const uint32_t keep = (st.vision && st.vision->device() >= 0 && st.vision->device() < 32)
                                      ? (1u << st.vision->device())
                                      : 0u;
            const uint32_t prev = st.used_dev_mask.exchange(keep);
            reset_cuda_mask(prev & ~keep);
        }
        throw ServerRuntimeError("engine load failed");
    }
    st.engine_loading.store(false);

    uint32_t dev_bits = 1u << opts.dev_main;
    if (st.engine->is_dual_gpu()) dev_bits |= (1u << opts.dev_early);
    st.used_dev_mask.fetch_or(dev_bits);

    sync_engine_telemetry_locked(st);
    touch_activity(st);

    const double secs = ms_since(t0) / 1000.0;
    std::fprintf(stderr,
                 "Loaded %s (%u layers: %u SWA + %u Global, H=%u, FF=%u, V=%u) in %.2f s\n"
                 "  Placement: split=%u (%s), ctx=%d, kv=%s, swa_ring=%d, host_embd=%.2f GiB\n"
                 "  GPU 0: weights=%.2f GiB, kv=%.2f GiB | GPU 1: weights=%.2f GiB, kv=%.2f GiB\n",
                 st.model_cfg.name.empty() ? st.cfg.alias.c_str() : st.model_cfg.name.c_str(), st.model_cfg.n_layer,
                 st.model_cfg.n_swa_layers(), st.model_cfg.n_global_layers(), st.model_cfg.n_embd, st.model_cfg.n_ff,
                 st.model_cfg.n_vocab, secs, st.engine->split_layer(),
                 st.engine->is_dual_gpu() ? "GPU1(early)->GPU0(late+head)" : "GPU0-only", st.engine->max_ctx(),
                 st.engine->kv_q8() ? "q8_0" : "fp16", st.engine->swa_ring(),
                 st.engine->host_embd_bytes() / kGiB, st.engine->weight_bytes(0) / kGiB, st.engine->kv_bytes(0) / kGiB,
                 st.engine->weight_bytes(1) / kGiB, st.engine->kv_bytes(1) / kGiB);
    if (st.engine->has_dflash()) {
        std::fprintf(stderr, "  DFlash-2: weights=%.2f GiB, kv=%.2f GiB, n_draft=%d\n",
                     st.engine->dflash_weight_bytes() / kGiB, st.engine->dflash_kv_bytes() / kGiB,
                     st.engine->dflash_n_draft());
    }
    if (st.engine->ram_cache_cap_bytes() > 0) {
        std::fprintf(stderr, "  RAM KV pool: %.1f GiB max (4 x 16 MiB pinned DMA%s)\n",
                     st.engine->ram_cache_cap_bytes() / kGiB,
                     st.engine->ram_cache_fp8() ? ", fp8-compressed" : "");
    }
    std::fflush(stderr);
    return *st.engine;
}

VisionEncoder& ensure_vision_locked(ServerState& st) {
    if (st.vision) return *st.vision;
    if (st.mmproj_path.empty()) {
        throw std::runtime_error("vision input received, but server was started without --mmproj");
    }
    uint32_t vtouch = 0u;
    if (st.vopt.device >= 0 && st.vopt.device < 32) {
        vtouch = (1u << st.vopt.device);
    } else {
        int n_dev = 0;
        if (cudaGetDeviceCount(&n_dev) == cudaSuccess && n_dev > 0) {
            for (int d = 0; d < std::min(n_dev, 32); ++d) vtouch |= (1u << d);
        } else {
            vtouch = 1u;
        }
    }
    st.used_dev_mask.fetch_or(vtouch);
    try {
        st.vision = std::make_unique<VisionEncoder>(st.mmproj_path, st.vopt);
    } catch (const std::exception& e) {
        sync_vision_telemetry_locked(st);
        std::unique_lock<std::mutex> elk(st.mu, std::try_to_lock);
        if (elk.owns_lock() && !st.engine) {
            reset_cuda_mask(st.used_dev_mask.exchange(0));
        }
        throw ServerRuntimeError(e.what());
    } catch (...) {
        sync_vision_telemetry_locked(st);
        std::unique_lock<std::mutex> elk(st.mu, std::try_to_lock);
        if (elk.owns_lock() && !st.engine) {
            reset_cuda_mask(st.used_dev_mask.exchange(0));
        }
        throw ServerRuntimeError("vision encoder load failed");
    }
    st.used_dev_mask.fetch_or(1u << st.vision->device());
    sync_vision_telemetry_locked(st);
    touch_activity(st);
    std::fprintf(stderr, "  Vision: GPU %d, weights=%.2f GiB, %d layers, max_tokens=%d (loaded in %.2f s)\n",
                 st.vision->device(), st.vision->vram_bytes() / kGiB, st.vision->n_layers(), st.vision->max_tokens(),
                 st.vision->load_seconds());
    std::fflush(stderr);
    return *st.vision;
}

bool unload_all_locked(ServerState& st, const std::string& reason) {
    const bool     had_engine = (st.engine != nullptr);
    const bool     had_vision = (st.vision != nullptr);
    const uint32_t prev_mask  = st.used_dev_mask.load();
    if (!had_engine && !had_vision && prev_mask == 0) return false;

    st.engine.reset();
    st.vision.reset();
    sync_engine_telemetry_locked(st);
    sync_vision_telemetry_locked(st);

    const uint32_t mask = st.used_dev_mask.exchange(0);
    reset_cuda_mask(mask);

    std::fprintf(stderr, "[server] unloaded%s%s%s (%s; VRAM freed)\n", had_engine ? " engine" : "",
                 had_vision ? " vision" : "", (!had_engine && !had_vision) ? " cuda-ctx" : "", reason.c_str());
    std::fflush(stderr);
    return true;
}

void handle_health(SOCKET sock, ServerState& st) {
    const bool loaded = st.engine_loaded.load();
    const bool vis    = st.vision_loaded.load();
    Json       j      = Json::object();
    j.set("status", "ok");
    j.set("loaded", loaded);
    j.set("loading", st.engine_loading.load());
    j.set("lazy", st.cfg.lazy);
    j.set("idle_unload_sec", st.cfg.idle_unload_sec);
    j.set("auto_switch_ctx", st.cfg.auto_switch_ctx);
    const int cur_ctx = st.active_ctx.load();
    if (st.cfg.auto_switch_ctx) {
        const AutoCtxModelIds ids = resolve_auto_ctx_ids(st);
        j.set("model", cur_ctx >= 524288 ? ids.id_512k : ids.id_256k);
    } else {
        j.set("model", st.cfg.alias);
    }
    j.set("ctx", cur_ctx);
    j.set("kv", st.active_kv_q8.load() ? "q8_0" : "fp16");
    j.set("dual_gpu", st.active_dual_gpu.load());
    j.set("split_layer", static_cast<int64_t>(st.active_split_layer.load()));
    j.set("dflash", st.active_dflash.load());
    j.set("vision_configured", !st.mmproj_path.empty());
    j.set("vision", vis);
    if (vis) {
        j.set("vision_device", st.active_vision_dev.load());
        j.set("vision_max_tokens", st.active_vision_max_tokens.load());
    }
    j.set("ram_cache_gb", static_cast<double>(st.ram_cache_cap_bytes.load()) / kGiB);
    j.set("ram_cache_fp8", st.active_ram_cache_fp8.load());
    j.set("ram_cache_used_mb", static_cast<double>(st.ram_cache_used_bytes.load()) / (1024.0 * 1024.0));
    j.set("ram_cache_sessions", static_cast<int64_t>(st.ram_cache_sessions.load()));
    j.set("ram_cache_hits", static_cast<int64_t>(st.ram_cache_hits.load()));
    j.set("ram_cache_saves", static_cast<int64_t>(st.ram_cache_saves.load()));
    j.set("reasoning_effort_default", st.cfg.default_reasoning_effort);
    if (loaded || vis) {
        const int64_t idle_ms = std::max<int64_t>(0, now_ms() - st.last_activity_ms.load());
        j.set("idle_seconds", static_cast<double>(idle_ms) / 1000.0);
    }
    send_json(sock, 200, "OK", j);
}

void handle_unload(SOCKET sock, ServerState& st) {
    bool unloaded = false;
    {
        std::scoped_lock lk(st.mu, st.vision_mu);
        unloaded = unload_all_locked(st, "requested via /unload");
    }
    Json j = Json::object();
    j.set("status", unloaded ? "unloaded" : "already_unloaded");
    j.set("loaded", false);
    j.set("vision", false);
    send_json(sock, 200, "OK", j);
}

void handle_models(SOCKET sock, ServerState& st) {
    const int64_t created = static_cast<int64_t>(std::time(nullptr));
    auto          make_m  = [&](const std::string& id, int ctx_len) {
        Json m = Json::object();
        m.set("id", id);
        m.set("object", "model");
        m.set("created", created);
        m.set("owned_by", "local");
        m.set("max_model_len", ctx_len);
        m.set("context_window", ctx_len);
        return m;
    };

    Json data = Json::array();
    if (st.cfg.auto_switch_ctx) {
        const AutoCtxModelIds ids = resolve_auto_ctx_ids(st);
        data.push(make_m(ids.id_256k, 262144));
        data.push(make_m(ids.id_512k, 524288));
    } else {
        data.push(make_m(st.cfg.alias, st.active_ctx.load()));
    }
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
    ActiveRequestGuard active_guard(st);
    const Json*        msgs = get_field(body, "messages");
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

    const std::string   model       = get_str(body, "model", st.cfg.alias);
    const EngineProfile want_prof   = resolve_engine_profile(st, model);
    const std::string   prompt_text = render_muse_chat(creq);
    const auto          raw_ids     = st.tok.encode(prompt_text, true);
    if (raw_ids.empty() || static_cast<int>(raw_ids.size()) >= want_prof.max_ctx) {
        send_error(sock, 400, "Bad Request",
                   strfmt("prompt has %d tokens, exceeding max_ctx %d", static_cast<int>(raw_ids.size()),
                          want_prof.max_ctx));
        return;
    }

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
        if (st.mmproj_path.empty()) {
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
        // Fetch image bytes outside vision_mu (so slow remote URLs never stall /unload or other vision clients),
        // then encode on GPU 1 BEFORE taking st.mu so GPU 1 vision overlaps with GPU 0 text!
        std::vector<std::vector<uint8_t>> raw_images;
        raw_images.reserve(image_urls.size());
        try {
            for (const std::string& url : image_urls) {
                raw_images.push_back(fetch_image_url(url, false));
            }
        } catch (const std::exception& e) {
            send_error(sock, 400, "Bad Request", strfmt("failed to decode/encode image: %s", e.what()));
            return;
        }
        std::vector<EncodedImage> encoded;
        encoded.reserve(raw_images.size());
        try {
            std::lock_guard<std::mutex> vlock(st.vision_mu);
            VisionEncoder&              vis = ensure_vision_locked(st);
            for (const auto& bytes : raw_images) {
                encoded.push_back(vis.encode_bytes(bytes));
            }
        } catch (const ServerRuntimeError&) {
            throw;
        } catch (const std::exception& e) {
            send_error(sock, 400, "Bad Request", strfmt("failed to decode/encode image: %s", e.what()));
            return;
        }
        const int E = static_cast<int>(st.model_cfg.n_embd);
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

    const int  n_prompt = static_cast<int>(prompt_ids.size());
    const bool stream   = get_bool(body, "stream", false);
    bool       include_usage = false;
    if (const Json* so = get_field(body, "stream_options"); so && so->is_object()) {
        include_usage = get_bool(*so, "include_usage", false);
    }

    const int         req_max_tokens = static_cast<int>(get_num(body, "max_completion_tokens", get_num(body, "max_tokens", -1)));
    const auto        stops          = parse_stops(body);
    const std::string req_id         = strfmt("chatcmpl-glimmer-%llu", ++st.req_seq);
    const int64_t     created        = static_cast<int64_t>(std::time(nullptr));

    if (n_prompt <= 0 || n_prompt >= want_prof.max_ctx) {
        send_error(sock, 400, "Bad Request",
                   strfmt("prompt has %d tokens, exceeding max_ctx %d", n_prompt, want_prof.max_ctx));
        return;
    }

    std::lock_guard<std::mutex> lock(st.mu);
    Engine&                     eng = ensure_engine_locked(st, model);
    if (n_prompt >= eng.max_ctx()) {
        send_error(sock, 400, "Bad Request",
                   strfmt("prompt has %d tokens, exceeding max_ctx %d", n_prompt, eng.max_ctx()));
        return;
    }
    const int avail      = eng.max_ctx() - n_prompt;
    int       max_tokens = req_max_tokens;
    if (max_tokens <= 0 || max_tokens > avail) max_tokens = avail;

    const SampleParams sp     = parse_sample(body, st.cfg, st.rng);
    const bool         greedy = sp.temperature <= 0.0f;

    const auto   t_pre0 = clock::now();
    const int    cached = eng.prefill(prompt_ids, nullptr, false, nullptr, has_mm ? &mm_input : nullptr);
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
    std::string      finish_reason       = "length";
    int              n_gen               = 0;
    size_t           streamed_tool_calls = 0;
    const auto       t_dec0              = clock::now();

    auto emit_delta = [&](const MuseDelta& d) {
        if (!stream) return;
        const std::string r_txt = d.reasoning.empty() ? std::string() : u8_reason.push(d.reasoning);
        const std::string c_txt = d.content.empty() ? std::string() : u8_content.push(d.content);
        if (r_txt.empty() && c_txt.empty() && d.tool_calls.empty()) return;
        Json delta = Json::object();
        if (!r_txt.empty()) delta.set("reasoning_content", r_txt);
        if (!c_txt.empty()) delta.set("content", c_txt);
        if (!d.tool_calls.empty()) {
            delta.set("tool_calls", tool_calls_to_json(d.tool_calls, true, streamed_tool_calls));
            streamed_tool_calls += d.tool_calls.size();
        }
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

    int32_t              tok = eng.sample_current(sp, greedy);
    std::vector<int32_t> batch_toks;
    eng.reset_dflash_stats();
    auto                 emit_tok = [&](int32_t t) -> bool {
        if (is_stop_token(eng.config(), t)) {
            finish_reason = "stop";
            return false;
        }
        ++n_gen;
        const bool         is_sp = is_special_control(eng.config(), t, st.tok);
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
        if (eng.has_dflash()) {
            eng.step_dflash(tok, sp, greedy, batch_toks);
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
            tok = eng.step_and_sample(tok, sp, greedy);
        }
    }

    sync_engine_telemetry_locked(st);

    const MuseDelta tail = parser.finish();
    emit_delta(tail);
    if (!parser.tool_calls().empty() && finish_reason == "stop") {
        finish_reason = "tool_calls";
    }

    const double dec_ms  = ms_since(t_dec0);
    const int    new_tok = n_prompt - cached;
    if (eng.has_dflash() && eng.dflash_steps() > 0) {
        const double avg_tok =
            static_cast<double>(eng.dflash_accepted() + eng.dflash_steps()) / eng.dflash_steps();
        const double acc_pct = eng.dflash_drafted() > 0
                                   ? 100.0 * static_cast<double>(eng.dflash_accepted()) / eng.dflash_drafted()
                                   : 0.0;
        std::fprintf(stderr,
                     "[chat] prompt=%d (cached=%d, new=%d in %.1f ms = %.1f t/s) gen=%d in %.1f ms (%.2f t/s) "
                     "dflash=(%llu steps, %.2f tok/step, %.1f%% acc) finish=%s\n",
                     n_prompt, cached, new_tok, pre_ms, new_tok > 0 && pre_ms > 0 ? new_tok * 1000.0 / pre_ms : 0.0,
                     n_gen, dec_ms, n_gen > 0 && dec_ms > 0 ? n_gen * 1000.0 / dec_ms : 0.0,
                     static_cast<unsigned long long>(eng.dflash_steps()), avg_tok, acc_pct,
                     finish_reason.c_str());
    } else {
        std::fprintf(stderr,
                     "[chat] prompt=%d (cached=%d, new=%d in %.1f ms = %.1f t/s) gen=%d in %.1f ms (%.2f t/s) finish=%s\n",
                     n_prompt, cached, new_tok, pre_ms, new_tok > 0 && pre_ms > 0 ? new_tok * 1000.0 / pre_ms : 0.0,
                     n_gen, dec_ms, n_gen > 0 && dec_ms > 0 ? n_gen * 1000.0 / dec_ms : 0.0, finish_reason.c_str());
    }
    std::fflush(stderr);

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
    ActiveRequestGuard   active_guard(st);
    const std::string    prompt_text = get_str(body, "prompt", "");
    std::vector<int32_t> prompt_ids;
    if (get_bool(body, "add_bos", true)) prompt_ids.push_back(st.model_cfg.bos_token_id);
    st.tok.encode_append(prompt_text, true, prompt_ids);
    const int  n_prompt       = static_cast<int>(prompt_ids.size());
    const bool stream         = get_bool(body, "stream", false);
    const int  req_max_tokens = static_cast<int>(get_num(body, "max_tokens", 256));

    const auto          stops     = parse_stops(body);
    const std::string   req_id    = strfmt("cmpl-glimmer-%llu", ++st.req_seq);
    const int64_t       created   = static_cast<int64_t>(std::time(nullptr));
    const std::string   model     = get_str(body, "model", st.cfg.alias);
    const EngineProfile want_prof = resolve_engine_profile(st, model);
    if (n_prompt <= 0 || n_prompt >= want_prof.max_ctx) {
        send_error(sock, 400, "Bad Request",
                   strfmt("prompt has %d tokens (max_ctx %d)", n_prompt, want_prof.max_ctx));
        return;
    }

    std::lock_guard<std::mutex> lock(st.mu);
    Engine&                     eng = ensure_engine_locked(st, model);
    if (n_prompt <= 0 || n_prompt >= eng.max_ctx()) {
        send_error(sock, 400, "Bad Request",
                   strfmt("prompt has %d tokens (max_ctx %d)", n_prompt, eng.max_ctx()));
        return;
    }
    const int avail      = eng.max_ctx() - n_prompt;
    int       max_tokens = req_max_tokens;
    if (max_tokens <= 0 || max_tokens > avail) max_tokens = avail;

    const SampleParams sp     = parse_sample(body, st.cfg, st.rng);
    const bool         greedy = sp.temperature <= 0.0f;

    const int   cached = eng.prefill(prompt_ids);
    EventStream sse(sock);
    if (stream && !sse.start()) return;

    Utf8StreamBuf u8;
    std::string   text;
    std::string   finish_reason = "length";
    int           n_gen         = 0;

    int32_t              tok = eng.sample_current(sp, greedy);
    std::vector<int32_t> batch_toks;
    eng.reset_dflash_stats();
    auto                 emit_raw = [&](int32_t t) -> bool {
        if (is_stop_token(eng.config(), t)) {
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
        if (eng.has_dflash()) {
            eng.step_dflash(tok, sp, greedy, batch_toks);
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
            tok = eng.step_and_sample(tok, sp, greedy);
        }
    }

    sync_engine_telemetry_locked(st);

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
                } else if (req.path == "/unload") {
                    handle_unload(sock, *st);
                } else {
                    send_error(sock, 404, "Not Found", "unknown endpoint " + req.path);
                }
            } else {
                send_error(sock, 404, "Not Found", "unknown route");
            }
        } catch (const ServerRuntimeError& e) {
            std::fprintf(stderr, "[server-err] %s\n", e.what());
            std::fflush(stderr);
            send_error(sock, 503, "Service Unavailable", e.what(), "server_error");
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[server-err] %s\n", e.what());
            std::fflush(stderr);
            send_error(sock, 400, "Bad Request", e.what());
        }
    }
    ::closesocket(sock);
}

} // namespace

int run_server(const GgufFile& gguf, const GlimmerConfig& model_cfg, const Tokenizer& tok,
               const Engine::Options& engine_opts, const std::string& mmproj_path,
               const VisionEncoder::Options& vision_opts, const ServerConfig& cfg) {
    WSADATA wsa{};
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        throw std::runtime_error("WSAStartup failed");
    }

    ServerState st(gguf, model_cfg, tok, engine_opts, mmproj_path, vision_opts, cfg);
    if (!cfg.lazy) {
        std::scoped_lock lk(st.mu, st.vision_mu);
        ensure_engine_locked(st);
        if (!mmproj_path.empty()) {
            ensure_vision_locked(st);
        }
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

    if (cfg.idle_unload_sec > 0) {
        std::thread([&st]() {
            const int64_t limit_ms = static_cast<int64_t>(st.cfg.idle_unload_sec) * 1000;
            for (;;) {
                std::this_thread::sleep_for(std::chrono::seconds(2));
                if (st.active_requests.load(std::memory_order_acquire) != 0) continue;
                if (!st.engine_loaded.load() && !st.vision_loaded.load() && st.used_dev_mask.load() == 0) continue;
                if (now_ms() - st.last_activity_ms.load(std::memory_order_relaxed) < limit_ms) continue;
                std::scoped_lock lk(st.mu, st.vision_mu);
                if (st.active_requests.load(std::memory_order_acquire) != 0) continue;
                if (!st.engine && !st.vision && st.used_dev_mask.load() == 0) continue;
                if (now_ms() - st.last_activity_ms.load(std::memory_order_relaxed) < limit_ms) continue;
                unload_all_locked(st, strfmt("idle %ds", st.cfg.idle_unload_sec));
            }
        }).detach();
    }

    if (cfg.lazy) {
        std::fprintf(stderr,
                     "glimmer server listening on http://%s:%u (lazy=on, idle_unload=%ds, auto_ctx=%s, model=%s, "
                     "ctx=%d, kv=%s, vision=%s)\n",
                     cfg.host.c_str(), cfg.port, cfg.idle_unload_sec, cfg.auto_switch_ctx ? "on" : "off",
                     cfg.alias.c_str(), engine_opts.max_ctx, engine_opts.kv_q8 ? "q8_0" : "fp16",
                     mmproj_path.empty() ? "off" : "lazy");
    } else {
        std::fprintf(stderr,
                     "glimmer server listening on http://%s:%u (model=%s, ctx=%d, kv=%s, split=%u, vision=%s, "
                     "idle_unload=%ds)\n",
                     cfg.host.c_str(), cfg.port, cfg.alias.c_str(), st.active_ctx.load(),
                     st.active_kv_q8.load() ? "q8_0" : "fp16", st.active_split_layer.load(),
                     st.vision_loaded.load() ? strfmt("GPU%d", st.active_vision_dev.load()).c_str() : "off",
                     cfg.idle_unload_sec);
    }
    std::fflush(stderr);

    for (;;) {
        SOCKET client = ::accept(listen_sock, nullptr, nullptr);
        if (client == INVALID_SOCKET) continue;
        ::setsockopt(client, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&one), sizeof(one));
        std::thread(handle_client, client, &st).detach();
    }
}

} // namespace glimmer
