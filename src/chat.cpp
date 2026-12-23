#include "chat.h"

#include "common.h"

#include <algorithm>
#include <cctype>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <stdexcept>

namespace glimmer {

namespace {

std::string today_iso_date() {
    std::time_t now = std::time(nullptr);
    std::tm     tmv{};
    localtime_s(&tmv, &now);
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%04d-%02d-%02d", tmv.tm_year + 1900, tmv.tm_mon + 1, tmv.tm_mday);
    return buf;
}

std::string replace_all(std::string s, std::string_view from, std::string_view to) {
    if (from.empty()) return s;
    size_t pos = 0;
    while ((pos = s.find(from, pos)) != std::string::npos) {
        s.replace(pos, from.size(), to);
        pos += to.size();
    }
    return s;
}

std::string lower_ascii(std::string_view s) {
    std::string out(s);
    for (char& ch : out) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return out;
}

std::string trim_ws(std::string_view s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return std::string(s.substr(a, b - a));
}

std::string esc(std::string_view value) {
    std::string s(value);
    s = replace_all(std::move(s), "<|", "< |");
    s = replace_all(std::move(s), "<image>", "< image>");
    s = replace_all(std::move(s), "<video>", "< video>");
    return s;
}

std::string esc_header(std::string_view value) {
    std::string s = esc(value);
    s             = replace_all(std::move(s), "\r", " ");
    s             = replace_all(std::move(s), "\n", " ");
    return s;
}

std::string esc_attr(std::string_view value) {
    std::string s = esc_header(value);
    s             = replace_all(std::move(s), "&", "&amp;");
    s             = replace_all(std::move(s), "\"", "&quot;");
    s             = replace_all(std::move(s), "'", "&#39;");
    s             = replace_all(std::move(s), "<", "&lt;");
    s             = replace_all(std::move(s), ">", "&gt;");
    return s;
}

const Json* field(const Json& o, std::string_view key) {
    if (!o.is_object()) return nullptr;
    for (const auto& [k, v] : o.obj) {
        if (k == key) return &v;
    }
    return nullptr;
}

std::string tojson_spaced(const Json& v);

std::string float_repr(double val) {
    if (!std::isfinite(val)) return std::isnan(val) ? "nan" : val < 0 ? "-inf" : "inf";
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.17g", val);
    std::string s(buf);
    if (s.find('.') == std::string::npos && s.find('e') == std::string::npos && s.find('E') == std::string::npos) {
        s += ".0";
    }
    return s;
}

void write_json_spaced(std::string& out, const Json& v) {
    switch (v.type) {
        case Json::Type::Null:   out += "null"; break;
        case Json::Type::Bool:   out += v.bval ? "true" : "false"; break;
        case Json::Type::Int:    out += std::to_string(v.ival); break;
        case Json::Type::Float:  out += float_repr(v.fval); break;
        case Json::Type::String: Json::append_escaped_string(out, v.sval); break;
        case Json::Type::Array:
            out += '[';
            for (size_t i = 0; i < v.arr.size(); ++i) {
                if (i) out += ", ";
                write_json_spaced(out, v.arr[i]);
            }
            out += ']';
            break;
        case Json::Type::Object:
            out += '{';
            for (size_t i = 0; i < v.obj.size(); ++i) {
                if (i) out += ", ";
                Json::append_escaped_string(out, v.obj[i].first);
                out += ": ";
                write_json_spaced(out, v.obj[i].second);
            }
            out += '}';
            break;
    }
}

std::string tojson_spaced(const Json& v) {
    std::string s;
    write_json_spaced(s, v);
    return s;
}

std::string render_content(const Json* content) {
    if (!content || content->is_null()) return {};
    if (content->is_string()) return esc(content->sval);
    if (content->is_array()) {
        std::string out;
        for (const Json& part : content->arr) {
            if (!part.is_object()) continue;
            const Json* pt = field(part, "type");
            if (!pt || !pt->is_string()) continue;
            const std::string& t = pt->sval;
            if (t == "text" || t == "input_text" || t == "output_text") {
                const Json* txt = field(part, "text");
                if (txt && txt->is_string()) out += esc(txt->sval);
            } else if (t == "image" || t == "input_image" || t == "image_url") {
                out += "<|patch|>";
            } else if (t == "video" || t == "input_video" || t == "video_url") {
                out += "<|video|>";
            }
        }
        return out;
    }
    return {};
}

std::string render_atem(const Json& tc) {
    const Json* fn = field(tc, "function");
    if (!fn || !fn->is_object()) return {};
    const Json* name_j = field(*fn, "name");
    const std::string name = (name_j && name_j->is_string()) ? name_j->sval : "";

    Json        parsed_args = Json::object();
    const Json* args_j      = field(*fn, "arguments");
    if (args_j) {
        if (args_j->is_object()) {
            parsed_args = *args_j;
        } else if (args_j->is_string() && !args_j->sval.empty()) {
            try {
                Json p = Json::parse(args_j->sval);
                if (p.is_object()) parsed_args = std::move(p);
            } catch (...) {
            }
        }
    }

    std::string out = "<atem:function_calls>\n<atem:invoke name=\"" + esc_attr(name) + "\">\n";
    for (const auto& [k, v] : parsed_args.obj) {
        out += "<atem:parameter name=\"" + esc_attr(k) + "\">";
        if (v.is_bool()) {
            out += v.bval ? "true" : "false";
        } else if (v.is_null()) {
            out += "null";
        } else if (v.is_object() || v.is_array()) {
            out += esc(tojson_spaced(v));
        } else if (v.is_string()) {
            out += esc(v.sval);
        } else if (v.is_int()) {
            out += std::to_string(v.ival);
        } else if (v.is_float()) {
            out += float_repr(v.fval);
        }
        out += "</atem:parameter>\n";
    }
    out += "</atem:invoke>\n</atem:function_calls>";
    return out;
}

std::string fn_line(const std::string& name, const Json& fn) {
    const Json* desc_j = field(fn, "description");
    std::string desc   = (desc_j && desc_j->is_string()) ? desc_j->sval : "";
    const Json* p_j    = field(fn, "parameters");
    std::string p_str;
    if (!p_j || !p_j->is_object() || p_j->obj.empty()) {
        p_str = "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}";
    } else if (!field(*p_j, "additionalProperties")) {
        std::string s = tojson_spaced(*p_j);
        if (!s.empty() && s.back() == '}') s.pop_back();
        p_str = s + ", \"additionalProperties\": false}";
    } else {
        p_str = tojson_spaced(*p_j);
    }
    return "\n{\"name\": " + esc(tojson_spaced(Json(name))) + ", \"description\": " + esc(tojson_spaced(Json(desc))) +
           ", \"parameters\": " + esc(p_str) + "}";
}

std::string render_tool_defs(const Json& tools) {
    std::string out;
    out += "In this environment you have access to a set of tools you can use to answer the user's question.\n\n";
    out += "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n";
    out += "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n";
    out += "<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n";
    out += "</atem:invoke>\n</atem:function_calls>\n\n";
    out += "String and scalar parameters should be specified as is, while lists and objects should use JSON format. "
           "Note that spaces for string values are not stripped. The output is not expected to be valid XML and is "
           "parsed with regular expressions.\n";
    out += "Here are the functions available in JSONSchema format:\n";

    std::string meta, fns;
    bool        loose = false;
    for (const Json& tool : tools.arr) {
        if (!tool.is_object()) continue;
        const Json* fn     = field(tool, "function");
        const Json& fn_obj = (fn && fn->is_object()) ? *fn : tool;
        const Json* name_j = field(fn_obj, "name");
        if (!name_j || !name_j->is_string()) continue;
        if (!loose) {
            meta += "\n{\"name\": \"\", \"description\": \"\"}";
            loose = true;
        }
        fns += fn_line(name_j->sval, fn_obj);
    }
    out += "// Tool metadata" + meta + "\n// Function schemas" + fns + "\n\n";
    out += "Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call "
           "as its own message (one tool call per message) in consecutive messages, as shown below:\n";
    out += "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather "
           "than `example_tool_name_1.example_function_name_1`)\n\n";
    out += "to=example_tool_name_1.example_function_name_1\n\n";
    out += "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n";
    out += "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n";
    out += "</atem:invoke>\n</atem:function_calls>\n\n";
    out += "to=example_tool_name_2.example_function_name_2\n\n";
    out += "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n";
    out += "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\n"
           "that can span\n\"multiple\" lines\n</atem:parameter>\n";
    out += "<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n";
    out += "</atem:invoke>\n</atem:function_calls>\n\n";
    out += "Tool Use Constraints:\n";
    out += "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them "
           "across separate messages in the same assistant turn, one per message.";
    return out;
}

std::string render_valid_recipients(const Json* tools) {
    std::vector<std::string> recipients;
    std::string              out = "Use the appropriate recipient for each message:\n\n";
    recipients.push_back("\"self\"");
    out += "- \"self\": private reasoning and tool planning.\n";
    recipients.push_back("\"commentary\"");
    out += "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including "
           "messages sent to the user before or between tool calls.\n";
    if (tools && tools->is_array() && !tools->arr.empty()) {
        std::string first_name;
        for (const Json& tool : tools->arr) {
            if (!tool.is_object()) continue;
            const Json* fn     = field(tool, "function");
            const Json& fn_obj = (fn && fn->is_object()) ? *fn : tool;
            const Json* nm     = field(fn_obj, "name");
            if (nm && nm->is_string()) {
                first_name = nm->sval;
                break;
            }
        }
        if (!first_name.empty()) {
            recipients.push_back("\"" + esc_header("[func_name] (e.g., " + first_name + ")") + "\"");
        }
        out += "- \"tool\" or \"[tool name]\": the name of the tool to call.\n";
    }
    recipients.push_back("\"user\"");
    out += "- \"user\": messages that end the assistant turn, such as a completed response or clarification question "
           "that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n# Valid "
           "recipients: ";
    for (size_t i = 0; i < recipients.size(); ++i) {
        if (i) out += ", ";
        out += recipients[i];
    }
    out += ".";
    return out;
}

std::string unescape_xml_attr(std::string s) {
    s = replace_all(std::move(s), "&quot;", "\"");
    s = replace_all(std::move(s), "&#39;", "'");
    s = replace_all(std::move(s), "&lt;", "<");
    s = replace_all(std::move(s), "&gt;", ">");
    s = replace_all(std::move(s), "&amp;", "&");
    return s;
}

// Parse <atem:function_calls><atem:invoke name="..."><atem:parameter name="k">v</atem:parameter>...</atem:invoke></atem:function_calls>
bool parse_atem_call(std::string_view text, const std::string& fallback_name, std::string& out_name,
                     std::string& out_args_json) {
    out_name = fallback_name;
    const size_t inv = text.find("<atem:invoke");
    if (inv != std::string_view::npos) {
        const size_t npos = text.find("name=\"", inv);
        if (npos != std::string_view::npos) {
            const size_t nend = text.find('"', npos + 6);
            if (nend != std::string_view::npos) {
                out_name = unescape_xml_attr(std::string(text.substr(npos + 6, nend - (npos + 6))));
            }
        }
    }
    Json   args = Json::object();
    size_t pos  = 0;
    while ((pos = text.find("<atem:parameter", pos)) != std::string_view::npos) {
        const size_t npos = text.find("name=\"", pos);
        if (npos == std::string_view::npos) break;
        const size_t nend = text.find('"', npos + 6);
        if (nend == std::string_view::npos) break;
        const std::string pname = unescape_xml_attr(std::string(text.substr(npos + 6, nend - (npos + 6))));
        const size_t      gt    = text.find('>', nend);
        if (gt == std::string_view::npos) break;
        const size_t close = text.find("</atem:parameter>", gt + 1);
        if (close == std::string_view::npos) break;
        const std::string pval(text.substr(gt + 1, close - (gt + 1)));
        // Try JSON parse for numbers/bools/objects/arrays; keep as string if plain text
        const std::string trimmed = trim_ws(pval);
        bool              parsed  = false;
        if (!trimmed.empty() &&
            (trimmed.front() == '{' || trimmed.front() == '[' || trimmed == "true" || trimmed == "false" ||
             trimmed == "null" || std::isdigit(static_cast<unsigned char>(trimmed.front())) ||
             (trimmed.front() == '-' && trimmed.size() > 1 && std::isdigit(static_cast<unsigned char>(trimmed[1]))))) {
            try {
                args.set(pname, Json::parse(trimmed));
                parsed = true;
            } catch (...) {
            }
        }
        if (!parsed) args.set(pname, Json(pval));
        pos = close + 17;
    }
    out_args_json = args.dump();
    return !out_name.empty();
}

} // namespace

std::string render_muse_chat(const ChatRequest& req) {
    if (!req.messages || !req.messages->is_array()) {
        throw std::runtime_error("chat template requires a messages array");
    }

    // Reasoning effort map from chat_template.jinja: {'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512}
    const std::string eff = lower_ascii(req.reasoning_effort.empty() ? "medium" : req.reasoning_effort);
    int               strength = 32;
    bool              thinking = req.enable_thinking;
    if (eff == "off" || eff == "none") {
        strength = 8;
        thinking = false;
    } else if (eff == "low") {
        strength = 8;
    } else if (eff == "medium") {
        strength = 32;
    } else if (eff == "high") {
        strength = 256;
    } else if (eff == "xhigh") {
        strength = 512;
    } else {
        throw std::runtime_error(
            strfmt("Unsupported reasoning_effort: '%s' (expected off, low, medium, high, xhigh)", eff.c_str()));
    }

    const auto& msgs  = req.messages->arr;
    size_t      start = 0;
    std::string instructions;
    if (!msgs.empty() && msgs[0].is_object()) {
        const Json* r = field(msgs[0], "role");
        if (r && r->is_string() && (r->sval == "system" || r->sval == "developer")) {
            instructions = render_content(field(msgs[0], "content"));
            instructions = replace_all(std::move(instructions), "Reasoning effort", "Reasoning strength");
            instructions = replace_all(std::move(instructions), "Reasoning Effort", "Reasoning Strength");
            instructions = replace_all(std::move(instructions), "reasoning effort", "reasoning strength");
            instructions = replace_all(std::move(instructions), "REASONING EFFORT", "REASONING STRENGTH");
            start        = 1;
        }
    }

    const bool has_tools = req.tools && req.tools->is_array() && !req.tools->arr.empty();

    std::vector<std::string> sys_parts;
    sys_parts.push_back("You are an open source large language model trained by Meta Superintelligence Labs");
    sys_parts.push_back("Knowledge cutoff: " + req.cutoff_date + ".");
    const std::string cdate = req.current_date.empty() ? today_iso_date() : req.current_date;
    if (!cdate.empty()) sys_parts.push_back("Current date: " + cdate + ".");
    if (!instructions.empty()) sys_parts.push_back(instructions);
    if (has_tools) sys_parts.push_back(trim_ws(render_tool_defs(*req.tools)));

    if (req.response_format && req.response_format->is_object()) {
        const Json* rt = field(*req.response_format, "type");
        if (rt && rt->is_string() && rt->sval == "json_schema") {
            const Json* js = field(*req.response_format, "json_schema");
            if (js && js->is_object()) {
                const Json* sc = field(*js, "schema");
                if (sc && sc->is_object()) {
                    sys_parts.push_back("In your final response to the user's latest message the output must adhere "
                                        "to the following json schema: " +
                                        esc(tojson_spaced(*sc)));
                }
            }
        }
    }

    if (lower_ascii(instructions).find("reasoning strength:") == std::string::npos) {
        sys_parts.push_back("Reasoning strength: " + std::to_string(strength) + ".");
    }
    sys_parts.push_back(trim_ws(render_valid_recipients(has_tools ? req.tools : nullptr)));

    std::string out = "<|begin_of_text|><|start|>system<|message|>";
    for (size_t i = 0; i < sys_parts.size(); ++i) {
        if (i) out += "\n\n";
        out += sys_parts[i];
    }
    out += "<|eot|>";

    for (size_t i = start; i < msgs.size(); ++i) {
        const Json& m = msgs[i];
        if (!m.is_object()) continue;
        const Json* rj = field(m, "role");
        if (!rj || !rj->is_string()) continue;
        const std::string& role = rj->sval;

        bool next_same_role = false;
        if (i + 1 < msgs.size() && msgs[i + 1].is_object()) {
            const Json* nr = field(msgs[i + 1], "role");
            next_same_role = (nr && nr->is_string() && nr->sval == role);
        }
        const char* end_token = next_same_role ? "<|eom|>" : "<|eot|>";

        if (role == "system" || role == "developer") {
            out += "<|start|>" + role + "<|message|>" + render_content(field(m, "content")) + "<|eot|>";
        } else if (role == "user") {
            out += "<|start|>user<|message|>" + render_content(field(m, "content")) + "<|eot|>";
        } else if (role == "tool") {
            std::string tname;
            if (const Json* nj = field(m, "name"); nj && nj->is_string()) tname = nj->sval;
            if (tname.empty()) {
                std::string tcid;
                if (const Json* cj = field(m, "tool_call_id"); cj && cj->is_string()) tcid = cj->sval;
                tname = tcid;
                for (const Json& prev : msgs) {
                    const Json* tcs = field(prev, "tool_calls");
                    if (!tcs || !tcs->is_array()) continue;
                    for (const Json& tc : tcs->arr) {
                        const Json* idj = field(tc, "id");
                        const Json* fnj = field(tc, "function");
                        if (idj && idj->is_string() && idj->sval == tcid && fnj && fnj->is_object()) {
                            const Json* fnm = field(*fnj, "name");
                            if (fnm && fnm->is_string()) tname = fnm->sval;
                        }
                    }
                }
            }
            if (tname.empty()) tname = "tool";
            out += "<|start|>tool " + esc_header(tname) + "<|message|><tool_output name=\"" + esc_attr(tname) +
                   "\">\n" + render_content(field(m, "content")) + "\n</tool_output><|eot|>";
        } else if (role == "assistant") {
            std::string reasoning;
            if (const Json* rc = field(m, "reasoning_content"); rc && rc->is_string()) reasoning = rc->sval;
            else if (const Json* rr = field(m, "reasoning"); rr && rr->is_string()) reasoning = rr->sval;
            if (!reasoning.empty()) {
                out += "<|start|>assistant to=self<|message|>" + esc(reasoning) + "<|eom|>";
            }
            const std::string body = render_content(field(m, "content"));
            const Json*       tcs  = field(m, "tool_calls");
            if (tcs && tcs->is_array() && !tcs->arr.empty()) {
                if (!body.empty()) {
                    out += "<|start|>assistant to=commentary<|message|>" + body + "<|eom|>";
                }
                for (size_t k = 0; k < tcs->arr.size(); ++k) {
                    const Json& tc    = tcs->arr[k];
                    std::string fname = "tool";
                    if (const Json* fnj = field(tc, "function"); fnj && fnj->is_object()) {
                        if (const Json* nm = field(*fnj, "name"); nm && nm->is_string()) fname = nm->sval;
                    }
                    out += "<|start|>assistant to=" + esc_header(fname) + "<|message|>" + render_atem(tc);
                    out += (k + 1 == tcs->arr.size()) ? end_token : "<|eom|>";
                }
            } else if (!body.empty() || reasoning.empty()) {
                std::string recipient = "user";
                if (const Json* rec = field(m, "recipient"); rec && rec->is_string() && !rec->sval.empty()) {
                    recipient = rec->sval;
                }
                const bool end_turn = (recipient == "user");
                out += "<|start|>assistant to=" + esc_header(recipient) + "<|message|>" + body +
                       (end_turn ? "<|eot|>" : "<|eom|>");
            }
        }
    }

    if (req.add_generation_prompt) {
        out += "<|start|>assistant";
        if (!thinking) {
            out += " to=user<|message|>";
        }
    }
    return out;
}

// ---------------------------------------------------------------------------------------------------------------
// MuseStreamParser

MuseStreamParser::MuseStreamParser(bool initial_user_channel, bool extract_reasoning)
    : state_(initial_user_channel ? State::BodyContent : State::Header), extract_reasoning_(extract_reasoning) {}

void MuseStreamParser::flush_tool_body(MuseDelta& out) {
    if (tool_buf_.empty() && tool_name_.empty()) return;
    std::string fname, fargs;
    if (parse_atem_call(tool_buf_, tool_name_, fname, fargs)) {
        ParsedToolCall tc;
        tc.id             = strfmt("call_%d", ++tool_seq_);
        tc.name           = std::move(fname);
        tc.arguments_json = std::move(fargs);
        tool_calls_.push_back(tc);
        out.tool_calls.push_back(std::move(tc));
    }
    tool_name_.clear();
    tool_buf_.clear();
}

MuseDelta MuseStreamParser::feed(std::string_view piece, bool is_special) {
    MuseDelta out;

    if (is_special) {
        if (piece == "<|eot|>" || piece == "<|end_of_text|>") {
            if (state_ == State::BodyTool) flush_tool_body(out);
            state_ = State::WaitStart;
            return out;
        }
        if (piece == "<|eom|>") {
            if (state_ == State::BodyTool) flush_tool_body(out);
            state_ = State::WaitStart;
            header_buf_.clear();
            return out;
        }
        if (piece == "<|start|>") {
            if (state_ == State::BodyTool) flush_tool_body(out);
            state_ = State::Header;
            header_buf_.clear();
            return out;
        }
        if (piece == "<|message|>") {
            if (state_ == State::Header) {
                const std::string hdr = trim_ws(header_buf_);
                header_buf_.clear();
                std::string recipient;
                const size_t tp = hdr.find("to=");
                if (tp != std::string::npos) {
                    recipient = trim_ws(hdr.substr(tp + 3));
                }
                if (recipient == "self") {
                    state_ = extract_reasoning_ ? State::BodySelf : State::BodyContent;
                } else if (recipient.empty() || recipient == "user" || recipient == "commentary") {
                    state_ = State::BodyContent;
                } else {
                    tool_name_ = recipient;
                    tool_buf_.clear();
                    state_ = State::BodyTool;
                }
            }
            return out;
        }
        // Other special tokens are ignored in output text
        return out;
    }

    switch (state_) {
        case State::WaitStart:
            // Tolerate raw text if model omits <|start|> after <|eom|>
            header_buf_ += piece;
            if (header_buf_.size() > 64) {
                state_ = State::BodyContent;
                out.content += header_buf_;
                full_content_ += header_buf_;
                header_buf_.clear();
            }
            break;
        case State::Header:
            header_buf_ += piece;
            // Fallback: if model never emits <|message|> after >96 chars, treat as plain content
            if (header_buf_.size() > 96) {
                state_ = State::BodyContent;
                out.content += header_buf_;
                full_content_ += header_buf_;
                header_buf_.clear();
            }
            break;
        case State::BodySelf:
            out.reasoning += piece;
            full_reasoning_ += piece;
            break;
        case State::BodyContent:
            out.content += piece;
            full_content_ += piece;
            break;
        case State::BodyTool:
            tool_buf_ += piece;
            break;
    }
    return out;
}

MuseDelta MuseStreamParser::finish() {
    MuseDelta out;
    if (state_ == State::BodyTool) {
        flush_tool_body(out);
    } else if (state_ == State::Header && !header_buf_.empty()) {
        // Only flush if it wasn't just a partial "assistant to=..." header
        if (header_buf_.find("to=") == std::string::npos && header_buf_ != "assistant") {
            out.content += header_buf_;
            full_content_ += header_buf_;
        }
        header_buf_.clear();
    }
    return out;
}

} // namespace glimmer
