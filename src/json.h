#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace glimmer {

// Compact RFC-8259 JSON DOM (preserves insertion order in objects for exact Jinja tojson parity)
struct Json {
    enum class Type { Null, Bool, Int, Float, String, Array, Object };

    Type type = Type::Null;
    bool bval = false;
    int64_t ival = 0;
    double fval = 0.0;
    std::string sval;
    std::vector<Json> arr;
    std::vector<std::pair<std::string, Json>> obj;

    Json() = default;
    Json(std::nullptr_t) : type(Type::Null) {}
    Json(bool b) : type(Type::Bool), bval(b) {}
    Json(int v) : type(Type::Int), ival(v) {}
    Json(int64_t v) : type(Type::Int), ival(v) {}
    Json(size_t v) : type(Type::Int), ival((int64_t)v) {}
    Json(double v) : type(Type::Float), fval(v) {}
    Json(const char* s) : type(Type::String), sval(s ? s : "") {}
    Json(std::string s) : type(Type::String), sval(std::move(s)) {}

    static Json array() { Json j; j.type = Type::Array; return j; }
    static Json object() { Json j; j.type = Type::Object; return j; }

    bool is_null()   const { return type == Type::Null; }
    bool is_bool()   const { return type == Type::Bool; }
    bool is_int()    const { return type == Type::Int; }
    bool is_float()  const { return type == Type::Float; }
    bool is_number() const { return type == Type::Int || type == Type::Float; }
    bool is_string() const { return type == Type::String; }
    bool is_array()  const { return type == Type::Array; }
    bool is_object() const { return type == Type::Object; }

    double as_double(double def = 0.0) const {
        if (type == Type::Float) return fval;
        if (type == Type::Int) return (double)ival;
        return def;
    }
    int64_t as_int(int64_t def = 0) const {
        if (type == Type::Int) return ival;
        if (type == Type::Float) return (int64_t)fval;
        return def;
    }
    bool as_bool(bool def = false) const {
        return type == Type::Bool ? bval : def;
    }
    const std::string& as_string() const {
        static const std::string empty;
        return type == Type::String ? sval : empty;
    }

    const Json* find(const std::string& key) const {
        if (type != Type::Object) return nullptr;
        for (const auto& kv : obj) {
            if (kv.first == key) return &kv.second;
        }
        return nullptr;
    }
    Json* find_mut(const std::string& key) {
        if (type != Type::Object) return nullptr;
        for (auto& kv : obj) {
            if (kv.first == key) return &kv.second;
        }
        return nullptr;
    }
    bool has(const std::string& key) const { return find(key) != nullptr; }

    void set(const std::string& key, Json val) {
        if (type != Type::Object) type = Type::Object;
        for (auto& kv : obj) {
            if (kv.first == key) { kv.second = std::move(val); return; }
        }
        obj.emplace_back(key, std::move(val));
    }

    void push(Json val) {
        if (type != Type::Array) type = Type::Array;
        arr.push_back(std::move(val));
    }

    static void append_escaped_string(std::string& out, const std::string& s) {
        out.push_back('"');
        for (unsigned char c : s) {
            switch (c) {
                case '"':  out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\b': out += "\\b"; break;
                case '\f': out += "\\f"; break;
                case '\n': out += "\\n"; break;
                case '\r': out += "\\r"; break;
                case '\t': out += "\\t"; break;
                default:
                    if (c < 0x20) {
                        char buf[8];
                        std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
                        out += buf;
                    } else {
                        out.push_back((char)c); // ensure_ascii=False: preserve raw UTF-8
                    }
                    break;
            }
        }
        out.push_back('"');
    }

    void dump_to(std::string& out, bool space_after_sep = false) const {
        switch (type) {
            case Type::Null: out += "null"; break;
            case Type::Bool: out += (bval ? "true" : "false"); break;
            case Type::Int: {
                char buf[32];
                std::snprintf(buf, sizeof(buf), "%lld", (long long)ival);
                out += buf;
                break;
            }
            case Type::Float: {
                if (!std::isfinite(fval)) { out += "null"; break; }
                char buf[64];
                std::snprintf(buf, sizeof(buf), "%.15g", fval);
                // Ensure JSON floats stay distinguishable if needed, standard %.15g is valid JSON
                out += buf;
                break;
            }
            case Type::String:
                append_escaped_string(out, sval);
                break;
            case Type::Array:
                out.push_back('[');
                for (size_t i = 0; i < arr.size(); ++i) {
                    if (i > 0) { out.push_back(','); if (space_after_sep) out.push_back(' '); }
                    arr[i].dump_to(out, space_after_sep);
                }
                out.push_back(']');
                break;
            case Type::Object:
                out.push_back('{');
                for (size_t i = 0; i < obj.size(); ++i) {
                    if (i > 0) { out.push_back(','); if (space_after_sep) out.push_back(' '); }
                    append_escaped_string(out, obj[i].first);
                    out.push_back(':');
                    if (space_after_sep) out.push_back(' ');
                    obj[i].second.dump_to(out, space_after_sep);
                }
                out.push_back('}');
                break;
        }
    }

    std::string dump(bool space_after_sep = false) const {
        std::string out;
        out.reserve(64);
        dump_to(out, space_after_sep);
        return out;
    }

    static Json parse(const std::string& input) {
        Json        out;
        std::string err;
        if (!parse(input, out, &err)) throw std::runtime_error("JSON parse error: " + err);
        return out;
    }

    static bool parse(const std::string& input, Json& out, std::string* err = nullptr) {
        size_t pos = 0;
        auto skip_ws = [&]() {
            while (pos < input.size()) {
                char c = input[pos];
                if (c == ' ' || c == '\t' || c == '\r' || c == '\n') ++pos;
                else break;
            }
        };
        auto fail = [&](const char* msg) -> bool {
            if (err) *err = std::string(msg) + " at offset " + std::to_string(pos);
            return false;
        };
        auto parse_hex4 = [&](uint32_t& v) -> bool {
            if (pos + 4 > input.size()) return false;
            v = 0;
            for (int k = 0; k < 4; ++k) {
                char c = input[pos++];
                v <<= 4;
                if (c >= '0' && c <= '9') v |= (uint32_t)(c - '0');
                else if (c >= 'a' && c <= 'f') v |= (uint32_t)(c - 'a' + 10);
                else if (c >= 'A' && c <= 'F') v |= (uint32_t)(c - 'A' + 10);
                else return false;
            }
            return true;
        };
        auto append_utf8 = [](std::string& s, uint32_t cp) {
            if (cp < 0x80) {
                s.push_back((char)cp);
            } else if (cp < 0x800) {
                s.push_back((char)(0xC0 | (cp >> 6)));
                s.push_back((char)(0x80 | (cp & 0x3F)));
            } else if (cp < 0x10000) {
                s.push_back((char)(0xE0 | (cp >> 12)));
                s.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
                s.push_back((char)(0x80 | (cp & 0x3F)));
            } else {
                s.push_back((char)(0xF0 | (cp >> 18)));
                s.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
                s.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
                s.push_back((char)(0x80 | (cp & 0x3F)));
            }
        };
        auto parse_string = [&](std::string& s) -> bool {
            if (pos >= input.size() || input[pos] != '"') return fail("Expected '\"'");
            ++pos;
            s.clear();
            while (pos < input.size()) {
                char c = input[pos++];
                if (c == '"') return true;
                if (c == '\\') {
                    if (pos >= input.size()) return fail("Unterminated escape");
                    char e = input[pos++];
                    switch (e) {
                        case '"':  s.push_back('"'); break;
                        case '\\': s.push_back('\\'); break;
                        case '/':  s.push_back('/'); break;
                        case 'b':  s.push_back('\b'); break;
                        case 'f':  s.push_back('\f'); break;
                        case 'n':  s.push_back('\n'); break;
                        case 'r':  s.push_back('\r'); break;
                        case 't':  s.push_back('\t'); break;
                        case 'u': {
                            uint32_t cp = 0;
                            if (!parse_hex4(cp)) return fail("Invalid \\u escape");
                            if (cp >= 0xD800 && cp <= 0xDBFF && pos + 6 <= input.size() &&
                                input[pos] == '\\' && input[pos + 1] == 'u') {
                                pos += 2;
                                uint32_t lo = 0;
                                if (!parse_hex4(lo)) return fail("Invalid surrogate \\u");
                                if (lo >= 0xDC00 && lo <= 0xDFFF) {
                                    cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                                }
                            }
                            append_utf8(s, cp);
                            break;
                        }
                        default: return fail("Unknown escape char");
                    }
                } else {
                    s.push_back(c);
                }
            }
            return fail("Unterminated string");
        };

        auto parse_val = [&](auto& self, Json& dst, int depth) -> bool {
            if (depth > 128) return fail("JSON nesting too deep");
            skip_ws();
            if (pos >= input.size()) return fail("Unexpected EOF");
            char c = input[pos];
            if (c == '"') {
                dst.type = Type::String;
                return parse_string(dst.sval);
            }
            if (c == '{') {
                ++pos;
                dst = Json::object();
                skip_ws();
                if (pos < input.size() && input[pos] == '}') { ++pos; return true; }
                while (true) {
                    skip_ws();
                    std::string key;
                    if (!parse_string(key)) return false;
                    skip_ws();
                    if (pos >= input.size() || input[pos] != ':') return fail("Expected ':'");
                    ++pos;
                    Json val;
                    if (!self(self, val, depth + 1)) return false;
                    dst.set(key, std::move(val));
                    skip_ws();
                    if (pos >= input.size()) return fail("Unterminated object");
                    if (input[pos] == '}') { ++pos; return true; }
                    if (input[pos] != ',') return fail("Expected ',' or '}'");
                    ++pos;
                }
            }
            if (c == '[') {
                ++pos;
                dst = Json::array();
                skip_ws();
                if (pos < input.size() && input[pos] == ']') { ++pos; return true; }
                while (true) {
                    Json elem;
                    if (!self(self, elem, depth + 1)) return false;
                    dst.arr.push_back(std::move(elem));
                    skip_ws();
                    if (pos >= input.size()) return fail("Unterminated array");
                    if (input[pos] == ']') { ++pos; return true; }
                    if (input[pos] != ',') return fail("Expected ',' or ']'");
                    ++pos;
                }
            }
            if (c == 't' && input.compare(pos, 4, "true") == 0) {
                pos += 4; dst = Json(true); return true;
            }
            if (c == 'f' && input.compare(pos, 5, "false") == 0) {
                pos += 5; dst = Json(false); return true;
            }
            if (c == 'n' && input.compare(pos, 4, "null") == 0) {
                pos += 4; dst = Json(nullptr); return true;
            }
            if (c == '-' || (c >= '0' && c <= '9')) {
                size_t start = pos;
                if (input[pos] == '-') ++pos;
                bool is_float = false;
                while (pos < input.size() && input[pos] >= '0' && input[pos] <= '9') ++pos;
                if (pos < input.size() && input[pos] == '.') {
                    is_float = true; ++pos;
                    while (pos < input.size() && input[pos] >= '0' && input[pos] <= '9') ++pos;
                }
                if (pos < input.size() && (input[pos] == 'e' || input[pos] == 'E')) {
                    is_float = true; ++pos;
                    if (pos < input.size() && (input[pos] == '+' || input[pos] == '-')) ++pos;
                    while (pos < input.size() && input[pos] >= '0' && input[pos] <= '9') ++pos;
                }
                std::string num = input.substr(start, pos - start);
                if (is_float) {
                    char* endp = nullptr;
                    dst = Json(std::strtod(num.c_str(), &endp));
                    if (!endp || *endp != '\0') return fail("Invalid float");
                } else {
                    char* endp = nullptr;
                    long long iv = std::strtoll(num.c_str(), &endp, 10);
                    if (!endp || *endp != '\0') return fail("Invalid int");
                    dst = Json((int64_t)iv);
                }
                return true;
            }
            return fail("Unexpected token");
        };

        if (!parse_val(parse_val, out, 0)) return false;
        skip_ws();
        if (pos != input.size()) return fail("Trailing characters after JSON");
        return true;
    }
};

} // namespace glimmer
