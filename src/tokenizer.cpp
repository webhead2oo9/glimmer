#include "tokenizer.h"

#include "common.h"
#include "gguf.h"
#include "unicode_table.h"

#include <algorithm>
#include <stdexcept>

namespace glimmer {

namespace {

constexpr uint32_t kInvalidCpt  = 0xFFFFFFFFu;
constexpr uint32_t kReplacement = 0xFFFD;

enum : int64_t {
    kTypeUndefined   = 0,
    kTypeNormal      = 1,
    kTypeUnknown     = 2,
    kTypeControl     = 3,
    kTypeUserDefined = 4,
    kTypeUnused      = 5,
    kTypeByte        = 6,
};

uint32_t next_cpt(std::string_view s, size_t& i) {
    const auto    b    = [&](size_t k) { return static_cast<uint8_t>(s[i + k]); };
    const auto    cont = [&](size_t k) { return (b(k) & 0xC0) == 0x80; };
    const uint8_t b0   = b(0);
    if (!(b0 & 0x80)) {
        i += 1;
        return b0;
    }
    if (b0 & 0x40) {
        if (!(b0 & 0x20)) {
            if (i + 1 < s.size() && cont(1)) {
                const uint32_t c = ((b0 & 0x1Fu) << 6) | (b(1) & 0x3Fu);
                if (c >= 0x80) {
                    i += 2;
                    return c;
                }
            }
        } else if (!(b0 & 0x10)) {
            if (i + 2 < s.size() && cont(1) && cont(2)) {
                const uint32_t c = ((b0 & 0x0Fu) << 12) | ((b(1) & 0x3Fu) << 6) | (b(2) & 0x3Fu);
                if (c >= 0x800) {
                    i += 3;
                    return c;
                }
            }
        } else if (!(b0 & 0x08)) {
            if (i + 3 < s.size() && cont(1) && cont(2) && cont(3)) {
                const uint32_t c =
                    ((b0 & 0x07u) << 18) | ((b(1) & 0x3Fu) << 12) | ((b(2) & 0x3Fu) << 6) | (b(3) & 0x3Fu);
                if (c >= 0x10000 && c <= 0x10FFFF) {
                    i += 4;
                    return c;
                }
            }
        }
    }
    i += 1;
    return kInvalidCpt;
}

struct ByteMap {
    uint32_t to_cpt[256];
    int16_t  to_byte[256 + 68];

    ByteMap() {
        std::fill(std::begin(to_byte), std::end(to_byte), int16_t{-1});
        const auto printable = [](int ch) {
            return (ch >= 0x21 && ch <= 0x7E) || (ch >= 0xA1 && ch <= 0xAC) || ch >= 0xAE;
        };
        uint32_t n = 0;
        for (int ch = 0; ch < 256; ++ch) {
            to_cpt[ch]          = printable(ch) ? static_cast<uint32_t>(ch) : 256 + n++;
            to_byte[to_cpt[ch]] = static_cast<int16_t>(ch);
        }
    }
};

bool bytes_of_text(std::string_view text, const ByteMap& map, std::string& out) {
    out.clear();
    for (size_t i = 0; i < text.size();) {
        const uint32_t c = next_cpt(text, i);
        if (c >= std::size(map.to_byte) || map.to_byte[c] < 0) return false;
        out.push_back(static_cast<char>(map.to_byte[c]));
    }
    return true;
}

void append_utf8(uint32_t c, std::string& out) {
    if (c <= 0x7F) {
        out.push_back(static_cast<char>(c));
    } else if (c <= 0x7FF) {
        out.push_back(static_cast<char>(0xC0 | (c >> 6)));
        out.push_back(static_cast<char>(0x80 | (c & 0x3F)));
    } else if (c <= 0xFFFF) {
        out.push_back(static_cast<char>(0xE0 | (c >> 12)));
        out.push_back(static_cast<char>(0x80 | ((c >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (c & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (c >> 18)));
        out.push_back(static_cast<char>(0x80 | ((c >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((c >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (c & 0x3F)));
    }
}

uint32_t fold_contraction(uint32_t c) {
    if (c == 0x017Fu) return 's'; // Unicode case folding of long s
    return (c >= 'A' && c <= 'Z') ? (c + ('a' - 'A')) : c;
}

// Exact port of llama.cpp's LLAMA_VOCAB_PRE_TYPE_GPT4O (o200k / llama4) pre-tokenizer regex:
//   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
// | [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?
// | \p{N}{1,3}
// |  ?[^\s\p{L}\p{N}]+[\r\n/]*
// | \s*[\r\n]+
// | \s+(?!\S)
// | \s+
void split_gpt4o(const uint32_t* cpts, const uint8_t* flags, size_t n, std::vector<size_t>& ends) {
    using namespace unicode;
    const auto cpt_at   = [&](size_t p) -> uint32_t { return p < n ? cpts[p] : kInvalidCpt; };
    const auto flags_at = [&](size_t p) -> uint8_t { return p < n ? flags[p] : 0; };
    const auto is_rn    = [](uint32_t c) { return c == '\r' || c == '\n'; };
    const auto is_upper = [&](size_t p) { return (flags_at(p) & kUpperClass) != 0; };
    const auto is_lower = [&](size_t p) { return (flags_at(p) & kLowerClass) != 0; };
    const auto is_lead  = [&](size_t p) {
        if (p >= n) return false;
        const uint32_t c = cpts[p];
        const uint8_t  f = flags[p];
        return !(c == '\r' || c == '\n' || (f & (kLetter | kNumber)));
    };

    const auto contraction = [&](size_t end) -> size_t {
        if (cpt_at(end) == '\'' && end + 1 < n) {
            const uint32_t c1 = fold_contraction(cpts[end + 1]);
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                return end + 2;
            }
            if (end + 2 < n) {
                const uint32_t c2 = fold_contraction(cpts[end + 2]);
                if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                    return end + 3;
                }
            }
        }
        return end;
    };

    const auto word_alt1 = [&](size_t p) -> size_t {
        size_t upper_end = p;
        while (is_upper(upper_end)) ++upper_end;
        size_t end = p;
        if (is_lower(upper_end)) {
            end = upper_end;
            while (is_lower(end)) ++end;
        } else {
            for (size_t i = upper_end; i > p; --i) {
                if (is_lower(i - 1)) {
                    end = i;
                    break;
                }
            }
        }
        return end == p ? p : contraction(end);
    };

    const auto word_alt2 = [&](size_t p) -> size_t {
        size_t end = p;
        while (is_upper(end)) ++end;
        if (end == p) return p;
        while (is_lower(end)) ++end;
        return contraction(end);
    };

    size_t pos = 0;
    while (pos < n) {
        // 1. o200k_words: alt1 (with opt lead), then alt2 (with opt lead)
        size_t word_end = pos;
        if (is_lead(pos)) {
            const size_t e = word_alt1(pos + 1);
            if (e > pos + 1) word_end = e;
        }
        if (word_end == pos) word_end = word_alt1(pos);
        if (word_end == pos && is_lead(pos)) {
            const size_t e = word_alt2(pos + 1);
            if (e > pos + 1) word_end = e;
        }
        if (word_end == pos) word_end = word_alt2(pos);
        if (word_end > pos) {
            pos = word_end;
            ends.push_back(pos);
            continue;
        }

        const uint32_t c = cpts[pos];
        const uint8_t  f = flags[pos];

        // 2. \p{N}{1,3}
        if (f & kNumber) {
            size_t cnt = 1;
            while (cnt < 3 && (flags_at(pos + cnt) & kNumber)) ++cnt;
            pos += cnt;
            ends.push_back(pos);
            continue;
        }

        // 3.  ?[^\s\p{L}\p{N}]+[\r\n/]*
        constexpr uint8_t kNonPunct = kSpace | kLetter | kNumber;
        uint8_t           f2        = c == ' ' ? flags_at(pos + 1) : f;
        if (!(f2 & kNonPunct) && f2) {
            if (c == ' ') ++pos;
            while (!(flags_at(pos) & kNonPunct) && flags_at(pos)) ++pos;
            while (pos < n && (is_rn(cpts[pos]) || cpts[pos] == '/')) ++pos;
            ends.push_back(pos);
            continue;
        }

        // 4. \s*[\r\n]+ | \s+(?!\S) | \s+
        size_t n_space     = 0;
        size_t last_rn_end = 0;
        while (flags_at(pos + n_space) & kSpace) {
            if (is_rn(cpts[pos + n_space])) last_rn_end = pos + n_space + 1;
            ++n_space;
        }
        if (last_rn_end > 0) {
            pos = last_rn_end;
        } else if (n_space > 1 && pos + n_space < n) {
            pos += n_space - 1;
        } else if (n_space > 0) {
            pos += n_space;
        } else {
            ++pos;
        }
        ends.push_back(pos);
    }
}

} // namespace

struct Tokenizer::Scratch {
    std::vector<uint32_t> cpts;
    std::vector<uint8_t>  flags;
    std::vector<size_t>   offs;
    std::vector<size_t>   ends;
    std::string           clean;

    struct Symbol {
        int32_t  id;
        int32_t  prev;
        int32_t  next;
        uint32_t n;
    };
    struct Bigram {
        int32_t  rank;
        int32_t  left;
        int32_t  right;
        int32_t  result;
        uint32_t n;
    };
    std::vector<Symbol> symbols;
    std::vector<Bigram> queue;
};

size_t Tokenizer::StrHash::operator()(std::string_view s) const noexcept {
    uint64_t h = 0xCBF29CE484222325ull;
    for (const char c : s) h = (h ^ static_cast<uint8_t>(c)) * 0x100000001B3ull;
    return static_cast<size_t>(h ^ (h >> 32));
}

size_t Tokenizer::PairHash::operator()(uint64_t k) const noexcept {
    k = (k ^ (k >> 31)) * 0x9E3779B97F4A7C15ull;
    return static_cast<size_t>(k ^ (k >> 29));
}

Tokenizer::Tokenizer(const GgufFile& f) {
    const std::string model = f.get_str("tokenizer.ggml.model");
    if (model != "gpt2") {
        throw std::runtime_error(strfmt("tokenizer: unsupported model '%s' (want gpt2)", model.c_str()));
    }
    const std::string pre = f.has("tokenizer.ggml.pre") ? f.get_str("tokenizer.ggml.pre") : std::string();
    if (pre != "llama4" && pre != "gpt-4o" && pre != "inkling2" && !pre.empty()) {
        throw std::runtime_error(
            strfmt("tokenizer: unsupported pre '%s' (want llama4, gpt-4o, or inkling2)", pre.c_str()));
    }
    ignore_merges_ = (pre == "inkling2"); // llama-vocab.cpp:3009-3020

    const auto&  texts = f.get_str_arr("tokenizer.ggml.tokens");
    const size_t n     = texts.size();
    std::vector<int64_t> types;
    if (f.has("tokenizer.ggml.token_type")) {
        types = f.get_int_arr("tokenizer.ggml.token_type");
    } else {
        types.assign(n, kTypeNormal);
    }

    const ByteMap bmap;
    pieces_.resize(n);
    by_bytes_.reserve(n);
    std::string raw;
    for (size_t i = 0; i < n; ++i) {
        std::string text       = texts[i].empty() ? strfmt("[EMPTY_%zu]", i) : std::string(texts[i]);
        const bool  byte_level = bytes_of_text(text, bmap, raw);
        if (byte_level) {
            by_bytes_.insert_or_assign(raw, static_cast<int32_t>(i));
        }
        switch (types[i]) {
            case kTypeNormal:
                if (!byte_level) {
                    throw std::runtime_error(strfmt("tokenizer: normal token %zu is not byte-level BPE", i));
                }
                pieces_[i] = raw;
                break;
            case kTypeUnknown:
            case kTypeControl:
            case kTypeUserDefined:
                special_order_.push_back(static_cast<int32_t>(i));
                pieces_[i] = std::move(text);
                break;
            case kTypeByte:
                throw std::runtime_error("tokenizer: byte tokens not supported by gpt2 BPE");
            default: break;
        }
    }
    std::sort(special_order_.begin(), special_order_.end(),
              [&](int32_t a, int32_t b) { return pieces_[a].size() > pieces_[b].size(); });
    for (const int32_t id : special_order_) {
        special_parse_only_.push_back(types[id] != kTypeUserDefined);
    }

    for (int b = 0; b < 256; ++b) {
        const char c  = static_cast<char>(b);
        const auto it = by_bytes_.find(std::string_view(&c, 1));
        if (it == by_bytes_.end()) throw std::runtime_error(strfmt("tokenizer: missing byte 0x%02X", b));
        byte_token_[b] = it->second;
    }

    const auto& merges = f.get_str_arr("tokenizer.ggml.merges");
    merges_.reserve(merges.size());
    std::string left, right;
    for (size_t r = 0; r < merges.size(); ++r) {
        const std::string_view m   = merges[r];
        const size_t           sep = m.empty() ? std::string_view::npos : m.find(' ', 1);
        if (sep == std::string_view::npos) continue;
        if (!bytes_of_text(m.substr(0, sep), bmap, left) || !bytes_of_text(m.substr(sep + 1), bmap, right)) continue;
        const auto l  = by_bytes_.find(left);
        const auto rt = by_bytes_.find(right);
        raw           = left + right;
        const auto rs = by_bytes_.find(raw);
        if (l == by_bytes_.end() || rt == by_bytes_.end() || rs == by_bytes_.end()) continue;
        const uint64_t key = (static_cast<uint64_t>(l->second) << 32) | static_cast<uint32_t>(rt->second);
        merges_.emplace(key, Merge{static_cast<int32_t>(r), rs->second});
    }
}

const std::string& Tokenizer::token_bytes(int32_t id) const {
    if (id < 0 || static_cast<size_t>(id) >= pieces_.size()) {
        throw std::runtime_error(strfmt("tokenizer: token id %d out of range", id));
    }
    return pieces_[id];
}

std::string Tokenizer::decode(std::span<const int32_t> ids) const {
    std::string out;
    for (const int32_t id : ids) out += token_bytes(id);
    return out;
}

int32_t Tokenizer::special_id(std::string_view text) const {
    for (const int32_t id : special_order_) {
        if (pieces_[id] == text) return id;
    }
    return -1;
}

std::string Tokenizer::sanitize_utf8(std::string_view text) {
    std::string out;
    out.reserve(text.size());
    for (size_t i = 0; i < text.size();) {
        const size_t   start = i;
        const uint32_t c     = next_cpt(text, i);
        if (c == kInvalidCpt) append_utf8(kReplacement, out);
        else out.append(text.substr(start, i - start));
    }
    return out;
}

std::vector<int32_t> Tokenizer::encode(std::string_view text, bool parse_special) const {
    std::vector<int32_t> out;
    encode_append(text, parse_special, out);
    return out;
}

void Tokenizer::encode_append(std::string_view text, bool parse_special, std::vector<int32_t>& out) const {
    struct Fragment {
        size_t  off;
        size_t  len;
        int32_t token;
    };
    std::vector<Fragment> frags;
    if (!text.empty()) frags.push_back({0, text.size(), -1});
    std::vector<Fragment> next;
    for (size_t k = 0; k < special_order_.size(); ++k) {
        if (!parse_special && special_parse_only_[k]) continue;
        const int32_t      id = special_order_[k];
        const std::string& st = pieces_[id];
        next.clear();
        bool split = false;
        for (const Fragment& fr : frags) {
            if (fr.token >= 0) {
                next.push_back(fr);
                continue;
            }
            const std::string_view window = text.substr(0, fr.off + fr.len);
            size_t                 off    = fr.off;
            for (size_t m; off < fr.off + fr.len && (m = window.find(st, off)) != std::string_view::npos;) {
                if (m > off) next.push_back({off, m - off, -1});
                next.push_back({m, st.size(), id});
                off   = m + st.size();
                split = true;
            }
            if (off < fr.off + fr.len) next.push_back({off, fr.off + fr.len - off, -1});
        }
        if (split) frags.swap(next);
    }

    Scratch s;
    for (const Fragment& fr : frags) {
        if (fr.token >= 0) out.push_back(fr.token);
        else encode_fragment(text.substr(fr.off, fr.len), s, out);
    }
}

void Tokenizer::encode_fragment(std::string_view text, Scratch& s, std::vector<int32_t>& out) const {
    s.cpts.clear();
    s.flags.clear();
    s.offs.clear();
    s.ends.clear();
    bool dirty = false;
    for (size_t i = 0; i < text.size();) {
        const size_t start = i;
        uint32_t     c     = next_cpt(text, i);
        s.offs.push_back(dirty ? s.clean.size() : start);
        if (c == kInvalidCpt) {
            if (!dirty) {
                s.clean.assign(text.substr(0, start));
                dirty = true;
            }
            c = kReplacement;
            append_utf8(c, s.clean);
        } else if (dirty) {
            s.clean.append(text.substr(start, i - start));
        }
        s.cpts.push_back(c);
        s.flags.push_back(unicode::flags(c));
    }
    const std::string_view bytes = dirty ? std::string_view(s.clean) : text;
    s.offs.push_back(bytes.size());

    split_gpt4o(s.cpts.data(), s.flags.data(), s.cpts.size(), s.ends);
    size_t start = 0;
    for (const size_t end : s.ends) {
        encode_word(bytes.substr(s.offs[start], s.offs[end] - s.offs[start]), s, out);
        start = end;
    }
}

void Tokenizer::encode_word(std::string_view word, Scratch& s, std::vector<int32_t>& out) const {
    if (ignore_merges_) {
        const auto it = by_bytes_.find(word);
        if (it != by_bytes_.end()) {
            out.push_back(it->second);
            return;
        }
    }

    using Symbol = Scratch::Symbol;
    using Bigram = Scratch::Bigram;
    auto& sym    = s.symbols;
    auto& q      = s.queue;
    sym.clear();
    q.clear();
    const int32_t n = static_cast<int32_t>(word.size());
    for (int32_t i = 0; i < n; ++i) {
        sym.push_back(Symbol{byte_token_[static_cast<uint8_t>(word[i])], i - 1, i + 1 < n ? i + 1 : -1, 1});
    }

    const auto later = [](const Bigram& a, const Bigram& b) {
        return a.rank > b.rank || (a.rank == b.rank && a.left > b.left);
    };
    const auto add_bigram = [&](int32_t l, int32_t r) {
        if (l < 0 || r < 0) return;
        const uint64_t key = (static_cast<uint64_t>(sym[l].id) << 32) | static_cast<uint32_t>(sym[r].id);
        const auto     it  = merges_.find(key);
        if (it == merges_.end()) return;
        q.push_back(Bigram{it->second.rank, l, r, it->second.result, sym[l].n + sym[r].n});
        std::push_heap(q.begin(), q.end(), later);
    };
    for (int32_t i = 1; i < n; ++i) add_bigram(i - 1, i);

    while (!q.empty()) {
        std::pop_heap(q.begin(), q.end(), later);
        const Bigram b = q.back();
        q.pop_back();
        Symbol& l = sym[b.left];
        Symbol& r = sym[b.right];
        if (l.n == 0 || r.n == 0 || l.n + r.n != b.n) continue;
        l.id = b.result;
        l.n += r.n;
        r.n    = 0;
        l.next = r.next;
        if (r.next >= 0) sym[r.next].prev = b.left;
        add_bigram(l.prev, b.left);
        add_bigram(b.left, l.next);
    }

    for (const Symbol& x : sym) {
        if (x.n > 0) out.push_back(x.id);
    }
}

} // namespace glimmer
