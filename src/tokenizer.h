#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace glimmer {

class GgufFile;

// Byte-level BPE tokenizer matching llama.cpp's gpt-4o / llama4 (o200k) pre-tokenizer bit-for-bit.
class Tokenizer {
public:
    explicit Tokenizer(const GgufFile& f);

    std::vector<int32_t> encode(std::string_view text, bool parse_special) const;
    void                 encode_append(std::string_view text, bool parse_special, std::vector<int32_t>& out) const;

    std::string        decode(std::span<const int32_t> ids) const;
    const std::string& token_bytes(int32_t id) const;
    int32_t            special_id(std::string_view text) const;
    uint32_t           n_vocab() const { return static_cast<uint32_t>(pieces_.size()); }

    static std::string sanitize_utf8(std::string_view text);

private:
    struct StrHash {
        using is_transparent = void;
        size_t operator()(std::string_view s) const noexcept;
    };
    struct PairHash {
        size_t operator()(uint64_t k) const noexcept;
    };
    struct Merge {
        int32_t rank;
        int32_t result;
    };
    struct Scratch;

    void encode_fragment(std::string_view text, Scratch& s, std::vector<int32_t>& out) const;
    void encode_word(std::string_view word, Scratch& s, std::vector<int32_t>& out) const;

    std::vector<std::string> pieces_;
    std::vector<int32_t>     special_order_;
    std::vector<uint8_t>     special_parse_only_;
    std::unordered_map<std::string, int32_t, StrHash, std::equal_to<>> by_bytes_;
    std::unordered_map<uint64_t, Merge, PairHash> merges_;
    int32_t byte_token_[256] = {};
    bool    ignore_merges_   = false;
};

} // namespace glimmer
