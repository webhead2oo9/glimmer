#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace glimmer {

struct GgufTensor {
    std::string    name;
    uint32_t       n_dims      = 0;
    int64_t        ne[4]       = {1, 1, 1, 1}; // ne[0] is the contiguous dimension, as in ggml
    uint32_t       type        = 0;            // GgmlType
    uint64_t       file_offset = 0;            // absolute offset of the first byte in the file
    uint64_t       nbytes      = 0;
    const uint8_t* data        = nullptr;      // into the read-only file mapping

    int64_t     n_elements() const { return ne[0] * ne[1] * ne[2] * ne[3]; }
    uint64_t    row_bytes() const { return nbytes / static_cast<uint64_t>(ne[1] * ne[2] * ne[3]); }
    std::string shape_str() const; // "[2048, 248320]"
};

// A GGUF v2/v3 file: metadata, tensor directory, and a read-only mapping of the whole file.
// Mapping costs only address space; pages load when touched.
class GgufFile {
public:
    explicit GgufFile(const std::filesystem::path& path);
    ~GgufFile();
    GgufFile(const GgufFile&)            = delete;
    GgufFile& operator=(const GgufFile&) = delete;

    const std::filesystem::path& path() const { return path_; }
    uint64_t                     size() const { return size_; }

    // Metadata. get_* throw when the key is missing or its value does not convert losslessly;
    // find_* return false when the key is missing.
    bool        has(const std::string& key) const;
    uint32_t    get_u32(const std::string& key) const;
    bool        find_u32(const std::string& key, uint32_t& out) const;
    float       get_f32(const std::string& key) const;
    std::string get_str(const std::string& key) const;
    // integer or bool arrays
    std::vector<uint64_t> get_uint_arr(const std::string& key) const; // rejects negative elements
    std::vector<int64_t>  get_int_arr(const std::string& key) const;  // rejects uint64 elements >= 2^63
    std::vector<float>    get_float_arr(const std::string& key) const;
    size_t                arr_len(const std::string& key) const;
    const std::vector<std::string_view>& get_str_arr(const std::string& key) const;

    const std::vector<GgufTensor>& tensors() const { return tensors_; }
    const GgufTensor*              find_tensor(std::string_view name) const;
    const GgufTensor&              tensor(std::string_view name) const; // throws when missing

private:
    struct Value {
        uint32_t                      type     = 0; // GGUF value type
        uint32_t                      arr_type = 0; // element type of an array
        uint64_t                      bits     = 0; // integer/bool scalar, sign-extended for signed types
        double                        f        = 0; // float scalar
        std::string_view              str;          // into the mapping
        std::vector<uint64_t>         ints;         // integer/bool array, sign-extended for signed types
        std::vector<double>           floats;
        std::vector<std::string_view> strs;         // into the mapping
    };

    const Value& value(const std::string& key) const;
    void         parse();

    std::filesystem::path path_;
    uint64_t              size_ = 0;
    void*                 file_ = nullptr;
    void*                 map_  = nullptr;
    const uint8_t*        base_ = nullptr;

    std::unordered_map<std::string, Value>         kv_;
    std::vector<GgufTensor>                        tensors_;
    std::unordered_map<std::string_view, size_t>   tensor_index_; // keys view tensors_[i].name
};

} // namespace glimmer
