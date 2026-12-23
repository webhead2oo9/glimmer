#include "gguf.h"

#include "common.h"
#include "ggml_types.h"
#include "host_io.h"

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include <cstring>
#include <limits>

namespace glimmer {

namespace {

enum GgufValueType : uint32_t {
    GGUF_TYPE_UINT8   = 0,
    GGUF_TYPE_INT8    = 1,
    GGUF_TYPE_UINT16  = 2,
    GGUF_TYPE_INT16   = 3,
    GGUF_TYPE_UINT32  = 4,
    GGUF_TYPE_INT32   = 5,
    GGUF_TYPE_FLOAT32 = 6,
    GGUF_TYPE_BOOL    = 7,
    GGUF_TYPE_STRING  = 8,
    GGUF_TYPE_ARRAY   = 9,
    GGUF_TYPE_UINT64  = 10,
    GGUF_TYPE_INT64   = 11,
    GGUF_TYPE_FLOAT64 = 12,
};

bool is_int_type(uint32_t t) {
    switch (t) {
        case GGUF_TYPE_UINT8: case GGUF_TYPE_INT8: case GGUF_TYPE_UINT16: case GGUF_TYPE_INT16:
        case GGUF_TYPE_UINT32: case GGUF_TYPE_INT32: case GGUF_TYPE_UINT64: case GGUF_TYPE_INT64:
        case GGUF_TYPE_BOOL:
            return true;
        default:
            return false;
    }
}

bool is_signed_type(uint32_t t) {
    return t == GGUF_TYPE_INT8 || t == GGUF_TYPE_INT16 || t == GGUF_TYPE_INT32 || t == GGUF_TYPE_INT64;
}

struct Cursor {
    const uint8_t* ptr;
    const uint8_t* end;

    template <typename T>
    T read() {
        if (static_cast<size_t>(end - ptr) < sizeof(T)) {
            throw std::runtime_error("GGUF: unexpected end of file in the header");
        }
        T v;
        std::memcpy(&v, ptr, sizeof(T));
        ptr += sizeof(T);
        return v;
    }

    std::string_view read_str() {
        const uint64_t len = read<uint64_t>();
        if (static_cast<uint64_t>(end - ptr) < len) {
            throw std::runtime_error("GGUF: string runs past the end of the file");
        }
        std::string_view s(reinterpret_cast<const char*>(ptr), static_cast<size_t>(len));
        ptr += len;
        return s;
    }

    // integer/bool element as 64-bit bits, sign-extended for signed types
    uint64_t read_int(uint32_t t) {
        switch (t) {
            case GGUF_TYPE_UINT8:  return read<uint8_t>();
            case GGUF_TYPE_INT8:   return static_cast<uint64_t>(static_cast<int64_t>(read<int8_t>()));
            case GGUF_TYPE_UINT16: return read<uint16_t>();
            case GGUF_TYPE_INT16:  return static_cast<uint64_t>(static_cast<int64_t>(read<int16_t>()));
            case GGUF_TYPE_UINT32: return read<uint32_t>();
            case GGUF_TYPE_INT32:  return static_cast<uint64_t>(static_cast<int64_t>(read<int32_t>()));
            case GGUF_TYPE_UINT64: return read<uint64_t>();
            case GGUF_TYPE_INT64:  return static_cast<uint64_t>(read<int64_t>());
            case GGUF_TYPE_BOOL:   return read<uint8_t>() != 0 ? 1u : 0u;
            default: throw std::runtime_error(strfmt("GGUF: type %u is not an integer type", t));
        }
    }

    double read_float(uint32_t t) {
        if (t == GGUF_TYPE_FLOAT32) return read<float>();
        if (t == GGUF_TYPE_FLOAT64) return read<double>();
        throw std::runtime_error(strfmt("GGUF: type %u is not a float type", t));
    }
};

} // namespace

std::string GgufTensor::shape_str() const {
    std::string s = "[";
    for (uint32_t d = 0; d < n_dims; ++d) {
        s += strfmt(d ? ", %lld" : "%lld", static_cast<long long>(ne[d]));
    }
    return s + "]";
}

GgufFile::GgufFile(const std::filesystem::path& path) : path_(path) {
    HANDLE file = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                              FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) {
        throw std::runtime_error(strfmt("cannot open %s: %s", path.string().c_str(),
                                        win32_error_string(GetLastError()).c_str()));
    }
    file_ = file;

    LARGE_INTEGER sz;
    if (!GetFileSizeEx(file, &sz) || sz.QuadPart <= 0) {
        CloseHandle(file);
        throw std::runtime_error(strfmt("cannot size %s", path.string().c_str()));
    }
    size_ = static_cast<uint64_t>(sz.QuadPart);

    HANDLE map = CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!map) {
        const DWORD err = GetLastError();
        CloseHandle(file);
        throw std::runtime_error(strfmt("cannot map %s: %s", path.string().c_str(), win32_error_string(err).c_str()));
    }
    map_ = map;

    base_ = static_cast<const uint8_t*>(MapViewOfFile(map, FILE_MAP_READ, 0, 0, 0));
    if (!base_) {
        const DWORD err = GetLastError();
        CloseHandle(map);
        CloseHandle(file);
        throw std::runtime_error(strfmt("cannot map %s: %s", path.string().c_str(), win32_error_string(err).c_str()));
    }

    try {
        parse();
    } catch (const std::exception& e) {
        UnmapViewOfFile(base_);
        CloseHandle(map);
        CloseHandle(file);
        throw std::runtime_error(strfmt("%s: %s", path.string().c_str(), e.what()));
    }
}

GgufFile::~GgufFile() {
    UnmapViewOfFile(base_);
    CloseHandle(static_cast<HANDLE>(map_));
    CloseHandle(static_cast<HANDLE>(file_));
}

void GgufFile::parse() {
    Cursor cur{base_, base_ + size_};

    if (cur.read<uint32_t>() != 0x46554747u) { // "GGUF"
        throw std::runtime_error("not a GGUF file");
    }
    const uint32_t version = cur.read<uint32_t>();
    if (version != 2 && version != 3) {
        throw std::runtime_error(strfmt("unsupported GGUF version %u", version));
    }
    const uint64_t n_tensors = cur.read<uint64_t>();
    const uint64_t n_kv      = cur.read<uint64_t>();

    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key(cur.read_str());
        Value       v;
        v.type = cur.read<uint32_t>();
        if (v.type == GGUF_TYPE_STRING) {
            v.str = cur.read_str();
        } else if (v.type == GGUF_TYPE_FLOAT32 || v.type == GGUF_TYPE_FLOAT64) {
            v.f = cur.read_float(v.type);
        } else if (is_int_type(v.type)) {
            v.bits = cur.read_int(v.type);
        } else if (v.type == GGUF_TYPE_ARRAY) {
            v.arr_type       = cur.read<uint32_t>();
            const uint64_t n = cur.read<uint64_t>();
            if (n > size_) { // every element takes at least one byte
                throw std::runtime_error(strfmt("array %s claims %llu elements", key.c_str(),
                                                static_cast<unsigned long long>(n)));
            }
            if (v.arr_type == GGUF_TYPE_STRING) {
                v.strs.reserve(static_cast<size_t>(n));
                for (uint64_t j = 0; j < n; ++j) v.strs.push_back(cur.read_str());
            } else if (v.arr_type == GGUF_TYPE_FLOAT32 || v.arr_type == GGUF_TYPE_FLOAT64) {
                v.floats.reserve(static_cast<size_t>(n));
                for (uint64_t j = 0; j < n; ++j) v.floats.push_back(cur.read_float(v.arr_type));
            } else if (is_int_type(v.arr_type)) {
                v.ints.reserve(static_cast<size_t>(n));
                for (uint64_t j = 0; j < n; ++j) v.ints.push_back(cur.read_int(v.arr_type));
            } else {
                throw std::runtime_error(strfmt("array %s has unsupported element type %u", key.c_str(), v.arr_type));
            }
        } else {
            throw std::runtime_error(strfmt("key %s has unknown value type %u", key.c_str(), v.type));
        }
        if (!kv_.emplace(std::move(key), std::move(v)).second) {
            throw std::runtime_error("duplicate metadata key");
        }
    }

    uint64_t alignment = 32;
    if (has("general.alignment")) {
        alignment = get_u32("general.alignment");
        if (alignment == 0 || (alignment & (alignment - 1)) != 0) {
            throw std::runtime_error(strfmt("general.alignment %llu is not a power of two",
                                            static_cast<unsigned long long>(alignment)));
        }
    }

    if (n_tensors > size_) {
        throw std::runtime_error("tensor count exceeds the file size");
    }
    tensors_.reserve(static_cast<size_t>(n_tensors));
    std::vector<uint64_t> rel_offsets;
    rel_offsets.reserve(static_cast<size_t>(n_tensors));
    for (uint64_t i = 0; i < n_tensors; ++i) {
        GgufTensor t;
        t.name   = std::string(cur.read_str());
        t.n_dims = cur.read<uint32_t>();
        if (t.n_dims == 0 || t.n_dims > 4) {
            throw std::runtime_error(strfmt("tensor %s has %u dimensions", t.name.c_str(), t.n_dims));
        }
        for (uint32_t d = 0; d < t.n_dims; ++d) {
            const uint64_t ne = cur.read<uint64_t>();
            if (ne == 0 || ne > (1ull << 40)) {
                throw std::runtime_error(strfmt("tensor %s has dimension %u of size %llu", t.name.c_str(), d,
                                                static_cast<unsigned long long>(ne)));
            }
            t.ne[d] = static_cast<int64_t>(ne);
        }
        t.type = cur.read<uint32_t>();
        rel_offsets.push_back(cur.read<uint64_t>());

        const GgmlTypeInfo* info = ggml_type_info(t.type);
        if (!info) {
            throw std::runtime_error(strfmt("tensor %s has type %s, which this engine does not read", t.name.c_str(),
                                            ggml_type_name(t.type).c_str()));
        }
        if (t.ne[0] % info->block_elems != 0) {
            throw std::runtime_error(strfmt("tensor %s: row of %lld elements is not a whole number of %s blocks",
                                            t.name.c_str(), static_cast<long long>(t.ne[0]), info->name));
        }
        const uint64_t rows = static_cast<uint64_t>(t.ne[1]) * static_cast<uint64_t>(t.ne[2]) * static_cast<uint64_t>(t.ne[3]);
        const uint64_t row_bytes = static_cast<uint64_t>(t.ne[0]) / info->block_elems * info->block_bytes;
        if (rows > size_ || row_bytes > size_ || (rows != 0 && row_bytes > size_ / rows)) {
            throw std::runtime_error(strfmt("tensor %s is larger than the file", t.name.c_str()));
        }
        t.nbytes = rows * row_bytes;
        tensors_.push_back(std::move(t));
    }

    const uint64_t header_end  = static_cast<uint64_t>(cur.ptr - base_);
    const uint64_t data_offset = (header_end + alignment - 1) / alignment * alignment;

    tensor_index_.reserve(tensors_.size());
    for (size_t i = 0; i < tensors_.size(); ++i) {
        GgufTensor&    t   = tensors_[i];
        const uint64_t rel = rel_offsets[i];
        if (rel % alignment != 0) {
            throw std::runtime_error(strfmt("tensor %s offset %llu is not %llu-aligned", t.name.c_str(),
                                            static_cast<unsigned long long>(rel),
                                            static_cast<unsigned long long>(alignment)));
        }
        if (data_offset > size_ || rel > size_ - data_offset || t.nbytes > size_ - data_offset - rel) {
            throw std::runtime_error(strfmt("tensor %s runs past the end of the file", t.name.c_str()));
        }
        t.file_offset = data_offset + rel;
        t.data        = base_ + t.file_offset;
        if (!tensor_index_.emplace(std::string_view(t.name), i).second) {
            throw std::runtime_error(strfmt("duplicate tensor %s", t.name.c_str()));
        }
    }
}

bool GgufFile::has(const std::string& key) const {
    return kv_.count(key) != 0;
}

const GgufFile::Value& GgufFile::value(const std::string& key) const {
    const auto it = kv_.find(key);
    if (it == kv_.end()) {
        throw std::runtime_error(strfmt("%s: missing metadata key %s", path_.string().c_str(), key.c_str()));
    }
    return it->second;
}

bool GgufFile::find_u32(const std::string& key, uint32_t& out) const {
    if (!has(key)) {
        return false;
    }
    out = get_u32(key);
    return true;
}

uint32_t GgufFile::get_u32(const std::string& key) const {
    const Value& v = value(key);
    if (!is_int_type(v.type)) {
        throw std::runtime_error(strfmt("%s: metadata key %s is not an integer", path_.string().c_str(), key.c_str()));
    }
    const bool negative = is_signed_type(v.type) && static_cast<int64_t>(v.bits) < 0;
    if (negative || v.bits > std::numeric_limits<uint32_t>::max()) {
        throw std::runtime_error(strfmt("%s: metadata key %s does not fit uint32", path_.string().c_str(), key.c_str()));
    }
    return static_cast<uint32_t>(v.bits);
}

float GgufFile::get_f32(const std::string& key) const {
    const Value& v = value(key);
    if (v.type != GGUF_TYPE_FLOAT32 && v.type != GGUF_TYPE_FLOAT64) {
        throw std::runtime_error(strfmt("%s: metadata key %s is not a float", path_.string().c_str(), key.c_str()));
    }
    return static_cast<float>(v.f);
}

std::string GgufFile::get_str(const std::string& key) const {
    const Value& v = value(key);
    if (v.type != GGUF_TYPE_STRING) {
        throw std::runtime_error(strfmt("%s: metadata key %s is not a string", path_.string().c_str(), key.c_str()));
    }
    return std::string(v.str);
}

size_t GgufFile::arr_len(const std::string& key) const {
    const Value& v = value(key);
    if (v.type != GGUF_TYPE_ARRAY) {
        throw std::runtime_error(strfmt("%s: metadata key %s is not an array", path_.string().c_str(), key.c_str()));
    }
    return v.ints.size() + v.floats.size() + v.strs.size();
}

std::vector<uint64_t> GgufFile::get_uint_arr(const std::string& key) const {
    const Value& v = value(key);
    if (v.type != GGUF_TYPE_ARRAY || !is_int_type(v.arr_type)) {
        throw std::runtime_error(strfmt("%s: metadata key %s is not an integer array", path_.string().c_str(), key.c_str()));
    }
    if (is_signed_type(v.arr_type)) {
        for (uint64_t x : v.ints) {
            if (static_cast<int64_t>(x) < 0) {
                throw std::runtime_error(strfmt("%s: metadata array %s has a negative element", path_.string().c_str(), key.c_str()));
            }
        }
    }
    return v.ints;
}

std::vector<int64_t> GgufFile::get_int_arr(const std::string& key) const {
    const Value& v = value(key);
    if (v.type != GGUF_TYPE_ARRAY || !is_int_type(v.arr_type)) {
        throw std::runtime_error(strfmt("%s: metadata key %s is not an integer array", path_.string().c_str(), key.c_str()));
    }
    std::vector<int64_t> out;
    out.reserve(v.ints.size());
    for (uint64_t x : v.ints) {
        if (v.arr_type == GGUF_TYPE_UINT64 && x > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
            throw std::runtime_error(strfmt("%s: metadata array %s has an element above INT64_MAX", path_.string().c_str(), key.c_str()));
        }
        out.push_back(static_cast<int64_t>(x));
    }
    return out;
}

std::vector<float> GgufFile::get_float_arr(const std::string& key) const {
    const Value& v = value(key);
    if (v.type != GGUF_TYPE_ARRAY || (v.arr_type != GGUF_TYPE_FLOAT32 && v.arr_type != GGUF_TYPE_FLOAT64)) {
        throw std::runtime_error(strfmt("%s: metadata key %s is not a float array", path_.string().c_str(), key.c_str()));
    }
    std::vector<float> out;
    out.reserve(v.floats.size());
    for (double x : v.floats) out.push_back(static_cast<float>(x));
    return out;
}

const std::vector<std::string_view>& GgufFile::get_str_arr(const std::string& key) const {
    const Value& v = value(key);
    if (v.type != GGUF_TYPE_ARRAY || v.arr_type != GGUF_TYPE_STRING) {
        throw std::runtime_error(strfmt("%s: metadata key %s is not a string array", path_.string().c_str(), key.c_str()));
    }
    return v.strs;
}

const GgufTensor* GgufFile::find_tensor(std::string_view name) const {
    const auto it = tensor_index_.find(name);
    return it == tensor_index_.end() ? nullptr : &tensors_[it->second];
}

const GgufTensor& GgufFile::tensor(std::string_view name) const {
    const GgufTensor* t = find_tensor(name);
    if (!t) {
        throw std::runtime_error(strfmt("%s: missing tensor %.*s", path_.string().c_str(), static_cast<int>(name.size()),
                                        name.data()));
    }
    return *t;
}

} // namespace glimmer
