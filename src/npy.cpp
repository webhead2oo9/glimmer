#include "npy.h"

#include "common.h"

#include <cstdio>
#include <string>

namespace glimmer {

namespace {

void write_npy(const std::filesystem::path& path, const char* descr, const void* data, size_t elem_size,
               const std::vector<int64_t>& shape) {
    std::string dims;
    int64_t     n = 1;
    for (size_t i = 0; i < shape.size(); ++i) {
        dims += strfmt(i ? ", %lld" : "%lld", static_cast<long long>(shape[i]));
        n *= shape[i];
    }
    if (shape.size() == 1) {
        dims += ",";
    }
    std::string header = strfmt("{'descr': '%s', 'fortran_order': False, 'shape': (%s), }", descr, dims.c_str());
    // magic + version + length + header + '\n' is padded to a multiple of 64 bytes
    const size_t unpadded = 10 + header.size() + 1;
    header.append((64 - unpadded % 64) % 64, ' ');
    header += '\n';

    FILE* fp = _wfopen(path.c_str(), L"wb");
    if (!fp) {
        throw std::runtime_error(strfmt("cannot write %s", path.string().c_str()));
    }
    const uint16_t hlen = static_cast<uint16_t>(header.size());
    const bool     ok   = std::fwrite("\x93NUMPY\x01\x00", 1, 8, fp) == 8 && std::fwrite(&hlen, 2, 1, fp) == 1 &&
                    std::fwrite(header.data(), 1, header.size(), fp) == header.size() &&
                    std::fwrite(data, elem_size, static_cast<size_t>(n), fp) == static_cast<size_t>(n);
    if (std::fclose(fp) != 0 || !ok) {
        throw std::runtime_error(strfmt("write to %s failed", path.string().c_str()));
    }
}

} // namespace

void write_npy_f32(const std::filesystem::path& path, const float* data, const std::vector<int64_t>& shape) {
    write_npy(path, "<f4", data, sizeof(float), shape);
}

void write_npy_i32(const std::filesystem::path& path, const int32_t* data, const std::vector<int64_t>& shape) {
    write_npy(path, "<i4", data, sizeof(int32_t), shape);
}

} // namespace glimmer
