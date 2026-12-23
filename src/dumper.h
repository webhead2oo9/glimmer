#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <filesystem>
#include <map>
#include <regex>
#include <string>
#include <vector>

namespace glimmer {

// Collects named device tensors, one row per decoded token, and writes them as DIR/<name>.npy with
// the names llama.cpp's graph uses, so tools/compare.py can diff them against refdump output.
class Dumper {
public:
    Dumper(std::filesystem::path dir, const std::vector<std::string>& filters);

    bool wants(const std::string& name) const;
    // copies n_rows rows (synchronizing the stream) and appends them; row_shape is numpy order
    void add(const std::string& name, const float* dev, const std::vector<int64_t>& row_shape, cudaStream_t stream,
             int64_t n_rows = 1);
    void write() const;

private:
    struct Entry {
        std::vector<int64_t> row_shape;
        int64_t              row_elems = 0;
        int64_t              rows      = 0;
        std::vector<float>   data;
    };

    std::filesystem::path        dir_;
    std::vector<std::regex>      filters_;
    std::map<std::string, Entry> entries_;
};

} // namespace glimmer
