#pragma once

#include <cstdint>
#include <filesystem>
#include <vector>

namespace glimmer {

// NumPy .npy v1.0, C order; `shape` is numpy order (slowest dimension first).
void write_npy_f32(const std::filesystem::path& path, const float* data, const std::vector<int64_t>& shape);
void write_npy_i32(const std::filesystem::path& path, const int32_t* data, const std::vector<int64_t>& shape);

} // namespace glimmer
