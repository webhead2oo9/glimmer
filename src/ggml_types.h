#pragma once

#include <cstdint>
#include <cstring>
#include <string>

namespace glimmer {

// ggml tensor type ids as stored in GGUF: the subset Muse-Glimmer GGUFs use
enum GgmlType : uint32_t {
    GGML_TYPE_F32  = 0,
    GGML_TYPE_F16  = 1,
    GGML_TYPE_Q4_0 = 2,
    GGML_TYPE_Q4_1 = 3,
    GGML_TYPE_Q5_0 = 6,
    GGML_TYPE_Q8_0 = 8,
    GGML_TYPE_Q4_K = 12,
    GGML_TYPE_Q6_K = 14,
    GGML_TYPE_BF16 = 30,
};

struct GgmlTypeInfo {
    const char* name;
    uint32_t    block_elems; // elements per block
    uint32_t    block_bytes; // bytes per block
};

// nullptr for a type this engine does not read
const GgmlTypeInfo* ggml_type_info(uint32_t type);

// "Q4_K", or "type<N>" for an unknown id
std::string ggml_type_name(uint32_t type);

constexpr int QK_K = 256;

// block layouts, byte-identical to ggml-common.h
struct BlockQ4_0 {
    uint16_t d;      // fp16 scale
    uint8_t  qs[16]; // 32 nibbles: elements j and j + 16
};
struct BlockQ4_1 {
    uint16_t d;      // fp16 scale
    uint16_t m;      // fp16 min
    uint8_t  qs[16]; // 32 nibbles: elements j and j + 16
};
struct BlockQ5_0 {
    uint16_t d;      // fp16 scale
    uint8_t  qh[4];  // 5th bit of each quant
    uint8_t  qs[16]; // low nibbles: elements j and j + 16
};
struct BlockQ8_0 {
    uint16_t d;
    int8_t   qs[32];
};
struct BlockQ4_K {
    uint16_t d;          // fp16 super-block scale of the scales
    uint16_t dmin;       // fp16 super-block scale of the mins
    uint8_t  scales[12]; // 8 x (6-bit scale, 6-bit min)
    uint8_t  qs[QK_K / 2];
};
struct BlockQ6_K {
    uint8_t  ql[QK_K / 2]; // low 4 bits
    uint8_t  qh[QK_K / 4]; // high 2 bits
    int8_t   scales[QK_K / 16];
    uint16_t d;
};
static_assert(sizeof(BlockQ4_0) == 18, "block_q4_0 layout");
static_assert(sizeof(BlockQ4_1) == 20, "block_q4_1 layout");
static_assert(sizeof(BlockQ5_0) == 22, "block_q5_0 layout");
static_assert(sizeof(BlockQ8_0) == 34, "block_q8_0 layout");
static_assert(sizeof(BlockQ4_K) == 144, "block_q4_K layout");
static_assert(sizeof(BlockQ6_K) == 210, "block_q6_K layout");

// exact IEEE half -> float, including subnormals, inf and nan
float fp16_to_fp32(uint16_t h);

inline float bf16_to_fp32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// Dequantize n elements (a multiple of the type's block size) to float, bit-identical to
// ggml's reference dequantize_row_* (the code ggml's CPU get_rows runs).
void dequantize_row(uint32_t type, const void* src, float* dst, int64_t n);

} // namespace glimmer
