#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace glimmer {

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ float block_sum(float v, float* scratch) {
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    v              = warp_sum(v);
    __syncthreads();
    if (lane == 0) scratch[warp] = v;
    __syncthreads();
    float t = 0.0f;
    for (int w = 0; w < static_cast<int>(blockDim.x / 32); ++w) t += scratch[w];
    return t;
}

__device__ __forceinline__ float half_bits_to_f32(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ float bf16_round(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

__device__ __forceinline__ float sigmoidf_(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float siluf_(float x) {
    return x / (1.0f + expf(-x));
}

// Every lane of a full warp holds x[i], with the warp covering one 32-value block (i = 32 * b + lane):
// stores block b in q8_1 form: d = amax / 127, q = round(x / d), s = d * sum(q).
__device__ __forceinline__ void store_q8_block(float v, int i, int8_t* __restrict__ q, float2* __restrict__ ds) {
    const float amax = warp_max(fabsf(v));
    const int   qi   = amax > 0.0f ? __float2int_rn(v * (127.0f / amax)) : 0;
    const float sum  = warp_sum(static_cast<float>(qi));
    q[i]             = static_cast<int8_t>(qi);
    if ((threadIdx.x & 31) == 0) {
        const float d = amax / 127.0f;
        ds[i >> 5]    = make_float2(d, d * sum);
    }
}

} // namespace glimmer
