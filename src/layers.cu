#include "layers.h"

#include "common.h"
#include "cuda_util.h"
#include "device.cuh"

#include <algorithm>
#include <cfloat>
#include <climits>
#include <cmath>

namespace glimmer {

namespace {

constexpr int kBlock = 256;

// ---------------------------------------------------------------------------------------------
// Norms & Elementwise Fusions

__global__ void rms_norm_kernel(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y, int E,
                                float eps, int8_t* __restrict__ q, float2* __restrict__ ds) {
    __shared__ float scratch[kBlock / 32];
    const size_t     base = static_cast<size_t>(blockIdx.x) * E;
    const float*     xg   = x + base;
    float*           yg   = (y != nullptr) ? (y + base) : nullptr;
    float            ss   = 0.0f;
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        const float v = xg[e];
        ss += v * v;
    }
    ss                = block_sum(ss, scratch);
    const float scale = rsqrtf(ss / static_cast<float>(E) + eps);
    if (q != nullptr) {
        // E is a multiple of 32 (6656): each warp processes contiguous 32-element blocks for q8 quantization.
        const int warp = threadIdx.x / 32;
        const int lane = threadIdx.x % 32;
        const int nwarps = blockDim.x / 32;
        int8_t*   qg   = q + base;
        float2*   dsg  = ds + base / 32;
        for (int blk = warp; blk < E / 32; blk += nwarps) {
            const int   e = blk * 32 + lane;
            const float v = xg[e] * scale * (w != nullptr ? w[e] : 1.0f);
            if (yg != nullptr) yg[e] = v;
            store_q8_block(v, e, qg, dsg);
        }
    } else {
        for (int e = threadIdx.x; e < E; e += blockDim.x) {
            yg[e] = xg[e] * scale * (w != nullptr ? w[e] : 1.0f);
        }
    }
}

__global__ void post_norm_add_kernel(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ res,
                                     int E, float eps, float* __restrict__ dump_post) {
    __shared__ float scratch[kBlock / 32];
    const size_t     base = static_cast<size_t>(blockIdx.x) * E;
    const float*     xg   = x + base;
    float*           rg   = res + base;
    float            ss   = 0.0f;
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        const float v = xg[e];
        ss += v * v;
    }
    ss                = block_sum(ss, scratch);
    const float scale = rsqrtf(ss / static_cast<float>(E) + eps);
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        const float v = xg[e] * scale * w[e];
        if (dump_post != nullptr) dump_post[base + e] = v;
        rg[e] += v;
    }
}

__global__ void post_norm_add_pre_norm_q8_kernel(const float* __restrict__ x, const float* __restrict__ post_w,
                                                 float* __restrict__ res, const float* __restrict__ pre_w,
                                                 float* __restrict__ y_pre, int E, float post_eps, float pre_eps,
                                                 int8_t* __restrict__ q, float2* __restrict__ ds) {
    __shared__ float scratch[kBlock / 32];
    const size_t     base = static_cast<size_t>(blockIdx.x) * E;
    const float*     xg   = x + base;
    float*           rg   = res + base;
    float*           yg   = (y_pre != nullptr) ? (y_pre + base) : nullptr;

    float ss1 = 0.0f;
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        const float v = xg[e];
        ss1 += v * v;
    }
    ss1                = block_sum(ss1, scratch);
    const float scale1 = rsqrtf(ss1 / static_cast<float>(E) + post_eps);

    float ss2 = 0.0f;
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        const float r = rg[e] + xg[e] * scale1 * post_w[e];
        rg[e]         = r;
        ss2 += r * r;
    }
    ss2                = block_sum(ss2, scratch);
    const float scale2 = rsqrtf(ss2 / static_cast<float>(E) + pre_eps);

    const int warp   = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int nwarps = blockDim.x >> 5;
    int8_t*   qg     = q + base;
    float2*   dsg    = ds + base / 32;
    for (int blk = warp; blk < E / 32; blk += nwarps) {
        const int   e = blk * 32 + lane;
        const float v = rg[e] * scale2 * pre_w[e];
        if (yg != nullptr) yg[e] = v;
        store_q8_block(v, e, qg, dsg);
    }
}

// ---------------------------------------------------------------------------------------------
// QK-Norm + NORM RoPE (adjacent pairs 2i, 2i+1) + KV Cache Store

// One block per (head, token), 128 threads (1 thread per head_dim).
__global__ void __launch_bounds__(128) q_norm_rope_kernel(float* __restrict__ q, const float* __restrict__ w,
                                                          int n_head, const int32_t* __restrict__ pos, bool use_rope,
                                                          float theta_scale, float eps) {
    __shared__ float qs[128];
    __shared__ float scratch[4];
    const int        h      = blockIdx.x;
    const size_t     t      = blockIdx.y;
    const int        d      = threadIdx.x;
    float*           qh     = q + (t * n_head + h) * 128;
    const float      v      = qh[d];
    const float      ss     = block_sum(v * v, scratch);
    const float      scale  = rsqrtf(ss / 128.0f + eps);
    qs[d]                   = v * scale * w[d];
    __syncthreads();
    if (use_rope) {
        if (d < 64) {
            const float p     = static_cast<float>(*pos + static_cast<int>(t));
            const float angle = p * powf(theta_scale, static_cast<float>(d)); // theta^(-2d / 128)
            float       s, c;
            __sincosf(angle, &s, &c);
            const float x0  = qs[2 * d];
            const float x1  = qs[2 * d + 1];
            qh[2 * d]       = x0 * c - x1 * s;
            qh[2 * d + 1]   = x0 * s + x1 * c;
        }
    } else {
        qh[d] = qs[d];
    }
}

template <bool Q8>
__global__ void __launch_bounds__(128) kv_norm_rope_store_kernel(const float* __restrict__ k,
                                                                 const float* __restrict__ v,
                                                                 const float* __restrict__ w, KvCache kv,
                                                                 const int32_t* __restrict__ pos, bool use_rope,
                                                                 float theta_scale, float eps,
                                                                 float* __restrict__ k_out) {
    __shared__ float ks[128];
    __shared__ float scratch[4];
    const int        kvh    = blockIdx.x;
    const size_t     t      = blockIdx.y;
    const int        d      = threadIdx.x;
    const size_t     width  = static_cast<size_t>(gridDim.x) * 128;
    const size_t     in_off = t * width + static_cast<size_t>(kvh) * 128 + d;
    const float      kin    = k[in_off];
    const float      ss     = block_sum(kin * kin, scratch);
    const float      scale  = rsqrtf(ss / 128.0f + eps);
    ks[d]                   = kin * scale * w[d];
    __syncthreads();
    const int p = *pos + static_cast<int>(t);
    if (use_rope) {
        if (d < 64) {
            const float angle = static_cast<float>(p) * powf(theta_scale, static_cast<float>(d));
            float       s, c;
            __sincosf(angle, &s, &c);
            const float x0  = ks[2 * d];
            const float x1  = ks[2 * d + 1];
            ks[2 * d]       = x0 * c - x1 * s;
            ks[2 * d + 1]   = x0 * s + x1 * c;
        }
        __syncthreads();
    }
    const float kx = ks[d];
    if (k_out != nullptr) k_out[in_off] = kx;
    const float  vx   = v[in_off];
    const size_t cell = kv.ring_cap > 0 ? static_cast<size_t>(p & (kv.ring_cap - 1)) : static_cast<size_t>(p);
    const size_t dst  = cell * width + static_cast<size_t>(kvh) * 128 + d;
    if constexpr (Q8) {
        const float kd                   = warp_max(fabsf(kx)) / 127.0f;
        const float vd                   = warp_max(fabsf(vx)) / 127.0f;
        static_cast<int8_t*>(kv.k)[dst]  = static_cast<int8_t>(kd > 0.0f ? __float2int_rn(kx / kd) : 0);
        static_cast<int8_t*>(kv.v)[dst]  = static_cast<int8_t>(vd > 0.0f ? __float2int_rn(vx / vd) : 0);
        if ((d & (kKvBlock - 1)) == 0) {
            kv.ks[dst / kKvBlock] = __float2half(kd);
            kv.vs[dst / kKvBlock] = __float2half(vd);
        }
    } else {
        static_cast<__half*>(kv.k)[dst] = __float2half(kx);
        static_cast<__half*>(kv.v)[dst] = __float2half(vx);
    }
}

// ---------------------------------------------------------------------------------------------
// KV Load Helpers

template <bool Q8>
__device__ __forceinline__ float4 kv_load4(const void* base, const __half* scales, size_t e) {
    if constexpr (Q8) {
        const uint32_t raw = *reinterpret_cast<const uint32_t*>(static_cast<const int8_t*>(base) + e);
        const int8_t*  q   = reinterpret_cast<const int8_t*>(&raw);
        const float    d   = __half2float(scales[e / kKvBlock]);
        return make_float4(q[0] * d, q[1] * d, q[2] * d, q[3] * d);
    } else {
        const uint2    raw = *reinterpret_cast<const uint2*>(static_cast<const __half*>(base) + e);
        const __half2* h2  = reinterpret_cast<const __half2*>(&raw);
        const float2   a   = __half22float2(h2[0]);
        const float2   b   = __half22float2(h2[1]);
        return make_float4(a.x, a.y, b.x, b.y);
    }
}

template <bool Q8>
__device__ __forceinline__ uint4 kv_load8_h(const void* base, const __half* scales, size_t e) {
    if constexpr (Q8) {
        const uint2   raw = *reinterpret_cast<const uint2*>(static_cast<const int8_t*>(base) + e);
        const int8_t* q   = reinterpret_cast<const int8_t*>(&raw);
        const float   d   = __half2float(scales[e / kKvBlock]);
        uint4         r;
        __half2*      h2 = reinterpret_cast<__half2*>(&r);
#pragma unroll
        for (int i = 0; i < 4; ++i) h2[i] = __floats2half2_rn(q[2 * i] * d, q[2 * i + 1] * d);
        return r;
    } else {
        return *reinterpret_cast<const uint4*>(static_cast<const __half*>(base) + e);
    }
}

// ---------------------------------------------------------------------------------------------
// FP16 Tensor Core Helpers (mma.sync.m16n8k16) shared by FlashDecoding & FlashAttention-2

__device__ __forceinline__ void mma_f16_m16n8k16(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                 uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t pack_f2_h2(float a, float b) {
    const __half2 h2 = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h2);
}

int dev_sm_count() {
    static int n[16] = {};
    int        dev   = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    if (dev >= 16) throw std::runtime_error("dev_sm_count: device index out of range");
    if (n[dev] == 0) CUDA_CHECK(cudaDeviceGetAttribute(&n[dev], cudaDevAttrMultiProcessorCount, dev));
    return n[dev];
}

// ---------------------------------------------------------------------------------------------
// Decode Attention (T = 1): Tensor-Core Split-KV FlashDecoding for head_dim = 128, 16:1 GQA.
//
// Grid: (max_splits / 2, n_head_kv), Block: 64 threads (2 warps, each warp = 1 independent split).
// Each block loads Q [16, 128] once into shared memory (4.35 KB), then each warp independently
// streams K & V [32, 128] tiles into its own 8.7 KB smem slice (total 21.76 KB -> 4 blocks/SM!)
// and computes QK, online softmax, and PV for all 16 Q heads via mma.sync.m16n8k16 with zero
// cross-warp synchronization inside the KV loop.

constexpr int kHeadDim      = 128;
constexpr int kSwaMaxSplits = 32;  // SWA has <= 2048 cells -> at most 32 splits of 64 cells
constexpr int kDecWarps     = 2;   // 2 independent splits per 64-thread block
constexpr int kFaBQ         = 8;   // prefill tokens per block
constexpr int kFaM          = 128; // 8 tokens * 16 Q heads = 128 query rows
constexpr int kFaBKV        = 32;  // keys per KV tile
constexpr int kFaPad        = kHeadDim + 8;

__device__ __forceinline__ int decode_chunk_size(int n_cells, int max_splits) {
    int cs = (n_cells + max_splits - 1) / max_splits;
    cs     = (cs + 31) & ~31;
    return max(32, cs);
}

template <bool Q8>
__global__ void __launch_bounds__(kDecWarps * 32) attention_decode_chunk_kernel(
    const float* __restrict__ q, KvCache kv, int n_head, int n_head_kv, const int32_t* __restrict__ pos, int n_swa,
    int max_splits, float scale, float* __restrict__ part_acc, float* __restrict__ part_ml) {
    __shared__ __align__(16) __half qs[16][kFaPad];                 //  4,352 B
    __shared__ __align__(16) __half kvs[kDecWarps][kFaBKV][kFaPad]; // 17,408 B (total 21,760 B)

    const int kvh   = blockIdx.y;
    const int hbase = kvh * 16;
    for (int i = threadIdx.x; i < 16 * (kHeadDim / 2); i += kDecWarps * 32) {
        const int    r  = i / (kHeadDim / 2);
        const int    w  = i % (kHeadDim / 2);
        const float2 qf = *reinterpret_cast<const float2*>(q + static_cast<size_t>(hbase + r) * kHeadDim + 2 * w);
        *reinterpret_cast<__half2*>(&qs[r][2 * w]) = __float22half2_rn(qf);
    }
    __syncthreads();

    const int warp    = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int split   = blockIdx.x * kDecWarps + warp;
    const int p       = *pos;
    const int j_start = kv.ring_cap > 0 ? max(0, p - n_swa + 1) : 0;
    const int n_cells = p - j_start + 1;
    const int cs      = decode_chunk_size(n_cells, max_splits);
    const int c0      = split * cs;
    if (split >= max_splits || c0 >= n_cells) return;
    const int c1 = min(n_cells, c0 + cs);

    const int    g      = lane >> 2; // 0..7
    const int    lt     = lane & 3;  // 0..3
    const int    r0     = g;
    const int    r1     = g + 8;
    const size_t stride = static_cast<size_t>(n_head_kv) * kHeadDim;
    const size_t koff   = static_cast<size_t>(kvh) * kHeadDim;
    const int    rmask  = kv.ring_cap - 1;

    float m0_run = -FLT_MAX, l0_run = 0.0f;
    float m1_run = -FLT_MAX, l1_run = 0.0f;
    float o_acc[16][4] = {};

    for (int j0 = c0; j0 < c1; j0 += kFaBKV) {
        const int nj = min(kFaBKV, c1 - j0);

        // Stage K [nj][128] into kvs[warp] (half-warp coalesced 16B loads, 2 keys per pass)
        for (int i = lane; i < kFaBKV * (kHeadDim / 8); i += 32) {
            const int j    = i >> 4;
            const int part = i & 15;
            uint4     v    = make_uint4(0, 0, 0, 0);
            if (j < nj) {
                const int    p_k  = j_start + j0 + j;
                const size_t cell = kv.ring_cap > 0 ? static_cast<size_t>(p_k & rmask) : static_cast<size_t>(p_k);
                v                 = kv_load8_h<Q8>(kv.k, kv.ks, cell * stride + koff + part * 8);
            }
            *reinterpret_cast<uint4*>(&kvs[warp][j][part * 8]) = v;
        }
        __syncwarp();

        float s[4][4] = {};
#pragma unroll
        for (int kk = 0; kk < kHeadDim / 16; ++kk) {
            const int      kd = kk * 16;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&qs[r0][kd + 2 * lt]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&qs[r1][kd + 2 * lt]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&qs[r0][kd + 2 * lt + 8]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&qs[r1][kd + 2 * lt + 8]);
#pragma unroll
            for (int nt_k = 0; nt_k < 4; ++nt_k) {
                const int      kn = nt_k * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&kvs[warp][kn][kd + 2 * lt]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&kvs[warp][kn][kd + 2 * lt + 8]);
                mma_f16_m16n8k16(s[nt_k], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncwarp();

        // Stage V [nj][128] into kvs[warp]
        for (int i = lane; i < kFaBKV * (kHeadDim / 8); i += 32) {
            const int j    = i >> 4;
            const int part = i & 15;
            uint4     v    = make_uint4(0, 0, 0, 0);
            if (j < nj) {
                const int    p_k  = j_start + j0 + j;
                const size_t cell = kv.ring_cap > 0 ? static_cast<size_t>(p_k & rmask) : static_cast<size_t>(p_k);
                v                 = kv_load8_h<Q8>(kv.v, kv.vs, cell * stride + koff + part * 8);
            }
            *reinterpret_cast<uint4*>(&kvs[warp][j][part * 8]) = v;
        }

        // In-register online softmax across 32 keys (only 2 shfl_xor per 8-head half!)
        float mx0 = -FLT_MAX, mx1 = -FLT_MAX;
#pragma unroll
        for (int nt_k = 0; nt_k < 4; ++nt_k) {
            const int  k_a = nt_k * 8 + 2 * lt;
            const int  k_b = k_a + 1;
            const bool va  = (k_a < nj);
            const bool vb  = (k_b < nj);
            s[nt_k][0] = va ? (s[nt_k][0] * scale) : -FLT_MAX;
            s[nt_k][1] = vb ? (s[nt_k][1] * scale) : -FLT_MAX;
            s[nt_k][2] = va ? (s[nt_k][2] * scale) : -FLT_MAX;
            s[nt_k][3] = vb ? (s[nt_k][3] * scale) : -FLT_MAX;
            mx0        = fmaxf(mx0, fmaxf(s[nt_k][0], s[nt_k][1]));
            mx1        = fmaxf(mx1, fmaxf(s[nt_k][2], s[nt_k][3]));
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));

        const float m0_new = fmaxf(m0_run, mx0);
        const float m1_new = fmaxf(m1_run, mx1);
        const float a0_sc  = (m0_run > -FLT_MAX) ? expf(m0_run - m0_new) : 0.0f;
        const float a1_sc  = (m1_run > -FLT_MAX) ? expf(m1_run - m1_new) : 0.0f;

        float l0_blk = 0.0f, l1_blk = 0.0f;
        float pf[4][4];
#pragma unroll
        for (int nt_k = 0; nt_k < 4; ++nt_k) {
            pf[nt_k][0] = (s[nt_k][0] > -FLT_MAX) ? expf(s[nt_k][0] - m0_new) : 0.0f;
            pf[nt_k][1] = (s[nt_k][1] > -FLT_MAX) ? expf(s[nt_k][1] - m0_new) : 0.0f;
            pf[nt_k][2] = (s[nt_k][2] > -FLT_MAX) ? expf(s[nt_k][2] - m1_new) : 0.0f;
            pf[nt_k][3] = (s[nt_k][3] > -FLT_MAX) ? expf(s[nt_k][3] - m1_new) : 0.0f;
            l0_blk += pf[nt_k][0] + pf[nt_k][1];
            l1_blk += pf[nt_k][2] + pf[nt_k][3];
        }
        l0_blk += __shfl_xor_sync(0xffffffffu, l0_blk, 1);
        l0_blk += __shfl_xor_sync(0xffffffffu, l0_blk, 2);
        l1_blk += __shfl_xor_sync(0xffffffffu, l1_blk, 1);
        l1_blk += __shfl_xor_sync(0xffffffffu, l1_blk, 2);
        l0_run = l0_run * a0_sc + l0_blk;
        l1_run = l1_run * a1_sc + l1_blk;
        m0_run = m0_new;
        m1_run = m1_new;

#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            o_acc[dt][0] *= a0_sc;
            o_acc[dt][1] *= a0_sc;
            o_acc[dt][2] *= a1_sc;
            o_acc[dt][3] *= a1_sc;
        }

        const uint32_t pa0[2] = {pack_f2_h2(pf[0][0], pf[0][1]), pack_f2_h2(pf[2][0], pf[2][1])};
        const uint32_t pa1[2] = {pack_f2_h2(pf[0][2], pf[0][3]), pack_f2_h2(pf[2][2], pf[2][3])};
        const uint32_t pa2[2] = {pack_f2_h2(pf[1][0], pf[1][1]), pack_f2_h2(pf[3][0], pf[3][1])};
        const uint32_t pa3[2] = {pack_f2_h2(pf[1][2], pf[1][3]), pack_f2_h2(pf[3][2], pf[3][3])};

        __syncwarp();

        auto pack_v = [&](int k_idx, int d_idx) -> uint32_t {
            const __half2 h2 = __halves2half2(kvs[warp][k_idx][d_idx], kvs[warp][k_idx + 1][d_idx]);
            return *reinterpret_cast<const uint32_t*>(&h2);
        };
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const int k0 = kk * 16;
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                const int      dc = dt * 8 + g;
                const uint32_t b0 = pack_v(k0 + 2 * lt, dc);
                const uint32_t b1 = pack_v(k0 + 2 * lt + 8, dc);
                mma_f16_m16n8k16(o_acc[dt], pa0[kk], pa1[kk], pa2[kk], pa3[kk], b0, b1);
            }
        }
        __syncwarp();
    }

    const size_t slot0 = static_cast<size_t>(split) * n_head + (hbase + g);
    const size_t slot1 = static_cast<size_t>(split) * n_head + (hbase + g + 8);
    float*       dst0  = part_acc + slot0 * kHeadDim;
    float*       dst1  = part_acc + slot1 * kHeadDim;
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        dst0[dt * 8 + 2 * lt]     = o_acc[dt][0];
        dst0[dt * 8 + 2 * lt + 1] = o_acc[dt][1];
        dst1[dt * 8 + 2 * lt]     = o_acc[dt][2];
        dst1[dt * 8 + 2 * lt + 1] = o_acc[dt][3];
    }
    if (lt == 0) {
        part_ml[slot0 * 2]     = m0_run;
        part_ml[slot0 * 2 + 1] = l0_run;
        part_ml[slot1 * 2]     = m1_run;
        part_ml[slot1 * 2 + 1] = l1_run;
    }
}

__global__ void __launch_bounds__(128) attention_decode_combine_kernel(
    const float* __restrict__ part_acc, const float* __restrict__ part_ml, const float* __restrict__ gate,
    const int32_t* __restrict__ pos, int n_swa, bool is_swa, int max_splits, int n_head, float* __restrict__ out,
    int8_t* __restrict__ out_q, float2* __restrict__ out_ds) {
    const int p        = *pos;
    const int n_cells  = is_swa ? min(p + 1, n_swa) : (p + 1);
    const int cs       = decode_chunk_size(n_cells, max_splits);
    const int n_splits = (n_cells + cs - 1) / cs;
    const int h        = blockIdx.x;
    const int d        = threadIdx.x;

    float m = -FLT_MAX;
    for (int s = 0; s < n_splits; ++s) {
        m = fmaxf(m, part_ml[(static_cast<size_t>(s) * n_head + h) * 2]);
    }
    float l = 0.0f, acc = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const float* ml = part_ml + (static_cast<size_t>(s) * n_head + h) * 2;
        if (ml[1] > 0.0f) {
            const float w = expf(ml[0] - m);
            l += w * ml[1];
            acc += w * part_acc[(static_cast<size_t>(s) * n_head + h) * kHeadDim + d];
        }
    }
    const int idx = h * kHeadDim + d;
    float     val = acc / l;
    if (gate != nullptr) val *= sigmoidf_(gate[idx]);
    out[idx] = val;
    if (out_q != nullptr) store_q8_block(val, idx, out_q, out_ds);
}

// ---------------------------------------------------------------------------------------------
// Prefill Attention (T >= 1): True FlashAttention-2 with In-Register Softmax + Optional Split-KV
//
// Grid: ((T + 7) / 8, n_head_kv, n_splits), Block: 256 threads (8 warps).
// Each block handles 8 query tokens x ALL 16 Q heads of one KV head = 128 query rows per KV load!

template <bool Q8, bool SPLIT>
__global__ void __launch_bounds__(256) attention_prefill_kernel(
    const float* __restrict__ q, KvCache kv, int T, int n_head, int n_head_kv, const int32_t* __restrict__ pos,
    int n_swa, int n_splits, float scale, float* __restrict__ out, float* __restrict__ part_acc,
    float* __restrict__ part_ml) {
    __shared__ __align__(16) __half qs[kFaM][kFaPad];   // 34,816 B
    __shared__ __align__(16) __half kvs[kFaBKV][kFaPad]; //  8,704 B  (total ~43.5 KB -> 2 blocks/SM)

    const int t0    = blockIdx.x * kFaBQ;
    const int nt    = min(kFaBQ, T - t0);
    const int kvh   = blockIdx.y;
    const int split = SPLIT ? static_cast<int>(blockIdx.z) : 0;
    const int hbase = kvh * 16;
    const int p0    = *pos;

    // Early-exit inactive splits BEFORE staging 34.8 KB of Q into shared memory!
    const int j_begin = kv.ring_cap > 0 ? max(0, p0 + t0 - n_swa + 1) : 0;
    const int j_end   = p0 + t0 + nt;
    int       s_begin = j_begin;
    int       s_end   = j_end;
    if constexpr (SPLIT) {
        const int total_kv = max(0, j_end - j_begin);
        const int cs       = decode_chunk_size(total_kv, n_splits);
        s_begin            = j_begin + split * cs;
        s_end              = min(j_end, s_begin + cs);
        if (s_begin >= s_end) return;
    }

    const int warp  = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int g     = lane >> 2; // 0..7
    const int lt    = lane & 3;  // 0..3

    // Stage Q [nt * 16][128] -> qs [128][128] as FP16
    for (int i = threadIdx.x; i < kFaM * (kHeadDim / 2); i += 256) {
        const int r  = i / (kHeadDim / 2);
        const int w  = i % (kHeadDim / 2);
        const int qt = r >> 4;
        const int qh = r & 15;
        __half2   h2 = __floats2half2_rn(0.0f, 0.0f);
        if (qt < nt) {
            const float2 qf = *reinterpret_cast<const float2*>(
                q + (static_cast<size_t>(t0 + qt) * n_head + hbase + qh) * kHeadDim + 2 * w);
            h2 = __float22half2_rn(qf);
        }
        *reinterpret_cast<__half2*>(&qs[r][2 * w]) = h2;
    }
    __syncthreads();

    const size_t stride = static_cast<size_t>(n_head_kv) * kHeadDim;
    const size_t koff   = static_cast<size_t>(kvh) * kHeadDim;
    const int    rmask  = kv.ring_cap - 1;

    // Each warp owns 16 query rows: m0 .. m0 + 15 (exactly 1 token x 16 Q heads!)
    const int  m0         = warp * 16;
    const int  r0         = m0 + g;
    const int  r1         = m0 + g + 8;
    const int  qt0        = r0 >> 4; // == warp
    const int  p_q        = p0 + t0 + qt0;
    const bool active_row = (qt0 < nt);

    float m0_run = -FLT_MAX, l0_run = 0.0f;
    float m1_run = -FLT_MAX, l1_run = 0.0f;
    float o_acc[16][4] = {};

    for (int j0 = s_begin; j0 < s_end; j0 += kFaBKV) {
        const int nj = min(kFaBKV, s_end - j0);

        // Stage K [nj][128] into kvs
        for (int i = threadIdx.x; i < kFaBKV * (kHeadDim / 8); i += 256) {
            const int j    = i >> 4;
            const int part = i & 15;
            uint4     v    = make_uint4(0, 0, 0, 0);
            if (j < nj) {
                const int    p_k  = j0 + j;
                const size_t cell = kv.ring_cap > 0 ? static_cast<size_t>(p_k & rmask) : static_cast<size_t>(p_k);
                v                 = kv_load8_h<Q8>(kv.k, kv.ks, cell * stride + koff + part * 8);
            }
            *reinterpret_cast<uint4*>(&kvs[j][part * 8]) = v;
        }
        __syncthreads();

        // QK: Q_s [m0..m0+15, 128] * K_s [0..31, 128]^T -> s[4][4] in registers!
        float s[4][4] = {};
#pragma unroll
        for (int kk = 0; kk < kHeadDim / 16; ++kk) {
            const int      kd = kk * 16;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&qs[r0][kd + 2 * lt]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&qs[r1][kd + 2 * lt]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&qs[r0][kd + 2 * lt + 8]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&qs[r1][kd + 2 * lt + 8]);
#pragma unroll
            for (int nt_k = 0; nt_k < 4; ++nt_k) {
                const int      kn = nt_k * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&kvs[kn][kd + 2 * lt]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&kvs[kn][kd + 2 * lt + 8]);
                mma_f16_m16n8k16(s[nt_k], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();

        // Stage V [nj][128] into kvs while computing in-register online softmax!
        for (int i = threadIdx.x; i < kFaBKV * (kHeadDim / 8); i += 256) {
            const int j    = i >> 4;
            const int part = i & 15;
            uint4     v    = make_uint4(0, 0, 0, 0);
            if (j < nj) {
                const int    p_k  = j0 + j;
                const size_t cell = kv.ring_cap > 0 ? static_cast<size_t>(p_k & rmask) : static_cast<size_t>(p_k);
                v                 = kv_load8_h<Q8>(kv.v, kv.vs, cell * stride + koff + part * 8);
            }
            *reinterpret_cast<uint4*>(&kvs[j][part * 8]) = v;
        }

        // Apply causal + SWA mask and compute row max across 4 lanes (lt = 0..3)
        float mx0 = -FLT_MAX;
        float mx1 = -FLT_MAX;
#pragma unroll
        for (int nt_k = 0; nt_k < 4; ++nt_k) {
            const int  k_a  = nt_k * 8 + 2 * lt;
            const int  k_b  = k_a + 1;
            const int  pk_a = j0 + k_a;
            const int  pk_b = j0 + k_b;
            const bool va   = active_row && (k_a < nj) && (pk_a <= p_q) && (kv.ring_cap == 0 || (p_q - pk_a < n_swa));
            const bool vb   = active_row && (k_b < nj) && (pk_b <= p_q) && (kv.ring_cap == 0 || (p_q - pk_b < n_swa));
            s[nt_k][0] = va ? (s[nt_k][0] * scale) : -FLT_MAX;
            s[nt_k][1] = vb ? (s[nt_k][1] * scale) : -FLT_MAX;
            s[nt_k][2] = va ? (s[nt_k][2] * scale) : -FLT_MAX;
            s[nt_k][3] = vb ? (s[nt_k][3] * scale) : -FLT_MAX;
            mx0        = fmaxf(mx0, fmaxf(s[nt_k][0], s[nt_k][1]));
            mx1        = fmaxf(mx1, fmaxf(s[nt_k][2], s[nt_k][3]));
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));

        const float m0_new = fmaxf(m0_run, mx0);
        const float m1_new = fmaxf(m1_run, mx1);
        const float a0_sc  = (m0_run > -FLT_MAX && m0_new > -FLT_MAX) ? expf(m0_run - m0_new) : 0.0f;
        const float a1_sc  = (m1_run > -FLT_MAX && m1_new > -FLT_MAX) ? expf(m1_run - m1_new) : 0.0f;

        float l0_blk = 0.0f, l1_blk = 0.0f;
        float pf[4][4];
#pragma unroll
        for (int nt_k = 0; nt_k < 4; ++nt_k) {
            pf[nt_k][0] = (s[nt_k][0] > -FLT_MAX) ? expf(s[nt_k][0] - m0_new) : 0.0f;
            pf[nt_k][1] = (s[nt_k][1] > -FLT_MAX) ? expf(s[nt_k][1] - m0_new) : 0.0f;
            pf[nt_k][2] = (s[nt_k][2] > -FLT_MAX) ? expf(s[nt_k][2] - m1_new) : 0.0f;
            pf[nt_k][3] = (s[nt_k][3] > -FLT_MAX) ? expf(s[nt_k][3] - m1_new) : 0.0f;
            l0_blk += pf[nt_k][0] + pf[nt_k][1];
            l1_blk += pf[nt_k][2] + pf[nt_k][3];
        }
        l0_blk += __shfl_xor_sync(0xffffffffu, l0_blk, 1);
        l0_blk += __shfl_xor_sync(0xffffffffu, l0_blk, 2);
        l1_blk += __shfl_xor_sync(0xffffffffu, l1_blk, 1);
        l1_blk += __shfl_xor_sync(0xffffffffu, l1_blk, 2);
        l0_run = l0_run * a0_sc + l0_blk;
        l1_run = l1_run * a1_sc + l1_blk;
        m0_run = m0_new;
        m1_run = m1_new;

#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            o_acc[dt][0] *= a0_sc;
            o_acc[dt][1] *= a0_sc;
            o_acc[dt][2] *= a1_sc;
            o_acc[dt][3] *= a1_sc;
        }

        const uint32_t pa0[2] = {pack_f2_h2(pf[0][0], pf[0][1]), pack_f2_h2(pf[2][0], pf[2][1])};
        const uint32_t pa1[2] = {pack_f2_h2(pf[0][2], pf[0][3]), pack_f2_h2(pf[2][2], pf[2][3])};
        const uint32_t pa2[2] = {pack_f2_h2(pf[1][0], pf[1][1]), pack_f2_h2(pf[3][0], pf[3][1])};
        const uint32_t pa3[2] = {pack_f2_h2(pf[1][2], pf[1][3]), pack_f2_h2(pf[3][2], pf[3][3])};

        __syncthreads();

        auto pack_v = [&](int k_idx, int d_idx) -> uint32_t {
            const __half2 h2 = __halves2half2(kvs[k_idx][d_idx], kvs[k_idx + 1][d_idx]);
            return *reinterpret_cast<const uint32_t*>(&h2);
        };
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const int k0 = kk * 16;
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                const int      dc = dt * 8 + g;
                const uint32_t b0 = pack_v(k0 + 2 * lt, dc);
                const uint32_t b1 = pack_v(k0 + 2 * lt + 8, dc);
                mma_f16_m16n8k16(o_acc[dt], pa0[kk], pa1[kk], pa2[kk], pa3[kk], b0, b1);
            }
        }
        __syncthreads();
    }

    if (active_row) {
        if constexpr (!SPLIT) {
            const float inv0 = l0_run > 0.0f ? (1.0f / l0_run) : 0.0f;
            const float inv1 = l1_run > 0.0f ? (1.0f / l1_run) : 0.0f;
            float*      dst0 = out + (static_cast<size_t>(t0 + qt0) * n_head + hbase + g) * kHeadDim;
            float*      dst1 = out + (static_cast<size_t>(t0 + qt0) * n_head + hbase + g + 8) * kHeadDim;
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                dst0[dt * 8 + 2 * lt]     = o_acc[dt][0] * inv0;
                dst0[dt * 8 + 2 * lt + 1] = o_acc[dt][1] * inv0;
                dst1[dt * 8 + 2 * lt]     = o_acc[dt][2] * inv1;
                dst1[dt * 8 + 2 * lt + 1] = o_acc[dt][3] * inv1;
            }
        } else {
            const size_t slot0 = (static_cast<size_t>(split) * T + (t0 + qt0)) * n_head + (hbase + g);
            const size_t slot1 = (static_cast<size_t>(split) * T + (t0 + qt0)) * n_head + (hbase + g + 8);
            float*       dst0  = part_acc + slot0 * kHeadDim;
            float*       dst1  = part_acc + slot1 * kHeadDim;
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                dst0[dt * 8 + 2 * lt]     = o_acc[dt][0];
                dst0[dt * 8 + 2 * lt + 1] = o_acc[dt][1];
                dst1[dt * 8 + 2 * lt]     = o_acc[dt][2];
                dst1[dt * 8 + 2 * lt + 1] = o_acc[dt][3];
            }
            if (lt == 0) {
                part_ml[slot0 * 2]     = m0_run;
                part_ml[slot0 * 2 + 1] = l0_run;
                part_ml[slot1 * 2]     = m1_run;
                part_ml[slot1 * 2 + 1] = l1_run;
            }
        }
    }
}

__global__ void __launch_bounds__(128) attention_prefill_combine_kernel(
    const float* __restrict__ part_acc, const float* __restrict__ part_ml, const float* __restrict__ gate,
    const int32_t* __restrict__ pos, int n_swa, bool is_swa, int T, int n_head, int n_splits, float* __restrict__ out,
    int8_t* __restrict__ out_q, float2* __restrict__ out_ds) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int d = threadIdx.x;

    const int p0       = *pos;
    const int t0       = (t / kFaBQ) * kFaBQ;
    const int nt       = min(kFaBQ, T - t0);
    const int j_begin  = is_swa ? max(0, p0 + t0 - n_swa + 1) : 0;
    const int total_kv = max(0, (p0 + t0 + nt) - j_begin);
    const int cs       = decode_chunk_size(total_kv, n_splits);
    const int n_act    = min(n_splits, (total_kv + cs - 1) / cs);

    float m = -FLT_MAX;
    for (int s = 0; s < n_act; ++s) {
        const size_t slot = (static_cast<size_t>(s) * T + t) * n_head + h;
        if (part_ml[slot * 2 + 1] > 0.0f) m = fmaxf(m, part_ml[slot * 2]);
    }
    float l = 0.0f, acc = 0.0f;
    for (int s = 0; s < n_act; ++s) {
        const size_t slot = (static_cast<size_t>(s) * T + t) * n_head + h;
        const float  ls   = part_ml[slot * 2 + 1];
        if (ls > 0.0f) {
            const float w = expf(part_ml[slot * 2] - m);
            l += w * ls;
            acc += w * part_acc[slot * kHeadDim + d];
        }
    }
    const int idx = (t * n_head + h) * kHeadDim + d;
    float     val = l > 0.0f ? (acc / l) : 0.0f;
    if (gate != nullptr) val *= sigmoidf_(gate[idx]);
    if (out != nullptr) out[idx] = val;
    if (out_q != nullptr) store_q8_block(val, idx, out_q, out_ds);
}

// ---------------------------------------------------------------------------------------------
// Elementwise Gate, SwiGLU, Softcap, Argmax, Handoff

__global__ void attn_gate_mul_kernel(float* __restrict__ attn, const float* __restrict__ gate, int n,
                                     int8_t* __restrict__ q, float2* __restrict__ ds) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = attn[i] * sigmoidf_(gate[i]);
    attn[i]       = v;
    if (q != nullptr) store_q8_block(v, i, q, ds);
}

__global__ void swiglu_mul_kernel(const float* __restrict__ gate, const float* __restrict__ up, float* __restrict__ out,
                                  int n, int8_t* __restrict__ q, float2* __restrict__ ds) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = siluf_(gate[i]) * up[i];
    if (out != nullptr) out[i] = v;
    if (q != nullptr) store_q8_block(v, i, q, ds);
}

__global__ void logit_scale_softcap_kernel(float* __restrict__ logits, int n, float scale, float softcap) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = logits[i] * scale;
    if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
    logits[i] = v;
}

__device__ __forceinline__ void argmax_merge(float& bv, int& bi, float ov, int oi) {
    if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
    }
}

__device__ void block_argmax(float& bv, int& bi) {
    __shared__ float bv_s[32];
    __shared__ int   bi_s[32];
    for (int o = 16; o > 0; o >>= 1) {
        argmax_merge(bv, bi, __shfl_xor_sync(0xffffffffu, bv, o), __shfl_xor_sync(0xffffffffu, bi, o));
    }
    if (threadIdx.x % 32 == 0) {
        bv_s[threadIdx.x / 32] = bv;
        bi_s[threadIdx.x / 32] = bi;
    }
    __syncthreads();
    bv = bv_s[0];
    bi = bi_s[0];
    for (int w = 1; w < static_cast<int>(blockDim.x / 32); ++w) argmax_merge(bv, bi, bv_s[w], bi_s[w]);
}

__global__ void argmax_partial_kernel(const float* __restrict__ x, int n, float* __restrict__ part_v,
                                      int32_t* __restrict__ part_i) {
    float bv = -FLT_MAX;
    int   bi = n;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        if (x[i] > bv) {
            bv = x[i];
            bi = i;
        }
    }
    block_argmax(bv, bi);
    if (threadIdx.x == 0) {
        part_v[blockIdx.x] = bv;
        part_i[blockIdx.x] = bi;
    }
}

__global__ void argmax_final_kernel(const float* __restrict__ part_v, const int32_t* __restrict__ part_i, int n_parts,
                                    const int32_t* __restrict__ pos, const int32_t* __restrict__ n_prompt,
                                    int32_t* __restrict__ seq, int max_seq, int32_t* __restrict__ last) {
    float bv = -FLT_MAX;
    int   bi = INT_MAX;
    for (int i = threadIdx.x; i < n_parts; i += blockDim.x) argmax_merge(bv, bi, part_v[i], part_i[i]);
    block_argmax(bv, bi);
    if (threadIdx.x == 0) {
        *last        = bi;
        const int nx = *pos + 1;
        if (nx >= *n_prompt && nx < max_seq) seq[nx] = bi;
    }
}

__global__ void advance_pos_kernel(int32_t* pos, int n) {
    *pos += n;
}

__global__ void handoff_kernel(float4* __restrict__ dst, const float4* __restrict__ src, size_t n4,
                               int32_t* __restrict__ idst, const int32_t* __restrict__ isrc, int ni) {
    const size_t t0 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    for (size_t i = t0; i < n4; i += static_cast<size_t>(gridDim.x) * blockDim.x) dst[i] = src[i];
    if (t0 < static_cast<size_t>(ni)) idst[t0] = isrc[t0];
}

} // namespace

#define LAUNCH_CHECK() CUDA_CHECK(cudaGetLastError())

size_t attention_scratch_floats(int n_head, int head_dim) {
    const size_t slots = static_cast<size_t>(std::max(kMaxAttnSplits, kMaxPrefillSplitTokens));
    return slots * n_head * (head_dim + 2);
}

void rms_norm(const float* x, const float* w, float* y, int groups, int E, float eps, cudaStream_t stream, int8_t* q,
              float2* ds) {
    rms_norm_kernel<<<groups, kBlock, 0, stream>>>(x, w, y, E, eps, q, ds);
    LAUNCH_CHECK();
}

void post_norm_add(const float* x, const float* post_w, float* res, int T, int E, float post_eps, cudaStream_t stream,
                   float* dump_post) {
    post_norm_add_kernel<<<T, kBlock, 0, stream>>>(x, post_w, res, E, post_eps, dump_post);
    LAUNCH_CHECK();
}

void post_norm_add_pre_norm_q8(const float* x, const float* post_w, float* res, const float* pre_w, float* y_pre,
                               int T, int E, float post_eps, float pre_eps, int8_t* q, float2* ds,
                               cudaStream_t stream) {
    post_norm_add_pre_norm_q8_kernel<<<T, kBlock, 0, stream>>>(x, post_w, res, pre_w, y_pre, E, post_eps, pre_eps, q,
                                                               ds);
    LAUNCH_CHECK();
}

void q_norm_rope(float* q, const float* q_norm_w, int T, int n_head, int head_dim, const int32_t* pos, bool use_rope,
                 float rope_theta, float eps, cudaStream_t stream) {
    if (head_dim != kHeadDim) throw std::runtime_error("q_norm_rope: head_dim must be 128");
    const float theta_scale = std::pow(rope_theta, -2.0f / static_cast<float>(head_dim));
    q_norm_rope_kernel<<<dim3(n_head, T), kHeadDim, 0, stream>>>(q, q_norm_w, n_head, pos, use_rope, theta_scale, eps);
    LAUNCH_CHECK();
}

void kv_norm_rope_store(const float* k, const float* v, const float* k_norm_w, KvCache kv, int T, int n_head_kv,
                        int head_dim, const int32_t* pos, bool use_rope, float rope_theta, float eps,
                        cudaStream_t stream, float* k_out) {
    if (head_dim != kHeadDim) throw std::runtime_error("kv_norm_rope_store: head_dim must be 128");
    const float theta_scale = std::pow(rope_theta, -2.0f / static_cast<float>(head_dim));
    if (kv.q8) {
        kv_norm_rope_store_kernel<true><<<dim3(n_head_kv, T), kHeadDim, 0, stream>>>(
            k, v, k_norm_w, kv, pos, use_rope, theta_scale, eps, k_out);
    } else {
        kv_norm_rope_store_kernel<false><<<dim3(n_head_kv, T), kHeadDim, 0, stream>>>(
            k, v, k_norm_w, kv, pos, use_rope, theta_scale, eps, k_out);
    }
    LAUNCH_CHECK();
}

void attention_decode(const float* q, const float* gate, KvCache kv, int n_head, int n_head_kv, int head_dim,
                      const int32_t* pos, int n_swa, float scale, float* scratch, float* out, int8_t* out_q,
                      float2* out_ds, cudaStream_t stream) {
    if (head_dim != kHeadDim || n_head != n_head_kv * 16) {
        throw std::runtime_error("attention_decode: expects head_dim=128 and 16:1 GQA");
    }
    const bool   is_swa     = kv.ring_cap > 0;
    const int    dev_max    = dev_sm_count() >= 80 ? kMaxAttnSplits : 128;
    const int    max_splits = is_swa ? kSwaMaxSplits : dev_max;
    float* const part_acc   = scratch;
    float* const part_ml    = scratch + static_cast<size_t>(max_splits) * n_head * kHeadDim;
    const dim3   grid((max_splits + kDecWarps - 1) / kDecWarps, n_head_kv);
    if (kv.q8) {
        attention_decode_chunk_kernel<true><<<grid, kDecWarps * 32, 0, stream>>>(
            q, kv, n_head, n_head_kv, pos, n_swa, max_splits, scale, part_acc, part_ml);
    } else {
        attention_decode_chunk_kernel<false><<<grid, kDecWarps * 32, 0, stream>>>(
            q, kv, n_head, n_head_kv, pos, n_swa, max_splits, scale, part_acc, part_ml);
    }
    LAUNCH_CHECK();
    attention_decode_combine_kernel<<<n_head, kHeadDim, 0, stream>>>(part_acc, part_ml, gate, pos, n_swa, is_swa,
                                                                     max_splits, n_head, out, out_q, out_ds);
    LAUNCH_CHECK();
}

void attention_prefill(const float* q, KvCache kv, int T, int n_head, int n_head_kv, int head_dim, const int32_t* pos,
                       int n_swa, float scale, float* out, cudaStream_t stream, int host_pos, float* scratch) {
    if (head_dim != kHeadDim || n_head != n_head_kv * 16) {
        throw std::runtime_error("attention_prefill: expects head_dim=128 and 16:1 GQA");
    }
    const int q_blocks = (T + kFaBQ - 1) / kFaBQ;
    int       n_splits = 1;
    if (kv.ring_cap == 0 && scratch != nullptr && host_pos >= 8192) {
        const int target  = 2 * dev_sm_count();
        const int max_scr = kMaxPrefillSplitTokens / std::max(T, 1);
        const int max_kv  = std::max(1, (host_pos + T) / 4096);
        const int desired = (target + q_blocks * n_head_kv - 1) / (q_blocks * n_head_kv);
        n_splits          = std::max(1, std::min({desired, max_scr, max_kv}));
    }
    if (n_splits <= 1) {
        const dim3 grid(q_blocks, n_head_kv);
        if (kv.q8) {
            attention_prefill_kernel<true, false><<<grid, 256, 0, stream>>>(
                q, kv, T, n_head, n_head_kv, pos, n_swa, 1, scale, out, nullptr, nullptr);
        } else {
            attention_prefill_kernel<false, false><<<grid, 256, 0, stream>>>(
                q, kv, T, n_head, n_head_kv, pos, n_swa, 1, scale, out, nullptr, nullptr);
        }
        LAUNCH_CHECK();
    } else {
        float* const part_acc = scratch;
        float* const part_ml  = scratch + static_cast<size_t>(n_splits) * T * n_head * kHeadDim;
        const dim3   grid(q_blocks, n_head_kv, n_splits);
        if (kv.q8) {
            attention_prefill_kernel<true, true><<<grid, 256, 0, stream>>>(
                q, kv, T, n_head, n_head_kv, pos, n_swa, n_splits, scale, out, part_acc, part_ml);
        } else {
            attention_prefill_kernel<false, true><<<grid, 256, 0, stream>>>(
                q, kv, T, n_head, n_head_kv, pos, n_swa, n_splits, scale, out, part_acc, part_ml);
        }
        LAUNCH_CHECK();
        attention_prefill_combine_kernel<<<dim3(n_head, T), kHeadDim, 0, stream>>>(
            part_acc, part_ml, nullptr, pos, n_swa, kv.ring_cap > 0, T, n_head, n_splits, out, nullptr, nullptr);
        LAUNCH_CHECK();
    }
}

void attention_prefill_gated_graph(const float* q, const float* gate, KvCache kv, int T, int n_head, int n_head_kv,
                                   int head_dim, const int32_t* pos, int n_swa, float scale, float* scratch,
                                   float* out, int8_t* out_q, float2* out_ds, cudaStream_t stream) {
    if (head_dim != kHeadDim || n_head != n_head_kv * 16) {
        throw std::runtime_error("attention_prefill_gated_graph: expects head_dim=128 and 16:1 GQA");
    }
    const int    q_blocks   = (T + kFaBQ - 1) / kFaBQ;
    const bool   is_swa     = kv.ring_cap > 0;
    const int    max_scr    = std::max(1, kMaxPrefillSplitTokens / std::max(T, 1));
    const int    n_splits   = std::min(is_swa ? 16 : 64, max_scr);
    float* const part_acc   = scratch;
    float* const part_ml    = scratch + static_cast<size_t>(n_splits) * T * n_head * kHeadDim;
    const dim3   grid(q_blocks, n_head_kv, n_splits);
    if (kv.q8) {
        attention_prefill_kernel<true, true><<<grid, 256, 0, stream>>>(
            q, kv, T, n_head, n_head_kv, pos, n_swa, n_splits, scale, out, part_acc, part_ml);
    } else {
        attention_prefill_kernel<false, true><<<grid, 256, 0, stream>>>(
            q, kv, T, n_head, n_head_kv, pos, n_swa, n_splits, scale, out, part_acc, part_ml);
    }
    LAUNCH_CHECK();
    attention_prefill_combine_kernel<<<dim3(n_head, T), kHeadDim, 0, stream>>>(
        part_acc, part_ml, gate, pos, n_swa, is_swa, T, n_head, n_splits, out, out_q, out_ds);
    LAUNCH_CHECK();
}

void attn_gate_mul(float* attn, const float* gate, int n, int8_t* q, float2* ds, cudaStream_t stream) {
    attn_gate_mul_kernel<<<(n + kBlock - 1) / kBlock, kBlock, 0, stream>>>(attn, gate, n, q, ds);
    LAUNCH_CHECK();
}

void swiglu_mul(const float* gate, const float* up, float* out, int n, int8_t* q, float2* ds, cudaStream_t stream) {
    swiglu_mul_kernel<<<(n + kBlock - 1) / kBlock, kBlock, 0, stream>>>(gate, up, out, n, q, ds);
    LAUNCH_CHECK();
}

void logit_scale_softcap(float* logits, int n, float scale, float softcap, cudaStream_t stream) {
    logit_scale_softcap_kernel<<<(n + kBlock - 1) / kBlock, kBlock, 0, stream>>>(logits, n, scale, softcap);
    LAUNCH_CHECK();
}

void argmax_next(const float* logits, int n, float* part_v, int32_t* part_i, const int32_t* pos,
                 const int32_t* n_prompt, int32_t* seq, int max_seq, int32_t* last, cudaStream_t stream) {
    argmax_partial_kernel<<<kArgmaxParts, kBlock, 0, stream>>>(logits, n, part_v, part_i);
    LAUNCH_CHECK();
    argmax_final_kernel<<<1, kBlock, 0, stream>>>(part_v, part_i, kArgmaxParts, pos, n_prompt, seq, max_seq, last);
    LAUNCH_CHECK();
}

void advance_pos(int32_t* pos, int n, cudaStream_t stream) {
    advance_pos_kernel<<<1, 1, 0, stream>>>(pos, n);
    LAUNCH_CHECK();
}

void handoff_copy(float* dst, const float* src, size_t n, int32_t* idst, const int32_t* isrc, int ni,
                  cudaStream_t stream) {
    const size_t n4     = n / 4;
    const int    blocks = static_cast<int>(std::min<size_t>(std::max<size_t>((n4 + kBlock - 1) / kBlock, 1), 64));
    handoff_kernel<<<blocks, kBlock, 0, stream>>>(reinterpret_cast<float4*>(dst), reinterpret_cast<const float4*>(src),
                                                  n4, idst, isrc, ni);
    LAUNCH_CHECK();
}

} // namespace glimmer
