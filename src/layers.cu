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
                                float eps, int8_t* __restrict__ q, float2* __restrict__ ds,
                                __nv_bfloat16* __restrict__ y_bf16) {
    __shared__ float scratch[kBlock / 32];
    const size_t     base = static_cast<size_t>(blockIdx.x) * E;
    const float*     xg   = x + base;
    float*           yg   = (y != nullptr) ? (y + base) : nullptr;
    __nv_bfloat16*   bg   = (y_bf16 != nullptr) ? (y_bf16 + base) : nullptr;
    float            ss   = 0.0f;
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        const float v = xg[e];
        ss += v * v;
    }
    ss                = block_sum(ss, scratch);
    const float scale = rsqrtf(ss / static_cast<float>(E) + eps);
    if (q != nullptr) {
        const int warp   = threadIdx.x / 32;
        const int lane   = threadIdx.x % 32;
        const int nwarps = blockDim.x / 32;
        int8_t*   qg     = q + base;
        float2*   dsg    = ds + base / 32;
        for (int blk = warp; blk < E / 32; blk += nwarps) {
            const int   e = blk * 32 + lane;
            const float v = xg[e] * scale * (w != nullptr ? w[e] : 1.0f);
            if (yg != nullptr) yg[e] = v;
            if (bg != nullptr) bg[e] = __float2bfloat16_rn(v);
            store_q8_block(v, e, qg, dsg);
        }
    } else {
        for (int e = threadIdx.x; e < E; e += blockDim.x) {
            const float v = xg[e] * scale * (w != nullptr ? w[e] : 1.0f);
            if (yg != nullptr) yg[e] = v;
            if (bg != nullptr) bg[e] = __float2bfloat16_rn(v);
        }
    }
}

__global__ void post_norm_add_kernel(const float* __restrict__ x, int sk, size_t sk_stride,
                                     const float* __restrict__ w, float* __restrict__ res, int E, float eps,
                                     float* __restrict__ dump_post) {
    extern __shared__ float sm_x[];
    __shared__ float        scratch[kBlock / 32];
    const size_t            base = static_cast<size_t>(blockIdx.x) * E;
    const float*            xg   = x + base;
    float*                  rg   = res + base;
    float                   ss   = 0.0f;
    if (E <= 8192) {
        for (int e = threadIdx.x; e < E; e += blockDim.x) {
            float v = xg[e];
            for (int k = 1; k < sk; ++k) v += xg[e + static_cast<size_t>(k) * sk_stride];
            sm_x[e] = v;
            ss += v * v;
        }
        ss                = block_sum(ss, scratch);
        const float scale = rsqrtf(ss / static_cast<float>(E) + eps);
        for (int e = threadIdx.x; e < E; e += blockDim.x) {
            const float v = sm_x[e] * scale * w[e];
            if (dump_post != nullptr) dump_post[base + e] = v;
            rg[e] += v;
        }
    } else {
        for (int e = threadIdx.x; e < E; e += blockDim.x) {
            float v = xg[e];
            for (int k = 1; k < sk; ++k) v += xg[e + static_cast<size_t>(k) * sk_stride];
            ss += v * v;
        }
        ss                = block_sum(ss, scratch);
        const float scale = rsqrtf(ss / static_cast<float>(E) + eps);
        for (int e = threadIdx.x; e < E; e += blockDim.x) {
            float v = xg[e];
            for (int k = 1; k < sk; ++k) v += xg[e + static_cast<size_t>(k) * sk_stride];
            v = v * scale * w[e];
            if (dump_post != nullptr) dump_post[base + e] = v;
            rg[e] += v;
        }
    }
}

constexpr int kNormThreads = 512;

__global__ void __launch_bounds__(kNormThreads) post_norm_add_pre_norm_q8_kernel(
    const float* __restrict__ x, int sk, size_t sk_stride, const float* __restrict__ post_w, float* __restrict__ res,
    float* __restrict__ tap_dst, int tap_n_slots, int tap_slot, const float* __restrict__ pre_w,
    float* __restrict__ y_pre, int E, float post_eps, float pre_eps, int8_t* __restrict__ q, float2* __restrict__ ds) {
    extern __shared__ __align__(16) float sm_buf[];
    __shared__ float                      scratch[kNormThreads / 32];
    const size_t                          t    = blockIdx.x;
    const size_t                          base = t * E;
    const float*                          xg   = x + base;
    float*                                rg   = res + base;
    float*                                yg   = (y_pre != nullptr) ? (y_pre + base) : nullptr;
    float*                                tg   = (tap_dst != nullptr && tap_slot >= 0)
                                                     ? (tap_dst + (t * tap_n_slots + static_cast<size_t>(tap_slot)) * E)
                                                     : nullptr;

    if (E <= 8192 && (E & 3) == 0) {
        const int     E4    = E >> 2;
        const size_t  sk4   = sk_stride >> 2;
        const float4* xg4   = reinterpret_cast<const float4*>(xg);
        float4*       rg4   = reinterpret_cast<float4*>(rg);
        const float4* pw4   = reinterpret_cast<const float4*>(post_w);
        float4*       tg4   = reinterpret_cast<float4*>(tg);
        float4*       sb4   = reinterpret_cast<float4*>(sm_buf);

        float ss1 = 0.0f;
        for (int i = threadIdx.x; i < E4; i += kNormThreads) {
            float4 v = xg4[i];
            for (int k = 1; k < sk; ++k) {
                const float4 vk = xg4[i + static_cast<size_t>(k) * sk4];
                v.x += vk.x;
                v.y += vk.y;
                v.z += vk.z;
                v.w += vk.w;
            }
            sb4[i] = v;
            ss1 += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        ss1                = block_sum(ss1, scratch);
        const float scale1 = rsqrtf(ss1 / static_cast<float>(E) + post_eps);

        float ss2 = 0.0f;
        for (int i = threadIdx.x; i < E4; i += kNormThreads) {
            const float4 sv = sb4[i];
            const float4 pw = pw4[i];
            float4       rv = rg4[i];
            rv.x += sv.x * scale1 * pw.x;
            rv.y += sv.y * scale1 * pw.y;
            rv.z += sv.z * scale1 * pw.z;
            rv.w += sv.w * scale1 * pw.w;
            rg4[i] = rv;
            if (tg4 != nullptr) tg4[i] = rv;
            sb4[i] = rv;
            ss2 += rv.x * rv.x + rv.y * rv.y + rv.z * rv.z + rv.w * rv.w;
        }
        ss2                = block_sum(ss2, scratch);
        const float scale2 = rsqrtf(ss2 / static_cast<float>(E) + pre_eps);
        __syncthreads();

        const int warp   = threadIdx.x >> 5;
        const int lane   = threadIdx.x & 31;
        const int nwarps = kNormThreads >> 5;
        int8_t*   qg     = q + base;
        float2*   dsg    = ds + base / 32;
        for (int blk = warp; blk < E / 32; blk += nwarps) {
            const int   e = blk * 32 + lane;
            const float v = sm_buf[e] * scale2 * pre_w[e];
            if (yg != nullptr) yg[e] = v;
            store_q8_block(v, e, qg, dsg);
        }
        return;
    }

    if (E <= 8192) {
        float ss1 = 0.0f;
        for (int e = threadIdx.x; e < E; e += kNormThreads) {
            float v = xg[e];
            for (int k = 1; k < sk; ++k) v += xg[e + static_cast<size_t>(k) * sk_stride];
            sm_buf[e] = v;
            ss1 += v * v;
        }
        ss1                = block_sum(ss1, scratch);
        const float scale1 = rsqrtf(ss1 / static_cast<float>(E) + post_eps);

        float ss2 = 0.0f;
        for (int e = threadIdx.x; e < E; e += kNormThreads) {
            const float r = rg[e] + sm_buf[e] * scale1 * post_w[e];
            rg[e]         = r;
            if (tg != nullptr) tg[e] = r;
            sm_buf[e]     = r;
            ss2 += r * r;
        }
        ss2                = block_sum(ss2, scratch);
        const float scale2 = rsqrtf(ss2 / static_cast<float>(E) + pre_eps);
        __syncthreads();

        const int warp   = threadIdx.x >> 5;
        const int lane   = threadIdx.x & 31;
        const int nwarps = kNormThreads >> 5;
        int8_t*   qg     = q + base;
        float2*   dsg    = ds + base / 32;
        for (int blk = warp; blk < E / 32; blk += nwarps) {
            const int   e = blk * 32 + lane;
            const float v = sm_buf[e] * scale2 * pre_w[e];
            if (yg != nullptr) yg[e] = v;
            store_q8_block(v, e, qg, dsg);
        }
        return;
    }

    float ss1 = 0.0f;
    for (int e = threadIdx.x; e < E; e += kNormThreads) {
        float v = xg[e];
        for (int k = 1; k < sk; ++k) v += xg[e + static_cast<size_t>(k) * sk_stride];
        ss1 += v * v;
    }
    ss1                = block_sum(ss1, scratch);
    const float scale1 = rsqrtf(ss1 / static_cast<float>(E) + post_eps);

    float ss2 = 0.0f;
    for (int e = threadIdx.x; e < E; e += kNormThreads) {
        float v = xg[e];
        for (int k = 1; k < sk; ++k) v += xg[e + static_cast<size_t>(k) * sk_stride];
        const float r = rg[e] + v * scale1 * post_w[e];
        rg[e]         = r;
        if (tg != nullptr) tg[e] = r;
        ss2 += r * r;
    }
    ss2                = block_sum(ss2, scratch);
    const float scale2 = rsqrtf(ss2 / static_cast<float>(E) + pre_eps);

    const int warp   = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int nwarps = kNormThreads >> 5;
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

// Fused single-launch Q RMSNorm/RoPE + K RMSNorm/RoPE + KV Cache Store (grid.x = n_head + n_head_kv, grid.y = T).
template <bool Q8>
__global__ void __launch_bounds__(128) qkv_norm_rope_store_kernel(
    float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v, const float* __restrict__ q_w,
    const float* __restrict__ k_w, KvCache kv, int n_head, int n_head_kv, const int32_t* __restrict__ pos,
    bool use_rope, float theta_scale, float eps) {
    __shared__ float sm[128];
    __shared__ float scratch[4];
    const size_t     t = blockIdx.y;
    const int        d = threadIdx.x;
    if (static_cast<int>(blockIdx.x) < n_head) {
        const int   h     = static_cast<int>(blockIdx.x);
        float*      qh    = q + (t * n_head + h) * 128;
        const float val   = qh[d];
        const float ss    = block_sum(val * val, scratch);
        const float scale = rsqrtf(ss / 128.0f + eps);
        sm[d]             = val * scale * q_w[d];
        __syncthreads();
        if (use_rope) {
            if (d < 64) {
                const float p     = static_cast<float>(*pos + static_cast<int>(t));
                const float angle = p * powf(theta_scale, static_cast<float>(d));
                float       s, c;
                __sincosf(angle, &s, &c);
                const float x0 = sm[2 * d];
                const float x1 = sm[2 * d + 1];
                qh[2 * d]      = x0 * c - x1 * s;
                qh[2 * d + 1]  = x0 * s + x1 * c;
            }
        } else {
            qh[d] = sm[d];
        }
        return;
    }

    const int    kvh    = static_cast<int>(blockIdx.x) - n_head;
    const size_t width  = static_cast<size_t>(n_head_kv) * 128;
    const size_t in_off = t * width + static_cast<size_t>(kvh) * 128 + d;
    const float  kin    = k[in_off];
    const float  ss     = block_sum(kin * kin, scratch);
    const float  scale  = rsqrtf(ss / 128.0f + eps);
    sm[d]               = kin * scale * k_w[d];
    __syncthreads();
    const int p = *pos + static_cast<int>(t);
    if (use_rope) {
        if (d < 64) {
            const float angle = static_cast<float>(p) * powf(theta_scale, static_cast<float>(d));
            float       s, c;
            __sincosf(angle, &s, &c);
            const float x0 = sm[2 * d];
            const float x1 = sm[2 * d + 1];
            sm[2 * d]      = x0 * c - x1 * s;
            sm[2 * d + 1]  = x0 * s + x1 * c;
        }
        __syncthreads();
    }
    const float  kx   = sm[d];
    const float  vx   = v[in_off];
    const size_t cell = kv.ring_cap > 0 ? static_cast<size_t>(p & (kv.ring_cap - 1)) : static_cast<size_t>(p);
    const size_t dst  = cell * width + static_cast<size_t>(kvh) * 128 + d;
    if constexpr (Q8) {
        const float kd                  = warp_max(fabsf(kx)) / 127.0f;
        const float vd                  = warp_max(fabsf(vx)) / 127.0f;
        static_cast<int8_t*>(kv.k)[dst] = static_cast<int8_t>(kd > 0.0f ? __float2int_rn(kx / kd) : 0);
        static_cast<int8_t*>(kv.v)[dst] = static_cast<int8_t>(vd > 0.0f ? __float2int_rn(vx / vd) : 0);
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
// KV Load & Hardware cp.async Helpers + Bank-Conflict-Free 16B XOR Swizzle

__device__ __forceinline__ int swz128(int row, int col) {
    return col ^ ((row & 7) << 3);
}

__device__ __forceinline__ void cp_async16_pred(void* smem_dst, const void* gmem_src, bool valid) {
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    const int      src_bytes = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :
                 : "r"(smem_addr), "l"(gmem_src), "r"(src_bytes));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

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

// Full-rate (2x = 360 TFLOPs on GeForce Ada sm_89!) FP16-accumulate mma.sync.m16n8k16
__device__ __forceinline__ void mma_f16_m16n8k16_f16(uint32_t (&c)[2], uint32_t a0, uint32_t a1, uint32_t a2,
                                                     uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
        : "+r"(c[0]), "+r"(c[1])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& d0, uint32_t& d1, uint32_t& d2, uint32_t& d3,
                                            const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                 : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t& d0, uint32_t& d1, uint32_t& d2, uint32_t& d3,
                                                  const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                 : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4_dep(uint32_t& d0, uint32_t& d1, uint32_t& d2, uint32_t& d3,
                                                const void* smem_ptr, uint32_t dep) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "{ .reg .pred %%p; setp.eq.u32 %%p, %5, 0x7fffffff; @%%p xor.b32 %4, %4, 1; }\n"
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3), "+r"(addr)
        : "r"(dep));
}

__device__ __forceinline__ void ldmatrix_x4_trans_dep(uint32_t& d0, uint32_t& d1, uint32_t& d2, uint32_t& d3,
                                                      const void* smem_ptr, uint32_t dep) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "{ .reg .pred %%p; setp.eq.u32 %%p, %5, 0x7fffffff; @%%p xor.b32 %4, %4, 1; }\n"
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3), "+r"(addr)
        : "r"(dep));
}

__device__ __forceinline__ void ldmatrix_x2_trans(uint32_t& d0, uint32_t& d1, const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(d0), "=r"(d1)
                 : "r"(addr));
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
constexpr int kDecWarps     = 4;   // 4 independent splits per 128-thread block (36 KB smem -> 2 blocks/SM = 8 warps/SM!)
constexpr int kDecBKV       = 16;  // 16 keys per decode KV tile (double-buffered ks + vs in 8 KB/warp)
constexpr int kFaBQ         = 8;   // 8 query tokens/CTA x 2 CTAs/SM = 16 warps/SM (4 warps/sub-partition, exact 256-CTA wave!)
constexpr int kFaM          = 128; // 8 tokens * 16 Q heads = 128 query rows
constexpr int kFaBKV        = 32;  // keys per KV tile
constexpr int kFaThreads    = 256; // 8 warps x 2 CTAs/SM = 512 threads/SM (48 KB/CTA = 96 KB/SM <= 100 KB, STACK:0!)
constexpr size_t kFaSmemBytes = static_cast<size_t>(kFaM + 2 * kFaBKV) * kHeadDim * sizeof(__half); // 49,152 B (48.0 KB)

__device__ __forceinline__ int decode_chunk_size(int n_cells, int max_splits) {
    int cs = (n_cells + max_splits - 1) / max_splits;
    cs     = (cs + 31) & ~31;
    return max(32, cs);
}

template <bool Q8>
__global__ void __launch_bounds__(kDecWarps * 32, 2) attention_decode_chunk_kernel(
    const float* __restrict__ q, KvCache kv, int n_head, int n_head_kv, const int32_t* __restrict__ pos, int n_swa,
    int max_splits, float scale, float* __restrict__ part_acc, float* __restrict__ part_ml) {
    __shared__ __align__(16) __half qs[16][kHeadDim];                  //  4,096 B (XOR-swizzled, 0 bank conflicts!)
    __shared__ __align__(16) __half ks[kDecWarps][kDecBKV][kHeadDim];  // 16,384 B
    __shared__ __align__(16) __half vs[kDecWarps][kDecBKV][kHeadDim];  // 16,384 B (total 36,864 B -> 2 blocks/SM = 8 warps/SM!)

    const int p       = *pos;
    const int j_start = kv.ring_cap > 0 ? max(0, p - n_swa + 1) : 0;
    const int n_cells = p - j_start + 1;
    const int cs      = decode_chunk_size(n_cells, max_splits);
    if (static_cast<int>(blockIdx.x) * kDecWarps * cs >= n_cells) return;

    const int kvh   = blockIdx.y;
    const int hbase = kvh * 16;
    for (int i = threadIdx.x; i < 16 * (kHeadDim / 2); i += kDecWarps * 32) {
        const int    r  = i / (kHeadDim / 2);
        const int    w  = i % (kHeadDim / 2);
        const float2 qf = *reinterpret_cast<const float2*>(q + static_cast<size_t>(hbase + r) * kHeadDim + 2 * w);
        *reinterpret_cast<__half2*>(&qs[r][swz128(r, 2 * w)]) = __float22half2_rn(qf);
    }
    __syncthreads();

    const int warp  = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int split = blockIdx.x * kDecWarps + warp;
    const int c0    = split * cs;
    if (split >= max_splits || c0 >= n_cells) return;
    const int c1 = min(n_cells, c0 + cs);

    const int           g         = lane >> 2; // 0..7
    const int           lt        = lane & 3;  // 0..3
    const int           q_row     = lane & 15;
    const int           q_col_off = (lane >> 4) << 3;
    const int           k_row     = (lane & 7) | ((lane >> 1) & 8);
    const int           k_col_off = lane & 8;
    const int           v_row     = lane & 15;
    const size_t        stride    = static_cast<size_t>(n_head_kv) * kHeadDim;
    const size_t        koff      = static_cast<size_t>(kvh) * kHeadDim;
    const int           rmask     = kv.ring_cap - 1;
    const __half* const k_base    = static_cast<const __half*>(kv.k);
    const __half* const v_base    = static_cast<const __half*>(kv.v);

    auto stage_kv = [&](const __half* gbase, const void* q8_base, const __half* q8_sc, __half (&dst)[kDecBKV][kHeadDim],
                        int j0_tile) {
        const int nj = min(kDecBKV, c1 - j0_tile);
#pragma unroll
        for (int i = lane; i < kDecBKV * (kHeadDim / 8); i += 32) {
            const int j    = i >> 4;
            const int part = i & 15;
            const int scol = swz128(j, part * 8);
            if constexpr (!Q8) {
                const bool    ok   = (j < nj);
                const int     p_k  = j_start + j0_tile + j;
                const size_t  cell = kv.ring_cap > 0 ? static_cast<size_t>(p_k & rmask) : static_cast<size_t>(p_k);
                const __half* src  = ok ? (gbase + cell * stride + koff + part * 8) : gbase;
                cp_async16_pred(&dst[j][scol], src, ok);
            } else {
                uint4 v = make_uint4(0, 0, 0, 0);
                if (j < nj) {
                    const int    p_k  = j_start + j0_tile + j;
                    const size_t cell = kv.ring_cap > 0 ? static_cast<size_t>(p_k & rmask) : static_cast<size_t>(p_k);
                    v                 = kv_load8_h<true>(q8_base, q8_sc, cell * stride + koff + part * 8);
                }
                *reinterpret_cast<uint4*>(&dst[j][scol]) = v;
            }
        }
        if constexpr (!Q8) cp_async_commit();
    };

    float m0_run = -FLT_MAX, l0_run = 0.0f;
    float m1_run = -FLT_MAX, l1_run = 0.0f;
    float o_acc[16][4] = {};

    stage_kv(k_base, kv.k, kv.ks, ks[warp], c0);

    for (int j0 = c0; j0 < c1; j0 += kDecBKV) {
        const int nj = min(kDecBKV, c1 - j0);

        // Prefetch V[j0] concurrently while K[j0] finishes arriving!
        stage_kv(v_base, kv.v, kv.vs, vs[warp], j0);
        if constexpr (!Q8) cp_async_wait<1>();
        __syncwarp();

        float s[2][4] = {};
#pragma unroll
        for (int kk = 0; kk < kHeadDim / 16; ++kk) {
            const int kd = kk * 16;
            uint32_t  a0, a1, a2, a3, b0_0, b1_0, b0_1, b1_1;
            ldmatrix_x4(a0, a1, a2, a3, &qs[q_row][swz128(q_row, kd + q_col_off)]);
            ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &ks[warp][k_row][swz128(k_row, kd + k_col_off)]);
            mma_f16_m16n8k16(s[0], a0, a1, a2, a3, b0_0, b1_0);
            mma_f16_m16n8k16(s[1], a0, a1, a2, a3, b0_1, b1_1);
        }

        // In-register FP32 online softmax across 16 keys (overlapped with V[j0] cp.async DMA!)
        float mx0 = -FLT_MAX, mx1 = -FLT_MAX;
#pragma unroll
        for (int nt_k = 0; nt_k < 2; ++nt_k) {
            const int  k_a = nt_k * 8 + 2 * lt;
            const int  k_b = k_a + 1;
            const bool va  = (k_a < nj);
            const bool vb  = (k_b < nj);
            s[nt_k][0]     = va ? (s[nt_k][0] * scale) : -FLT_MAX;
            s[nt_k][1]     = vb ? (s[nt_k][1] * scale) : -FLT_MAX;
            s[nt_k][2]     = va ? (s[nt_k][2] * scale) : -FLT_MAX;
            s[nt_k][3]     = vb ? (s[nt_k][3] * scale) : -FLT_MAX;
            mx0            = fmaxf(mx0, fmaxf(s[nt_k][0], s[nt_k][1]));
            mx1            = fmaxf(mx1, fmaxf(s[nt_k][2], s[nt_k][3]));
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));

        const float m0_new = fmaxf(m0_run, mx0);
        const float m1_new = fmaxf(m1_run, mx1);
        const float a0_sc  = (m0_run > -FLT_MAX && m0_new > -FLT_MAX) ? expf(m0_run - m0_new) : 0.0f;
        const float a1_sc  = (m1_run > -FLT_MAX && m1_new > -FLT_MAX) ? expf(m1_run - m1_new) : 0.0f;

        float    l0_blk = 0.0f, l1_blk = 0.0f;
        uint32_t pa[2][2];
#pragma unroll
        for (int nt_k = 0; nt_k < 2; ++nt_k) {
            const float p0_a = (s[nt_k][0] > -FLT_MAX && m0_new > -FLT_MAX) ? expf(s[nt_k][0] - m0_new) : 0.0f;
            const float p0_b = (s[nt_k][1] > -FLT_MAX && m0_new > -FLT_MAX) ? expf(s[nt_k][1] - m0_new) : 0.0f;
            const float p1_a = (s[nt_k][2] > -FLT_MAX && m1_new > -FLT_MAX) ? expf(s[nt_k][2] - m1_new) : 0.0f;
            const float p1_b = (s[nt_k][3] > -FLT_MAX && m1_new > -FLT_MAX) ? expf(s[nt_k][3] - m1_new) : 0.0f;
            l0_blk += p0_a + p0_b;
            l1_blk += p1_a + p1_b;
            pa[nt_k][0] = pack_f2_h2(p0_a, p0_b);
            pa[nt_k][1] = pack_f2_h2(p1_a, p1_b);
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

        if constexpr (!Q8) cp_async_wait<0>();
        __syncwarp();

        // Immediately start prefetching K[j0 + 16] while hardware ldmatrix.trans + full-rate PV MMA runs!
        if (j0 + kDecBKV < c1) {
            stage_kv(k_base, kv.k, kv.ks, ks[warp], j0 + kDecBKV);
        }

#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            uint32_t b0, b1;
            ldmatrix_x2_trans(b0, b1, &vs[warp][v_row][swz128(v_row, dt * 8)]);
            uint32_t pv[2] = {0, 0};
            mma_f16_m16n8k16_f16(pv, pa[0][0], pa[0][1], pa[1][0], pa[1][1], b0, b1);
            const float2 v0 = __half22float2(*reinterpret_cast<const __half2*>(&pv[0]));
            const float2 v1 = __half22float2(*reinterpret_cast<const __half2*>(&pv[1]));
            o_acc[dt][0] += v0.x;
            o_acc[dt][1] += v0.y;
            o_acc[dt][2] += v1.x;
            o_acc[dt][3] += v1.y;
        }
        if (j0 + kDecBKV < c1) __syncwarp();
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

constexpr int kDecCombineThreads = 512;

__global__ void __launch_bounds__(kDecCombineThreads) attention_decode_combine_kernel(
    const float* __restrict__ part_acc, const float* __restrict__ part_ml, const float* __restrict__ gate,
    const int32_t* __restrict__ pos, int n_swa, bool is_swa, int max_splits, int n_head, float* __restrict__ out,
    int8_t* __restrict__ out_q, float2* __restrict__ out_ds) {
    __shared__ float sm_w[kMaxAttnSplits];
    __shared__ float sm_red[kDecCombineThreads / 32];
    __shared__ float sm_max;
    __shared__ float sm_acc[4][kHeadDim];

    const int p        = *pos;
    const int n_cells  = is_swa ? min(p + 1, n_swa) : (p + 1);
    const int cs       = decode_chunk_size(n_cells, max_splits);
    const int n_splits = min(max_splits, (n_cells + cs - 1) / cs);
    const int h        = blockIdx.x;
    const int tid      = threadIdx.x;

    float ms = -FLT_MAX, ls = 0.0f;
    if (tid < n_splits) {
        const float2 ml = *reinterpret_cast<const float2*>(part_ml + (static_cast<size_t>(tid) * n_head + h) * 2);
        if (ml.y > 0.0f) {
            ms = ml.x;
            ls = ml.y;
        }
    }

    float m = ms;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((tid & 31) == 0) sm_red[tid >> 5] = m;
    __syncthreads();
    if (tid < 32) {
        m = (tid < (kDecCombineThreads / 32)) ? sm_red[tid] : -FLT_MAX;
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        if (tid == 0) sm_max = m;
    }
    __syncthreads();
    m = sm_max;

    const float w = (ls > 0.0f && m > -FLT_MAX) ? expf(ms - m) : 0.0f;
    if (tid < n_splits) sm_w[tid] = w;
    float l = w * ls;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) l += __shfl_xor_sync(0xffffffffu, l, o);
    if ((tid & 31) == 0) sm_red[tid >> 5] = l;
    __syncthreads();
    if (tid < 32) {
        l = (tid < (kDecCombineThreads / 32)) ? sm_red[tid] : 0.0f;
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) l += __shfl_xor_sync(0xffffffffu, l, o);
        if (tid == 0) sm_red[0] = l;
    }
    __syncthreads();
    l = sm_red[0];

    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int s_grp = warp >> 2;              // 0..3 (4-way split parallelism)
    const int d     = (warp & 3) * 32 + lane; // 0..127
    float     acc   = 0.0f;
#pragma unroll 4
    for (int s = s_grp; s < n_splits; s += 4) {
        const float ws = sm_w[s];
        if (ws > 0.0f) {
            acc += ws * part_acc[(static_cast<size_t>(s) * n_head + h) * kHeadDim + d];
        }
    }
    sm_acc[s_grp][d] = acc;
    __syncthreads();

    if (s_grp == 0) {
        const int idx = h * kHeadDim + d;
        float     val = (l > 0.0f) ? ((acc + sm_acc[1][d] + sm_acc[2][d] + sm_acc[3][d]) / l) : 0.0f;
        if (gate != nullptr) val *= sigmoidf_(gate[idx]);
        out[idx] = val;
        if (out_q != nullptr) store_q8_block(val, idx, out_q, out_ds);
    }
}

// ---------------------------------------------------------------------------------------------
// Prefill Attention (T >= 1): True FlashAttention-2 with In-Register Softmax + Optional Split-KV
//
// Grid: ((T + 7) / 8, n_head_kv, n_splits), Block: 256 threads x 2 CTAs/SM (16 warps/SM, 48 KB/CTA = 96 KB/SM, STACK:0!).
// 2 concurrent 8-warp CTAs per SM overlap CTA-A Softmax/barriers with CTA-B full-rate .f16 Tensor-Core HMMA!

template <bool Q8>
__device__ __forceinline__ void stage_fa_kv(const void* gbase, const __half* q8_sc, __half (*dst)[kHeadDim],
                                            int j0_tile, int s_end, int ring_cap, uint32_t stride, uint32_t koff) {
    const int nj    = min(kFaBKV, s_end - j0_tile);
    const int rmask = ring_cap - 1;
#pragma unroll 1
    for (int pass = 0; pass < 2; ++pass) {
        const int  i      = static_cast<int>(threadIdx.x) + pass * kFaThreads;
        const int  kv_j   = i >> 4;
        const int  kv_col = (i & 15) << 3;
        const int  scol   = swz128(kv_j, kv_col);
        const bool ok     = (kv_j < nj);
        const int  p_k    = j0_tile + kv_j;
        if constexpr (!Q8) {
            const __half* gk   = static_cast<const __half*>(gbase) + koff;
            const size_t  cell = ring_cap > 0 ? static_cast<size_t>(p_k & rmask) : static_cast<size_t>(p_k);
            const __half* src  = ok ? (gk + cell * stride + kv_col) : gk;
            cp_async16_pred(&dst[kv_j][scol], src, ok);
        } else {
            uint4 v = make_uint4(0, 0, 0, 0);
            if (ok) {
                const size_t cell = ring_cap > 0 ? static_cast<size_t>(p_k & rmask) : static_cast<size_t>(p_k);
                v                 = kv_load8_h<true>(gbase, q8_sc, cell * stride + koff + kv_col);
            }
            *reinterpret_cast<uint4*>(&dst[kv_j][scol]) = v;
        }
    }
    if constexpr (!Q8) cp_async_commit();
}

template <bool Q8, bool SPLIT>
__global__ void __launch_bounds__(kFaThreads, 2) attention_prefill_kernel(
    const float* __restrict__ q, KvCache kv, int T, int n_head, int n_head_kv, const int32_t* __restrict__ pos,
    int n_swa, int n_splits, float scale, float* __restrict__ out, float* __restrict__ part_acc,
    float* __restrict__ part_ml) {
    extern __shared__ __align__(16) __half fa_smem[];
    auto* qs = reinterpret_cast<__half (*)[kHeadDim]>(fa_smem);                            // 32,768 B (XOR-swizzled)
    auto* ks = reinterpret_cast<__half (*)[kHeadDim]>(fa_smem + kFaM * kHeadDim);          //  8,192 B
    auto* vs = reinterpret_cast<__half (*)[kHeadDim]>(fa_smem + (kFaM + kFaBKV) * kHeadDim); //  8,192 B (48.0 KB total)

    const int t0    = static_cast<int>(blockIdx.x) * kFaBQ;
    const int nt    = min(kFaBQ, T - t0);
    const int kvh   = static_cast<int>(blockIdx.y);
    const int split = SPLIT ? static_cast<int>(blockIdx.z) : 0;
    const int hbase = kvh * 16;
    const int p_t0  = *pos + t0;

    // Early-exit inactive splits BEFORE staging 32 KB of Q into shared memory!
    const int j_begin = kv.ring_cap > 0 ? max(0, p_t0 - n_swa + 1) : 0;
    const int j_end   = p_t0 + nt;
    int       s_begin = j_begin;
    int       s_end   = j_end;
    if constexpr (SPLIT) {
        const int total_kv = max(0, j_end - j_begin);
        const int cs       = decode_chunk_size(total_kv, n_splits);
        s_begin            = j_begin + split * cs;
        s_end              = min(j_end, s_begin + cs);
        if (s_begin >= s_end) return;
    }

    constexpr float kLog2E = 1.4426950408889634f;
    constexpr float kLn2   = 0.6931471805599453f;
    const float     q_pre  = scale * (8.0f * kLog2E);
    for (int i = threadIdx.x; i < kFaM * (kHeadDim / 2); i += kFaThreads) {
        const int r  = i / (kHeadDim / 2);
        const int w  = i % (kHeadDim / 2);
        const int qt = r >> 4;
        const int qh = r & 15;
        __half2   h2 = __floats2half2_rn(0.0f, 0.0f);
        if (qt < nt) {
            const float2 qf = *reinterpret_cast<const float2*>(
                q + (static_cast<size_t>(t0 + qt) * n_head + hbase + qh) * kHeadDim + 2 * w);
            h2 = __floats2half2_rn(qf.x * q_pre, qf.y * q_pre);
        }
        *reinterpret_cast<__half2*>(&qs[r][swz128(r, 2 * w)]) = h2;
    }
    __syncthreads();

    const uint32_t stride = static_cast<uint32_t>(n_head_kv * kHeadDim);
    const uint32_t koff   = static_cast<uint32_t>(kvh * kHeadDim);

    float m0_run    = -FLT_MAX, l0_run = 0.0f;
    float m1_run    = -FLT_MAX, l1_run = 0.0f;
    float oa[16][4] = {};

    if (s_begin < s_end) {
        stage_fa_kv<Q8>(kv.k, kv.ks, ks, s_begin, s_end, kv.ring_cap, stride, koff);
    }

    for (int j0 = s_begin; j0 < s_end; j0 += kFaBKV) {
        const int nj = min(kFaBKV, s_end - j0);

        stage_fa_kv<Q8>(kv.v, kv.vs, vs, j0, s_end, kv.ring_cap, stride, koff);
        if constexpr (!Q8) cp_async_wait<1>();
        __syncthreads();

        uint32_t pa[4][2] = {};
        if (static_cast<int>(threadIdx.x >> 5) < nt) {
            const int lane      = static_cast<int>(threadIdx.x & 31);
            const int lt        = lane & 3;
            const int q_row     = static_cast<int>((threadIdx.x >> 5) * 16) + (lane & 15);
            const int q_col_off = (lane >> 4) << 3;
            const int k_row0    = (lane & 7) | ((lane >> 1) & 8);
            const int k_col_off = lane & 8;
#pragma unroll
            for (int kk = 0; kk < kHeadDim / 16; ++kk) {
                const int kd = kk * 16;
                uint32_t  a0, a1, a2, a3, b0, b1, b2, b3;
                if (kk == 0) {
                    ldmatrix_x4(a0, a1, a2, a3, &qs[q_row][swz128(q_row, kd + q_col_off)]);
                    ldmatrix_x4(b0, b1, b2, b3, &ks[k_row0][swz128(k_row0, kd + k_col_off)]);
                } else {
                    ldmatrix_x4_dep(a0, a1, a2, a3, &qs[q_row][swz128(q_row, kd + q_col_off)], pa[3][1]);
                    ldmatrix_x4_dep(b0, b1, b2, b3, &ks[k_row0][swz128(k_row0, kd + k_col_off)], pa[3][1]);
                }
                mma_f16_m16n8k16_f16(pa[0], a0, a1, a2, a3, b0, b1);
                mma_f16_m16n8k16_f16(pa[1], a0, a1, a2, a3, b2, b3);
                ldmatrix_x4_dep(b0, b1, b2, b3, &ks[k_row0 + 16][swz128(k_row0 + 16, kd + k_col_off)], pa[1][1]);
                mma_f16_m16n8k16_f16(pa[2], a0, a1, a2, a3, b0, b1);
                mma_f16_m16n8k16_f16(pa[3], a0, a1, a2, a3, b2, b3);
            }

            const bool full_valid = (kv.ring_cap == 0) && (j0 + kFaBKV <= s_end) && (j0 + kFaBKV - 1 <= p_t0);
            const int  p_q        = p_t0 + static_cast<int>(threadIdx.x >> 5);
            float      mx0        = -FLT_MAX, mx1 = -FLT_MAX;
            if (full_valid) {
                const __half2 h0 = __hmax2(__hmax2(*reinterpret_cast<const __half2*>(&pa[0][0]),
                                                   *reinterpret_cast<const __half2*>(&pa[1][0])),
                                           __hmax2(*reinterpret_cast<const __half2*>(&pa[2][0]),
                                                   *reinterpret_cast<const __half2*>(&pa[3][0])));
                const __half2 h1 = __hmax2(__hmax2(*reinterpret_cast<const __half2*>(&pa[0][1]),
                                                   *reinterpret_cast<const __half2*>(&pa[1][1])),
                                           __hmax2(*reinterpret_cast<const __half2*>(&pa[2][1]),
                                                   *reinterpret_cast<const __half2*>(&pa[3][1])));
                const float2  f0 = __half22float2(h0);
                const float2  f1 = __half22float2(h1);
                mx0              = fmaxf(f0.x, f0.y) * 0.125f;
                mx1              = fmaxf(f1.x, f1.y) * 0.125f;
            } else {
#pragma unroll
                for (int nt_k = 0; nt_k < 4; ++nt_k) {
                    const float2 s01  = __half22float2(*reinterpret_cast<const __half2*>(&pa[nt_k][0]));
                    const float2 s23  = __half22float2(*reinterpret_cast<const __half2*>(&pa[nt_k][1]));
                    const int    k_a  = nt_k * 8 + 2 * lt;
                    const int    k_b  = k_a + 1;
                    const int    pk_a = j0 + k_a;
                    const int    pk_b = j0 + k_b;
                    const bool   va   = (k_a < nj) && (pk_a <= p_q) && (kv.ring_cap == 0 || (p_q - pk_a < n_swa));
                    const bool   vb   = (k_b < nj) && (pk_b <= p_q) && (kv.ring_cap == 0 || (p_q - pk_b < n_swa));
                    if (va) {
                        mx0 = fmaxf(mx0, s01.x * 0.125f);
                        mx1 = fmaxf(mx1, s23.x * 0.125f);
                    }
                    if (vb) {
                        mx0 = fmaxf(mx0, s01.y * 0.125f);
                        mx1 = fmaxf(mx1, s23.y * 0.125f);
                    }
                }
            }
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));

            const float m0_new = fmaxf(m0_run, mx0);
            const float m1_new = fmaxf(m1_run, mx1);
            const bool  do_r0  = (m0_run > -FLT_MAX && mx0 > m0_run);
            const bool  do_r1  = (m1_run > -FLT_MAX && mx1 > m1_run);
            if (do_r0 || do_r1) {
                const float a0_sc = do_r0 ? exp2f(m0_run - m0_new) : 1.0f;
                const float a1_sc = do_r1 ? exp2f(m1_run - m1_new) : 1.0f;
                l0_run *= a0_sc;
                l1_run *= a1_sc;
#pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    if (do_r0) {
                        oa[dt][0] *= a0_sc;
                        oa[dt][1] *= a0_sc;
                    }
                    if (do_r1) {
                        oa[dt][2] *= a1_sc;
                        oa[dt][3] *= a1_sc;
                    }
                }
            }
            m0_run = m0_new;
            m1_run = m1_new;

            float l0_blk = 0.0f, l1_blk = 0.0f;
            if (full_valid) {
#pragma unroll
                for (int nt_k = 0; nt_k < 4; ++nt_k) {
                    const float2 s01  = __half22float2(*reinterpret_cast<const __half2*>(&pa[nt_k][0]));
                    const float2 s23  = __half22float2(*reinterpret_cast<const __half2*>(&pa[nt_k][1]));
                    const float  p0_a = exp2f(fmaf(s01.x, 0.125f, -m0_new));
                    const float  p0_b = exp2f(fmaf(s01.y, 0.125f, -m0_new));
                    const float  p1_a = exp2f(fmaf(s23.x, 0.125f, -m1_new));
                    const float  p1_b = exp2f(fmaf(s23.y, 0.125f, -m1_new));
                    l0_blk += p0_a + p0_b;
                    l1_blk += p1_a + p1_b;
                    pa[nt_k][0] = pack_f2_h2(p0_a, p0_b);
                    pa[nt_k][1] = pack_f2_h2(p1_a, p1_b);
                    __syncwarp();
                }
            } else {
#pragma unroll
                for (int nt_k = 0; nt_k < 4; ++nt_k) {
                    const float2 s01  = __half22float2(*reinterpret_cast<const __half2*>(&pa[nt_k][0]));
                    const float2 s23  = __half22float2(*reinterpret_cast<const __half2*>(&pa[nt_k][1]));
                    const int    k_a  = nt_k * 8 + 2 * lt;
                    const int    k_b  = k_a + 1;
                    const int    pk_a = j0 + k_a;
                    const int    pk_b = j0 + k_b;
                    const bool   va   = (k_a < nj) && (pk_a <= p_q) && (kv.ring_cap == 0 || (p_q - pk_a < n_swa));
                    const bool   vb   = (k_b < nj) && (pk_b <= p_q) && (kv.ring_cap == 0 || (p_q - pk_b < n_swa));
                    const float  p0_a = (va && m0_new > -FLT_MAX) ? exp2f(s01.x * 0.125f - m0_new) : 0.0f;
                    const float  p0_b = (vb && m0_new > -FLT_MAX) ? exp2f(s01.y * 0.125f - m0_new) : 0.0f;
                    const float  p1_a = (va && m1_new > -FLT_MAX) ? exp2f(s23.x * 0.125f - m1_new) : 0.0f;
                    const float  p1_b = (vb && m1_new > -FLT_MAX) ? exp2f(s23.y * 0.125f - m1_new) : 0.0f;
                    l0_blk += p0_a + p0_b;
                    l1_blk += p1_a + p1_b;
                    pa[nt_k][0] = pack_f2_h2(p0_a, p0_b);
                    pa[nt_k][1] = pack_f2_h2(p1_a, p1_b);
                    __syncwarp();
                }
            }
            l0_blk += __shfl_xor_sync(0xffffffffu, l0_blk, 1);
            l0_blk += __shfl_xor_sync(0xffffffffu, l0_blk, 2);
            l1_blk += __shfl_xor_sync(0xffffffffu, l1_blk, 1);
            l1_blk += __shfl_xor_sync(0xffffffffu, l1_blk, 2);
            l0_run += l0_blk;
            l1_run += l1_blk;
        }

        if constexpr (!Q8) cp_async_wait<0>();
        __syncthreads();

        if constexpr (!Q8) {
            if (j0 + kFaBKV < s_end) {
                stage_fa_kv<Q8>(kv.k, kv.ks, ks, j0 + kFaBKV, s_end, kv.ring_cap, stride, koff);
            }
        }

        if (static_cast<int>(threadIdx.x >> 5) < nt) {
            const int     lane  = static_cast<int>(threadIdx.x & 31);
            constexpr int kPipe = Q8 ? 1 : 2;
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                uint32_t b0_0, b1_0, b0_1, b1_1;
                if (dt < kPipe) {
                    ldmatrix_x4_trans(b0_0, b1_0, b0_1, b1_1, &vs[lane][swz128(lane, dt * 8)]);
                } else {
                    ldmatrix_x4_trans_dep(b0_0, b1_0, b0_1, b1_1, &vs[lane][swz128(lane, dt * 8)],
                                          __float_as_uint(oa[dt - kPipe][0]));
                }
                mma_f16_m16n8k16(oa[dt], pa[0][0], pa[0][1], pa[1][0], pa[1][1], b0_0, b1_0);
                mma_f16_m16n8k16(oa[dt], pa[2][0], pa[2][1], pa[3][0], pa[3][1], b0_1, b1_1);
            }
        }
        if constexpr (Q8) {
            if (j0 + kFaBKV < s_end) {
                stage_fa_kv<Q8>(kv.k, kv.ks, ks, j0 + kFaBKV, s_end, kv.ring_cap, stride, koff);
            }
        }
        if (j0 + kFaBKV < s_end) __syncthreads();
    }

    if (static_cast<int>(threadIdx.x >> 5) < nt) {
        const int warp      = static_cast<int>(threadIdx.x >> 5);
        const int lane      = static_cast<int>(threadIdx.x & 31);
        const int g         = lane >> 2;
        const int lt        = lane & 3;
        const int out_hbase = static_cast<int>(blockIdx.y) * 16;
        const int out_t     = static_cast<int>(blockIdx.x) * kFaBQ + warp;
        if constexpr (!SPLIT) {
            const float inv0 = l0_run > 0.0f ? (1.0f / l0_run) : 0.0f;
            const float inv1 = l1_run > 0.0f ? (1.0f / l1_run) : 0.0f;
            float*      dst0 = out + (static_cast<size_t>(out_t) * n_head + out_hbase + g) * kHeadDim;
            float*      dst1 = out + (static_cast<size_t>(out_t) * n_head + out_hbase + g + 8) * kHeadDim;
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                dst0[dt * 8 + 2 * lt]     = oa[dt][0] * inv0;
                dst0[dt * 8 + 2 * lt + 1] = oa[dt][1] * inv0;
                dst1[dt * 8 + 2 * lt]     = oa[dt][2] * inv1;
                dst1[dt * 8 + 2 * lt + 1] = oa[dt][3] * inv1;
            }
        } else {
            const size_t slot0 = (static_cast<size_t>(blockIdx.z) * T + out_t) * n_head + (out_hbase + g);
            const size_t slot1 = (static_cast<size_t>(blockIdx.z) * T + out_t) * n_head + (out_hbase + g + 8);
            float*       dst0  = part_acc + slot0 * kHeadDim;
            float*       dst1  = part_acc + slot1 * kHeadDim;
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                dst0[dt * 8 + 2 * lt]     = oa[dt][0];
                dst0[dt * 8 + 2 * lt + 1] = oa[dt][1];
                dst1[dt * 8 + 2 * lt]     = oa[dt][2];
                dst1[dt * 8 + 2 * lt + 1] = oa[dt][3];
            }
            if (lt == 0) {
                part_ml[slot0 * 2]     = (m0_run > -FLT_MAX) ? (m0_run * kLn2) : -FLT_MAX;
                part_ml[slot0 * 2 + 1] = l0_run;
                part_ml[slot1 * 2]     = (m1_run > -FLT_MAX) ? (m1_run * kLn2) : -FLT_MAX;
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
              float2* ds, uint16_t* y_bf16) {
    rms_norm_kernel<<<groups, kBlock, 0, stream>>>(x, w, y, E, eps, q, ds, reinterpret_cast<__nv_bfloat16*>(y_bf16));
    LAUNCH_CHECK();
}

void post_norm_add(const float* x, const float* post_w, float* res, int T, int E, float post_eps, cudaStream_t stream,
                   float* dump_post, int sk, size_t sk_stride) {
    const size_t smem = (E <= 8192) ? static_cast<size_t>(E) * sizeof(float) : 0;
    post_norm_add_kernel<<<T, kBlock, smem, stream>>>(x, sk, sk_stride, post_w, res, E, post_eps, dump_post);
    LAUNCH_CHECK();
}

void post_norm_add_pre_norm_q8(const float* x, const float* post_w, float* res, const float* pre_w, float* y_pre,
                               int T, int E, float post_eps, float pre_eps, int8_t* q, float2* ds,
                               cudaStream_t stream, int sk, size_t sk_stride, float* tap_dst, int tap_n_slots,
                               int tap_slot) {
    const size_t smem = (E <= 8192) ? static_cast<size_t>(E) * sizeof(float) : 0;
    post_norm_add_pre_norm_q8_kernel<<<T, kNormThreads, smem, stream>>>(
        x, sk, sk_stride, post_w, res, tap_dst, tap_n_slots, tap_slot, pre_w, y_pre, E, post_eps, pre_eps, q, ds);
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

void qkv_norm_rope_store(float* q, const float* k, const float* v, const float* q_norm_w, const float* k_norm_w,
                         KvCache kv, int T, int n_head, int n_head_kv, int head_dim, const int32_t* pos, bool use_rope,
                         float rope_theta, float eps, cudaStream_t stream) {
    if (head_dim != kHeadDim) throw std::runtime_error("qkv_norm_rope_store: head_dim must be 128");
    const float theta_scale = std::pow(rope_theta, -2.0f / static_cast<float>(head_dim));
    const dim3  grid(static_cast<unsigned>(n_head + n_head_kv), static_cast<unsigned>(T));
    if (kv.q8) {
        qkv_norm_rope_store_kernel<true><<<grid, kHeadDim, 0, stream>>>(q, k, v, q_norm_w, k_norm_w, kv, n_head,
                                                                        n_head_kv, pos, use_rope, theta_scale, eps);
    } else {
        qkv_norm_rope_store_kernel<false><<<grid, kHeadDim, 0, stream>>>(q, k, v, q_norm_w, k_norm_w, kv, n_head,
                                                                         n_head_kv, pos, use_rope, theta_scale, eps);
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
    attention_decode_combine_kernel<<<n_head, kDecCombineThreads, 0, stream>>>(
        part_acc, part_ml, gate, pos, n_swa, is_swa, max_splits, n_head, out, out_q, out_ds);
    LAUNCH_CHECK();
}

template <bool Q8, bool SPLIT>
void ensure_prefill_smem(cudaStream_t stream) {
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &st) == cudaSuccess && st == cudaStreamCaptureStatusNone) {
        CUDA_CHECK(cudaFuncSetAttribute(attention_prefill_kernel<Q8, SPLIT>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        static_cast<int>(kFaSmemBytes)));
    }
}

void attention_prefill(const float* q, KvCache kv, int T, int n_head, int n_head_kv, int head_dim, const int32_t* pos,
                       int n_swa, float scale, float* out, cudaStream_t stream, int host_pos, float* scratch) {
    if (head_dim != kHeadDim || n_head != n_head_kv * 16) {
        throw std::runtime_error("attention_prefill: expects head_dim=128 and 16:1 GQA");
    }
    const int q_blocks = (T + kFaBQ - 1) / kFaBQ;
    int       n_splits = 1;
    if (kv.ring_cap == 0 && scratch != nullptr && host_pos >= 2048) {
        const int wave_ctas = 2 * dev_sm_count(); // 2 CTAs/SM (48 KB/CTA = 96 KB/SM) -> 1 exact co-resident 256-CTA lockstep wave!
        const int cta_split = q_blocks * n_head_kv;
        const int max_scr   = kMaxPrefillSplitTokens / std::max(T, 1);
        const int max_kv    = std::max(1, (host_pos + T) / 1024);
        int       raw       = (wave_ctas + cta_split - 1) / cta_split;
        if (cta_split < wave_ctas && (wave_ctas % cta_split) == 0) {
            raw = wave_ctas / cta_split;
        }
        n_splits = std::max(1, std::min({raw, max_scr, max_kv}));
    }
    if (n_splits <= 1) {
        const dim3 grid(q_blocks, n_head_kv);
        if (kv.q8) {
            ensure_prefill_smem<true, false>(stream);
            attention_prefill_kernel<true, false><<<grid, kFaThreads, kFaSmemBytes, stream>>>(
                q, kv, T, n_head, n_head_kv, pos, n_swa, 1, scale, out, nullptr, nullptr);
        } else {
            ensure_prefill_smem<false, false>(stream);
            attention_prefill_kernel<false, false><<<grid, kFaThreads, kFaSmemBytes, stream>>>(
                q, kv, T, n_head, n_head_kv, pos, n_swa, 1, scale, out, nullptr, nullptr);
        }
        LAUNCH_CHECK();
    } else {
        float* const part_acc = scratch;
        float* const part_ml  = scratch + static_cast<size_t>(n_splits) * T * n_head * kHeadDim;
        const dim3   grid(q_blocks, n_head_kv, n_splits);
        if (kv.q8) {
            ensure_prefill_smem<true, true>(stream);
            attention_prefill_kernel<true, true><<<grid, kFaThreads, kFaSmemBytes, stream>>>(
                q, kv, T, n_head, n_head_kv, pos, n_swa, n_splits, scale, out, part_acc, part_ml);
        } else {
            ensure_prefill_smem<false, true>(stream);
            attention_prefill_kernel<false, true><<<grid, kFaThreads, kFaSmemBytes, stream>>>(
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
    const int    q_blocks = (T + kFaBQ - 1) / kFaBQ;
    const bool   is_swa   = kv.ring_cap > 0;
    const int    max_scr  = std::max(1, kMaxPrefillSplitTokens / std::max(T, 1));
    const int    n_splits = std::min(is_swa ? 8 : 64, max_scr);
    float* const part_acc = scratch;
    float* const part_ml  = scratch + static_cast<size_t>(n_splits) * T * n_head * kHeadDim;
    const dim3   grid(q_blocks, n_head_kv, n_splits);
    if (kv.q8) {
        ensure_prefill_smem<true, true>(stream);
        attention_prefill_kernel<true, true><<<grid, kFaThreads, kFaSmemBytes, stream>>>(
            q, kv, T, n_head, n_head_kv, pos, n_swa, n_splits, scale, out, part_acc, part_ml);
    } else {
        ensure_prefill_smem<false, true>(stream);
        attention_prefill_kernel<false, true><<<grid, kFaThreads, kFaSmemBytes, stream>>>(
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
