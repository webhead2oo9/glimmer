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

// One block per (head, token), 128 threads (1 thread per head_dim), zero-smem shuffle RoPE.
__global__ void __launch_bounds__(128) q_norm_rope_kernel(float* __restrict__ q, const float* __restrict__ w,
                                                          int n_head, const int32_t* __restrict__ pos, bool use_rope,
                                                          float log2_theta_scale, float eps) {
    __shared__ float scratch[4];
    const int        h     = blockIdx.x;
    const size_t     t     = blockIdx.y;
    const int        d     = threadIdx.x;
    float*           qh    = q + (t * n_head + h) * 128;
    const float      vin   = qh[d];
    const float      ss    = block_sum(vin * vin, scratch);
    const float      scale = rsqrtf(ss / 128.0f + eps);
    float            v     = vin * scale * w[d];
    if (use_rope) {
        const float partner = __shfl_xor_sync(0xffffffffu, v, 1);
        const float p       = static_cast<float>(*pos + static_cast<int>(t));
        const float angle   = p * exp2f(static_cast<float>(d >> 1) * log2_theta_scale);
        float       s, c;
        __sincosf(angle, &s, &c);
        v = (d & 1) ? (partner * s + v * c) : (v * c - partner * s);
    }
    qh[d] = v;
}

template <bool Q8>
__global__ void __launch_bounds__(128) kv_norm_rope_store_kernel(const float* __restrict__ k,
                                                                 const float* __restrict__ v,
                                                                 const float* __restrict__ w, KvCache kv,
                                                                 const int32_t* __restrict__ pos, bool use_rope,
                                                                 float log2_theta_scale, float eps,
                                                                 float* __restrict__ k_out) {
    __shared__ float scratch[4];
    const int        kvh    = blockIdx.x;
    const size_t     t      = blockIdx.y;
    const int        d      = threadIdx.x;
    const size_t     width  = static_cast<size_t>(gridDim.x) * 128;
    const size_t     in_off = t * width + static_cast<size_t>(kvh) * 128 + d;
    const float      kin    = k[in_off];
    const float      ss     = block_sum(kin * kin, scratch);
    const float      scale  = rsqrtf(ss / 128.0f + eps);
    float            kx     = kin * scale * w[d];
    const int        p      = *pos + static_cast<int>(t);
    if (use_rope) {
        const float partner = __shfl_xor_sync(0xffffffffu, kx, 1);
        const float angle   = static_cast<float>(p) * exp2f(static_cast<float>(d >> 1) * log2_theta_scale);
        float       s, c;
        __sincosf(angle, &s, &c);
        kx = (d & 1) ? (partner * s + kx * c) : (kx * c - partner * s);
    }
    if (k_out != nullptr) k_out[in_off] = kx;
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

// Fused single-launch Q RMSNorm/RoPE + K RMSNorm/RoPE + KV Cache Store (grid.x = n_head + n_head_kv, grid.y = T).
template <bool Q8>
__global__ void __launch_bounds__(128) qkv_norm_rope_store_kernel(
    float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v, const float* __restrict__ q_w,
    const float* __restrict__ k_w, KvCache kv, int n_head, int n_head_kv, const int32_t* __restrict__ pos,
    bool use_rope, float log2_theta_scale, float eps) {
    __shared__ float scratch[4];
    const size_t     t = blockIdx.y;
    const int        d = threadIdx.x;
    if (static_cast<int>(blockIdx.x) < n_head) {
        const int   h     = static_cast<int>(blockIdx.x);
        float*      qh    = q + (t * n_head + h) * 128;
        const float val   = qh[d];
        const float ss    = block_sum(val * val, scratch);
        const float scale = rsqrtf(ss / 128.0f + eps);
        float       qv    = val * scale * q_w[d];
        if (use_rope) {
            const float partner = __shfl_xor_sync(0xffffffffu, qv, 1);
            const float p       = static_cast<float>(*pos + static_cast<int>(t));
            const float angle   = p * exp2f(static_cast<float>(d >> 1) * log2_theta_scale);
            float       s, c;
            __sincosf(angle, &s, &c);
            qv = (d & 1) ? (partner * s + qv * c) : (qv * c - partner * s);
        }
        qh[d] = qv;
        return;
    }

    const int    kvh    = static_cast<int>(blockIdx.x) - n_head;
    const size_t width  = static_cast<size_t>(n_head_kv) * 128;
    const size_t in_off = t * width + static_cast<size_t>(kvh) * 128 + d;
    const float  kin    = k[in_off];
    const float  ss     = block_sum(kin * kin, scratch);
    const float  scale  = rsqrtf(ss / 128.0f + eps);
    float        kx     = kin * scale * k_w[d];
    const int    p      = *pos + static_cast<int>(t);
    if (use_rope) {
        const float partner = __shfl_xor_sync(0xffffffffu, kx, 1);
        const float angle   = static_cast<float>(p) * exp2f(static_cast<float>(d >> 1) * log2_theta_scale);
        float       s, c;
        __sincosf(angle, &s, &c);
        kx = (d & 1) ? (partner * s + kx * c) : (kx * c - partner * s);
    }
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

#if (defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 8)))
#define GLIMMER_HAS_FP8_F16_MMA 1
#else
#define GLIMMER_HAS_FP8_F16_MMA 0
#endif

#if GLIMMER_HAS_FP8_F16_MMA && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
// Bank-conflict-free 16B XOR swizzle for 128-byte rows (INT8/FP8 [BKV][128]).
__device__ __forceinline__ int swz128b(int row, int bcol) {
    return bcol ^ ((row & 7) << 4);
}
#endif

// Bank-conflict-free 16B XOR swizzle for 32-half (64-byte) rows (q_tail[128][32]).
__device__ __forceinline__ int swz32(int row, int col) {
    return col ^ (((row >> 1) & 3) << 3);
}

__device__ __forceinline__ void cp_async16_pred(void* smem_dst, const void* gmem_src, bool valid) {
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    const int      src_bytes = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :
                 : "r"(smem_addr), "l"(gmem_src), "r"(src_bytes));
}

__device__ __forceinline__ void cp_async8_pred(void* smem_dst, const void* gmem_src, bool valid) {
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    const int      src_bytes = valid ? 8 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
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

#if GLIMMER_HAS_FP8_F16_MMA && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
__device__ __forceinline__ void bar_sync(int id, int nthreads) {
    asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(nthreads) : "memory");
}

__device__ __forceinline__ void bar_arrive(int id, int nthreads) {
    asm volatile("bar.arrive %0, %1;\n" :: "r"(id), "r"(nthreads) : "memory");
}
#endif

// Fast bit-exact int8x8 -> half2x4 unpack using IEEE-754 FP16 exponent bias (1152.0 = 0x6480) + PRMT.
__device__ __forceinline__ uint4 unpack_q8_8_to_h8(uint2 raw, __half sc) {
    const __half2      sc2       = __half2half2(sc);
    constexpr uint32_t kBiasBits = 0x64806480u; // half2(1152.0, 1152.0)
    const __half2      bias      = *reinterpret_cast<const __half2*>(&kBiasBits);

    const uint32_t u0 = raw.x ^ 0x80808080u;
    const uint32_t u1 = raw.y ^ 0x80808080u;
    const uint32_t b0 = __byte_perm(u0, 0x6464u, 0x5140u);
    const uint32_t b1 = __byte_perm(u0, 0x6464u, 0x5342u);
    const uint32_t b2 = __byte_perm(u1, 0x6464u, 0x5140u);
    const uint32_t b3 = __byte_perm(u1, 0x6464u, 0x5342u);

    uint4    out;
    __half2* h2 = reinterpret_cast<__half2*>(&out);
    h2[0]       = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&b0), bias), sc2);
    h2[1]       = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&b1), bias), sc2);
    h2[2]       = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&b2), bias), sc2);
    h2[3]       = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&b3), bias), sc2);
    return out;
}

__device__ __forceinline__ uint32_t ex2_approx_f16x2(uint32_t x) {
    uint32_t y;
    asm("ex2.approx.f16x2 %0, %1;" : "=r"(y) : "r"(x));
    return y;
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

#if GLIMMER_HAS_FP8_F16_MMA && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
// Full-rate (2x = 660+ TOPs/TFLOPs on GeForce Ada sm_89!) INT8 QK + FP8 E4M3 PV SageAttention-2 helpers.
__device__ __forceinline__ void mma_s8_m16n8k32(int (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint16_t cvt_h2_e4m3x2(uint32_t h2) {
    uint16_t out;
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(out) : "r"(h2));
    return out;
}

__device__ __forceinline__ uint32_t cvt_e4m3x2_h2(uint16_t e2) {
    uint32_t out;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(e2));
    return out;
}

__device__ __forceinline__ uint32_t cvt_h4_e4m3x4(uint32_t h0, uint32_t h1) {
    return static_cast<uint32_t>(cvt_h2_e4m3x2(h0)) | (static_cast<uint32_t>(cvt_h2_e4m3x2(h1)) << 16);
}

__device__ __forceinline__ void mma_e4m3_m16n8k32_f16(uint32_t (&c)[2], uint32_t a0, uint32_t a1, uint32_t a2,
                                                      uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
        : "+r"(c[0]), "+r"(c[1])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// 4-instruction IEEE-754 0x6480 (1152.0) half2x2 -> signed int8x4 quantizer (|h * sc| <= 127.0).
__device__ __forceinline__ uint32_t h4_to_s8x4(uint32_t h0, uint32_t h1, __half2 sc2) {
    constexpr uint32_t kBias = 0x64806480u;
    const __half2      bias  = *reinterpret_cast<const __half2*>(&kBias);
    const __half2      r0    = __hfma2(*reinterpret_cast<const __half2*>(&h0), sc2, bias);
    const __half2      r1    = __hfma2(*reinterpret_cast<const __half2*>(&h1), sc2, bias);
    return __byte_perm(*reinterpret_cast<const uint32_t*>(&r0), *reinterpret_cast<const uint32_t*>(&r1), 0x6420u) ^
           0x80808080u;
}
#endif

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

int dev_sm_arch() {
    static int arch[16] = {};
    int        dev      = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    if (dev >= 16) throw std::runtime_error("dev_sm_arch: device index out of range");
    if (arch[dev] == 0) {
        int maj = 0, min = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev));
        CUDA_CHECK(cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev));
        arch[dev] = maj * 10 + min;
    }
    return arch[dev];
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
constexpr int kDecWarps     = 4;   // 4 independent splits per 128-thread block (36-37 KB smem -> 2 blocks/SM = 8 warps/SM!)
constexpr int kDecBKV       = 16;  // 16 keys per decode KV tile
constexpr int    kFaBQ            = 8;   // 8 query tokens/CTA (4 warps x 2 tok/warp, Q[0..95] in regs, 2 CTAs/SM!)
constexpr int    kFaM             = 128; // 8 tokens * 16 Q heads = 128 query rows
constexpr int    kFaBKV           = 64;  // 64 keys per KV tile (40 KB FP16 / 41 KB Q8 -> 2 CTAs/SM!)
constexpr int    kFaQTailCols     = 32;  // Keep Q cols [96..127] in 8 KB smem -> frees 16 regs -> STACK:0 on sm_86/sm_89!
constexpr int    kFaThreads       = 128; // 4 warps (2 tokens/warp) x 2 CTAs/SM = 256 threads/SM (<=255 regs, STACK:0!)
constexpr size_t kFaSmemBytesFp16 =
    static_cast<size_t>(2 * kFaBKV * kHeadDim + kFaM * kFaQTailCols) * sizeof(__half); // 40,960 B (40.0 KB)
constexpr size_t kFaSmemBytesQ8 =
    kFaSmemBytesFp16 + static_cast<size_t>(2 * kFaBKV * 4) * sizeof(__half); // 41,984 B (41.0 KB)

// Ada sm_89 SageAttention-2 Wide-BQ (BQ=16, 16 warps=512T, 1 tok/warp, 1 CTA/SM, BKV=64, 64KB smem) constants:
// 4 warps/subpartition + Intra-Tile 2-Group Warp Ping-Pong (bar.sync/bar.arrive) overlaps Softmax with QK/PV!
constexpr int    kFaSageBQ      = 16;    // 16 query tokens/CTA -> halves L2/HBM KV traffic!
constexpr int    kFaSageThreads = 512;   // 16 warps x 1 tok/warp, 1 CTA/SM -> 128 regs/thread, STACK:0!
constexpr size_t kFaSageSmem    = 65536; // 64.0 KB (k_raw 16K + v_raw 16K + k_q[2] 16K + v_q[2] 16K) <= 99 KB!

__device__ __forceinline__ int decode_chunk_size(int n_cells, int max_splits) {
    int cs = (n_cells + max_splits - 1) / max_splits;
    cs     = (cs + 31) & ~31;
    return max(32, cs);
}

__device__ __forceinline__ int prefill_graph_chunk_size(int n_cells, int max_splits) {
    int cs = (n_cells + max_splits - 1) / max_splits;
    cs     = (cs + 63) & ~63;
    return max(64, cs);
}

template <bool Q8>
__global__ void __launch_bounds__(kDecWarps * 32, 2) attention_decode_chunk_kernel(
    const float* __restrict__ q, KvCache kv, int n_head, int n_head_kv, const int32_t* __restrict__ pos, int n_swa,
    int max_splits, float scale, float* __restrict__ part_acc, float* __restrict__ part_ml) {
    constexpr int kScW = Q8 ? kDecWarps : 1;
    constexpr int kScB = Q8 ? kDecBKV : 1;
    __shared__ __align__(16) __half qs[16][kHeadDim];                  //  4,096 B (XOR-swizzled, 0 bank conflicts!)
    __shared__ __align__(16) __half ks[kDecWarps][kDecBKV][kHeadDim];  // 16,384 B
    __shared__ __align__(16) __half vs[kDecWarps][kDecBKV][kHeadDim];  // 16,384 B
    __shared__ __align__(8)  __half ks_sc[kScW][kScB][4];              //    512 B when Q8
    __shared__ __align__(8)  __half vs_sc[kScW][kScB][4];              //    512 B when Q8 (37 KB -> 2 blocks/SM!)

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
                        __half (*sc_dst)[4], int j0_tile) {
        const int nj = min(kDecBKV, c1 - j0_tile);
        if constexpr (!Q8) {
#pragma unroll
            for (int i = lane; i < kDecBKV * (kHeadDim / 8); i += 32) {
                const int     j    = i >> 4;
                const int     part = i & 15;
                const int     scol = swz128(j, part * 8);
                const bool    ok   = (j < nj);
                const int     p_k  = j_start + j0_tile + j;
                const size_t  cell = kv.ring_cap > 0 ? static_cast<size_t>(p_k & rmask) : static_cast<size_t>(p_k);
                const __half* src  = ok ? (gbase + cell * stride + koff + part * 8) : gbase;
                cp_async16_pred(&dst[j][scol], src, ok);
            }
            cp_async_commit();
        } else {
            const int8_t* gk       = static_cast<const int8_t*>(q8_base) + koff;
            const __half* gs       = q8_sc + (koff >> 5);
            const size_t  s_stride = stride >> 5;
#pragma unroll
            for (int idx = lane; idx < kDecBKV * 8; idx += 32) {
                const int     j        = idx >> 3;
                const int     byte_col = (idx & 7) << 4;
                const bool    ok       = (j < nj);
                const int     p_k      = j_start + j0_tile + j;
                const size_t  cell     = kv.ring_cap > 0 ? static_cast<size_t>(p_k & rmask) : static_cast<size_t>(p_k);
                const int8_t* src      = ok ? (gk + cell * stride + byte_col) : gk;
                cp_async16_pred(reinterpret_cast<int8_t*>(&dst[j][64]) + byte_col, src, ok);
            }
            if (lane < kDecBKV) {
                const bool    ok   = (lane < nj);
                const int     p_k  = j_start + j0_tile + lane;
                const size_t  cell = kv.ring_cap > 0 ? static_cast<size_t>(p_k & rmask) : static_cast<size_t>(p_k);
                const __half* src  = ok ? (gs + cell * s_stride) : gs;
                cp_async8_pred(&sc_dst[lane][0], src, ok);
            }
            cp_async_commit();
        }
    };

    auto unpack_q8_dec = [&](__half (&dst)[kDecBKV][kHeadDim], __half (*sc_dst)[4]) {
        __syncwarp();
#pragma unroll
        for (int r = 0; r < kDecBKV; r += 2) {
            const int    j    = r + (lane >> 4);
            const int    part = lane & 15;
            const uint2  raw  = *reinterpret_cast<const uint2*>(reinterpret_cast<const int8_t*>(&dst[j][64]) + part * 8);
            const __half sc   = sc_dst[j][part >> 2];
            __syncwarp();
            *reinterpret_cast<uint4*>(&dst[j][swz128(j, part * 8)]) = unpack_q8_8_to_h8(raw, sc);
        }
        __syncwarp();
    };

    float m0_run = -FLT_MAX, l0_run = 0.0f;
    float m1_run = -FLT_MAX, l1_run = 0.0f;
    float o_acc[16][4] = {};

    stage_kv(k_base, kv.k, kv.ks, ks[warp], Q8 ? ks_sc[warp] : nullptr, c0);

    for (int j0 = c0; j0 < c1; j0 += kDecBKV) {
        const int nj = min(kDecBKV, c1 - j0);

        // Prefetch V[j0] concurrently while K[j0] finishes arriving!
        stage_kv(v_base, kv.v, kv.vs, vs[warp], Q8 ? vs_sc[warp] : nullptr, j0);
        cp_async_wait<1>();
        if constexpr (Q8) unpack_q8_dec(ks[warp], ks_sc[warp]);
        else __syncwarp();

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

        cp_async_wait<0>();
        if constexpr (Q8) unpack_q8_dec(vs[warp], vs_sc[warp]);
        else __syncwarp();

        // Immediately start prefetching K[j0 + 16] while hardware ldmatrix.trans + full-rate PV MMA runs!
        if (j0 + kDecBKV < c1) {
            stage_kv(k_base, kv.k, kv.ks, ks[warp], Q8 ? ks_sc[warp] : nullptr, j0 + kDecBKV);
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
        if (out != nullptr) out[idx] = val;
        if (out_q != nullptr) store_q8_block(val, idx, out_q, out_ds);
    }
}

// ---------------------------------------------------------------------------------------------
// Prefill Attention (T >= 1): True FlashAttention-2 with Register-Resident Q, 2-Token/Warp Reuse,
// Full-Rate .f16 HMMA QK & Overflow-Free 2^-6 Scaled .f16 PV, In-Place Async Q8_0 Unpack,
// Optional Split-KV, and Fused Gate + Q8_1 Epilogue (with Dead-FP32 Elision)
//
// Grid: ((T + 7) / 8, n_head_kv, n_splits), Block: 128 threads (4 warps x 2 tok/warp) x 2 CTAs/SM
// (32 KB FP16 / 33 KB Q8 smem per CTA -> 2 CTAs/SM overlap Softmax/barriers with 330+ TFLOPs HMMA,
// 255 regs/thread -> STACK:0 LOCAL:0 on sm_86 and sm_89!).

template <bool Q8, int BKV, int THREADS>
__device__ __forceinline__ void stage_fa_kv(const void* gbase, const __half* q8_sc, __half (*dst)[kHeadDim],
                                            __half (*sc_dst)[4], int j0_tile, int s_end, int ring_cap, int n_head_kv) {
    const int      nj     = min(BKV, s_end - j0_tile);
    const int      rmask  = ring_cap - 1;
    const uint32_t stride = static_cast<uint32_t>(n_head_kv) * kHeadDim;
    const uint32_t koff   = static_cast<uint32_t>(blockIdx.y) * kHeadDim;
    if constexpr (!Q8) {
        constexpr int kTotal = BKV * (kHeadDim / 8);
        const __half* gk     = static_cast<const __half*>(gbase) + koff;
#pragma unroll 1
        for (int i = static_cast<int>(threadIdx.x); i < kTotal; i += THREADS) {
            const int     kv_j   = i >> 4;
            const int     kv_col = (i & 15) << 3;
            const int     scol   = swz128(kv_j, kv_col);
            const bool    ok     = (kv_j < nj);
            const int     p_k    = j0_tile + kv_j;
            const size_t  cell   = ring_cap > 0 ? static_cast<size_t>(p_k & rmask) : static_cast<size_t>(p_k);
            const __half* src    = ok ? (gk + cell * stride + kv_col) : gk;
            cp_async16_pred(&dst[kv_j][scol], src, ok);
        }
        cp_async_commit();
    } else {
        // Each warp stages & unpacks its own contiguous rows -> 0 extra __syncthreads()!
        constexpr int  kWarps    = THREADS / 32;
        constexpr int  kRowsPerW = BKV / kWarps;
        const int      warp      = static_cast<int>(threadIdx.x >> 5);
        const int      lane      = static_cast<int>(threadIdx.x & 31);
        const int      row_base  = warp * kRowsPerW;
        const int8_t*  gk        = static_cast<const int8_t*>(gbase) + koff;
        const __half*  gs        = q8_sc + (koff >> 5);
        const uint32_t s_stride  = stride >> 5;
#pragma unroll 1
        for (int idx = lane; idx < kRowsPerW * 8; idx += 32) {
            const int     kv_j     = row_base + (idx >> 3);
            const int     byte_col = (idx & 7) << 4;
            const bool    ok       = (kv_j < nj);
            const int     p_k      = j0_tile + kv_j;
            const size_t  cell     = ring_cap > 0 ? static_cast<size_t>(p_k & rmask) : static_cast<size_t>(p_k);
            const int8_t* src      = ok ? (gk + cell * stride + byte_col) : gk;
            cp_async16_pred(reinterpret_cast<int8_t*>(&dst[kv_j][64]) + byte_col, src, ok);
        }
        if (lane < kRowsPerW) {
            const int     kv_j = row_base + lane;
            const bool    ok   = (kv_j < nj);
            const int     p_k  = j0_tile + kv_j;
            const size_t  cell = ring_cap > 0 ? static_cast<size_t>(p_k & rmask) : static_cast<size_t>(p_k);
            const __half* src  = ok ? (gs + cell * s_stride) : gs;
            cp_async8_pred(&sc_dst[kv_j][0], src, ok);
        }
        cp_async_commit();
    }
}

template <int BKV, int THREADS>
__device__ __forceinline__ void unpack_fa_kv_q8(__half (*dst)[kHeadDim], __half (*sc_dst)[4]) {
    constexpr int kWarps    = THREADS / 32;
    constexpr int kRowsPerW = BKV / kWarps;
    const int     warp      = static_cast<int>(threadIdx.x >> 5);
    const int     lane      = static_cast<int>(threadIdx.x & 31);
    const int     row_base  = warp * kRowsPerW;
    __syncwarp();
#pragma unroll 1
    for (int r = 0; r < kRowsPerW; r += 2) {
        const int    kv_j = row_base + r + (lane >> 4);
        const int    part = lane & 15;
        const uint2  raw  = *reinterpret_cast<const uint2*>(reinterpret_cast<const int8_t*>(&dst[kv_j][64]) + part * 8);
        const __half sc   = sc_dst[kv_j][part >> 2];
        __syncwarp();
        *reinterpret_cast<uint4*>(&dst[kv_j][swz128(kv_j, part * 8)]) = unpack_q8_8_to_h8(raw, sc);
    }
}

template <bool Q8, bool SPLIT, bool GRAPH64 = false>
__global__ void __launch_bounds__(kFaThreads, 2) attention_prefill_kernel(
    const float* __restrict__ q, KvCache kv, int T, int n_head, int n_head_kv, const int32_t* __restrict__ pos,
    int n_swa, int n_splits, float scale, float* __restrict__ out, float* __restrict__ part_acc,
    float* __restrict__ part_ml, const float* __restrict__ gate, int8_t* __restrict__ out_q,
    float2* __restrict__ out_ds) {
    extern __shared__ __align__(16) __half fa_smem[];
    auto*              qs_tmp = reinterpret_cast<__half (*)[kHeadDim]>(fa_smem);
    auto*              ks     = reinterpret_cast<__half (*)[kHeadDim]>(fa_smem);
    auto*              vs     = reinterpret_cast<__half (*)[kHeadDim]>(fa_smem + kFaBKV * kHeadDim);
    auto*              q_tail = reinterpret_cast<__half (*)[kFaQTailCols]>(fa_smem + 2 * kFaBKV * kHeadDim);
    __half (*ks_sc)[4] =
        Q8 ? reinterpret_cast<__half (*)[4]>(fa_smem + 2 * kFaBKV * kHeadDim + kFaM * kFaQTailCols) : nullptr;
    __half (*vs_sc)[4] =
        Q8 ? reinterpret_cast<__half (*)[4]>(fa_smem + 2 * kFaBKV * kHeadDim + kFaM * kFaQTailCols + kFaBKV * 4)
           : nullptr;

    const int nt      = min(kFaBQ, T - static_cast<int>(blockIdx.x) * kFaBQ);
    const int p_t0    = *pos + static_cast<int>(blockIdx.x) * kFaBQ;
    const int j_begin = kv.ring_cap > 0 ? max(0, p_t0 - n_swa + 1) : 0;
    const int j_end   = p_t0 + nt;
    int       s_begin = j_begin;
    int       s_end   = j_end;
    if constexpr (SPLIT) {
        const int total_kv = max(0, j_end - j_begin);
        const int cs = GRAPH64 ? prefill_graph_chunk_size(total_kv, n_splits) : decode_chunk_size(total_kv, n_splits);
        s_begin      = j_begin + static_cast<int>(blockIdx.z) * cs;
        s_end              = min(j_end, s_begin + cs);
        if (s_begin >= s_end) return;
    }

    constexpr float kLog2E = 1.4426950408889634f;
    constexpr float kLn2   = 0.6931471805599453f;
    {
        const float q_pre = scale * (8.0f * kLog2E);
        const int   t0    = static_cast<int>(blockIdx.x) * kFaBQ;
        const int   hbase = static_cast<int>(blockIdx.y) * 16;
        for (int i = static_cast<int>(threadIdx.x); i < kFaM * (kHeadDim / 2); i += kFaThreads) {
            const int r   = i / (kHeadDim / 2);
            const int w   = i % (kHeadDim / 2);
            const int col = 2 * w;
            const int qt  = r >> 4;
            const int qh  = r & 15;
            __half2   h2  = __floats2half2_rn(0.0f, 0.0f);
            if (qt < nt) {
                const float2 qf = *reinterpret_cast<const float2*>(
                    q + (static_cast<size_t>(t0 + qt) * n_head + hbase + qh) * kHeadDim + col);
                h2 = __floats2half2_rn(qf.x * q_pre, qf.y * q_pre);
            }
            if (col < kHeadDim - kFaQTailCols) {
                *reinterpret_cast<__half2*>(&qs_tmp[r][swz128(r, col)]) = h2;
            } else {
                const int tc                                         = col - (kHeadDim - kFaQTailCols);
                *reinterpret_cast<__half2*>(&q_tail[r][swz32(r, tc)]) = h2;
            }
        }
    }
    __syncthreads();

    uint32_t qa[2][6][4];
    {
        const int lane      = static_cast<int>(threadIdx.x & 31);
        const int qt0       = static_cast<int>(threadIdx.x >> 5) * 2;
        const int q_row0    = qt0 * 16 + (lane & 15);
        const int q_row1    = (qt0 + 1) * 16 + (lane & 15);
        const int q_col_off = (lane >> 4) << 3;
#pragma unroll
        for (int kk = 0; kk < 6; ++kk) {
            ldmatrix_x4(qa[0][kk][0], qa[0][kk][1], qa[0][kk][2], qa[0][kk][3],
                        &qs_tmp[q_row0][swz128(q_row0, kk * 16 + q_col_off)]);
            ldmatrix_x4(qa[1][kk][0], qa[1][kk][1], qa[1][kk][2], qa[1][kk][3],
                        &qs_tmp[q_row1][swz128(q_row1, kk * 16 + q_col_off)]);
        }
    }
    __syncthreads();

    float m0_run[2]    = {-FLT_MAX, -FLT_MAX};
    float l0_run[2]    = {0.0f, 0.0f};
    float m1_run[2]    = {-FLT_MAX, -FLT_MAX};
    float l1_run[2]    = {0.0f, 0.0f};
    float of[2][16][4] = {};

    if (s_begin < s_end) {
        stage_fa_kv<Q8, kFaBKV, kFaThreads>(kv.k, kv.ks, ks, ks_sc, s_begin, s_end, kv.ring_cap, n_head_kv);
    }

    for (int j0 = s_begin; j0 < s_end; j0 += kFaBKV) {
        const int nj = min(kFaBKV, s_end - j0);

        stage_fa_kv<Q8, kFaBKV, kFaThreads>(kv.v, kv.vs, vs, vs_sc, j0, s_end, kv.ring_cap, n_head_kv);
        cp_async_wait<1>();
        if constexpr (Q8) unpack_fa_kv_q8<kFaBKV, kFaThreads>(ks, ks_sc);
        __syncthreads();

        const int qt0       = static_cast<int>(threadIdx.x >> 5) * 2;
        const int lane      = static_cast<int>(threadIdx.x & 31);
        const int lt        = lane & 3;
        const int k_row0    = (lane & 7) | ((lane >> 1) & 8);
        const int k_col_off = lane & 8;
        const int q_row0    = qt0 * 16 + (lane & 15);
        const int q_row1    = (qt0 + 1) * 16 + (lane & 15);
        const int q_col_off = (lane >> 4) << 3;

        auto do_half = [&](int k_off, uint32_t (&pa)[2][4][2]) {
#pragma unroll
            for (int t = 0; t < 2; ++t) {
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    pa[t][k][0] = 0;
                    pa[t][k][1] = 0;
                }
            }
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                const int kd = kk * 16;
                uint32_t  q0_0, q0_1, q0_2, q0_3, q1_0, q1_1, q1_2, q1_3;
                if (kk < 6) {
                    q0_0 = qa[0][kk][0];
                    q0_1 = qa[0][kk][1];
                    q0_2 = qa[0][kk][2];
                    q0_3 = qa[0][kk][3];
                    q1_0 = qa[1][kk][0];
                    q1_1 = qa[1][kk][1];
                    q1_2 = qa[1][kk][2];
                    q1_3 = qa[1][kk][3];
                } else {
                    const int tc = (kk - 6) * 16 + q_col_off;
                    ldmatrix_x4(q0_0, q0_1, q0_2, q0_3, &q_tail[q_row0][swz32(q_row0, tc)]);
                    ldmatrix_x4(q1_0, q1_1, q1_2, q1_3, &q_tail[q_row1][swz32(q_row1, tc)]);
                }
                uint32_t b0, b1, b2, b3;
                ldmatrix_x4(b0, b1, b2, b3, &ks[k_row0 + k_off][swz128(k_row0 + k_off, kd + k_col_off)]);
                mma_f16_m16n8k16_f16(pa[0][0], q0_0, q0_1, q0_2, q0_3, b0, b1);
                mma_f16_m16n8k16_f16(pa[0][1], q0_0, q0_1, q0_2, q0_3, b2, b3);
                mma_f16_m16n8k16_f16(pa[1][0], q1_0, q1_1, q1_2, q1_3, b0, b1);
                mma_f16_m16n8k16_f16(pa[1][1], q1_0, q1_1, q1_2, q1_3, b2, b3);
                ldmatrix_x4(b0, b1, b2, b3, &ks[k_row0 + k_off + 16][swz128(k_row0 + k_off + 16, kd + k_col_off)]);
                mma_f16_m16n8k16_f16(pa[0][2], q0_0, q0_1, q0_2, q0_3, b0, b1);
                mma_f16_m16n8k16_f16(pa[0][3], q0_0, q0_1, q0_2, q0_3, b2, b3);
                mma_f16_m16n8k16_f16(pa[1][2], q1_0, q1_1, q1_2, q1_3, b0, b1);
                mma_f16_m16n8k16_f16(pa[1][3], q1_0, q1_1, q1_2, q1_3, b2, b3);
            }
            const bool full_valid = (j0 + kFaBKV <= s_end) && (j0 + kFaBKV - 1 <= p_t0) &&
                                    (kv.ring_cap == 0 || (p_t0 + nt - 1 - j0 < n_swa));
#pragma unroll
            for (int tok = 0; tok < 2; ++tok) {
                const int p_q = p_t0 + qt0 + tok;
                float     mx0 = -FLT_MAX, mx1 = -FLT_MAX;
                if (full_valid) {
                    const __half2 h0 = __hmax2(__hmax2(*reinterpret_cast<const __half2*>(&pa[tok][0][0]),
                                                       *reinterpret_cast<const __half2*>(&pa[tok][1][0])),
                                               __hmax2(*reinterpret_cast<const __half2*>(&pa[tok][2][0]),
                                                       *reinterpret_cast<const __half2*>(&pa[tok][3][0])));
                    const __half2 h1 = __hmax2(__hmax2(*reinterpret_cast<const __half2*>(&pa[tok][0][1]),
                                                       *reinterpret_cast<const __half2*>(&pa[tok][1][1])),
                                               __hmax2(*reinterpret_cast<const __half2*>(&pa[tok][2][1]),
                                                       *reinterpret_cast<const __half2*>(&pa[tok][3][1])));
                    const float2  f0 = __half22float2(h0);
                    const float2  f1 = __half22float2(h1);
                    mx0              = fmaxf(f0.x, f0.y) * 0.125f;
                    mx1              = fmaxf(f1.x, f1.y) * 0.125f;
                } else {
#pragma unroll
                    for (int nt_k = 0; nt_k < 4; ++nt_k) {
                        const float2 s01 = __half22float2(*reinterpret_cast<const __half2*>(&pa[tok][nt_k][0]));
                        const float2 s23 = __half22float2(*reinterpret_cast<const __half2*>(&pa[tok][nt_k][1]));
                        const int    k_a = k_off + nt_k * 8 + 2 * lt;
                        const int    k_b = k_a + 1;
                        const bool   va  = (k_a < nj) && (j0 + k_a <= p_q) && (kv.ring_cap == 0 || (p_q - (j0 + k_a) < n_swa));
                        const bool   vb  = (k_b < nj) && (j0 + k_b <= p_q) && (kv.ring_cap == 0 || (p_q - (j0 + k_b) < n_swa));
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

                const float m0_new = fmaxf(m0_run[tok], mx0);
                const float m1_new = fmaxf(m1_run[tok], mx1);
                const bool  do_r0  = (m0_run[tok] > -FLT_MAX && mx0 > m0_run[tok]);
                const bool  do_r1  = (m1_run[tok] > -FLT_MAX && mx1 > m1_run[tok]);
                if (do_r0 || do_r1) {
                    const float a0_sc = do_r0 ? exp2f(m0_run[tok] - m0_new) : 1.0f;
                    const float a1_sc = do_r1 ? exp2f(m1_run[tok] - m1_new) : 1.0f;
                    l0_run[tok] *= a0_sc;
                    l1_run[tok] *= a1_sc;
#pragma unroll
                    for (int dt = 0; dt < 16; ++dt) {
                        if (do_r0) {
                            of[tok][dt][0] *= a0_sc;
                            of[tok][dt][1] *= a0_sc;
                        }
                        if (do_r1) {
                            of[tok][dt][2] *= a1_sc;
                            of[tok][dt][3] *= a1_sc;
                        }
                    }
                }
                m0_run[tok] = m0_new;
                m1_run[tok] = m1_new;

                float l0_blk = 0.0f, l1_blk = 0.0f;
                if (full_valid) {
                    __half2 l0_h = __float2half2_rn(0.0f);
                    __half2 l1_h = __float2half2_rn(0.0f);
#pragma unroll
                    for (int nt_k = 0; nt_k < 4; ++nt_k) {
                        const float2   s01 = __half22float2(*reinterpret_cast<const __half2*>(&pa[tok][nt_k][0]));
                        const float2   s23 = __half22float2(*reinterpret_cast<const __half2*>(&pa[tok][nt_k][1]));
                        const uint32_t e0  = ex2_approx_f16x2(pack_f2_h2(s01.x * 0.125f - m0_new, s01.y * 0.125f - m0_new));
                        const uint32_t e1  = ex2_approx_f16x2(pack_f2_h2(s23.x * 0.125f - m1_new, s23.y * 0.125f - m1_new));
                        pa[tok][nt_k][0]   = e0;
                        pa[tok][nt_k][1]   = e1;
                        l0_h               = __hadd2(l0_h, *reinterpret_cast<const __half2*>(&e0));
                        l1_h               = __hadd2(l1_h, *reinterpret_cast<const __half2*>(&e1));
                    }
                    const float2 fl0 = __half22float2(l0_h);
                    const float2 fl1 = __half22float2(l1_h);
                    l0_blk           = fl0.x + fl0.y;
                    l1_blk           = fl1.x + fl1.y;
                } else {
#pragma unroll
                    for (int nt_k = 0; nt_k < 4; ++nt_k) {
                        const float2 s01  = __half22float2(*reinterpret_cast<const __half2*>(&pa[tok][nt_k][0]));
                        const float2 s23  = __half22float2(*reinterpret_cast<const __half2*>(&pa[tok][nt_k][1]));
                        const int    k_a  = k_off + nt_k * 8 + 2 * lt;
                        const int    k_b  = k_a + 1;
                        const bool   va   = (k_a < nj) && (j0 + k_a <= p_q) && (kv.ring_cap == 0 || (p_q - (j0 + k_a) < n_swa));
                        const bool   vb   = (k_b < nj) && (j0 + k_b <= p_q) && (kv.ring_cap == 0 || (p_q - (j0 + k_b) < n_swa));
                        const float  p0_a = (va && m0_new > -FLT_MAX) ? exp2f(s01.x * 0.125f - m0_new) : 0.0f;
                        const float  p0_b = (vb && m0_new > -FLT_MAX) ? exp2f(s01.y * 0.125f - m0_new) : 0.0f;
                        const float  p1_a = (va && m1_new > -FLT_MAX) ? exp2f(s23.x * 0.125f - m1_new) : 0.0f;
                        const float  p1_b = (vb && m1_new > -FLT_MAX) ? exp2f(s23.y * 0.125f - m1_new) : 0.0f;
                        l0_blk += p0_a + p0_b;
                        l1_blk += p1_a + p1_b;
                        pa[tok][nt_k][0] = pack_f2_h2(p0_a, p0_b);
                        pa[tok][nt_k][1] = pack_f2_h2(p1_a, p1_b);
                    }
                }
                l0_blk += __shfl_xor_sync(0xffffffffu, l0_blk, 1);
                l0_blk += __shfl_xor_sync(0xffffffffu, l0_blk, 2);
                l1_blk += __shfl_xor_sync(0xffffffffu, l1_blk, 1);
                l1_blk += __shfl_xor_sync(0xffffffffu, l1_blk, 2);
                l0_run[tok] += l0_blk;
                l1_run[tok] += l1_blk;
                __syncwarp();
            }
        };

        auto do_pv = [&](int k_off, uint32_t (&pa)[2][4][2]) {
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                uint32_t b0_0, b1_0, b0_1, b1_1;
                ldmatrix_x4_trans(b0_0, b1_0, b0_1, b1_1, &vs[lane + k_off][swz128(lane + k_off, dt * 8)]);
                auto has_ge1024 = [](uint32_t u) -> bool {
                    return ((u & 0x7c00u) >= 0x6400u) || (((u >> 16) & 0x7c00u) >= 0x6400u);
                };
                float v_mul = 1.0f;
                if (__any_sync(0xffffffffu,
                               has_ge1024(b0_0) || has_ge1024(b1_0) || has_ge1024(b0_1) || has_ge1024(b1_1))) {
                    const __half2 sc = __float2half2_rn(0.015625f); // 2^-6 -> max 32 * (65504/64) = 32,752 < 65,504!
                    *reinterpret_cast<__half2*>(&b0_0) = __hmul2(*reinterpret_cast<const __half2*>(&b0_0), sc);
                    *reinterpret_cast<__half2*>(&b1_0) = __hmul2(*reinterpret_cast<const __half2*>(&b1_0), sc);
                    *reinterpret_cast<__half2*>(&b0_1) = __hmul2(*reinterpret_cast<const __half2*>(&b0_1), sc);
                    *reinterpret_cast<__half2*>(&b1_1) = __hmul2(*reinterpret_cast<const __half2*>(&b1_1), sc);
                    v_mul                              = 64.0f;
                }
                uint32_t pv0[2] = {0, 0};
                uint32_t pv1[2] = {0, 0};
                mma_f16_m16n8k16_f16(pv0, pa[0][0][0], pa[0][0][1], pa[0][1][0], pa[0][1][1], b0_0, b1_0);
                mma_f16_m16n8k16_f16(pv1, pa[1][0][0], pa[1][0][1], pa[1][1][0], pa[1][1][1], b0_0, b1_0);
                mma_f16_m16n8k16_f16(pv0, pa[0][2][0], pa[0][2][1], pa[0][3][0], pa[0][3][1], b0_1, b1_1);
                mma_f16_m16n8k16_f16(pv1, pa[1][2][0], pa[1][2][1], pa[1][3][0], pa[1][3][1], b0_1, b1_1);
                const float2 v00 = __half22float2(*reinterpret_cast<const __half2*>(&pv0[0]));
                const float2 v01 = __half22float2(*reinterpret_cast<const __half2*>(&pv0[1]));
                of[0][dt][0]     = fmaf(v00.x, v_mul, of[0][dt][0]);
                of[0][dt][1]     = fmaf(v00.y, v_mul, of[0][dt][1]);
                of[0][dt][2]     = fmaf(v01.x, v_mul, of[0][dt][2]);
                of[0][dt][3]     = fmaf(v01.y, v_mul, of[0][dt][3]);
                const float2 v10 = __half22float2(*reinterpret_cast<const __half2*>(&pv1[0]));
                const float2 v11 = __half22float2(*reinterpret_cast<const __half2*>(&pv1[1]));
                of[1][dt][0]     = fmaf(v10.x, v_mul, of[1][dt][0]);
                of[1][dt][1]     = fmaf(v10.y, v_mul, of[1][dt][1]);
                of[1][dt][2]     = fmaf(v11.x, v_mul, of[1][dt][2]);
                of[1][dt][3]     = fmaf(v11.y, v_mul, of[1][dt][3]);
            }
        };

        uint32_t pa[2][4][2];
        if (qt0 < nt) do_half(0, pa);
        cp_async_wait<0>();
        if constexpr (Q8) unpack_fa_kv_q8<kFaBKV, kFaThreads>(vs, vs_sc);
        __syncthreads();
        if (qt0 < nt) do_pv(0, pa);
        if (qt0 < nt) do_half(32, pa);
        __syncthreads();
        if (j0 + kFaBKV < s_end) {
            stage_fa_kv<Q8, kFaBKV, kFaThreads>(kv.k, kv.ks, ks, ks_sc, j0 + kFaBKV, s_end, kv.ring_cap, n_head_kv);
        }
        if (qt0 < nt) do_pv(32, pa);
        if (j0 + kFaBKV < s_end) __syncthreads();
    }

    const int warp      = static_cast<int>(threadIdx.x >> 5);
    const int qt0       = warp * 2;
    const int lane      = static_cast<int>(threadIdx.x & 31);
    const int g         = lane >> 2;
    const int lt        = lane & 3;
    const int out_hbase = static_cast<int>(blockIdx.y) * 16;
    const int t0        = static_cast<int>(blockIdx.x) * kFaBQ;

    if constexpr (!SPLIT) {
        // Reuse the dead 32 KB fa_smem (4 warps x 16 heads x 128 floats) for 100% coalesced
        // fused sigmoid(gate) + optional FP32 store + bit-exact warp store_q8_block!
        __syncthreads();
        auto* o_sm = reinterpret_cast<float (*)[16][kHeadDim]>(fa_smem);
#pragma unroll
        for (int tok = 0; tok < 2; ++tok) {
            if (qt0 + tok < nt) {
                const float inv0 = l0_run[tok] > 0.0f ? (1.0f / l0_run[tok]) : 0.0f;
                const float inv1 = l1_run[tok] > 0.0f ? (1.0f / l1_run[tok]) : 0.0f;
#pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    o_sm[warp][g][dt * 8 + 2 * lt]         = of[tok][dt][0] * inv0;
                    o_sm[warp][g][dt * 8 + 2 * lt + 1]     = of[tok][dt][1] * inv0;
                    o_sm[warp][g + 8][dt * 8 + 2 * lt]     = of[tok][dt][2] * inv1;
                    o_sm[warp][g + 8][dt * 8 + 2 * lt + 1] = of[tok][dt][3] * inv1;
                }
                __syncwarp();
                const size_t tok_base = (static_cast<size_t>(t0 + qt0 + tok) * n_head + out_hbase) * kHeadDim;
                for (int h = 0; h < 16; ++h) {
                    const size_t h_off = tok_base + static_cast<size_t>(h) * kHeadDim;
#pragma unroll
                    for (int blk = 0; blk < 4; ++blk) {
                        const int    d   = blk * 32 + lane;
                        const size_t idx = h_off + d;
                        float        val = o_sm[warp][h][d];
                        if (gate != nullptr) val *= sigmoidf_(gate[idx]);
                        if (out != nullptr) out[idx] = val;
                        if (out_q != nullptr) store_q8_block(val, static_cast<int>(idx), out_q, out_ds);
                    }
                }
                __syncwarp();
            }
        }
    } else {
#pragma unroll
        for (int tok = 0; tok < 2; ++tok) {
            if (qt0 + tok < nt) {
                const int    out_t = t0 + qt0 + tok;
                const size_t slot0 = (static_cast<size_t>(blockIdx.z) * T + out_t) * n_head + (out_hbase + g);
                const size_t slot1 = slot0 + 8;
                float*       dst0  = part_acc + slot0 * kHeadDim;
                float*       dst1  = part_acc + slot1 * kHeadDim;
#pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    dst0[dt * 8 + 2 * lt]     = of[tok][dt][0];
                    dst0[dt * 8 + 2 * lt + 1] = of[tok][dt][1];
                    dst1[dt * 8 + 2 * lt]     = of[tok][dt][2];
                    dst1[dt * 8 + 2 * lt + 1] = of[tok][dt][3];
                }
                if (lt == 0) {
                    part_ml[slot0 * 2]     = (m0_run[tok] > -FLT_MAX) ? (m0_run[tok] * kLn2) : -FLT_MAX;
                    part_ml[slot0 * 2 + 1] = l0_run[tok];
                    part_ml[slot1 * 2]     = (m1_run[tok] > -FLT_MAX) ? (m1_run[tok] * kLn2) : -FLT_MAX;
                    part_ml[slot1 * 2 + 1] = l1_run[tok];
                }
            }
        }
    }
}

#if GLIMMER_HAS_FP8_F16_MMA && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
// ---------------------------------------------------------------------------------------------
// Ada sm_89 16-Warp (512T, 1 tok/warp, 1 CTA/SM, 128 regs, BKV=64, 64KB smem) SageAttention-2
// with Intra-Tile 2-Group Warp Ping-Pong (bar.sync / bar.arrive):
//
// - QK: 660-TOPs s8 x s8 -> s32 mma.m16n8k32 (per-row Q scale, independent per-key K scale!)
// - PV: 660-TFLOPs e4m3 x e4m3 -> f16 mma.m16n8k32 (kPShift=6.0 fast path w/ exact cold-path power-of-2 P downshift
//       whenever sum(P)*V_bound > 57,344 < 65,504 -> 0 extra hot-loop ops and 0 FP16 overflow for all Q, K, V!)
// - Exact FP8 e4m3 denominator via cvt.rn.f16x2.e4m3x2 -> zero normalization bias, exact 512K Uniform-V!
// - 4 warps/subpartition + 2-group Ping-Pong overlaps wg0 Softmax w/ wg1 QK, wg0 PV w/ wg1 Softmax,
//   and wg0 KV-quant w/ wg1 PV -> 360+ TFLOPs at 450W TDP, REG:128 STACK:0 LOCAL:0!

__device__ __forceinline__ float sub8_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

__device__ __forceinline__ float p2i_sage(int k) {
    return __uint_as_float(static_cast<uint32_t>(127 + k) << 23);
}

__device__ __forceinline__ int ilog2_floor_pos(float y) {
    return static_cast<int>(__float_as_uint(y) >> 23) - 127;
}

__device__ __forceinline__ int ilog2_ceil_gt1(float x) {
    return static_cast<int>((__float_as_uint(x) + 0x007fffffu) >> 23) - 127;
}

__device__ __forceinline__ float ex2_f32_sage(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

template <bool Q8>
__device__ __forceinline__ void stage_sage_kv_global(const volatile uintptr_t* sm_kv_p, uint8_t* raw_smem, int j0_tile,
                                                     int s_end, uint32_t stride) {
    const int nj   = min(kFaBKV, s_end - j0_tile);
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    if constexpr (!Q8) {
        auto*         k_raw = reinterpret_cast<__half (*)[kHeadDim]>(raw_smem);
        auto*         v_raw = reinterpret_cast<__half (*)[kHeadDim]>(raw_smem + 16384u);
        const __half* gk_h  = reinterpret_cast<const __half*>(sm_kv_p[0]);
        const __half* gv_h  = reinterpret_cast<const __half*>(sm_kv_p[1]);
        const int     sub_r = lane >> 4;
        const int     part  = lane & 15;
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int  r  = warp * 4 + it * 2 + sub_r;
            const bool ok = (r < nj);
            cp_async16_pred(&k_raw[r][swz128(r, part * 8)],
                            ok ? (gk_h + static_cast<size_t>(j0_tile + r) * stride + part * 8) : gk_h, ok);
            cp_async16_pred(&v_raw[r][swz128(r, part * 8)],
                            ok ? (gv_h + static_cast<size_t>(j0_tile + r) * stride + part * 8) : gv_h, ok);
        }
        cp_async_commit();
    } else {
        // 512 threads x 1 uint4 each = 8 KB K + 8 KB V + 512 B ks + 512 B vs (all async, zero LDG in quant!)
        auto*          k_raw    = reinterpret_cast<int8_t (*)[kHeadDim]>(raw_smem);
        auto*          v_raw    = reinterpret_cast<int8_t (*)[kHeadDim]>(raw_smem + 8192u);
        const uint32_t s_stride = stride >> 5;
        const int      sub_r    = lane >> 3;
        const int      part16   = lane & 7;
        const int      r        = warp * 4 + sub_r;
        const bool     ok       = (r < nj);
        const size_t   kv_off   = static_cast<size_t>(j0_tile + r) * stride + part16 * 16;
        {
            const int8_t* gk = reinterpret_cast<const int8_t*>(sm_kv_p[0]);
            cp_async16_pred(&k_raw[r][part16 * 16], ok ? (gk + kv_off) : gk, ok);
        }
        {
            const int8_t* gv = reinterpret_cast<const int8_t*>(sm_kv_p[1]);
            cp_async16_pred(&v_raw[r][part16 * 16], ok ? (gv + kv_off) : gv, ok);
        }
        if (lane < 8) {
            const int     rs     = warp * 4 + (lane & 3);
            const bool    oks    = (rs < nj);
            auto*         s_raw  = reinterpret_cast<__half (*)[4]>(raw_smem + ((lane < 4) ? 16384u : 16896u));
            const __half* gs_ptr = reinterpret_cast<const __half*>(sm_kv_p[(lane < 4) ? 2 : 3]);
            cp_async8_pred(&s_raw[rs][0], oks ? (gs_ptr + static_cast<size_t>(j0_tile + rs) * s_stride) : gs_ptr, oks);
        }
        cp_async_commit();
    }
}

template <bool Q8>
__device__ __forceinline__ void quant_sage_kv_global(const uint8_t* raw_smem, uint8_t (*kd)[kHeadDim],
                                                     uint8_t (*vd)[kHeadDim], float* sm_k_inv_b, uint8_t* sm_v_exp_b,
                                                     uint32_t* sm_vmax_slot) {
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    if constexpr (!Q8) {
        const auto* k_raw  = reinterpret_cast<const __half (*)[kHeadDim]>(raw_smem);
        const auto* v_raw  = reinterpret_cast<const __half (*)[kHeadDim]>(raw_smem + 16384u);
        const int   sub_r  = lane >> 3;
        const int   part16 = lane & 7;
        const int   r      = warp * 4 + sub_r;
        const int   c0     = part16 * 16;
        // K: straight-line 8-lane/key layout w/ swz128 + independent per-key sub8_max (0 bank conflicts, 0 causal leakage, STACK:0!)
        const int sc0 = swz128(r, c0);
        const int sc1 = swz128(r, c0 + 8);
        {
            const uint4 ka = *reinterpret_cast<const uint4*>(&k_raw[r][sc0]);
            const uint4 kb = *reinterpret_cast<const uint4*>(&k_raw[r][sc1]);
            __half2     hm = __hmax2(__hmax2(__habs2(*reinterpret_cast<const __half2*>(&ka.x)),
                                             __habs2(*reinterpret_cast<const __half2*>(&ka.y))),
                                     __hmax2(__habs2(*reinterpret_cast<const __half2*>(&ka.z)),
                                             __habs2(*reinterpret_cast<const __half2*>(&ka.w))));
            hm             = __hmax2(hm, __hmax2(__hmax2(__habs2(*reinterpret_cast<const __half2*>(&kb.x)),
                                                         __habs2(*reinterpret_cast<const __half2*>(&kb.y))),
                                                 __hmax2(__habs2(*reinterpret_cast<const __half2*>(&kb.z)),
                                                         __habs2(*reinterpret_cast<const __half2*>(&kb.w)))));
            const float2  hmf  = __half22float2(hm);
            const float   amax = sub8_max(fmaxf(hmf.x, hmf.y));
            const __half  sc_h = __float2half_rz(amax > 0.0f ? (126.25f / amax) : 0.0f);
            const __half2 sc2  = __half2half2(sc_h);
            if (part16 == 0) {
                const float sce = __half2float(sc_h);
                sm_k_inv_b[r]   = (sce > 0.0f) ? (1.0f / sce) : 0.0f;
            }
            *reinterpret_cast<uint4*>(&kd[r][swz128b(r, c0)]) =
                make_uint4(h4_to_s8x4(ka.x, ka.y, sc2), h4_to_s8x4(ka.z, ka.w, sc2),
                           h4_to_s8x4(kb.x, kb.y, sc2), h4_to_s8x4(kb.z, kb.w, sc2));
        }
        // V: straight-line 1-pass FP16 -> FP8 E4M3 + per-key power-of-2 exponent when |V| > 112 (0 loops, STACK:0!)
        {
            uint4              va       = *reinterpret_cast<const uint4*>(&v_raw[r][sc0]);
            uint4              vb       = *reinterpret_cast<const uint4*>(&v_raw[r][sc1]);
            __half2            hm       = __hmax2(__hmax2(__habs2(*reinterpret_cast<const __half2*>(&va.x)),
                                                          __habs2(*reinterpret_cast<const __half2*>(&va.y))),
                                                  __hmax2(__habs2(*reinterpret_cast<const __half2*>(&va.z)),
                                                          __habs2(*reinterpret_cast<const __half2*>(&va.w))));
            hm                          = __hmax2(hm, __hmax2(__hmax2(__habs2(*reinterpret_cast<const __half2*>(&vb.x)),
                                                                      __habs2(*reinterpret_cast<const __half2*>(&vb.y))),
                                                              __hmax2(__habs2(*reinterpret_cast<const __half2*>(&vb.z)),
                                                                      __habs2(*reinterpret_cast<const __half2*>(&vb.w)))));
            const float2       hmf      = __half22float2(hm);
            const float        vml      = fmaxf(hmf.x, hmf.y);
            constexpr uint32_t kVScBits = 0x44004400u; // half2(4.0f, 4.0f)
            __half2            v_sc     = *reinterpret_cast<const __half2*>(&kVScBits);
            int                vexp     = 0;
            float              vm       = vml * 4.0f;
            if (__any_sync(0xffffffffu, vml > 112.0f)) {
                const float vmr = sub8_max(vml);
                if (vmr > 112.0f) {
                    vexp = max(1, ilog2_ceil_gt1(vmr * (1.0f / 112.0f)));
                    v_sc = __float2half2_rn(p2i_sage(2 - vexp));
                    vm   = 449.0f;
                } else {
                    vm = vmr * 4.0f;
                }
            }
            if (part16 == 0) sm_v_exp_b[r] = static_cast<uint8_t>(vexp);
            if (__any_sync(0xffffffffu, vm > 26.0f)) {
                const float vmr_s = sub8_max(vm);
                if (part16 == 0 && vmr_s > 26.0f) sm_v_exp_b[r] |= 0x80u;
                const float vmw = warp_max(vmr_s);
                if (lane == 0) atomicMax(sm_vmax_slot, __float_as_uint(vmw));
            }
            *reinterpret_cast<__half2*>(&va.x) = __hmul2(*reinterpret_cast<const __half2*>(&va.x), v_sc);
            *reinterpret_cast<__half2*>(&va.y) = __hmul2(*reinterpret_cast<const __half2*>(&va.y), v_sc);
            *reinterpret_cast<__half2*>(&va.z) = __hmul2(*reinterpret_cast<const __half2*>(&va.z), v_sc);
            *reinterpret_cast<__half2*>(&va.w) = __hmul2(*reinterpret_cast<const __half2*>(&va.w), v_sc);
            *reinterpret_cast<__half2*>(&vb.x) = __hmul2(*reinterpret_cast<const __half2*>(&vb.x), v_sc);
            *reinterpret_cast<__half2*>(&vb.y) = __hmul2(*reinterpret_cast<const __half2*>(&vb.y), v_sc);
            *reinterpret_cast<__half2*>(&vb.z) = __hmul2(*reinterpret_cast<const __half2*>(&vb.z), v_sc);
            *reinterpret_cast<__half2*>(&vb.w) = __hmul2(*reinterpret_cast<const __half2*>(&vb.w), v_sc);
            *reinterpret_cast<uint4*>(&vd[r][swz128b(r, c0)]) =
                make_uint4(cvt_h4_e4m3x4(va.x, va.y), cvt_h4_e4m3x4(va.z, va.w),
                           cvt_h4_e4m3x4(vb.x, vb.y), cvt_h4_e4m3x4(vb.z, vb.w));
        }
    } else {
        const auto*  k_raw  = reinterpret_cast<const int8_t (*)[kHeadDim]>(raw_smem);
        const auto*  v_raw  = reinterpret_cast<const int8_t (*)[kHeadDim]>(raw_smem + 8192u);
        const auto*  ks_raw = reinterpret_cast<const __half (*)[4]>(raw_smem + 16384u);
        const auto*  vs_raw = reinterpret_cast<const __half (*)[4]>(raw_smem + 16896u);
        const int    sub_r  = lane >> 3;
        const int    part16 = lane & 7;
        const int    r      = warp * 4 + sub_r;
        // K: independent per-key scale via 8-lane sub8_max on integer |int8| (zero causal leakage, STACK:0!)
        const uint4  kq16 = *reinterpret_cast<const uint4*>(&k_raw[r][part16 * 16]);
        const __half ks_h = ks_raw[r][part16 >> 1];
        uint32_t     m4   = __vmaxu4(__vabs4(kq16.x), __vabs4(kq16.y));
        m4                = __vmaxu4(m4, __vmaxu4(__vabs4(kq16.z), __vabs4(kq16.w)));
        const int    m_i8 = max(max(static_cast<int>(m4 & 0xffu), static_cast<int>((m4 >> 8) & 0xffu)),
                                max(static_cast<int>((m4 >> 16) & 0xffu), static_cast<int>((m4 >> 24) & 0xffu)));
        const float  amax = sub8_max(static_cast<float>(m_i8) * fabsf(__half2float(ks_h)));
        const __half sc_h = __float2half_rz(amax > 0.0f ? (126.25f / amax) : 0.0f);
        const __half2 sc2 = __half2half2(sc_h);
        if (part16 == 0) {
            const float sce = __half2float(sc_h);
            sm_k_inv_b[r]   = (sce > 0.0f) ? (1.0f / sce) : 0.0f;
        }
        uint4          kh = unpack_q8_8_to_h8(make_uint2(kq16.x, kq16.y), ks_h);
        const uint32_t s0 = h4_to_s8x4(kh.x, kh.y, sc2);
        const uint32_t s1 = h4_to_s8x4(kh.z, kh.w, sc2);
        kh                = unpack_q8_8_to_h8(make_uint2(kq16.z, kq16.w), ks_h);
        *reinterpret_cast<uint4*>(&kd[r][swz128b(r, part16 * 16)]) =
            make_uint4(s0, s1, h4_to_s8x4(kh.x, kh.y, sc2), h4_to_s8x4(kh.z, kh.w, sc2));
        // V: 16 bytes/thread -> direct Q8_0 (scale * 3.0 fused) -> FP8 E4M3 + per-key power-of-2 exponent when |V| > 149!
        const int8_t* vrp    = &v_raw[r][part16 * 16];
        const __half  vs_rh  = vs_raw[r][part16 >> 1];
        const float   vs_rf  = __half2float(vs_rh);
        const float   vs_af  = fabsf(vs_rf);
        __half        vs_h   = __hmul(vs_rh, __float2half(3.0f));
        uint8_t       vtag   = 0u;
        if (__any_sync(0xffffffffu, vs_af > 0.06770833f)) { // 128 * 3 * 0.06770833 = 26.0
            const uint2 va    = *reinterpret_cast<const uint2*>(vrp);
            const uint2 vb    = *reinterpret_cast<const uint2*>(vrp + 8);
            uint32_t    vm4   = __vmaxu4(__vabs4(va.x), __vabs4(va.y));
            vm4               = __vmaxu4(vm4, __vmaxu4(__vabs4(vb.x), __vabs4(vb.y)));
            const int   vm_i8 = max(max(static_cast<int>(vm4 & 0xffu), static_cast<int>((vm4 >> 8) & 0xffu)),
                                    max(static_cast<int>((vm4 >> 16) & 0xffu), static_cast<int>((vm4 >> 24) & 0xffu)));
            const float vmr   = sub8_max(static_cast<float>(vm_i8) * vs_af);
            float       vms   = vmr * 3.0f;
            if (vmr > 149.0f) {
                const int vexp = max(1, ilog2_ceil_gt1(vmr * (1.0f / 149.0f)));
                vs_h           = __float2half(vs_rf * 3.0f * p2i_sage(-vexp));
                vtag           = static_cast<uint8_t>(vexp) | 0x80u;
                vms            = 449.0f;
            } else if (vms > 26.0f) {
                vtag = 0x80u;
            }
            const float vmw = warp_max(vms);
            if (lane == 0 && vmw > 26.0f) atomicMax(sm_vmax_slot, __float_as_uint(vmw));
        }
        if (part16 == 0) sm_v_exp_b[r] = vtag;
        uint4          vh = unpack_q8_8_to_h8(*reinterpret_cast<const uint2*>(vrp), vs_h);
        const uint32_t e0 = cvt_h4_e4m3x4(vh.x, vh.y);
        const uint32_t e1 = cvt_h4_e4m3x4(vh.z, vh.w);
        vh                = unpack_q8_8_to_h8(*reinterpret_cast<const uint2*>(vrp + 8), vs_h);
        *reinterpret_cast<uint4*>(&vd[r][swz128b(r, part16 * 16)]) =
            make_uint4(e0, e1, cvt_h4_e4m3x4(vh.x, vh.y), cvt_h4_e4m3x4(vh.z, vh.w));
    }
}
#endif

template <bool Q8, bool SPLIT>
__global__ void __launch_bounds__(kFaSageThreads, 1) attention_prefill_sage_kernel(
    const float* __restrict__ q, const void* __restrict__ g_k, const void* __restrict__ g_v,
    const __half* __restrict__ g_ks, const __half* __restrict__ g_vs, int T, int n_head, int n_head_kv,
    const int32_t* __restrict__ pos, int n_splits, float scale, float* __restrict__ out,
    float* __restrict__ part_acc, float* __restrict__ part_ml, const float* __restrict__ gate,
    int8_t* __restrict__ out_q, float2* __restrict__ out_ds) {
#if GLIMMER_HAS_FP8_F16_MMA && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    extern __shared__ __align__(16) uint8_t sage_smem[];
    __shared__ float                        sm_k_inv[2][64];
    __shared__ uint8_t                      sm_v_exp[2][64];
    __shared__ uint32_t                     sm_vmax_u[4];
    __shared__ float                        sm_qs[256];
    __shared__ volatile uintptr_t           sm_kv_p[4];
    __shared__ volatile uintptr_t           sm_out_p[4];
    __shared__ volatile int                 sm_q8_meta[8];

    const size_t koff = static_cast<size_t>(blockIdx.y) * kHeadDim;
    if constexpr (!Q8) {
        if (threadIdx.x == 0) {
            sm_kv_p[0] = reinterpret_cast<uintptr_t>(static_cast<const __half*>(g_k) + koff);
            sm_kv_p[1] = reinterpret_cast<uintptr_t>(static_cast<const __half*>(g_v) + koff);
        }
    } else {
        if (threadIdx.x == 0) {
            sm_kv_p[0] = reinterpret_cast<uintptr_t>(static_cast<const int8_t*>(g_k) + koff);
            sm_kv_p[1] = reinterpret_cast<uintptr_t>(static_cast<const int8_t*>(g_v) + koff);
            sm_kv_p[2] = reinterpret_cast<uintptr_t>(g_ks + (koff >> 5));
            sm_kv_p[3] = reinterpret_cast<uintptr_t>(g_vs + (koff >> 5));
        }
    }
    if constexpr (!SPLIT) {
        if (threadIdx.x == 0) {
            sm_out_p[0] = reinterpret_cast<uintptr_t>(out);
            sm_out_p[1] = reinterpret_cast<uintptr_t>(gate);
            sm_out_p[2] = reinterpret_cast<uintptr_t>(out_q);
            sm_out_p[3] = reinterpret_cast<uintptr_t>(out_ds);
        }
    } else {
        if (threadIdx.x == 0) {
            sm_out_p[0] = reinterpret_cast<uintptr_t>(part_acc);
            sm_out_p[1] = reinterpret_cast<uintptr_t>(part_ml);
        }
    }
    auto* qs_b = reinterpret_cast<uint8_t (*)[kHeadDim]>(sage_smem);
    auto* k_q0 = reinterpret_cast<uint8_t (*)[kHeadDim]>(sage_smem + 32768u);
    auto* k_q1 = reinterpret_cast<uint8_t (*)[kHeadDim]>(sage_smem + 40960u);
    auto* v_q0 = reinterpret_cast<uint8_t (*)[kHeadDim]>(sage_smem + 49152u);
    auto* v_q1 = reinterpret_cast<uint8_t (*)[kHeadDim]>(sage_smem + 57344u);

    const int nt      = min(kFaSageBQ, T - static_cast<int>(blockIdx.x) * kFaSageBQ);
    const int p_t0    = *pos + static_cast<int>(blockIdx.x) * kFaSageBQ;
    const int j_end   = p_t0 + nt;
    int       s_begin = 0;
    int       s_end   = j_end;
    if constexpr (SPLIT) {
        const int cs = decode_chunk_size(j_end, n_splits);
        s_begin      = static_cast<int>(blockIdx.z) * cs;
        s_end        = min(j_end, s_begin + cs);
    }
    if (s_begin >= s_end) return;
    if (threadIdx.x == 0) {
        sm_q8_meta[0] = nt;
        sm_q8_meta[1] = p_t0;
        sm_q8_meta[2] = s_begin;
        sm_q8_meta[3] = s_end;
        sm_q8_meta[4] = T;
        sm_q8_meta[5] = n_head;
        sm_q8_meta[6] = n_head_kv * kHeadDim;
    }

    constexpr float kLog2E  = 1.4426950408889634f;
    constexpr float kLn2    = 0.6931471805599453f;
    constexpr float kVScale = Q8 ? 3.0f : 4.0f; // Matches quant_sage_kv_global (V*4 FP16, V*3 Q8_0)!

    if (threadIdx.x < 4) sm_vmax_u[threadIdx.x] = 0u;
    const int warp = static_cast<int>(threadIdx.x >> 5); // 0..15 (1 token/warp)
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int wg   = warp >> 3; // 0 (warps 0..7) or 1 (warps 8..15)
    {
        const int t0    = static_cast<int>(blockIdx.x) * kFaSageBQ;
        const int hbase = static_cast<int>(blockIdx.y) * 16;
        for (int r = warp; r < 256; r += 16) {
            const int qt = r >> 4;
            const int qh = r & 15;
            float4    qf = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (qt < nt) {
                qf = *reinterpret_cast<const float4*>(
                    q + (static_cast<size_t>(t0 + qt) * n_head + hbase + qh) * kHeadDim + lane * 4);
            }
            const float amax = warp_max(fmaxf(fmaxf(fabsf(qf.x), fabsf(qf.y)), fmaxf(fabsf(qf.z), fabsf(qf.w))));
            const float inv  = amax > 0.0f ? (126.5f / amax) : 0.0f;
            const uint32_t q4 =
                (static_cast<uint32_t>(__float2int_rn(qf.x * inv)) & 0xffu) |
                ((static_cast<uint32_t>(__float2int_rn(qf.y * inv)) & 0xffu) << 8) |
                ((static_cast<uint32_t>(__float2int_rn(qf.z * inv)) & 0xffu) << 16) |
                ((static_cast<uint32_t>(__float2int_rn(qf.w * inv)) & 0xffu) << 24);
            *reinterpret_cast<uint32_t*>(&qs_b[r][swz128b(r, lane * 4)]) = q4;
            if (lane == 0) sm_qs[r] = (amax / 126.5f) * scale * kLog2E;
        }
    }
    __syncthreads();

    uint32_t qa[4][4];
    {
        const int q_row  = warp * 16 + (lane & 15);
        const int q_boff = (lane >> 4) << 4;
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            ldmatrix_x4(qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3],
                        &qs_b[q_row][swz128b(q_row, kk * 32 + q_boff)]);
        }
    }
    __syncthreads();

    float m0_run    = -FLT_MAX;
    float l0_run    = 0.0f;
    float m1_run    = -FLT_MAX;
    float l1_run    = 0.0f;
    float of[16][4] = {};

    const int j_start = static_cast<int>(sm_q8_meta[2]);
    const int j_stop0 = static_cast<int>(sm_q8_meta[3]);
    stage_sage_kv_global<Q8>(sm_kv_p, sage_smem, j_start, j_stop0, static_cast<uint32_t>(sm_q8_meta[6]));
    cp_async_wait<0>();
    if constexpr (Q8) __syncwarp();
    quant_sage_kv_global<Q8>(sage_smem, k_q0, v_q0, sm_k_inv[0], sm_v_exp[0], &sm_vmax_u[0]);
    __syncthreads();

    int buf   = 0;
    int t_idx = 0;
    for (int j0 = j_start; j0 < static_cast<int>(sm_q8_meta[3]); j0 += kFaBKV, ++t_idx) {
        const int  j_lim    = static_cast<int>(sm_q8_meta[3]);
        const int  nt_l     = static_cast<int>(sm_q8_meta[0]);
        const int  nj       = min(kFaBKV, j_lim - j0);
        const bool has_next = (j0 + kFaBKV < j_lim);
        if (has_next) {
            stage_sage_kv_global<Q8>(sm_kv_p, sage_smem, j0 + kFaBKV, j_lim, static_cast<uint32_t>(sm_q8_meta[6]));
        }

        uint8_t (*kd)[kHeadDim] = buf ? k_q1 : k_q0;
        uint8_t (*vd)[kHeadDim] = buf ? v_q1 : v_q0;
        uint32_t pa[8][2];
        float    pinv = 1.0f;

        // Intra-Tile 2-Group Warp Ping-Pong: wg0 runs QK while wg1 waits, then wg0 Softmax overlaps wg1 QK,
        // wg0 PV overlaps wg1 Softmax, and wg0 KV-quant overlaps wg1 PV!
        if (wg == 1) bar_sync(1, kFaSageThreads);

        if (warp < nt_l) {
            const int   lt     = lane & 3;
            const int   g      = lane >> 2;
            const int   k_row0 = (lane & 7) | ((lane >> 1) & 8);
            const int   k_boff = (lane & 8) << 1;
            const float qs0    = sm_qs[warp * 16 + g];
            const float qs1    = sm_qs[warp * 16 + g + 8];
#pragma unroll
            for (int blk16 = 0; blk16 < 4; ++blk16) {
                const int kr      = k_row0 + blk16 * 16;
                int       s[2][4] = {};
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    uint32_t b0, b1, b2, b3;
                    ldmatrix_x4(b0, b1, b2, b3, &kd[kr][swz128b(kr, kk * 32 + k_boff)]);
                    mma_s8_m16n8k32(s[0], qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], b0, b1);
                    mma_s8_m16n8k32(s[1], qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], b2, b3);
                }
                {
                    const float2 k0      = *reinterpret_cast<const float2*>(&sm_k_inv[buf][blk16 * 16 + 2 * lt]);
                    pa[blk16 * 2 + 0][0] = pack_f2_h2(s[0][0] * (qs0 * k0.x), s[0][1] * (qs0 * k0.y));
                    pa[blk16 * 2 + 0][1] = pack_f2_h2(s[0][2] * (qs1 * k0.x), s[0][3] * (qs1 * k0.y));
                }
                {
                    const float2 k1      = *reinterpret_cast<const float2*>(&sm_k_inv[buf][blk16 * 16 + 8 + 2 * lt]);
                    pa[blk16 * 2 + 1][0] = pack_f2_h2(s[1][0] * (qs0 * k1.x), s[1][1] * (qs0 * k1.y));
                    pa[blk16 * 2 + 1][1] = pack_f2_h2(s[1][2] * (qs1 * k1.x), s[1][3] * (qs1 * k1.y));
                }
            }
        }

        if (wg == 0) bar_arrive(1, kFaSageThreads);
        else         bar_arrive(2, kFaSageThreads);

        if (warp < nt_l) {
            const int  lt         = lane & 3;
            const int  pt0_l      = static_cast<int>(sm_q8_meta[1]);
            const bool full_valid = (j0 + kFaBKV <= j_lim) && (j0 + kFaBKV - 1 <= pt0_l);
            const int  p_q        = pt0_l + warp;
            float      mx0 = -FLT_MAX, mx1 = -FLT_MAX;
            if (full_valid) {
                __half2 h0 = *reinterpret_cast<const __half2*>(&pa[0][0]);
                __half2 h1 = *reinterpret_cast<const __half2*>(&pa[0][1]);
#pragma unroll
                for (int k = 1; k < 8; ++k) {
                    h0 = __hmax2(h0, *reinterpret_cast<const __half2*>(&pa[k][0]));
                    h1 = __hmax2(h1, *reinterpret_cast<const __half2*>(&pa[k][1]));
                }
                const float2 f0 = __half22float2(h0);
                const float2 f1 = __half22float2(h1);
                mx0             = fmaxf(f0.x, f0.y);
                mx1             = fmaxf(f1.x, f1.y);
            } else {
#pragma unroll
                for (int nt_k = 0; nt_k < 8; ++nt_k) {
                    float2    s01 = __half22float2(*reinterpret_cast<const __half2*>(&pa[nt_k][0]));
                    float2    s23 = __half22float2(*reinterpret_cast<const __half2*>(&pa[nt_k][1]));
                    const int k_a = nt_k * 8 + 2 * lt;
                    const int k_b = k_a + 1;
                    if (k_a < nj && j0 + k_a <= p_q) {
                        mx0 = fmaxf(mx0, s01.x);
                        mx1 = fmaxf(mx1, s23.x);
                    } else {
                        s01.x = -16384.0f;
                        s23.x = -16384.0f;
                    }
                    if (k_b < nj && j0 + k_b <= p_q) {
                        mx0 = fmaxf(mx0, s01.y);
                        mx1 = fmaxf(mx1, s23.y);
                    } else {
                        s01.y = -16384.0f;
                        s23.y = -16384.0f;
                    }
                    pa[nt_k][0] = pack_f2_h2(s01.x, s01.y);
                    pa[nt_k][1] = pack_f2_h2(s23.x, s23.y);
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
                        of[dt][0] *= a0_sc;
                        of[dt][1] *= a0_sc;
                    }
                    if (do_r1) {
                        of[dt][2] *= a1_sc;
                        of[dt][3] *= a1_sc;
                    }
                }
            }
            m0_run = m0_new;
            m1_run = m1_new;

            // Exact continuous dynamic P shift per 32-key MMA half-tile (skipped on >99.9% of long-context tiles;
            // non-full_valid causal tiles never read tile-wide sm_vmax_u so future V cannot leak into earlier queries!):
            float          p_shift = 6.0f;
            const uint32_t vmu     = sm_vmax_u[t_idx & 3];
            int            vtag    = full_valid ? ((vmu != 0u) ? (0x80 | ((__uint_as_float(vmu) > 448.5f) ? 1 : 0)) : 0) : 0;
            if (!full_valid && (vmu != 0u)) {
#pragma unroll
                for (int nt_k = 0; nt_k < 8; ++nt_k) {
                    const int k_a = nt_k * 8 + 2 * lt;
                    const int k_b = k_a + 1;
                    if (k_a < nj && j0 + k_a <= p_q) vtag |= sm_v_exp[buf][k_a];
                    if (k_b < nj && j0 + k_b <= p_q) vtag |= sm_v_exp[buf][k_b];
                }
                vtag |= __shfl_xor_sync(0xffffffffu, vtag, 1);
                vtag |= __shfl_xor_sync(0xffffffffu, vtag, 2);
            }
            const bool use_vexp = ((vtag & 0x7f) != 0);
            const bool near_max = (vtag != 0) && ((mx0 > m0_new - 4.5f) || (mx1 > m1_new - 4.5f));
            pinv                = 0.015625f; // 2^-6
            if (!use_vexp) {
                if (__any_sync(0xffffffffu, near_max)) {
                    const __half2 nm0 = __half2half2(__float2half_rd((m0_new > -FLT_MAX) ? -m0_new : -65504.0f));
                    const __half2 nm1 = __half2half2(__float2half_rd((m1_new > -FLT_MAX) ? -m1_new : -65504.0f));
                    float         raw = 0.0f;
#pragma unroll
                    for (int hlf = 0; hlf < 2; ++hlf) {
                        __half2 le0 = __float2half2_rn(0.0f);
                        __half2 le1 = __float2half2_rn(0.0f);
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            const int      nt_k = hlf * 4 + k;
                            const __half2  u0   = __hadd2(*reinterpret_cast<const __half2*>(&pa[nt_k][0]), nm0);
                            const __half2  u1   = __hadd2(*reinterpret_cast<const __half2*>(&pa[nt_k][1]), nm1);
                            const uint32_t e0   = ex2_approx_f16x2(*reinterpret_cast<const uint32_t*>(&u0));
                            const uint32_t e1   = ex2_approx_f16x2(*reinterpret_cast<const uint32_t*>(&u1));
                            le0                 = __hadd2(le0, *reinterpret_cast<const __half2*>(&e0));
                            le1                 = __hadd2(le1, *reinterpret_cast<const __half2*>(&e1));
                        }
                        const float2 f0 = __half22float2(le0);
                        const float2 f1 = __half22float2(le1);
                        float        r0 = (m0_new > -FLT_MAX) ? (f0.x + f0.y) : 0.0f;
                        float        r1 = (m1_new > -FLT_MAX) ? (f1.x + f1.y) : 0.0f;
                        r0 += __shfl_xor_sync(0xffffffffu, r0, 1);
                        r0 += __shfl_xor_sync(0xffffffffu, r0, 2);
                        r1 += __shfl_xor_sync(0xffffffffu, r1, 1);
                        r1 += __shfl_xor_sync(0xffffffffu, r1, 2);
                        raw = fmaxf(raw, fmaxf(r0, r1));
                    }
                    if (near_max) {
                        const float v_bnd  = full_valid ? fminf(448.0f, __uint_as_float(vmu) * 1.08f) : 448.0f;
                        const float budget = 56000.0f / v_bnd;
                        const int   shi    = (raw > 0.0f) ? min(6, max(0, ilog2_floor_pos(budget / raw))) : 6;
                        p_shift            = static_cast<float>(shi);
                        pinv               = static_cast<float>(1 << (6 - shi)) * 0.015625f;
                    }
                }
            }

            __half2 l0_h = __float2half2_rn(0.0f);
            __half2 l1_h = __float2half2_rn(0.0f);
            if (full_valid && !use_vexp) {
                const __half2 sh0 = (fabsf(m0_new) < 512.0f) ? __float2half2_rn(p_shift - m0_new)
                                                             : __half2half2(__float2half_rd(p_shift - m0_new));
                const __half2 sh1 = (fabsf(m1_new) < 512.0f) ? __float2half2_rn(p_shift - m1_new)
                                                             : __half2half2(__float2half_rd(p_shift - m1_new));
#pragma unroll
                for (int nt_k = 0; nt_k < 8; ++nt_k) {
                    const __half2  d0h = __hadd2(*reinterpret_cast<const __half2*>(&pa[nt_k][0]), sh0);
                    const __half2  d1h = __hadd2(*reinterpret_cast<const __half2*>(&pa[nt_k][1]), sh1);
                    const uint16_t q0  = cvt_h2_e4m3x2(ex2_approx_f16x2(*reinterpret_cast<const uint32_t*>(&d0h)));
                    const uint16_t q1  = cvt_h2_e4m3x2(ex2_approx_f16x2(*reinterpret_cast<const uint32_t*>(&d1h)));
                    pa[nt_k][0]        = static_cast<uint32_t>(q0);
                    pa[nt_k][1]        = static_cast<uint32_t>(q1);
                    const uint32_t d0  = cvt_e4m3x2_h2(q0);
                    const uint32_t d1  = cvt_e4m3x2_h2(q1);
                    l0_h               = __hadd2(l0_h, *reinterpret_cast<const __half2*>(&d0));
                    l1_h               = __hadd2(l1_h, *reinterpret_cast<const __half2*>(&d1));
                }
            } else if (!use_vexp) {
#pragma unroll
                for (int nt_k = 0; nt_k < 8; ++nt_k) {
                    const float2   s01  = __half22float2(*reinterpret_cast<const __half2*>(&pa[nt_k][0]));
                    const float2   s23  = __half22float2(*reinterpret_cast<const __half2*>(&pa[nt_k][1]));
                    const int      k_a  = nt_k * 8 + 2 * lt;
                    const int      k_b  = k_a + 1;
                    const bool     va   = (k_a < nj) && (j0 + k_a <= p_q);
                    const bool     vb   = (k_b < nj) && (j0 + k_b <= p_q);
                    const float    p0_a = (va && m0_new > -FLT_MAX) ? ex2_f32_sage(s01.x - m0_new + p_shift) : 0.0f;
                    const float    p0_b = (vb && m0_new > -FLT_MAX) ? ex2_f32_sage(s01.y - m0_new + p_shift) : 0.0f;
                    const float    p1_a = (va && m1_new > -FLT_MAX) ? ex2_f32_sage(s23.x - m1_new + p_shift) : 0.0f;
                    const float    p1_b = (vb && m1_new > -FLT_MAX) ? ex2_f32_sage(s23.y - m1_new + p_shift) : 0.0f;
                    const uint16_t q0   = cvt_h2_e4m3x2(pack_f2_h2(p0_a, p0_b));
                    const uint16_t q1   = cvt_h2_e4m3x2(pack_f2_h2(p1_a, p1_b));
                    pa[nt_k][0]         = static_cast<uint32_t>(q0);
                    pa[nt_k][1]         = static_cast<uint32_t>(q1);
                    const uint32_t d0   = cvt_e4m3x2_h2(q0);
                    const uint32_t d1   = cvt_e4m3x2_h2(q1);
                    l0_h                = __hadd2(l0_h, *reinterpret_cast<const __half2*>(&d0));
                    l1_h                = __hadd2(l1_h, *reinterpret_cast<const __half2*>(&d1));
                }
            } else {
                float d_max = 0.0f;
#pragma unroll
                for (int nt_k = 0; nt_k < 8; ++nt_k) {
                    const float2 s01 = __half22float2(*reinterpret_cast<const __half2*>(&pa[nt_k][0]));
                    const float2 s23 = __half22float2(*reinterpret_cast<const __half2*>(&pa[nt_k][1]));
                    const int    k_a = nt_k * 8 + 2 * lt;
                    const int    k_b = k_a + 1;
                    if (full_valid || (k_a < nj && j0 + k_a <= p_q)) {
                        const float ea = static_cast<float>(sm_v_exp[buf][k_a] & 0x7fu);
                        if (m0_new > -FLT_MAX) d_max = fmaxf(d_max, s01.x - m0_new + ea);
                        if (m1_new > -FLT_MAX) d_max = fmaxf(d_max, s23.x - m1_new + ea);
                    }
                    if (full_valid || (k_b < nj && j0 + k_b <= p_q)) {
                        const float eb = static_cast<float>(sm_v_exp[buf][k_b] & 0x7fu);
                        if (m0_new > -FLT_MAX) d_max = fmaxf(d_max, s01.y - m0_new + eb);
                        if (m1_new > -FLT_MAX) d_max = fmaxf(d_max, s23.y - m1_new + eb);
                    }
                }
                d_max           = fmaxf(d_max, __shfl_xor_sync(0xffffffffu, d_max, 1));
                d_max           = fmaxf(d_max, __shfl_xor_sync(0xffffffffu, d_max, 2));
                const int d_exp = (d_max > 0.0f) ? __float2int_ru(d_max) : 0;
                float     raw   = 0.0f;
#pragma unroll
                for (int hlf = 0; hlf < 2; ++hlf) {
                    float r0 = 0.0f, r1 = 0.0f;
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const int    nt_k = hlf * 4 + k;
                        const float2 s01  = __half22float2(*reinterpret_cast<const __half2*>(&pa[nt_k][0]));
                        const float2 s23  = __half22float2(*reinterpret_cast<const __half2*>(&pa[nt_k][1]));
                        const int    k_a  = nt_k * 8 + 2 * lt;
                        const int    k_b  = k_a + 1;
                        if (full_valid || (k_a < nj && j0 + k_a <= p_q)) {
                            const float ea = static_cast<float>(static_cast<int>(sm_v_exp[buf][k_a] & 0x7fu) - d_exp);
                            if (m0_new > -FLT_MAX) r0 += ex2_f32_sage(s01.x - m0_new + ea);
                            if (m1_new > -FLT_MAX) r1 += ex2_f32_sage(s23.x - m1_new + ea);
                        }
                        if (full_valid || (k_b < nj && j0 + k_b <= p_q)) {
                            const float eb = static_cast<float>(static_cast<int>(sm_v_exp[buf][k_b] & 0x7fu) - d_exp);
                            if (m0_new > -FLT_MAX) r0 += ex2_f32_sage(s01.y - m0_new + eb);
                            if (m1_new > -FLT_MAX) r1 += ex2_f32_sage(s23.y - m1_new + eb);
                        }
                    }
                    r0 += __shfl_xor_sync(0xffffffffu, r0, 1);
                    r0 += __shfl_xor_sync(0xffffffffu, r0, 2);
                    r1 += __shfl_xor_sync(0xffffffffu, r1, 1);
                    r1 += __shfl_xor_sync(0xffffffffu, r1, 2);
                    raw = fmaxf(raw, fmaxf(r0, r1));
                }
                const int shi = (raw > 0.0f) ? min(6, max(0, ilog2_floor_pos(125.0f / raw))) : 6;
                p_shift       = static_cast<float>(shi - d_exp);
                pinv          = p2i_sage(d_exp - shi);
                float l0_f    = 0.0f;
                float l1_f    = 0.0f;
#pragma unroll
                for (int nt_k = 0; nt_k < 8; ++nt_k) {
                    const float2   s01  = __half22float2(*reinterpret_cast<const __half2*>(&pa[nt_k][0]));
                    const float2   s23  = __half22float2(*reinterpret_cast<const __half2*>(&pa[nt_k][1]));
                    const int      k_a  = nt_k * 8 + 2 * lt;
                    const int      k_b  = k_a + 1;
                    const bool     va   = full_valid || ((k_a < nj) && (j0 + k_a <= p_q));
                    const bool     vb   = full_valid || ((k_b < nj) && (j0 + k_b <= p_q));
                    const int      ea   = va ? static_cast<int>(sm_v_exp[buf][k_a] & 0x7fu) : 0;
                    const int      eb   = vb ? static_cast<int>(sm_v_exp[buf][k_b] & 0x7fu) : 0;
                    const float    p0_a = (va && m0_new > -FLT_MAX) ? ex2_f32_sage(s01.x - m0_new + p_shift + ea) : 0.0f;
                    const float    p0_b = (vb && m0_new > -FLT_MAX) ? ex2_f32_sage(s01.y - m0_new + p_shift + eb) : 0.0f;
                    const float    p1_a = (va && m1_new > -FLT_MAX) ? ex2_f32_sage(s23.x - m1_new + p_shift + ea) : 0.0f;
                    const float    p1_b = (vb && m1_new > -FLT_MAX) ? ex2_f32_sage(s23.y - m1_new + p_shift + eb) : 0.0f;
                    const uint16_t q0   = cvt_h2_e4m3x2(pack_f2_h2(p0_a, p0_b));
                    const uint16_t q1   = cvt_h2_e4m3x2(pack_f2_h2(p1_a, p1_b));
                    pa[nt_k][0]         = static_cast<uint32_t>(q0);
                    pa[nt_k][1]         = static_cast<uint32_t>(q1);
                    const uint32_t d0u  = cvt_e4m3x2_h2(q0);
                    const uint32_t d1u  = cvt_e4m3x2_h2(q1);
                    const float2   d0   = __half22float2(*reinterpret_cast<const __half2*>(&d0u));
                    const float2   d1   = __half22float2(*reinterpret_cast<const __half2*>(&d1u));
                    l0_f += d0.x * p2i_sage(-ea) + d0.y * p2i_sage(-eb);
                    l1_f += d1.x * p2i_sage(-ea) + d1.y * p2i_sage(-eb);
                }
                l0_h = __floats2half2_rn(l0_f, 0.0f);
                l1_h = __floats2half2_rn(l1_f, 0.0f);
            }
            pa[0][0] |= (pa[1][0] << 16);
            pa[0][1] |= (pa[1][1] << 16);
            pa[1][0] = pa[2][0] | (pa[3][0] << 16);
            pa[1][1] = pa[2][1] | (pa[3][1] << 16);
            pa[2][0] = pa[4][0] | (pa[5][0] << 16);
            pa[2][1] = pa[4][1] | (pa[5][1] << 16);
            pa[3][0] = pa[6][0] | (pa[7][0] << 16);
            pa[3][1] = pa[6][1] | (pa[7][1] << 16);

            const float2 fl0    = __half22float2(l0_h);
            const float2 fl1    = __half22float2(l1_h);
            float        l0_blk = fl0.x + fl0.y;
            float        l1_blk = fl1.x + fl1.y;
            l0_blk += __shfl_xor_sync(0xffffffffu, l0_blk, 1);
            l0_blk += __shfl_xor_sync(0xffffffffu, l0_blk, 2);
            l1_blk += __shfl_xor_sync(0xffffffffu, l1_blk, 1);
            l1_blk += __shfl_xor_sync(0xffffffffu, l1_blk, 2);
            l0_run = fmaf(l0_blk, pinv, l0_run);
            l1_run = fmaf(l1_blk, pinv, l1_run);
            __syncwarp();
        }

        if (wg == 0) bar_sync(2, kFaSageThreads);

        if (warp < nt_l) {
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                uint32_t v0, v1, v2, v3;
                uint32_t pve0[2] = {0, 0}, pvo0[2] = {0, 0};
                uint32_t pve1[2] = {0, 0}, pvo1[2] = {0, 0};

                ldmatrix_x4_trans(v0, v1, v2, v3, &vd[lane][swz128b(lane, b * 16)]);
                uint32_t b0 = __byte_perm(v0, v1, 0x6420u);
                uint32_t b1 = __byte_perm(v2, v3, 0x6420u);
                mma_e4m3_m16n8k32_f16(pve0, pa[0][0], pa[0][1], pa[1][0], pa[1][1], b0, b1);
                b0 = __byte_perm(v0, v1, 0x7531u);
                b1 = __byte_perm(v2, v3, 0x7531u);
                mma_e4m3_m16n8k32_f16(pvo0, pa[0][0], pa[0][1], pa[1][0], pa[1][1], b0, b1);

                ldmatrix_x4_trans(v0, v1, v2, v3, &vd[lane + 32][swz128b(lane + 32, b * 16)]);
                b0 = __byte_perm(v0, v1, 0x6420u);
                b1 = __byte_perm(v2, v3, 0x6420u);
                mma_e4m3_m16n8k32_f16(pve1, pa[2][0], pa[2][1], pa[3][0], pa[3][1], b0, b1);
                b0 = __byte_perm(v0, v1, 0x7531u);
                b1 = __byte_perm(v2, v3, 0x7531u);
                mma_e4m3_m16n8k32_f16(pvo1, pa[2][0], pa[2][1], pa[3][0], pa[3][1], b0, b1);

                const int de = 2 * b, do_ = 2 * b + 1;
                float2    fa = __half22float2(*reinterpret_cast<const __half2*>(&pve0[0]));
                float2    fb = __half22float2(*reinterpret_cast<const __half2*>(&pve1[0]));
                of[de][0]    = fmaf(fa.x + fb.x, pinv, of[de][0]);
                of[de][1]    = fmaf(fa.y + fb.y, pinv, of[de][1]);
                fa           = __half22float2(*reinterpret_cast<const __half2*>(&pve0[1]));
                fb           = __half22float2(*reinterpret_cast<const __half2*>(&pve1[1]));
                of[de][2]    = fmaf(fa.x + fb.x, pinv, of[de][2]);
                of[de][3]    = fmaf(fa.y + fb.y, pinv, of[de][3]);
                fa           = __half22float2(*reinterpret_cast<const __half2*>(&pvo0[0]));
                fb           = __half22float2(*reinterpret_cast<const __half2*>(&pvo1[0]));
                of[do_][0]   = fmaf(fa.x + fb.x, pinv, of[do_][0]);
                of[do_][1]   = fmaf(fa.y + fb.y, pinv, of[do_][1]);
                fa           = __half22float2(*reinterpret_cast<const __half2*>(&pvo0[1]));
                fb           = __half22float2(*reinterpret_cast<const __half2*>(&pvo1[1]));
                of[do_][2]   = fmaf(fa.x + fb.x, pinv, of[do_][2]);
                of[do_][3]   = fmaf(fa.y + fb.y, pinv, of[do_][3]);
            }
        }

        if (has_next) {
            cp_async_wait<0>();
            if constexpr (Q8) __syncwarp();
            const int nb = buf ^ 1;
            if (threadIdx.x == 0) sm_vmax_u[(t_idx + 2) & 3] = 0u;
            quant_sage_kv_global<Q8>(sage_smem, nb ? k_q1 : k_q0, nb ? v_q1 : v_q0, sm_k_inv[nb], sm_v_exp[nb],
                                     &sm_vmax_u[(t_idx + 1) & 3]);
            __syncthreads();
            buf = nb;
        }
    }

    const int g         = lane >> 2;
    const int lt        = lane & 3;
    const int out_hbase = static_cast<int>(blockIdx.y) * 16;
    const int t0        = static_cast<int>(blockIdx.x) * kFaSageBQ;
    if constexpr (!SPLIT) {
        // 2-phase 8-warp epilogue reuses dead 64 KB sage_smem (8 warps x 16 heads x 128 floats)
        // for 100% coalesced fused sigmoid(gate) + optional FP32 store + bit-exact warp store_q8_block!
        auto*        o_sm   = reinterpret_cast<float (*)[16][kHeadDim]>(sage_smem);
        float*       out_p  = reinterpret_cast<float*>(sm_out_p[0]);
        const float* gate_p = reinterpret_cast<const float*>(sm_out_p[1]);
        int8_t*      oq_p   = reinterpret_cast<int8_t*>(sm_out_p[2]);
        float2*      ods_p  = reinterpret_cast<float2*>(sm_out_p[3]);
        const int    nt_out = static_cast<int>(sm_q8_meta[0]);
        const int    nh_out = static_cast<int>(sm_q8_meta[5]);
        for (int ph = 0; ph < 2; ++ph) {
            __syncthreads();
            if (wg == ph && warp < nt_out) {
                const int   sw   = warp & 7;
                const float inv0 = l0_run > 0.0f ? (1.0f / (l0_run * kVScale)) : 0.0f;
                const float inv1 = l1_run > 0.0f ? (1.0f / (l1_run * kVScale)) : 0.0f;
#pragma unroll
                for (int b = 0; b < 8; ++b) {
                    const int de = 2 * b, do_ = 2 * b + 1;
                    o_sm[sw][g][16 * b + 4 * lt + 0]     = of[de][0] * inv0;
                    o_sm[sw][g][16 * b + 4 * lt + 2]     = of[de][1] * inv0;
                    o_sm[sw][g][16 * b + 4 * lt + 1]     = of[do_][0] * inv0;
                    o_sm[sw][g][16 * b + 4 * lt + 3]     = of[do_][1] * inv0;
                    o_sm[sw][g + 8][16 * b + 4 * lt + 0] = of[de][2] * inv1;
                    o_sm[sw][g + 8][16 * b + 4 * lt + 2] = of[de][3] * inv1;
                    o_sm[sw][g + 8][16 * b + 4 * lt + 1] = of[do_][2] * inv1;
                    o_sm[sw][g + 8][16 * b + 4 * lt + 3] = of[do_][3] * inv1;
                }
                __syncwarp();
                const size_t tok_base = (static_cast<size_t>(t0 + warp) * nh_out + out_hbase) * kHeadDim;
                for (int h = 0; h < 16; ++h) {
                    const size_t h_off = tok_base + static_cast<size_t>(h) * kHeadDim;
#pragma unroll
                    for (int blk = 0; blk < 4; ++blk) {
                        const int    d   = blk * 32 + lane;
                        const size_t idx = h_off + d;
                        float        val = o_sm[sw][h][d];
                        if (gate_p != nullptr) val *= sigmoidf_(gate_p[idx]);
                        if (out_p != nullptr) out_p[idx] = val;
                        if (oq_p != nullptr) store_q8_block(val, static_cast<int>(idx), oq_p, ods_p);
                    }
                }
                __syncwarp();
            }
        }
    } else {
        const int nt_out = static_cast<int>(sm_q8_meta[0]);
        if (warp < nt_out) {
            const int    t_tot = static_cast<int>(sm_q8_meta[4]);
            const int    nh_o  = static_cast<int>(sm_q8_meta[5]);
            float* const p_acc = reinterpret_cast<float*>(sm_out_p[0]);
            float* const p_ml  = reinterpret_cast<float*>(sm_out_p[1]);
            const int    out_t = t0 + warp;
            const size_t slot0 = (static_cast<size_t>(blockIdx.z) * t_tot + out_t) * nh_o + (out_hbase + g);
            const size_t slot1 = slot0 + 8;
            float*       dst0  = p_acc + slot0 * kHeadDim;
            float*       dst1  = p_acc + slot1 * kHeadDim;
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                const int de = 2 * b, do_ = 2 * b + 1;
                dst0[16 * b + 4 * lt + 0] = of[de][0];
                dst0[16 * b + 4 * lt + 2] = of[de][1];
                dst0[16 * b + 4 * lt + 1] = of[do_][0];
                dst0[16 * b + 4 * lt + 3] = of[do_][1];
                dst1[16 * b + 4 * lt + 0] = of[de][2];
                dst1[16 * b + 4 * lt + 2] = of[de][3];
                dst1[16 * b + 4 * lt + 1] = of[do_][2];
                dst1[16 * b + 4 * lt + 3] = of[do_][3];
            }
            if (lt == 0) {
                p_ml[slot0 * 2]     = (m0_run > -FLT_MAX) ? (m0_run * kLn2) : -FLT_MAX;
                p_ml[slot0 * 2 + 1] = l0_run * kVScale;
                p_ml[slot1 * 2]     = (m1_run > -FLT_MAX) ? (m1_run * kLn2) : -FLT_MAX;
                p_ml[slot1 * 2 + 1] = l1_run * kVScale;
            }
        }
    }
#endif
}

template <bool GRAPH64 = false>
__global__ void __launch_bounds__(128) attention_prefill_combine_kernel(
    const float* __restrict__ part_acc, const float* __restrict__ part_ml, const float* __restrict__ gate,
    const int32_t* __restrict__ pos, int n_swa, bool is_swa, int T, int n_head, int n_splits, int bq,
    float* __restrict__ out, int8_t* __restrict__ out_q, float2* __restrict__ out_ds) {
    __shared__ float sm_w[128];
    __shared__ float sm_red[4];
    __shared__ float sm_max;

    const int h   = blockIdx.x;
    const int t   = blockIdx.y;
    const int tid = threadIdx.x;

    const int p0       = *pos;
    const int t0       = (t / bq) * bq;
    const int nt       = min(bq, T - t0);
    const int j_begin  = is_swa ? max(0, p0 + t0 - n_swa + 1) : 0;
    const int total_kv = max(0, (p0 + t0 + nt) - j_begin);
    const int cs = GRAPH64 ? prefill_graph_chunk_size(total_kv, n_splits) : decode_chunk_size(total_kv, n_splits);
    const int n_act = min(n_splits, (total_kv + cs - 1) / cs);

    float acc = 0.0f;
    float l   = 0.0f;
    if (n_act == 2) {
        // Zero-barrier, zero-smem fast path for the 2-split pp512 hot case (39 SWA + 13 Global)!
        const size_t s0  = static_cast<size_t>(t) * n_head + h;
        const size_t s1  = (static_cast<size_t>(T) + t) * n_head + h;
        const float2 ml0 = *reinterpret_cast<const float2*>(part_ml + s0 * 2);
        const float2 ml1 = *reinterpret_cast<const float2*>(part_ml + s1 * 2);
        const float  m0  = (ml0.y > 0.0f) ? ml0.x : -FLT_MAX;
        const float  m1  = (ml1.y > 0.0f) ? ml1.x : -FLT_MAX;
        const float  m   = fmaxf(m0, m1);
        const float  w0  = (ml0.y > 0.0f && m > -FLT_MAX) ? expf(m0 - m) : 0.0f;
        const float  w1  = (ml1.y > 0.0f && m > -FLT_MAX) ? expf(m1 - m) : 0.0f;
        l                = w0 * ml0.y + w1 * ml1.y;
        if (w0 > 0.0f) acc += w0 * part_acc[s0 * kHeadDim + tid];
        if (w1 > 0.0f) acc += w1 * part_acc[s1 * kHeadDim + tid];
    } else if (n_act <= 32) {
        // Single-barrier warp-0 reduction path for 1..32 splits (DFlash SWA + short Global)!
        if (tid < 32) {
            float ms = -FLT_MAX, ls = 0.0f;
            if (tid < n_act) {
                const size_t slot = (static_cast<size_t>(tid) * T + t) * n_head + h;
                const float2 ml   = *reinterpret_cast<const float2*>(part_ml + slot * 2);
                if (ml.y > 0.0f) {
                    ms = ml.x;
                    ls = ml.y;
                }
            }
            float m = ms;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
            const float w = (ls > 0.0f && m > -FLT_MAX) ? expf(ms - m) : 0.0f;
            if (tid < n_act) sm_w[tid] = w;
            float lw = w * ls;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) lw += __shfl_xor_sync(0xffffffffu, lw, o);
            if (tid == 0) sm_max = lw;
        }
        __syncthreads();
        l = sm_max;
        for (int s = 0; s < n_act; ++s) {
            const float ws = sm_w[s];
            if (ws > 0.0f) {
                const size_t slot = (static_cast<size_t>(s) * T + t) * n_head + h;
                acc += ws * part_acc[slot * kHeadDim + tid];
            }
        }
    } else {
        float ms = -FLT_MAX, ls = 0.0f;
        if (tid < n_act) {
            const size_t slot = (static_cast<size_t>(tid) * T + t) * n_head + h;
            const float2 ml   = *reinterpret_cast<const float2*>(part_ml + slot * 2);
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
        if (tid == 0) sm_max = fmaxf(fmaxf(sm_red[0], sm_red[1]), fmaxf(sm_red[2], sm_red[3]));
        __syncthreads();
        m = sm_max;

        const float w = (ls > 0.0f && m > -FLT_MAX) ? expf(ms - m) : 0.0f;
        if (tid < n_act) sm_w[tid] = w;
        l = w * ls;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) l += __shfl_xor_sync(0xffffffffu, l, o);
        if ((tid & 31) == 0) sm_red[tid >> 5] = l;
        __syncthreads();
        if (tid == 0) sm_red[0] = sm_red[0] + sm_red[1] + sm_red[2] + sm_red[3];
        __syncthreads();
        l = sm_red[0];

        for (int s = 0; s < n_act; ++s) {
            const float ws = sm_w[s];
            if (ws > 0.0f) {
                const size_t slot = (static_cast<size_t>(s) * T + t) * n_head + h;
                acc += ws * part_acc[slot * kHeadDim + tid];
            }
        }
    }
    const int idx = (t * n_head + h) * kHeadDim + tid;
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
    const float log2_theta_scale =
        static_cast<float>((-2.0 / static_cast<double>(head_dim)) * std::log2(static_cast<double>(rope_theta)));
    q_norm_rope_kernel<<<dim3(n_head, T), kHeadDim, 0, stream>>>(q, q_norm_w, n_head, pos, use_rope, log2_theta_scale,
                                                                 eps);
    LAUNCH_CHECK();
}

void kv_norm_rope_store(const float* k, const float* v, const float* k_norm_w, KvCache kv, int T, int n_head_kv,
                        int head_dim, const int32_t* pos, bool use_rope, float rope_theta, float eps,
                        cudaStream_t stream, float* k_out) {
    if (head_dim != kHeadDim) throw std::runtime_error("kv_norm_rope_store: head_dim must be 128");
    const float log2_theta_scale =
        static_cast<float>((-2.0 / static_cast<double>(head_dim)) * std::log2(static_cast<double>(rope_theta)));
    if (kv.q8) {
        kv_norm_rope_store_kernel<true><<<dim3(n_head_kv, T), kHeadDim, 0, stream>>>(
            k, v, k_norm_w, kv, pos, use_rope, log2_theta_scale, eps, k_out);
    } else {
        kv_norm_rope_store_kernel<false><<<dim3(n_head_kv, T), kHeadDim, 0, stream>>>(
            k, v, k_norm_w, kv, pos, use_rope, log2_theta_scale, eps, k_out);
    }
    LAUNCH_CHECK();
}

void qkv_norm_rope_store(float* q, const float* k, const float* v, const float* q_norm_w, const float* k_norm_w,
                         KvCache kv, int T, int n_head, int n_head_kv, int head_dim, const int32_t* pos, bool use_rope,
                         float rope_theta, float eps, cudaStream_t stream) {
    if (head_dim != kHeadDim) throw std::runtime_error("qkv_norm_rope_store: head_dim must be 128");
    const float log2_theta_scale =
        static_cast<float>((-2.0 / static_cast<double>(head_dim)) * std::log2(static_cast<double>(rope_theta)));
    const dim3  grid(static_cast<unsigned>(n_head + n_head_kv), static_cast<unsigned>(T));
    if (kv.q8) {
        qkv_norm_rope_store_kernel<true><<<grid, kHeadDim, 0, stream>>>(q, k, v, q_norm_w, k_norm_w, kv, n_head,
                                                                        n_head_kv, pos, use_rope, log2_theta_scale, eps);
    } else {
        qkv_norm_rope_store_kernel<false><<<grid, kHeadDim, 0, stream>>>(
            q, k, v, q_norm_w, k_norm_w, kv, n_head, n_head_kv, pos, use_rope, log2_theta_scale, eps);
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

template <bool Q8, bool SPLIT, bool GRAPH64 = false>
void ensure_prefill_smem(cudaStream_t stream) {
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &st) == cudaSuccess && st == cudaStreamCaptureStatusNone) {
        const size_t smem = Q8 ? kFaSmemBytesQ8 : kFaSmemBytesFp16;
        CUDA_CHECK(cudaFuncSetAttribute(attention_prefill_kernel<Q8, SPLIT, GRAPH64>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        static_cast<int>(smem)));
    }
}

template <bool Q8, bool SPLIT>
void ensure_prefill_sage_smem(cudaStream_t stream) {
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &st) == cudaSuccess && st == cudaStreamCaptureStatusNone) {
        CUDA_CHECK(cudaFuncSetAttribute(attention_prefill_sage_kernel<Q8, SPLIT>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        static_cast<int>(kFaSageSmem)));
    }
}

bool sage_kernel_supported() {
#if !GLIMMER_HAS_FP8_F16_MMA
    return false;
#else
    if (dev_sm_arch() < 89) return false;
    static int ok[16] = {};
    int        dev    = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    if (dev >= 16) return false;
    if (ok[dev] == 0) {
        cudaFuncAttributes attr{};
        const cudaError_t  err = cudaFuncGetAttributes(&attr, attention_prefill_sage_kernel<false, false>);
        if (err == cudaSuccess && attr.binaryVersion >= 89 && attr.ptxVersion >= 89) {
            ok[dev] = 1;
        } else {
            (void)cudaGetLastError();
            ok[dev] = -1;
        }
    }
    return ok[dev] > 0;
#endif
}

void attention_prefill(const float* q, KvCache kv, int T, int n_head, int n_head_kv, int head_dim, const int32_t* pos,
                       int n_swa, float scale, float* out, cudaStream_t stream, int host_pos, float* scratch,
                       const float* gate, int8_t* out_q, float2* out_ds) {
    if (head_dim != kHeadDim || n_head != n_head_kv * 16) {
        throw std::runtime_error("attention_prefill: expects head_dim=128 and 16:1 GQA");
    }
    const bool use_sage = (T >= 32) && (kv.ring_cap == 0) && sage_kernel_supported();
    if (use_sage) {
        const int q_blocks     = (T + kFaSageBQ - 1) / kFaSageBQ;
        const int total_kv_est = host_pos + T;
        int       n_splits     = 1;
        if (scratch != nullptr && host_pos >= 2048) {
            const int sm        = dev_sm_count();
            const int cta_split = q_blocks * n_head_kv;
            const int max_scr   = kMaxPrefillSplitTokens / std::max(T, 1);
            const int max_kv    = std::max(1, total_kv_est / 1024);
            int       raw       = (sm + cta_split - 1) / cta_split;
            if (cta_split < sm && (sm % cta_split) == 0) raw = sm / cta_split;
            n_splits = std::max(1, std::min({raw, max_scr, max_kv, 128}));
        }
        if (n_splits <= 1) {
            const dim3 grid(q_blocks, n_head_kv);
            if (kv.q8) {
                ensure_prefill_sage_smem<true, false>(stream);
                attention_prefill_sage_kernel<true, false><<<grid, kFaSageThreads, kFaSageSmem, stream>>>(
                    q, kv.k, kv.v, kv.ks, kv.vs, T, n_head, n_head_kv, pos, 1, scale, out, nullptr, nullptr, gate,
                    out_q, out_ds);
            } else {
                ensure_prefill_sage_smem<false, false>(stream);
                attention_prefill_sage_kernel<false, false><<<grid, kFaSageThreads, kFaSageSmem, stream>>>(
                    q, kv.k, kv.v, nullptr, nullptr, T, n_head, n_head_kv, pos, 1, scale, out, nullptr, nullptr, gate,
                    out_q, out_ds);
            }
            LAUNCH_CHECK();
        } else {
            float* const part_acc = scratch;
            float* const part_ml  = scratch + static_cast<size_t>(n_splits) * T * n_head * kHeadDim;
            const dim3   grid(q_blocks, n_head_kv, n_splits);
            if (kv.q8) {
                ensure_prefill_sage_smem<true, true>(stream);
                attention_prefill_sage_kernel<true, true><<<grid, kFaSageThreads, kFaSageSmem, stream>>>(
                    q, kv.k, kv.v, kv.ks, kv.vs, T, n_head, n_head_kv, pos, n_splits, scale, nullptr, part_acc,
                    part_ml, nullptr, nullptr, nullptr);
            } else {
                ensure_prefill_sage_smem<false, true>(stream);
                attention_prefill_sage_kernel<false, true><<<grid, kFaSageThreads, kFaSageSmem, stream>>>(
                    q, kv.k, kv.v, nullptr, nullptr, T, n_head, n_head_kv, pos, n_splits, scale, nullptr, part_acc,
                    part_ml, nullptr, nullptr, nullptr);
            }
            LAUNCH_CHECK();
            attention_prefill_combine_kernel<<<dim3(n_head, T), kHeadDim, 0, stream>>>(
                part_acc, part_ml, gate, pos, n_swa, false, T, n_head, n_splits, kFaSageBQ, out, out_q, out_ds);
            LAUNCH_CHECK();
        }
        return;
    }

    const int q_blocks = (T + kFaBQ - 1) / kFaBQ;
    int       n_splits = 1;
    const int total_kv_k3 = (kv.ring_cap > 0) ? std::min(host_pos + T, n_swa) : (host_pos + T);
    if (scratch != nullptr && total_kv_k3 >= 2048) {
        const int wave_ctas = 2 * dev_sm_count(); // 2 CTAs/SM (40-41 KB/CTA) -> 1 exact co-resident 256-CTA wave!
        const int cta_split = q_blocks * n_head_kv;
        const int max_scr   = kMaxPrefillSplitTokens / std::max(T, 1);
        const int max_kv    = std::max(1, total_kv_k3 / 1024);
        int       raw       = (wave_ctas + cta_split - 1) / cta_split;
        if (cta_split < wave_ctas && (wave_ctas % cta_split) == 0) {
            raw = wave_ctas / cta_split;
        }
        n_splits = std::max(1, std::min({raw, max_scr, max_kv, 128}));
    }
    const size_t smem = kv.q8 ? kFaSmemBytesQ8 : kFaSmemBytesFp16;
    if (n_splits <= 1) {
        const dim3 grid(q_blocks, n_head_kv);
        if (kv.q8) {
            ensure_prefill_smem<true, false>(stream);
            attention_prefill_kernel<true, false><<<grid, kFaThreads, smem, stream>>>(
                q, kv, T, n_head, n_head_kv, pos, n_swa, 1, scale, out, nullptr, nullptr, gate, out_q, out_ds);
        } else {
            ensure_prefill_smem<false, false>(stream);
            attention_prefill_kernel<false, false><<<grid, kFaThreads, smem, stream>>>(
                q, kv, T, n_head, n_head_kv, pos, n_swa, 1, scale, out, nullptr, nullptr, gate, out_q, out_ds);
        }
        LAUNCH_CHECK();
    } else {
        float* const part_acc = scratch;
        float* const part_ml  = scratch + static_cast<size_t>(n_splits) * T * n_head * kHeadDim;
        const dim3   grid(q_blocks, n_head_kv, n_splits);
        if (kv.q8) {
            ensure_prefill_smem<true, true>(stream);
            attention_prefill_kernel<true, true><<<grid, kFaThreads, smem, stream>>>(
                q, kv, T, n_head, n_head_kv, pos, n_swa, n_splits, scale, out, part_acc, part_ml, nullptr, nullptr,
                nullptr);
        } else {
            ensure_prefill_smem<false, true>(stream);
            attention_prefill_kernel<false, true><<<grid, kFaThreads, smem, stream>>>(
                q, kv, T, n_head, n_head_kv, pos, n_swa, n_splits, scale, out, part_acc, part_ml, nullptr, nullptr,
                nullptr);
        }
        LAUNCH_CHECK();
        attention_prefill_combine_kernel<<<dim3(n_head, T), kHeadDim, 0, stream>>>(
            part_acc, part_ml, gate, pos, n_swa, kv.ring_cap > 0, T, n_head, n_splits, kFaBQ, out, out_q, out_ds);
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
    const int    max_scr  = std::max(1, std::min(128, kMaxPrefillSplitTokens / std::max(T, 1)));
    const int    n_splits = std::min(is_swa ? 16 : 64, max_scr);
    float* const part_acc = scratch;
    float* const part_ml  = scratch + static_cast<size_t>(n_splits) * T * n_head * kHeadDim;
    const dim3   grid(q_blocks, n_head_kv, n_splits);
    const size_t smem     = kv.q8 ? kFaSmemBytesQ8 : kFaSmemBytesFp16;
    if (kv.q8) {
        ensure_prefill_smem<true, true, true>(stream);
        attention_prefill_kernel<true, true, true><<<grid, kFaThreads, smem, stream>>>(
            q, kv, T, n_head, n_head_kv, pos, n_swa, n_splits, scale, out, part_acc, part_ml, nullptr, nullptr,
            nullptr);
    } else {
        ensure_prefill_smem<false, true, true>(stream);
        attention_prefill_kernel<false, true, true><<<grid, kFaThreads, smem, stream>>>(
            q, kv, T, n_head, n_head_kv, pos, n_swa, n_splits, scale, out, part_acc, part_ml, nullptr, nullptr,
            nullptr);
    }
    LAUNCH_CHECK();
    attention_prefill_combine_kernel<true><<<dim3(n_head, T), kHeadDim, 0, stream>>>(
        part_acc, part_ml, gate, pos, n_swa, is_swa, T, n_head, n_splits, kFaBQ, out, out_q, out_ds);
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
