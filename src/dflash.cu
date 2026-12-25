#include "dflash.h"

#include "common.h"
#include "cuda_util.h"
#include "device.cuh"
#include "gguf.h"
#include "mmq.cuh"
#include "quant_dot.cuh"

#include <algorithm>
#include <cfloat>
#include <climits>
#include <cmath>
#include <stdexcept>

namespace glimmer {

namespace {

constexpr int kHeadDim   = 128;
constexpr int kTopkParts = 64;
constexpr int kMaxTopK   = 16;

// ---------------------------------------------------------------------------------------------
// NeoX RoPE (split-half pairs d, d + 64) + Per-Head RMSNorm for DFlash-2 (llama-model.cpp:3624)

// Fused single-launch Q + K NeoX RoPE + Per-Head RMSNorm for DFlash-2 (grid.x = n_head + n_head_kv, grid.y = B).
__global__ void __launch_bounds__(128) dflash_qk_norm_neox_rope_kernel(
    float* __restrict__ q, float* __restrict__ k, const float* __restrict__ qw, const float* __restrict__ kw,
    int n_head, int n_head_kv, const int32_t* __restrict__ pos, float theta_scale, float eps) {
    __shared__ float sm[128];
    __shared__ float scratch[4];
    const size_t     t      = blockIdx.y;
    const int        d      = threadIdx.x;
    const bool       is_q   = static_cast<int>(blockIdx.x) < n_head;
    const int        h      = is_q ? static_cast<int>(blockIdx.x) : (static_cast<int>(blockIdx.x) - n_head);
    const int        nh_cur = is_q ? n_head : n_head_kv;
    float*           vec    = (is_q ? q : k) + (t * nh_cur + h) * 128;
    const float*     w      = is_q ? qw : kw;
    const float      v      = vec[d];
    const float      ss     = block_sum(v * v, scratch);
    const float      scale  = rsqrtf(ss / 128.0f + eps);
    sm[d]                   = v * scale * w[d];
    __syncthreads();
    if (d < 64) {
        const float p     = static_cast<float>(*pos + static_cast<int>(t));
        const float angle = p * powf(theta_scale, static_cast<float>(d));
        float       s, c;
        __sincosf(angle, &s, &c);
        const float x0 = sm[d];
        const float x1 = sm[d + 64];
        vec[d]         = x0 * c - x1 * s;
        vec[d + 64]    = x0 * s + x1 * c;
    }
}

__global__ void __launch_bounds__(128) dflash_kv_norm_neox_rope_store_kernel(
    const float* __restrict__ k, const float* __restrict__ v, const float* __restrict__ w, KvCache kv,
    const int32_t* __restrict__ pos, float theta_scale, float eps, const uint8_t* __restrict__ d_accepted = nullptr) {
    const size_t t = blockIdx.y;
    if (d_accepted != nullptr) {
        for (size_t i = 0; i < t; ++i) {
            if (d_accepted[i] == 0) return;
        }
    }
    __shared__ float ks[128];
    __shared__ float scratch[4];
    const int        kvh    = blockIdx.x;
    const int        d      = threadIdx.x;
    const size_t     width  = static_cast<size_t>(gridDim.x) * 128;
    const size_t     in_off = t * width + static_cast<size_t>(kvh) * 128 + d;
    const float      kin    = k[in_off];
    const float      ss     = block_sum(kin * kin, scratch);
    const float      scale  = rsqrtf(ss / 128.0f + eps);
    ks[d]                   = kin * scale * w[d];
    __syncthreads();
    const int p = *pos + static_cast<int>(t);
    if (d < 64) {
        const float angle = static_cast<float>(p) * powf(theta_scale, static_cast<float>(d));
        float       s, c;
        __sincosf(angle, &s, &c);
        const float x0 = ks[d];
        const float x1 = ks[d + 64];
        ks[d]          = x0 * c - x1 * s;
        ks[d + 64]     = x0 * s + x1 * c;
    }
    __syncthreads();
    const size_t cell = static_cast<size_t>(p & (kv.ring_cap - 1));
    const size_t dst  = cell * width + static_cast<size_t>(kvh) * 128 + d;
    static_cast<__half*>(kv.k)[dst] = __float2half(ks[d]);
    static_cast<__half*>(kv.v)[dst] = __float2half(v[in_off]);
}

struct DFlashKv5Meta {
    const float* k_norm[5] = {};
    __half*      kv_k[5]   = {};
    __half*      kv_v[5]   = {};
    int          ring_cap  = 0;
};

// Fused 5-layer K RMSNorm + NeoX RoPE + FP16 KV Ring Store for DFlash-2 inject_dev (1 launch instead of 5!).
__global__ void __launch_bounds__(128) dflash_kv5_norm_neox_rope_store_kernel(
    const float* __restrict__ kv_all, int T, DFlashKv5Meta meta, const int32_t* __restrict__ pos, float theta_scale,
    float eps, const uint8_t* __restrict__ d_accepted = nullptr) {
    const size_t t = blockIdx.y;
    if (d_accepted != nullptr) {
        for (size_t i = 0; i < t; ++i) {
            if (d_accepted[i] == 0) return;
        }
    }
    __shared__ float ks[128];
    __shared__ float scratch[4];
    const int        kvh       = blockIdx.x;
    const int        il        = blockIdx.z;
    const int        d         = threadIdx.x;
    const size_t     width     = static_cast<size_t>(gridDim.x) * 128;
    const size_t     mat_elems = static_cast<size_t>(T) * width;
    const float*     k         = kv_all + static_cast<size_t>(2 * il + 0) * mat_elems;
    const float*     v         = kv_all + static_cast<size_t>(2 * il + 1) * mat_elems;
    const float*     w         = meta.k_norm[0];
    __half*          dst_k     = meta.kv_k[0];
    __half*          dst_v     = meta.kv_v[0];
#pragma unroll
    for (int j = 1; j < 5; ++j) {
        if (il == j) {
            w     = meta.k_norm[j];
            dst_k = meta.kv_k[j];
            dst_v = meta.kv_v[j];
        }
    }
    const size_t     in_off    = t * width + static_cast<size_t>(kvh) * 128 + d;
    const float      kin       = k[in_off];
    const float      ss        = block_sum(kin * kin, scratch);
    const float      scale     = rsqrtf(ss / 128.0f + eps);
    ks[d]                      = kin * scale * w[d];
    __syncthreads();
    const int p = *pos + static_cast<int>(t);
    if (d < 64) {
        const float angle = static_cast<float>(p) * powf(theta_scale, static_cast<float>(d));
        float       s, c;
        __sincosf(angle, &s, &c);
        const float x0 = ks[d];
        const float x1 = ks[d + 64];
        ks[d]          = x0 * c - x1 * s;
        ks[d + 64]     = x0 * s + x1 * c;
    }
    __syncthreads();
    const size_t cell = static_cast<size_t>(p & (meta.ring_cap - 1));
    const size_t dst  = cell * width + static_cast<size_t>(kvh) * 128 + d;
    dst_k[dst]        = __float2half(ks[d]);
    dst_v[dst]        = __float2half(v[in_off]);
}

// Fused deterministic Split-K reduction + RMSNorm + Q8 (+ optional FP32/BF16) for DFlash-2 enc_output_norm!
__global__ void __launch_bounds__(256) dflash_rms_norm_splitk_q8_kernel(
    const float* __restrict__ x, int sk, size_t sk_stride, const float* __restrict__ w, float* __restrict__ y, int E,
    float eps, int8_t* __restrict__ q, float2* __restrict__ ds, __nv_bfloat16* __restrict__ y_bf16) {
    extern __shared__ float sm_x[];
    __shared__ float        scratch[8];
    const size_t            base = static_cast<size_t>(blockIdx.x) * E;
    const float*            xg   = x + base;
    float*                  yg   = (y != nullptr) ? (y + base) : nullptr;
    __nv_bfloat16*          bg   = (y_bf16 != nullptr) ? (y_bf16 + base) : nullptr;
    float                   ss   = 0.0f;
    for (int e = threadIdx.x; e < E; e += 256) {
        float v = xg[e];
        for (int k = 1; k < sk; ++k) v += xg[e + static_cast<size_t>(k) * sk_stride];
        sm_x[e] = v;
        ss += v * v;
    }
    ss                = block_sum(ss, scratch);
    const float scale = rsqrtf(ss / static_cast<float>(E) + eps);
    const int   warp  = threadIdx.x >> 5;
    const int   lane  = threadIdx.x & 31;
    int8_t*     qg    = q + base;
    float2*     dsg   = ds + base / 32;
    for (int blk = warp; blk < E / 32; blk += 8) {
        const int   e = blk * 32 + lane;
        const float v = sm_x[e] * scale * w[e];
        if (yg != nullptr) yg[e] = v;
        if (bg != nullptr) bg[e] = __float2bfloat16_rn(v);
        store_q8_block(v, e, qg, dsg);
    }
}

// ---------------------------------------------------------------------------------------------
// DFlash-2 Fused Dynamic 2-Tap Causal Depthwise Conv (exact port of dflash2.cpp:build_dflash2_conv)
//
// hidden:  [B, E]
// dynamic: [B, 2 (side), 2 (tap), n_groups]
// base:    [2 (side), 2 (tap), E]
// side=0:  writes out[B, E] + quantizes to (out_q, out_ds)
// side=1:  adds result in-place into res[B, E] (residual connection)

__global__ void __launch_bounds__(256) dflash2_conv_q8_kernel(
    const float* __restrict__ hidden, const float* __restrict__ dynamic, const float* __restrict__ base, int side,
    int B, int E, int group_size, int n_groups, float* __restrict__ out, int8_t* __restrict__ out_q,
    float2* __restrict__ out_ds) {
    const int t      = blockIdx.x;
    const int warp   = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int nwarps = blockDim.x >> 5;
    if (t >= B) return;

    const float*  h_cur  = hidden + static_cast<size_t>(t) * E;
    const float*  h_prev = t > 0 ? (hidden + static_cast<size_t>(t - 1) * E) : nullptr;
    const float*  d0     = dynamic + (static_cast<size_t>(t) * 4 + side * 2 + 0) * n_groups;
    const float*  d1     = dynamic + (static_cast<size_t>(t) * 4 + side * 2 + 1) * n_groups;
    const float*  b0     = base + (static_cast<size_t>(side) * 2 + 0) * E;
    const float*  b1     = base + (static_cast<size_t>(side) * 2 + 1) * E;
    float*        og     = (out != nullptr) ? (out + static_cast<size_t>(t) * E) : nullptr;
    int8_t*       qg     = out_q + static_cast<size_t>(t) * E;
    float2*       dsg    = out_ds + static_cast<size_t>(t) * (E / 32);

    for (int blk = warp; blk < E / 32; blk += nwarps) {
        const int   e   = blk * 32 + lane;
        const int   grp = e / group_size;
        float       val = (d0[grp] + b0[e]) * h_cur[e];
        if (h_prev != nullptr) val += (d1[grp] + b1[e]) * h_prev[e];
        if (og != nullptr) og[e] = val;
        store_q8_block(val, e, qg, dsg);
    }
}

__global__ void __launch_bounds__(256) dflash2_conv_add_kernel(
    const float* __restrict__ hidden, int sk, size_t sk_stride, const float* __restrict__ dynamic,
    const float* __restrict__ base, int side, int B, int E, int group_size, int n_groups, float* __restrict__ res) {
    const int t = blockIdx.x;
    if (t >= B) return;
    const float* h_cur  = hidden + static_cast<size_t>(t) * E;
    const float* h_prev = t > 0 ? (hidden + static_cast<size_t>(t - 1) * E) : nullptr;
    const float* d0     = dynamic + (static_cast<size_t>(t) * 4 + side * 2 + 0) * n_groups;
    const float* d1     = dynamic + (static_cast<size_t>(t) * 4 + side * 2 + 1) * n_groups;
    const float* b0     = base + (static_cast<size_t>(side) * 2 + 0) * E;
    const float* b1     = base + (static_cast<size_t>(side) * 2 + 1) * E;
    float*       rg     = res + static_cast<size_t>(t) * E;

    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        const int grp = e / group_size;
        float     h0  = h_cur[e];
        for (int k = 1; k < sk; ++k) h0 += h_cur[e + static_cast<size_t>(k) * sk_stride];
        float val = (d0[grp] + b0[e]) * h0;
        if (h_prev != nullptr) {
            float hp = h_prev[e];
            for (int k = 1; k < sk; ++k) hp += h_prev[e + static_cast<size_t>(k) * sk_stride];
            val += (d1[grp] + b1[e]) * hp;
        }
        rg[e] += val;
    }
}

// ---------------------------------------------------------------------------------------------
// DFlash-2 Non-Causal SWA-2048 4:1 GQA Attention + Fused Q8 Quantize
//
// Grid: (n_head_kv=8, B=16) = 128 blocks (1 block/SM on RTX 4090!).
// Block: 128 threads = 4 warps (1 warp per Q head of the 4:1 GQA group!).
// Each block streams K/V tiles [32, 128] from committed SWA ring [max(0, p_q - n_swa + 1) .. pos0 - 1]
// PLUS the B draft block keys/values k_blk[0..B-1], v_blk[0..B-1] (non-causal: all B see all B!).

constexpr int kDfTileK = 32;
constexpr int kDfPad   = kHeadDim + 8;

__global__ void __launch_bounds__(128) dflash_noncausal_swa_attn_kernel(
    const float* __restrict__ q, KvCache kv, const float* __restrict__ k_blk, const float* __restrict__ v_blk,
    int B, int n_head, int n_head_kv, const int32_t* __restrict__ pos0_ptr, int n_swa, float scale,
    float* __restrict__ out, int8_t* __restrict__ out_q, float2* __restrict__ out_ds) {
    __shared__ __align__(16) __half ks[kDfTileK][kDfPad];
    __shared__ __align__(16) __half vs[kDfTileK][kDfPad];

    const int kvh    = blockIdx.x; // 0..7
    const int qt     = blockIdx.y; // 0..B-1
    const int warp   = threadIdx.x >> 5; // 0..3 -> 4 Q heads per KV head!
    const int lane   = threadIdx.x & 31; // 0..31 -> 4 dims/lane!
    const int h      = kvh * 4 + warp;
    const int pos0   = *pos0_ptr;
    const int p_q    = pos0 + qt;

    const float4 qv = *reinterpret_cast<const float4*>(q + (static_cast<size_t>(qt) * n_head + h) * kHeadDim + lane * 4);
    float        m  = -FLT_MAX;
    float        l  = 0.0f;
    float4       ov = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    const int    ctx_beg = max(0, p_q - n_swa + 1);
    const int    ctx_end = pos0; // exclusive: committed context positions [ctx_beg .. pos0 - 1]
    const int    n_ctx   = max(0, ctx_end - ctx_beg);
    const int    n_tot   = n_ctx + B;
    const size_t stride  = static_cast<size_t>(n_head_kv) * kHeadDim;
    const size_t koff    = static_cast<size_t>(kvh) * kHeadDim;
    const int    rmask   = kv.ring_cap - 1;

    for (int j0 = 0; j0 < n_tot; j0 += kDfTileK) {
        const int nj = min(kDfTileK, n_tot - j0);

        // Cooperatively load K & V [nj][128] into shared memory (128 threads, 4 passes of 16B for FP16)
        for (int i = threadIdx.x; i < nj * (kHeadDim / 8); i += 128) {
            const int j    = i >> 4;
            const int part = i & 15;
            const int idx  = j0 + j;
            uint4     kv_k, kv_v;
            if (idx < n_ctx) {
                const int    p_k  = ctx_beg + idx;
                const size_t cell = static_cast<size_t>(p_k & rmask);
                const size_t src  = cell * stride + koff + part * 8;
                kv_k              = *reinterpret_cast<const uint4*>(static_cast<const __half*>(kv.k) + src);
                kv_v              = *reinterpret_cast<const uint4*>(static_cast<const __half*>(kv.v) + src);
            } else {
                const int    bt  = idx - n_ctx;
                const size_t src = static_cast<size_t>(bt) * stride + koff + part * 8;
                const float4 ka  = *reinterpret_cast<const float4*>(k_blk + src);
                const float4 kb  = *reinterpret_cast<const float4*>(k_blk + src + 4);
                const float4 va  = *reinterpret_cast<const float4*>(v_blk + src);
                const float4 vb  = *reinterpret_cast<const float4*>(v_blk + src + 4);
                __half2*     kh  = reinterpret_cast<__half2*>(&kv_k);
                __half2*     vh  = reinterpret_cast<__half2*>(&kv_v);
                kh[0] = __floats2half2_rn(ka.x, ka.y);
                kh[1] = __floats2half2_rn(ka.z, ka.w);
                kh[2] = __floats2half2_rn(kb.x, kb.y);
                kh[3] = __floats2half2_rn(kb.z, kb.w);
                vh[0] = __floats2half2_rn(va.x, va.y);
                vh[1] = __floats2half2_rn(va.z, va.w);
                vh[2] = __floats2half2_rn(vb.x, vb.y);
                vh[3] = __floats2half2_rn(vb.z, vb.w);
            }
            *reinterpret_cast<uint4*>(&ks[j][part * 8]) = kv_k;
            *reinterpret_cast<uint4*>(&vs[j][part * 8]) = kv_v;
        }
        __syncthreads();

        for (int j = 0; j < nj; ++j) {
            const uint2    kraw = *reinterpret_cast<const uint2*>(&ks[j][lane * 4]);
            const __half2* kh2  = reinterpret_cast<const __half2*>(&kraw);
            const float2   ka   = __half22float2(kh2[0]);
            const float2   kb   = __half22float2(kh2[1]);
            const float    s    = warp_sum(qv.x * ka.x + qv.y * ka.y + qv.z * kb.x + qv.w * kb.y) * scale;

            const uint2    vraw = *reinterpret_cast<const uint2*>(&vs[j][lane * 4]);
            const __half2* vh2  = reinterpret_cast<const __half2*>(&vraw);
            const float2   va   = __half22float2(vh2[0]);
            const float2   vb   = __half22float2(vh2[1]);

            const float m_n = fmaxf(m, s);
            const float a   = expf(m - m_n);
            const float pw  = expf(s - m_n);
            ov.x            = ov.x * a + pw * va.x;
            ov.y            = ov.y * a + pw * va.y;
            ov.z            = ov.z * a + pw * vb.x;
            ov.w            = ov.w * a + pw * vb.y;
            l               = l * a + pw;
            m               = m_n;
        }
        __syncthreads();
    }

    const float  inv   = l > 0.0f ? (1.0f / l) : 0.0f;
    const size_t hbase = (static_cast<size_t>(qt) * n_head + h) * kHeadDim;
    const float4 res   = make_float4(ov.x * inv, ov.y * inv, ov.z * inv, ov.w * inv);
    if (out != nullptr) *reinterpret_cast<float4*>(out + hbase + lane * 4) = res;

    // Also store directly into q8 (4 contiguous dims per lane -> rearrange via shared memory [4][128] so each warp
    // quantizes contiguous 32-element blocks!).
    __shared__ float sm_out[4][128];
    *reinterpret_cast<float4*>(&sm_out[warp][lane * 4]) = res;
    __syncwarp();
    for (int sub = 0; sub < 4; ++sub) {
        const int d = sub * 32 + lane;
        store_q8_block(sm_out[warp][d], static_cast<int>(hbase) + d, out_q, out_ds);
    }
}

// Tensor-Core Split-KV Non-Causal SWA-2048 4:1 GQA Attention for DFlash-2 (B <= 16 -> 64 Q rows/kvh, 7.7x faster at >=2K!).
constexpr int kDfAttnSplits = 16;

__device__ __forceinline__ int df_swz128(int row, int col) {
    return col ^ ((row & 7) << 3);
}

__device__ __forceinline__ void df_ldmatrix_x4(uint32_t& d0, uint32_t& d1, uint32_t& d2, uint32_t& d3,
                                               const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                 : "r"(addr));
}

__device__ __forceinline__ void df_ldmatrix_x4_trans(uint32_t& d0, uint32_t& d1, uint32_t& d2, uint32_t& d3,
                                                     const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                 : "r"(addr));
}

__device__ __forceinline__ void df_mma_f16_m16n8k16(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__global__ void __launch_bounds__(128, 2) dflash_noncausal_swa_attn_tc_split_kernel(
    const float* __restrict__ q, KvCache kv, const float* __restrict__ k_blk, const float* __restrict__ v_blk, int B,
    int n_head, int n_head_kv, const int32_t* __restrict__ pos0_ptr, int n_swa, int n_splits, float scale,
    float* __restrict__ part_acc, float* __restrict__ part_ml) {
    __shared__ __align__(16) __half qs[64][kHeadDim]; // 16 KB (B<=16 x 4 GQA heads)
    __shared__ __align__(16) __half ks[32][kHeadDim]; //  8 KB
    __shared__ __align__(16) __half vs[32][kHeadDim]; //  8 KB (32 KB total, STACK:0!)

    const int kvh     = blockIdx.x;
    const int split   = blockIdx.y;
    const int pos0    = *pos0_ptr;
    const int ctx_beg = max(0, pos0 - n_swa + 1);
    const int n_ctx   = max(0, pos0 - ctx_beg);
    const int n_tot   = n_ctx + B;
    const int cs      = max(32, ((n_tot + n_splits - 1) / n_splits + 31) & ~31);
    const int s0      = split * cs;
    if (s0 >= n_tot) return;
    const int s1 = min(n_tot, s0 + cs);

    constexpr float kLog2E = 1.4426950408889634f;
    constexpr float kLn2   = 0.6931471805599453f;
    const float     q_pre  = scale * kLog2E;

    for (int i = threadIdx.x; i < 64 * (kHeadDim / 2); i += 128) {
        const int r  = i >> 6;
        const int w  = i & 63;
        const int qt = r >> 2;
        const int qh = (kvh << 2) + (r & 3);
        __half2   h2 = __floats2half2_rn(0.0f, 0.0f);
        if (qt < B) {
            const float2 qf =
                *reinterpret_cast<const float2*>(q + (static_cast<size_t>(qt) * n_head + qh) * kHeadDim + 2 * w);
            h2 = __floats2half2_rn(qf.x * q_pre, qf.y * q_pre);
        }
        *reinterpret_cast<__half2*>(&qs[r][df_swz128(r, 2 * w)]) = h2;
    }
    __syncthreads();

    const int           warp      = threadIdx.x >> 5;
    const int           lane      = threadIdx.x & 31;
    const int           g         = lane >> 2;
    const int           lt        = lane & 3;
    const int           r0        = warp * 16 + g;
    const int           r1        = r0 + 8;
    const int           p_q0      = pos0 + (r0 >> 2);
    const int           p_q1      = pos0 + (r1 >> 2);
    const int           q_row     = warp * 16 + (lane & 15);
    const int           q_col_off = (lane >> 4) << 3;
    const int           k_row0    = (lane & 7) | ((lane >> 1) & 8);
    const int           k_col_off = lane & 8;
    const size_t        stride    = static_cast<size_t>(n_head_kv) * kHeadDim;
    const size_t        koff      = static_cast<size_t>(kvh) * kHeadDim;
    const int           rmask     = kv.ring_cap - 1;
    const __half* const k_base    = static_cast<const __half*>(kv.k);
    const __half* const v_base    = static_cast<const __half*>(kv.v);

    float m0_run = -FLT_MAX, l0_run = 0.0f;
    float m1_run = -FLT_MAX, l1_run = 0.0f;
    float oa[16][4] = {};

    for (int j0 = s0; j0 < s1; j0 += 32) {
        const int nj = min(32, s1 - j0);
        for (int pass = 0; pass < 4; ++pass) {
            const int i    = pass * 128 + static_cast<int>(threadIdx.x);
            const int j    = i >> 4;
            const int part = i & 15;
            const int scol = df_swz128(j, part * 8);
            const int idx  = j0 + j;
            if (j < nj && idx < n_ctx) {
                const size_t src = static_cast<size_t>((ctx_beg + idx) & rmask) * stride + koff + part * 8;
                mmq::cp_async16_uncond(&ks[j][scol], k_base + src);
                mmq::cp_async16_uncond(&vs[j][scol], v_base + src);
            } else {
                uint4 kk = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
                if (j < nj) {
                    const size_t src = static_cast<size_t>(idx - n_ctx) * stride + koff + part * 8;
                    const float4 ka  = *reinterpret_cast<const float4*>(k_blk + src);
                    const float4 kb  = *reinterpret_cast<const float4*>(k_blk + src + 4);
                    const float4 va  = *reinterpret_cast<const float4*>(v_blk + src);
                    const float4 vb  = *reinterpret_cast<const float4*>(v_blk + src + 4);
                    __half2*     kh  = reinterpret_cast<__half2*>(&kk);
                    __half2*     vh  = reinterpret_cast<__half2*>(&vv);
                    kh[0]            = __floats2half2_rn(ka.x, ka.y);
                    kh[1]            = __floats2half2_rn(ka.z, ka.w);
                    kh[2]            = __floats2half2_rn(kb.x, kb.y);
                    kh[3]            = __floats2half2_rn(kb.z, kb.w);
                    vh[0]            = __floats2half2_rn(va.x, va.y);
                    vh[1]            = __floats2half2_rn(va.z, va.w);
                    vh[2]            = __floats2half2_rn(vb.x, vb.y);
                    vh[3]            = __floats2half2_rn(vb.z, vb.w);
                }
                *reinterpret_cast<uint4*>(&ks[j][scol]) = kk;
                *reinterpret_cast<uint4*>(&vs[j][scol]) = vv;
            }
        }
        mmq::cp_async_commit();
        mmq::cp_async_wait<0>();
        __syncthreads();

        float sc[4][4] = {};
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            const int kd = kk * 16;
            uint32_t  a0, a1, a2, a3, b0, b1, b2, b3;
            df_ldmatrix_x4(a0, a1, a2, a3, &qs[q_row][df_swz128(q_row, kd + q_col_off)]);
            df_ldmatrix_x4(b0, b1, b2, b3, &ks[k_row0][df_swz128(k_row0, kd + k_col_off)]);
            df_mma_f16_m16n8k16(sc[0], a0, a1, a2, a3, b0, b1);
            df_mma_f16_m16n8k16(sc[1], a0, a1, a2, a3, b2, b3);
            df_ldmatrix_x4(b0, b1, b2, b3, &ks[k_row0 + 16][df_swz128(k_row0 + 16, kd + k_col_off)]);
            df_mma_f16_m16n8k16(sc[2], a0, a1, a2, a3, b0, b1);
            df_mma_f16_m16n8k16(sc[3], a0, a1, a2, a3, b2, b3);
        }

        float mx0 = -FLT_MAX, mx1 = -FLT_MAX;
#pragma unroll
        for (int nk = 0; nk < 4; ++nk) {
            const int  ka  = nk * 8 + 2 * lt;
            const int  kb  = ka + 1;
            const int  ia  = j0 + ka;
            const int  ib  = j0 + kb;
            const bool va0 = (ka < nj) && (ia >= n_ctx || (p_q0 - (ctx_beg + ia) < n_swa));
            const bool vb0 = (kb < nj) && (ib >= n_ctx || (p_q0 - (ctx_beg + ib) < n_swa));
            const bool va1 = (ka < nj) && (ia >= n_ctx || (p_q1 - (ctx_beg + ia) < n_swa));
            const bool vb1 = (kb < nj) && (ib >= n_ctx || (p_q1 - (ctx_beg + ib) < n_swa));
            sc[nk][0]      = va0 ? sc[nk][0] : -FLT_MAX;
            sc[nk][1]      = vb0 ? sc[nk][1] : -FLT_MAX;
            sc[nk][2]      = va1 ? sc[nk][2] : -FLT_MAX;
            sc[nk][3]      = vb1 ? sc[nk][3] : -FLT_MAX;
            mx0            = fmaxf(mx0, fmaxf(sc[nk][0], sc[nk][1]));
            mx1            = fmaxf(mx1, fmaxf(sc[nk][2], sc[nk][3]));
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));

        const float m0_new = fmaxf(m0_run, mx0);
        const float m1_new = fmaxf(m1_run, mx1);
        const float a0_sc  = (m0_run > -FLT_MAX && m0_new > -FLT_MAX) ? exp2f(m0_run - m0_new) : 0.0f;
        const float a1_sc  = (m1_run > -FLT_MAX && m1_new > -FLT_MAX) ? exp2f(m1_run - m1_new) : 0.0f;
        l0_run *= a0_sc;
        l1_run *= a1_sc;
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            oa[dt][0] *= a0_sc;
            oa[dt][1] *= a0_sc;
            oa[dt][2] *= a1_sc;
            oa[dt][3] *= a1_sc;
        }
        m0_run = m0_new;
        m1_run = m1_new;

        uint32_t pa[4][2];
        float    l0_b = 0.0f, l1_b = 0.0f;
#pragma unroll
        for (int nk = 0; nk < 4; ++nk) {
            const float   p0a = (sc[nk][0] > -FLT_MAX && m0_new > -FLT_MAX) ? exp2f(sc[nk][0] - m0_new) : 0.0f;
            const float   p0b = (sc[nk][1] > -FLT_MAX && m0_new > -FLT_MAX) ? exp2f(sc[nk][1] - m0_new) : 0.0f;
            const float   p1a = (sc[nk][2] > -FLT_MAX && m1_new > -FLT_MAX) ? exp2f(sc[nk][2] - m1_new) : 0.0f;
            const float   p1b = (sc[nk][3] > -FLT_MAX && m1_new > -FLT_MAX) ? exp2f(sc[nk][3] - m1_new) : 0.0f;
            const __half2 h0  = __floats2half2_rn(p0a, p0b);
            const __half2 h1  = __floats2half2_rn(p1a, p1b);
            l0_b += p0a + p0b;
            l1_b += p1a + p1b;
            pa[nk][0] = *reinterpret_cast<const uint32_t*>(&h0);
            pa[nk][1] = *reinterpret_cast<const uint32_t*>(&h1);
        }
        l0_b += __shfl_xor_sync(0xffffffffu, l0_b, 1);
        l0_b += __shfl_xor_sync(0xffffffffu, l0_b, 2);
        l1_b += __shfl_xor_sync(0xffffffffu, l1_b, 1);
        l1_b += __shfl_xor_sync(0xffffffffu, l1_b, 2);
        l0_run += l0_b;
        l1_run += l1_b;

#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            uint32_t b0, b1, b2, b3;
            df_ldmatrix_x4_trans(b0, b1, b2, b3, &vs[lane][df_swz128(lane, dt * 8)]);
            df_mma_f16_m16n8k16(oa[dt], pa[0][0], pa[0][1], pa[1][0], pa[1][1], b0, b1);
            df_mma_f16_m16n8k16(oa[dt], pa[2][0], pa[2][1], pa[3][0], pa[3][1], b2, b3);
        }
        __syncthreads();
    }

    const int qt0 = r0 >> 2, qh0 = (kvh << 2) + (r0 & 3);
    const int qt1 = r1 >> 2, qh1 = (kvh << 2) + (r1 & 3);
    if (qt0 < B) {
        const size_t sl0 = (static_cast<size_t>(split) * B + qt0) * n_head + qh0;
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            part_acc[sl0 * kHeadDim + dt * 8 + 2 * lt]     = oa[dt][0];
            part_acc[sl0 * kHeadDim + dt * 8 + 2 * lt + 1] = oa[dt][1];
        }
        if (lt == 0) {
            part_ml[sl0 * 2]     = (m0_run > -FLT_MAX) ? (m0_run * kLn2) : -FLT_MAX;
            part_ml[sl0 * 2 + 1] = l0_run;
        }
    }
    if (qt1 < B) {
        const size_t sl1 = (static_cast<size_t>(split) * B + qt1) * n_head + qh1;
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            part_acc[sl1 * kHeadDim + dt * 8 + 2 * lt]     = oa[dt][2];
            part_acc[sl1 * kHeadDim + dt * 8 + 2 * lt + 1] = oa[dt][3];
        }
        if (lt == 0) {
            part_ml[sl1 * 2]     = (m1_run > -FLT_MAX) ? (m1_run * kLn2) : -FLT_MAX;
            part_ml[sl1 * 2 + 1] = l1_run;
        }
    }
}

__global__ void __launch_bounds__(128) dflash_noncausal_swa_attn_tc_combine_kernel(
    const float* __restrict__ part_acc, const float* __restrict__ part_ml, const int32_t* __restrict__ pos0_ptr,
    int n_swa, int B, int n_head, int n_splits, float* __restrict__ out, int8_t* __restrict__ out_q,
    float2* __restrict__ out_ds) {
    const int h       = blockIdx.x;
    const int qt      = blockIdx.y;
    const int d       = threadIdx.x;
    const int pos0    = *pos0_ptr;
    const int ctx_beg = max(0, pos0 - n_swa + 1);
    const int n_tot   = max(0, pos0 - ctx_beg) + B;
    const int cs      = max(32, ((n_tot + n_splits - 1) / n_splits + 31) & ~31);
    const int n_act   = min(n_splits, (n_tot + cs - 1) / cs);

    float m = -FLT_MAX;
    for (int s = 0; s < n_act; ++s) {
        const size_t sl = (static_cast<size_t>(s) * B + qt) * n_head + h;
        if (part_ml[sl * 2 + 1] > 0.0f) m = fmaxf(m, part_ml[sl * 2]);
    }
    float l = 0.0f, acc = 0.0f;
    for (int s = 0; s < n_act; ++s) {
        const size_t sl = (static_cast<size_t>(s) * B + qt) * n_head + h;
        const float  ls = part_ml[sl * 2 + 1];
        if (ls > 0.0f) {
            const float w = expf(part_ml[sl * 2] - m);
            l += w * ls;
            acc += w * part_acc[sl * kHeadDim + d];
        }
    }
    const int   idx = (qt * n_head + h) * kHeadDim + d;
    const float val = l > 0.0f ? (acc / l) : 0.0f;
    if (out != nullptr) out[idx] = val;
    store_q8_block(val, idx, out_q, out_ds);
}

// ---------------------------------------------------------------------------------------------
// Exact 2-Stage GPU Top-K (K <= 16) over [n_rows, V] Logits

__device__ __forceinline__ void topk_merge(float& bv, int& bi, float ov, int oi) {
    if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
    }
}

__device__ void topk_block_max(float& bv, int& bi) {
    __shared__ float sv[8];
    __shared__ int   si[8];
    for (int o = 16; o > 0; o >>= 1) {
        topk_merge(bv, bi, __shfl_xor_sync(0xffffffffu, bv, o), __shfl_xor_sync(0xffffffffu, bi, o));
    }
    if ((threadIdx.x & 31) == 0) {
        sv[threadIdx.x >> 5] = bv;
        si[threadIdx.x >> 5] = bi;
    }
    __syncthreads();
    bv = sv[0];
    bi = si[0];
    for (int w = 1; w < static_cast<int>(blockDim.x >> 5); ++w) topk_merge(bv, bi, sv[w], si[w]);
    __syncthreads();
}

// Stage 1: grid = (kTopkParts=64, n_rows), block = 128 threads, float4-vectorized register-resident up to V=262,144
// with exact streaming fallback for arbitrary V > 262,144 and unaligned rows (STACK:0!).
__global__ void __launch_bounds__(128) dflash_topk_stage1_kernel(
    const float* __restrict__ logits, int V, int K, float* __restrict__ part_v, int32_t* __restrict__ part_i) {
    __shared__ float sv[4];
    __shared__ int   si[4];
    __shared__ float win_v;
    __shared__ int   win_i;

    const int    part    = blockIdx.x;
    const int    row     = blockIdx.y;
    const int    chunk   = ((V + kTopkParts - 1) / kTopkParts + 3) & ~3;
    const int    beg     = part * chunk;
    const int    end     = min(V, beg + chunk);
    const float* lrow    = logits + static_cast<size_t>(row) * V;
    const int    warp    = threadIdx.x >> 5;
    const int    lane    = threadIdx.x & 31;
    const size_t out_off = (static_cast<size_t>(row) * kTopkParts + part) * K;

    if (end - beg > 4096) {
        // Exact streaming fallback for oversize vocabularies (V > 262,144)
        float ceil_v = FLT_MAX;
        int   ceil_i = -1;
        for (int k = 0; k < K; ++k) {
            float bv = -FLT_MAX;
            int   bi = INT_MAX;
            for (int idx = beg + static_cast<int>(threadIdx.x); idx < end; idx += 128) {
                const float v = lrow[idx];
                if (v < ceil_v || (v == ceil_v && idx > ceil_i)) {
                    if (v > bv || (v == bv && idx < bi)) {
                        bv = v;
                        bi = idx;
                    }
                }
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                topk_merge(bv, bi, __shfl_xor_sync(0xffffffffu, bv, o), __shfl_xor_sync(0xffffffffu, bi, o));
            }
            if (lane == 0) {
                sv[warp] = bv;
                si[warp] = bi;
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                float gb = sv[0];
                int   gi = si[0];
#pragma unroll
                for (int w = 1; w < 4; ++w) topk_merge(gb, gi, sv[w], si[w]);
                part_v[out_off + k] = gb;
                part_i[out_off + k] = gi;
                win_v               = gb;
                win_i               = gi;
            }
            __syncthreads();
            ceil_v = win_v;
            ceil_i = win_i;
        }
        return;
    }

    const bool aligned = ((V & 3) == 0) || (row == 0);
    float      lv[32];
    int        li[32];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int idx = beg + (static_cast<int>(threadIdx.x) + j * 128) * 4;
        if (aligned && idx + 3 < end) {
            const float4 v4 = *reinterpret_cast<const float4*>(lrow + idx);
            lv[4 * j + 0]   = v4.x;
            li[4 * j + 0]   = idx + 0;
            lv[4 * j + 1]   = v4.y;
            li[4 * j + 1]   = idx + 1;
            lv[4 * j + 2]   = v4.z;
            li[4 * j + 2]   = idx + 2;
            lv[4 * j + 3]   = v4.w;
            li[4 * j + 3]   = idx + 3;
        } else {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                lv[4 * j + c] = (idx + c < end) ? lrow[idx + c] : -FLT_MAX;
                li[4 * j + c] = (idx + c < end) ? (idx + c) : INT_MAX;
            }
        }
    }

    for (int k = 0; k < K; ++k) {
        float bv = -FLT_MAX;
        int   bi = INT_MAX;
        int   bj = -1;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            if (lv[j] > bv || (lv[j] == bv && li[j] < bi)) {
                bv = lv[j];
                bi = li[j];
                bj = j;
            }
        }
        const int my_i = bi;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            topk_merge(bv, bi, __shfl_xor_sync(0xffffffffu, bv, o), __shfl_xor_sync(0xffffffffu, bi, o));
        }
        if (lane == 0) {
            sv[warp] = bv;
            si[warp] = bi;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            float gb = sv[0];
            int   gi = si[0];
#pragma unroll
            for (int w = 1; w < 4; ++w) topk_merge(gb, gi, sv[w], si[w]);
            part_v[out_off + k] = gb;
            part_i[out_off + k] = gi;
            win_i               = gi;
        }
        __syncthreads();
        if (my_i == win_i) {
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                if (j == bj) lv[j] = -FLT_MAX;
            }
        }
    }
}

// Stage 2: grid = n_rows, block = 256 threads (merges 64 * 16 = 1024 candidates -> exact top-K, STACK:0!).
__global__ void __launch_bounds__(256) dflash_topk_stage2_kernel(
    const float* __restrict__ part_v, const int32_t* __restrict__ part_i, int K, float* __restrict__ out_v,
    int32_t* __restrict__ out_i) {
    const int    row = blockIdx.x;
    const int    N   = kTopkParts * K; // 1024
    const size_t off = static_cast<size_t>(row) * N;
    float        lv[4];
    int          li[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int idx = static_cast<int>(threadIdx.x) + j * 256;
        if (idx < N) {
            lv[j] = part_v[off + idx];
            li[j] = part_i[off + idx];
        } else {
            lv[j] = -FLT_MAX;
            li[j] = INT_MAX;
        }
    }
    const size_t dst = static_cast<size_t>(row) * K;
    for (int k = 0; k < K; ++k) {
        float bv = -FLT_MAX;
        int   bi = INT_MAX;
        int   bj = -1;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (lv[j] > bv || (lv[j] == bv && li[j] < bi)) {
                bv = lv[j];
                bi = li[j];
                bj = j;
            }
        }
        float gb = bv;
        int   gi = bi;
        topk_block_max(gb, gi);
        if (threadIdx.x == 0) {
            out_v[dst + k] = gb;
            out_i[dst + k] = gi;
        }
        if (bi == gi) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (j == bj) lv[j] = -FLT_MAX;
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// DFlash-2 GPU Selector Lattice Walk (1 block of 256 threads = 1 thread per rank dim!)
//
// Exact port of dflash2.cpp:build_dflash2_selector + speculative.cpp:common_speculative_impl_draft_dflash2.
// Computes ONLY the 16 scores for the chosen predecessor at each step (16x less work than full lattice!).

__device__ __forceinline__ float splitmix_uniform(uint64_t& state) {
    state += 0x9e3779b97f4a7c15ull;
    uint64_t z = state;
    z          = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z          = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    z          = z ^ (z >> 31);
    return static_cast<float>((z >> 40) & 0xFFFFFFu) * (1.0f / 16777216.0f);
}

__global__ void __launch_bounds__(256) dflash2_selector_walk_kernel(
    const DFlashStepParams* __restrict__ d_params, const int32_t* __restrict__ top_ids,
    const float* __restrict__ top_vals, const float* __restrict__ sel_gate, const uint16_t* __restrict__ sel_prev_bf16,
    const uint16_t* __restrict__ sel_next_bf16, int n_draft, int rank, int top_k, bool sample,
    int32_t* __restrict__ out_draft_ids, int32_t* __restrict__ out_q_ids, float* __restrict__ out_q_probs) {
    __shared__ float   sm_red[8];
    __shared__ float   sm_scores[kMaxTopK];
    __shared__ float   sm_probs[kMaxTopK];
    __shared__ int     sm_order[kMaxTopK];
    __shared__ int32_t sm_pred_tok;

    const DFlashStepParams sp   = *d_params;
    const int              d    = threadIdx.x; // 0..255
    const int              warp = d >> 5;      // 0..7
    const int              lane = d & 31;      // 0..31
    if (d == 0) {
        out_draft_ids[0] = sp.anchor_token;
        sm_pred_tok      = sp.anchor_token;
    }
    __syncthreads();

    uint64_t rng_state = sp.df_seed ^ 0x85ebca6bull;

    for (int step = 0; step < n_draft; ++step) {
        const int32_t  prev_tok = sm_pred_tok;
        const int32_t* cands    = top_ids + static_cast<size_t>(step) * top_k;
        const float*   unary    = top_vals + static_cast<size_t>(step) * top_k;

        if (rank == 256) {
            // Fast 8-warp parallel uint4 BF16 dot product: all 8 warps score 16 candidates with ONE barrier!
            const uint4  pw = *reinterpret_cast<const uint4*>(sel_prev_bf16 + static_cast<size_t>(prev_tok) * 256 + 8 * lane);
            const float4 g0 = *reinterpret_cast<const float4*>(sel_gate + static_cast<size_t>(step) * 256 + 8 * lane);
            const float4 g1 = *reinterpret_cast<const float4*>(sel_gate + static_cast<size_t>(step) * 256 + 8 * lane + 4);
            const float4 c0 = make_float4(bf16_bits_to_f32(static_cast<uint16_t>(pw.x)) * g0.x,
                                          bf16_bits_to_f32(static_cast<uint16_t>(pw.x >> 16)) * g0.y,
                                          bf16_bits_to_f32(static_cast<uint16_t>(pw.y)) * g0.z,
                                          bf16_bits_to_f32(static_cast<uint16_t>(pw.y >> 16)) * g0.w);
            const float4 c1 = make_float4(bf16_bits_to_f32(static_cast<uint16_t>(pw.z)) * g1.x,
                                          bf16_bits_to_f32(static_cast<uint16_t>(pw.z >> 16)) * g1.y,
                                          bf16_bits_to_f32(static_cast<uint16_t>(pw.w)) * g1.z,
                                          bf16_bits_to_f32(static_cast<uint16_t>(pw.w >> 16)) * g1.w);
            for (int k = warp; k < top_k; k += 8) {
                const int32_t succ_tok = cands[k];
                const uint4   sw       = *reinterpret_cast<const uint4*>(sel_next_bf16 + static_cast<size_t>(succ_tok) * 256 +
                                                                   8 * lane);
                float part = bf16_bits_to_f32(static_cast<uint16_t>(sw.x)) * c0.x +
                             bf16_bits_to_f32(static_cast<uint16_t>(sw.x >> 16)) * c0.y +
                             bf16_bits_to_f32(static_cast<uint16_t>(sw.y)) * c0.z +
                             bf16_bits_to_f32(static_cast<uint16_t>(sw.y >> 16)) * c0.w +
                             bf16_bits_to_f32(static_cast<uint16_t>(sw.z)) * c1.x +
                             bf16_bits_to_f32(static_cast<uint16_t>(sw.z >> 16)) * c1.y +
                             bf16_bits_to_f32(static_cast<uint16_t>(sw.w)) * c1.z +
                             bf16_bits_to_f32(static_cast<uint16_t>(sw.w >> 16)) * c1.w;
                part = warp_sum(part);
                if (lane == 0) sm_scores[k] = part + unary[k];
            }
            __syncthreads();
        } else {
            const float p_val = d < rank ? bf16_bits_to_f32(sel_prev_bf16[static_cast<size_t>(prev_tok) * rank + d]) : 0.0f;
            const float g_val = d < rank ? sel_gate[static_cast<size_t>(step) * rank + d] : 0.0f;
            const float cond  = p_val * g_val;
            for (int k = 0; k < top_k; ++k) {
                const int32_t succ_tok = cands[k];
                const float   s_val =
                    d < rank ? bf16_bits_to_f32(sel_next_bf16[static_cast<size_t>(succ_tok) * rank + d]) : 0.0f;
                const float dot = block_sum(s_val * cond, sm_red);
                if (d == 0) sm_scores[k] = dot + unary[k];
                __syncthreads();
            }
        }

        if (d == 0) {
            for (int i = 0; i < top_k; ++i) sm_order[i] = i;
            // Sort candidates descending by score (matching target threshold_kernel order; tie-break by smaller token id)
            for (int i = 1; i < top_k; ++i) {
                const int   ki = sm_order[i];
                const float si = sm_scores[ki];
                int         j  = i - 1;
                while (j >= 0) {
                    const int   kj = sm_order[j];
                    const float sj = sm_scores[kj];
                    if (si > sj || (si == sj && cands[ki] < cands[kj])) {
                        sm_order[j + 1] = kj;
                        --j;
                    } else {
                        break;
                    }
                }
                sm_order[j + 1] = ki;
            }
            const int   best_k = sm_order[0];
            const float best_s = sm_scores[best_k];
            int         chosen_k = best_k;

            if (sample && sp.temp > 0.0f) {
                // Align draft proposal q with target sampler's exact top_k -> top_p (T=1) -> min_p (T=1) -> temp filter!
                // Eliminates dead tail proposals while verify_reject_kernel preserves 100% lossless target distribution.
                int m = (sp.top_k > 0 && sp.top_k < top_k) ? sp.top_k : top_k;
                if (m < 1) m = 1;

                float w_tot = 0.0f;
                for (int i = 0; i < m; ++i) {
                    const float w = expf(sm_scores[sm_order[i]] - best_s);
                    sm_probs[i]   = w;
                    w_tot += w;
                }
                if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
                    const float target = sp.top_p * w_tot;
                    float       cum    = 0.0f;
                    for (int i = 0; i < m; ++i) {
                        cum += sm_probs[i];
                        if (cum >= target) {
                            const float tau = sm_scores[sm_order[i]];
                            while (i + 1 < m && sm_scores[sm_order[i + 1]] >= tau) ++i;
                            m = i + 1;
                            break;
                        }
                    }
                }
                if (sp.min_p > 0.0f) {
                    while (m > 1 && sm_probs[m - 1] < sp.min_p) --m;
                }

                for (int k = 0; k < top_k; ++k) sm_probs[k] = 0.0f;
                const float inv_t = 1.0f / sp.temp;
                float       sum   = 0.0f;
                for (int i = 0; i < m; ++i) {
                    const int   k = sm_order[i];
                    const float p = expf((sm_scores[k] - best_s) * inv_t);
                    sm_probs[k]   = p;
                    sum += p;
                }
                const float inv_s = sum > 0.0f ? (1.0f / sum) : 0.0f;
                for (int k = 0; k < top_k; ++k) {
                    sm_probs[k] *= inv_s;
                    if (out_q_probs != nullptr) out_q_probs[static_cast<size_t>(step) * top_k + k] = sm_probs[k];
                    if (out_q_ids != nullptr) out_q_ids[static_cast<size_t>(step) * top_k + k] = cands[k];
                }
                float u = splitmix_uniform(rng_state);
                for (int i = 0; i < m; ++i) {
                    const int k = sm_order[i];
                    u -= sm_probs[k];
                    if (u < 0.0f) {
                        chosen_k = k;
                        break;
                    }
                }
            }
            const int32_t chosen_tok = cands[chosen_k];
            out_draft_ids[step + 1]  = chosen_tok;
            sm_pred_tok              = chosen_tok;
        }
        __syncthreads();
    }
}

__global__ void fill_dflash_block_ids_dev_kernel(int32_t* ids, const DFlashStepParams* d_params, int32_t mask_id,
                                                 int B) {
    const int i = threadIdx.x;
    if (i < B) ids[i] = (i == 0) ? d_params->anchor_token : mask_id;
}

} // namespace

// ---------------------------------------------------------------------------------------------
// DFlash Implementation

template <typename T>
T* DFlash::alloc_as(size_t n) {
    void* p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)));
    allocs_.push_back(p);
    return static_cast<T*>(p);
}

ActQ8 DFlash::alloc_q8(size_t n) {
    return {alloc_as<int8_t>(n), alloc_as<float2>(n / 32)};
}

DFlash::DFlash(const std::string& gguf_path, int device, int max_inject, int io_threads)
    : device_(device), max_inject_(std::max(max_inject, 16)) {
    GgufFile f(gguf_path);
    const std::string arch = f.get_str("general.architecture");
    if (arch != "dflash") {
        throw std::runtime_error(strfmt("DFlash: expected architecture 'dflash', got '%s'", arch.c_str()));
    }
    if (f.has("general.name")) c_.name = f.get_str("general.name");
    c_.n_layer          = f.get_u32("dflash.block_count");
    c_.n_embd           = f.get_u32("dflash.embedding_length");
    c_.n_ff             = f.get_u32("dflash.feed_forward_length");
    c_.n_head           = f.get_u32("dflash.attention.head_count");
    c_.n_head_kv        = f.get_u32("dflash.attention.head_count_kv");
    c_.head_dim         = f.has("dflash.attention.key_length") ? f.get_u32("dflash.attention.key_length") : 128u;
    c_.n_swa            = f.has("dflash.attention.sliding_window") ? f.get_u32("dflash.attention.sliding_window") : 2048u;
    c_.rope_theta       = f.has("dflash.rope.freq_base") ? f.get_f32("dflash.rope.freq_base") : 500000.0f;
    c_.rms_norm_eps     = f.has("dflash.attention.layer_norm_rms_epsilon")
                              ? f.get_f32("dflash.attention.layer_norm_rms_epsilon")
                              : 1e-5f;
    if (f.has("dflash.logit_scale")) c_.logit_scale = f.get_f32("dflash.logit_scale");
    if (f.has("dflash.final_logit_softcapping")) c_.logit_softcap = f.get_f32("dflash.final_logit_softcapping");
    c_.block_size       = static_cast<int>(f.get_u32("dflash.block_size"));
    c_.conv_kernel_size = static_cast<int>(f.get_u32("dflash.conv_kernel_size"));
    c_.conv_group_size  = static_cast<int>(f.get_u32("dflash.conv_group_size"));
    c_.selector_rank    = static_cast<int>(f.get_u32("dflash.selector_rank"));
    c_.selector_top_k   = static_cast<int>(f.get_u32("dflash.selector_top_k"));
    c_.mask_token_id    = static_cast<int32_t>(f.get_u32("tokenizer.ggml.mask_token_id"));
    c_.n_vocab          = static_cast<uint32_t>(f.get_str_arr("tokenizer.ggml.tokens").size());
    if (f.has("dflash.attention.causal")) c_.causal = f.get_u32("dflash.attention.causal") != 0;

    for (uint64_t v : f.get_uint_arr("dflash.target_layers")) {
        c_.target_layers.push_back(static_cast<uint32_t>(v));
    }
    if (c_.head_dim != kHeadDim || c_.n_head != c_.n_head_kv * 4 || c_.conv_kernel_size != 2 ||
        c_.selector_top_k > kMaxTopK || c_.selector_rank > 256) {
        throw std::runtime_error("DFlash: unsupported DFlash2 geometry");
    }

    ring_cap_ = 1;
    while (ring_cap_ < static_cast<int>(c_.n_swa) + max_inject_) ring_cap_ <<= 1;

    int cur_dev = 0;
    CUDA_CHECK(cudaGetDevice(&cur_dev));
    try {
        CUDA_CHECK(cudaSetDevice(device_));

        // Collect all DFlash-2 tensors into one GPU arena
        std::vector<const GgufTensor*> list;
        auto                           add_t = [&](const std::string& name) { list.push_back(&f.tensor(name)); };
        add_t("fc.weight");
        add_t("enc.output_norm.weight");
        add_t("output_norm.weight");
        add_t("selector_hidden.weight");
        add_t("selector_predecessor.weight");
        add_t("selector_successor.weight");
        for (uint32_t il = 0; il < c_.n_layer; ++il) {
            const std::string p = strfmt("blk.%u.", il);
            add_t(p + "attn_norm.weight");
            add_t(p + "attn_conv_base");
            add_t(p + "attn_conv_proj.weight");
            add_t(p + "attn_q.weight");
            add_t(p + "attn_k.weight");
            add_t(p + "attn_v.weight");
            add_t(p + "attn_q_norm.weight");
            add_t(p + "attn_k_norm.weight");
            add_t(p + "attn_output.weight");
            add_t(p + "ffn_norm.weight");
            add_t(p + "ffn_conv_base");
            add_t(p + "ffn_conv_proj.weight");
            add_t(p + "ffn_gate.weight");
            add_t(p + "ffn_up.weight");
            add_t(p + "ffn_down.weight");
        }
        arena_ = std::make_unique<TensorArena>(f, std::move(list), io_threads);

        fc_              = arena_->get("fc.weight");
        enc_output_norm_ = arena_->get("enc.output_norm.weight");
        output_norm_     = arena_->get("output_norm.weight");
        selector_hidden_ = arena_->get("selector_hidden.weight");
        selector_prev_   = arena_->get("selector_predecessor.weight");
        selector_next_   = arena_->get("selector_successor.weight");
        layers_.resize(c_.n_layer);
        for (uint32_t il = 0; il < c_.n_layer; ++il) {
            const std::string   p = strfmt("blk.%u.", il);
            DFlashLayerWeights& L = layers_[il];
            L.attn_norm           = arena_->get(p + "attn_norm.weight");
            L.attn_conv_base      = arena_->get(p + "attn_conv_base");
            L.attn_conv_proj      = arena_->get(p + "attn_conv_proj.weight");
            L.attn_q              = arena_->get(p + "attn_q.weight");
            L.attn_k              = arena_->get(p + "attn_k.weight");
            L.attn_v              = arena_->get(p + "attn_v.weight");
            L.attn_q_norm         = arena_->get(p + "attn_q_norm.weight");
            L.attn_k_norm         = arena_->get(p + "attn_k_norm.weight");
            L.attn_output         = arena_->get(p + "attn_output.weight");
            L.ffn_norm            = arena_->get(p + "ffn_norm.weight");
            L.ffn_conv_base       = arena_->get(p + "ffn_conv_base");
            L.ffn_conv_proj       = arena_->get(p + "ffn_conv_proj.weight");
            L.ffn_gate            = arena_->get(p + "ffn_gate.weight");
            L.ffn_up              = arena_->get(p + "ffn_up.weight");
            L.ffn_down            = arena_->get(p + "ffn_down.weight");
        }

        // Allocate 5 SWA-2048 FP16 KV rings in one contiguous 80 MiB buffer (enables single-burst PCIe DMA!)
        kv_.resize(c_.n_layer);
        const size_t elems   = static_cast<size_t>(ring_cap_) * c_.kv_dim();
        __half*      kv_pool = alloc_as<__half>(static_cast<size_t>(c_.n_layer) * 2 * elems);
        for (uint32_t il = 0; il < c_.n_layer; ++il) {
            kv_[il].k        = kv_pool + static_cast<size_t>(il) * 2 * elems;
            kv_[il].v        = kv_pool + (static_cast<size_t>(il) * 2 + 1) * elems;
            kv_[il].q8       = false;
            kv_[il].ring_cap = ring_cap_;
            kv_bytes_ += 2 * elems * sizeof(__half);
        }

        // Allocate inject & draft scratch buffers
        const size_t mi = static_cast<size_t>(max_inject_);
        fc_in_q8_       = alloc_q8(mi * c_.enc_in_dim());
        inp_g_          = alloc_as<float>(mi * c_.n_embd);
        inp_g_q8_       = alloc_q8(mi * c_.n_embd);
        inj_k_          = alloc_as<float>(mi * c_.kv_dim());
        inj_v_          = alloc_as<float>(mi * c_.kv_dim());
        d_inj_pos_      = alloc_as<int32_t>(1);

        const size_t B = static_cast<size_t>(c_.block_size);
        inj_kv5_       = alloc_as<float>(10 * B * c_.kv_dim());
        attn_scratch_  = alloc_as<float>(kDfAttnSplits * B * c_.n_head * (kHeadDim + 2));
        d_blk_ids_     = alloc_as<int32_t>(B);
        d_blk_pos_     = alloc_as<int32_t>(1);
        d_step_params_ = alloc_as<DFlashStepParams>(1);
        h_             = alloc_as<float>(B * c_.n_embd);
        xn_            = alloc_as<float>(B * c_.n_embd);
        xn2_           = alloc_as<float>(B * c_.n_embd);
        xn_bf16_       = alloc_as<uint16_t>(B * c_.n_embd);
        xn_q8_         = alloc_q8(B * c_.n_embd);
        conv_dyn_      = alloc_as<float>(B * c_.conv_proj_dim());
        q_             = alloc_as<float>(B * c_.q_dim());
        k_blk_         = alloc_as<float>(B * c_.kv_dim());
        v_blk_         = alloc_as<float>(B * c_.kv_dim());
        attn_out_      = alloc_as<float>(B * c_.q_dim());
        attn_q8_       = alloc_q8(B * c_.q_dim());
        proj_out_      = alloc_as<float>(B * c_.n_embd);
        ffn_gate_      = alloc_as<float>(B * c_.n_ff);
        ffn_up_        = alloc_as<float>(B * c_.n_ff);
        ffn_mid_       = alloc_as<float>(B * c_.n_ff);
        ffn_q8_        = alloc_q8(B * c_.n_ff);
        draft_logits_  = alloc_as<float>(B * c_.n_vocab);
        sel_gate_      = alloc_as<float>(B * c_.selector_rank);
        topk_pv_       = alloc_as<float>(B * kTopkParts * kMaxTopK);
        topk_pi_       = alloc_as<int32_t>(B * kTopkParts * kMaxTopK);
        top_vals_      = alloc_as<float>(B * kMaxTopK);
        top_ids_       = alloc_as<int32_t>(B * kMaxTopK);

        CUDA_CHECK(cudaSetDevice(cur_dev));
    } catch (...) {
        cleanup();
        cudaSetDevice(cur_dev);
        throw;
    }
}

void DFlash::cleanup() noexcept {
    int cur_dev = 0;
    cudaGetDevice(&cur_dev);
    cudaSetDevice(device_);
    gemm_.reset();
    for (void* p : allocs_) {
        if (p) cudaFree(p);
    }
    allocs_.clear();
    arena_.reset();
    cudaSetDevice(cur_dev);
}

DFlash::~DFlash() {
    cleanup();
}

void DFlash::inject_dev(const float* d_target_feats, const int32_t* d_pos, int n_tokens, cudaStream_t stream,
                        const uint8_t* d_accepted) {
    if (n_tokens <= 0) return;
    if (!gemm_) gemm_ = std::make_unique<Gemm>(stream);
    const float theta_scale = std::pow(c_.rope_theta, -2.0f / static_cast<float>(c_.head_dim));
    const int   E           = static_cast<int>(c_.n_embd);
    const int   enc_in      = static_cast<int>(c_.enc_in_dim());
    const int   T           = std::min(max_inject_, n_tokens);

    bool need_f32  = false;
    bool need_bf16 = false;
    for (uint32_t il = 0; il < c_.n_layer; ++il) {
        const auto kt = layers_[il].attn_k.type;
        const auto vt = layers_[il].attn_v.type;
        if (kt == GGML_TYPE_F32 || vt == GGML_TYPE_F32) need_f32 = true;
        if (kt == GGML_TYPE_BF16 || vt == GGML_TYPE_BF16) {
            if (T <= kMaxMatvecT) need_f32 = true;
            else need_bf16 = true;
        }
    }

    uint16_t* inj_bf16 = nullptr;
    if (need_bf16) {
        if (T <= c_.block_size) {
            inj_bf16 = xn_bf16_;
        } else {
            if (inp_g_bf16_ == nullptr) {
                int prev_dev = 0;
                CUDA_CHECK(cudaGetDevice(&prev_dev));
                CUDA_CHECK(cudaSetDevice(device_));
                inp_g_bf16_ = alloc_as<uint16_t>(static_cast<size_t>(max_inject_) * c_.n_embd);
                CUDA_CHECK(cudaSetDevice(prev_dev));
            }
            inj_bf16 = inp_g_bf16_;
        }
    }

    quantize_act(d_target_feats, T * enc_in, fc_in_q8_, stream);
    const float* fc_src    = nullptr;
    size_t       fc_stride = 0;
    const int    fc_sk     = gemm_->run_splitk(fc_, Act{d_target_feats, fc_in_q8_, nullptr}, T, inp_g_, &fc_src, &fc_stride);
    if (fc_sk > 1 && E <= 8192) {
        dflash_rms_norm_splitk_q8_kernel<<<T, 256, static_cast<size_t>(E) * sizeof(float), stream>>>(
            fc_src, fc_sk, fc_stride, reinterpret_cast<const float*>(enc_output_norm_.data), need_f32 ? inp_g_ : nullptr,
            E, c_.rms_norm_eps, inp_g_q8_.q, inp_g_q8_.ds, reinterpret_cast<__nv_bfloat16*>(inj_bf16));
        CUDA_CHECK(cudaGetLastError());
    } else {
        if (fc_sk > 1) gemm_->run(fc_, Act{d_target_feats, fc_in_q8_, nullptr}, T, inp_g_);
        rms_norm(inp_g_, reinterpret_cast<const float*>(enc_output_norm_.data), need_f32 ? inp_g_ : nullptr, T, E,
                 c_.rms_norm_eps, stream, inp_g_q8_.q, inp_g_q8_.ds, inj_bf16);
    }

    bool can_fuse_5 = (c_.n_layer == 5 && T > kMaxMatvecT && T <= c_.block_size && (E % mmq::kSlab == 0));
    for (uint32_t il = 0; can_fuse_5 && il < c_.n_layer; ++il) {
        const DFlashLayerWeights& L = layers_[il];
        if (L.attn_k.type != GGML_TYPE_Q4_K || L.attn_v.type != GGML_TYPE_Q4_K ||
            L.attn_k.rows() != static_cast<int64_t>(c_.kv_dim()) ||
            L.attn_v.rows() != static_cast<int64_t>(c_.kv_dim()) || (c_.kv_dim() % 32 != 0)) {
            can_fuse_5 = false;
        }
    }
    if (can_fuse_5) {
        KvProj5Q4K    kp;
        DFlashKv5Meta meta;
        meta.ring_cap = ring_cap_;
        for (uint32_t il = 0; il < 5; ++il) {
            kp.w[2 * il + 0]  = layers_[il].attn_k.data;
            kp.wd[2 * il + 0] = layers_[il].attn_k.scales;
            kp.w[2 * il + 1]  = layers_[il].attn_v.data;
            kp.wd[2 * il + 1] = layers_[il].attn_v.scales;
            meta.k_norm[il]   = reinterpret_cast<const float*>(layers_[il].attn_k_norm.data);
            meta.kv_k[il]     = static_cast<__half*>(kv_[il].k);
            meta.kv_v[il]     = static_cast<__half*>(kv_[il].v);
        }
        matmul_kv5_q4k(kp, static_cast<int64_t>(c_.kv_dim()), layers_[0].attn_k.payload_row_bytes(),
                       layers_[0].attn_k.scale_row_elems(), E, inp_g_q8_, T, inj_kv5_, stream);
        dflash_kv5_norm_neox_rope_store_kernel<<<dim3(c_.n_head_kv, T, 5), kHeadDim, 0, stream>>>(
            inj_kv5_, T, meta, d_pos, theta_scale, c_.rms_norm_eps, d_accepted);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    const Act gx{inp_g_, inp_g_q8_, inj_bf16};
    for (uint32_t il = 0; il < c_.n_layer; ++il) {
        const DFlashLayerWeights& L = layers_[il];
        if (T > kMaxMatvecT && (E % mmq::kSlab == 0) && L.attn_k.type == GGML_TYPE_Q4_K &&
            L.attn_v.type == GGML_TYPE_Q4_K && (L.attn_k.rows() % 16 == 0) && (L.attn_v.rows() % 16 == 0)) {
            matmul_kv_q4k(L.attn_k, L.attn_v, inp_g_q8_, T, inj_k_, inj_v_, stream);
        } else {
            gemm_->run(L.attn_k, gx, T, inj_k_);
            gemm_->run(L.attn_v, gx, T, inj_v_);
        }
        dflash_kv_norm_neox_rope_store_kernel<<<dim3(c_.n_head_kv, T), kHeadDim, 0, stream>>>(
            inj_k_, inj_v_, reinterpret_cast<const float*>(L.attn_k_norm.data), kv_[il], d_pos, theta_scale,
            c_.rms_norm_eps, d_accepted);
        CUDA_CHECK(cudaGetLastError());
    }
}

void DFlash::inject(const float* d_target_feats, int pos0, int n_tokens, cudaStream_t stream) {
    if (n_tokens <= 0) return;
    if (!gemm_) gemm_ = std::make_unique<Gemm>(stream);
    const int enc_in = static_cast<int>(c_.enc_in_dim());

    for (int off = 0; off < n_tokens; off += max_inject_) {
        const int    T  = std::min(max_inject_, n_tokens - off);
        const int    p0 = pos0 + off;
        const float* f  = d_target_feats + static_cast<size_t>(off) * enc_in;
        CUDA_CHECK(cudaMemcpyAsync(d_inj_pos_, &p0, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        inject_dev(f, d_inj_pos_, T, stream);
    }
    kv_len_ = pos0 + n_tokens;
}

void DFlash::draft_block(int32_t anchor_token, int pos0, int n_draft, const PinnedTable& tok_embd,
                         const DeviceTensor& lm_head, float temp, bool sample, uint64_t seed, int32_t* d_draft_ids,
                         int32_t* d_q_ids, float* d_q_probs, cudaStream_t stream) {
    const DFlashStepParams sp{anchor_token, temp, seed};
    CUDA_CHECK(cudaMemcpyAsync(d_step_params_, &sp, sizeof(DFlashStepParams), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_blk_pos_, &pos0, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    draft_block_dev(d_step_params_, d_blk_pos_, n_draft, tok_embd, lm_head, sample, d_draft_ids, d_q_ids, d_q_probs,
                    stream);
}

void DFlash::draft_block_dev(const DFlashStepParams* d_params, const int32_t* d_pos, int n_draft,
                             const PinnedTable& tok_embd, const DeviceTensor& lm_head, bool sample,
                             int32_t* d_draft_ids, int32_t* d_q_ids, float* d_q_probs, cudaStream_t stream) {
    if (!gemm_) gemm_ = std::make_unique<Gemm>(stream);
    n_draft = std::clamp(n_draft, 1, c_.block_size - 1);
    const int   B           = n_draft + 1;
    const int   E           = static_cast<int>(c_.n_embd);
    const int   FF          = static_cast<int>(c_.n_ff);
    const int   V           = static_cast<int>(c_.n_vocab);
    const int   NH          = static_cast<int>(c_.n_head);
    const int   NHK         = static_cast<int>(c_.n_head_kv);
    const int   ng          = static_cast<int>(c_.n_groups());
    const float kq_sc       = 1.0f / std::sqrt(static_cast<float>(c_.head_dim));
    const float theta_scale = std::pow(c_.rope_theta, -2.0f / static_cast<float>(c_.head_dim));

    fill_dflash_block_ids_dev_kernel<<<1, 32, 0, stream>>>(d_blk_ids_, d_params, c_.mask_token_id, B);
    CUDA_CHECK(cudaGetLastError());

    // DFlash-2 uses raw target embeddings WITHOUT scaleless RMSNorm (dflash.cpp:475)
    embed_tokens_norm_gpu(tok_embd, d_blk_ids_, nullptr, B, c_.rms_norm_eps, h_, stream, /*apply_norm=*/false);

    for (uint32_t il = 0; il < c_.n_layer; ++il) {
        const DFlashLayerWeights& L = layers_[il];

        // Attention block with pre- and post-dynamic depthwise conv (fused rms_norm -> xn_ + xn_bf16_)
        const bool conv_a_q8 = q8_dot_type(L.attn_conv_proj.type);
        rms_norm(h_, reinterpret_cast<const float*>(L.attn_norm.data), xn_, B, E, c_.rms_norm_eps, stream,
                 conv_a_q8 ? xn_q8_.q : nullptr, conv_a_q8 ? xn_q8_.ds : nullptr, xn_bf16_);
        gemm_->run(L.attn_conv_proj, Act{xn_, conv_a_q8 ? xn_q8_ : ActQ8{}, xn_bf16_}, B, conv_dyn_);
        const bool need_ax_f32  = (L.attn_q.type == GGML_TYPE_F32 || L.attn_k.type == GGML_TYPE_F32 ||
                                  L.attn_v.type == GGML_TYPE_F32) ||
                                 (B <= kMaxMatvecT && (L.attn_q.type == GGML_TYPE_BF16 ||
                                                       L.attn_k.type == GGML_TYPE_BF16 ||
                                                       L.attn_v.type == GGML_TYPE_BF16));
        const bool need_ax_bf16 = B > kMaxMatvecT && (L.attn_q.type == GGML_TYPE_BF16 ||
                                                      L.attn_k.type == GGML_TYPE_BF16 ||
                                                      L.attn_v.type == GGML_TYPE_BF16);
        dflash2_conv_q8_kernel<<<B, 256, 0, stream>>>(
            xn_, conv_dyn_, reinterpret_cast<const float*>(L.attn_conv_base.data), 0, B, E, c_.conv_group_size, ng,
            (need_ax_f32 || need_ax_bf16) ? xn2_ : nullptr, xn_q8_.q, xn_q8_.ds);
        CUDA_CHECK(cudaGetLastError());
        if (need_ax_bf16) to_bf16(xn2_, B * E, xn_bf16_, stream);

        const Act ax{need_ax_f32 ? xn2_ : nullptr, xn_q8_, need_ax_bf16 ? xn_bf16_ : nullptr};
        if (B > kMaxMatvecT && (E % mmq::kSlab == 0) && L.attn_q.type == GGML_TYPE_Q4_K &&
            L.attn_k.type == GGML_TYPE_Q4_K && L.attn_v.type == GGML_TYPE_Q4_K && (L.attn_q.rows() % 32 == 0) &&
            (L.attn_k.rows() % 32 == 0) && (L.attn_v.rows() % 32 == 0)) {
            matmul_qkv_q4k(L.attn_q, L.attn_k, L.attn_v, xn_q8_, B, q_, k_blk_, v_blk_, stream);
        } else {
            gemm_->run(L.attn_q, ax, B, q_);
            gemm_->run(L.attn_k, ax, B, k_blk_);
            gemm_->run(L.attn_v, ax, B, v_blk_);
        }

        dflash_qk_norm_neox_rope_kernel<<<dim3(NH + NHK, B), kHeadDim, 0, stream>>>(
            q_, k_blk_, reinterpret_cast<const float*>(L.attn_q_norm.data),
            reinterpret_cast<const float*>(L.attn_k_norm.data), NH, NHK, d_pos, theta_scale, c_.rms_norm_eps);
        CUDA_CHECK(cudaGetLastError());

        const bool need_ao_f32  = L.attn_output.type == GGML_TYPE_F32 ||
                                  (B <= kMaxMatvecT && L.attn_output.type == GGML_TYPE_BF16);
        const bool need_ao_bf16 = B > kMaxMatvecT && L.attn_output.type == GGML_TYPE_BF16;
        float* const ao_f32_dst = (need_ao_f32 || need_ao_bf16) ? attn_out_ : nullptr;
        if (B <= 16) {
            float* const part_acc = attn_scratch_;
            float* const part_ml  = attn_scratch_ + static_cast<size_t>(kDfAttnSplits) * B * NH * kHeadDim;
            dflash_noncausal_swa_attn_tc_split_kernel<<<dim3(NHK, kDfAttnSplits), 128, 0, stream>>>(
                q_, kv_[il], k_blk_, v_blk_, B, NH, NHK, d_pos, static_cast<int>(c_.n_swa), kDfAttnSplits, kq_sc,
                part_acc, part_ml);
            CUDA_CHECK(cudaGetLastError());
            dflash_noncausal_swa_attn_tc_combine_kernel<<<dim3(NH, B), kHeadDim, 0, stream>>>(
                part_acc, part_ml, d_pos, static_cast<int>(c_.n_swa), B, NH, kDfAttnSplits, ao_f32_dst, attn_q8_.q,
                attn_q8_.ds);
            CUDA_CHECK(cudaGetLastError());
        } else {
            dflash_noncausal_swa_attn_kernel<<<dim3(NHK, B), 128, 0, stream>>>(
                q_, kv_[il], k_blk_, v_blk_, B, NH, NHK, d_pos, static_cast<int>(c_.n_swa), kq_sc, ao_f32_dst, attn_q8_.q,
                attn_q8_.ds);
            CUDA_CHECK(cudaGetLastError());
        }
        if (need_ao_bf16 && c_.q_dim() <= c_.n_embd) to_bf16(attn_out_, B * static_cast<int>(c_.q_dim()), xn_bf16_, stream);

        const float* ao_src    = nullptr;
        size_t       ao_stride = 0;
        const int    ao_sk     = gemm_->run_splitk(
            L.attn_output,
            Act{need_ao_f32 ? attn_out_ : nullptr, attn_q8_, (need_ao_bf16 && c_.q_dim() <= c_.n_embd) ? xn_bf16_ : nullptr},
            B, proj_out_, &ao_src, &ao_stride);
        dflash2_conv_add_kernel<<<B, 256, 0, stream>>>(ao_src, ao_sk, ao_stride, conv_dyn_,
                                                       reinterpret_cast<const float*>(L.attn_conv_base.data), 1, B, E,
                                                       c_.conv_group_size, ng, h_);
        CUDA_CHECK(cudaGetLastError());

        // FFN block with pre- and post-dynamic depthwise conv (fused rms_norm -> xn_ + xn_bf16_)
        const bool conv_f_q8 = q8_dot_type(L.ffn_conv_proj.type);
        rms_norm(h_, reinterpret_cast<const float*>(L.ffn_norm.data), xn_, B, E, c_.rms_norm_eps, stream,
                 conv_f_q8 ? xn_q8_.q : nullptr, conv_f_q8 ? xn_q8_.ds : nullptr, xn_bf16_);
        gemm_->run(L.ffn_conv_proj, Act{xn_, conv_f_q8 ? xn_q8_ : ActQ8{}, xn_bf16_}, B, conv_dyn_);
        const bool need_fx_f32  = (L.ffn_gate.type == GGML_TYPE_F32 || L.ffn_up.type == GGML_TYPE_F32) ||
                                  (B <= kMaxMatvecT &&
                                   (L.ffn_gate.type == GGML_TYPE_BF16 || L.ffn_up.type == GGML_TYPE_BF16));
        const bool need_fx_bf16 = B > kMaxMatvecT &&
                                  (L.ffn_gate.type == GGML_TYPE_BF16 || L.ffn_up.type == GGML_TYPE_BF16);
        dflash2_conv_q8_kernel<<<B, 256, 0, stream>>>(
            xn_, conv_dyn_, reinterpret_cast<const float*>(L.ffn_conv_base.data), 0, B, E, c_.conv_group_size, ng,
            (need_fx_f32 || need_fx_bf16) ? xn2_ : nullptr, xn_q8_.q, xn_q8_.ds);
        CUDA_CHECK(cudaGetLastError());
        if (need_fx_bf16) to_bf16(xn2_, B * E, xn_bf16_, stream);

        const Act fx{need_fx_f32 ? xn2_ : nullptr, xn_q8_, need_fx_bf16 ? xn_bf16_ : nullptr};
        if (B > kMaxMatvecT && B <= 16 && (E % mmq::kSlab == 0) && L.ffn_gate.type == GGML_TYPE_Q4_K &&
            L.ffn_up.type == GGML_TYPE_Q4_K && (L.ffn_gate.rows() % 64 == 0) && q8_dot_type(L.ffn_down.type)) {
            matmul_gate_up_swiglu_q4k_t16(L.ffn_gate, L.ffn_up, xn_q8_, B, ffn_q8_, stream);
        } else {
            gemm_->run(L.ffn_gate, fx, B, ffn_gate_);
            gemm_->run(L.ffn_up, fx, B, ffn_up_);
            const bool need_mid_f32 = L.ffn_down.type == GGML_TYPE_F32 || L.ffn_down.type == GGML_TYPE_BF16;
            swiglu_mul(ffn_gate_, ffn_up_, need_mid_f32 ? ffn_mid_ : nullptr, B * FF, ffn_q8_.q, ffn_q8_.ds, stream);
        }
        const bool   need_fd_f32 = L.ffn_down.type == GGML_TYPE_F32 ||
                                   (B <= kMaxMatvecT && L.ffn_down.type == GGML_TYPE_BF16);
        const float* fd_src      = nullptr;
        size_t       fd_stride   = 0;
        const int    fd_sk       = gemm_->run_splitk(
            L.ffn_down, Act{need_fd_f32 ? ffn_mid_ : nullptr, ffn_q8_, nullptr}, B, proj_out_, &fd_src, &fd_stride);
        dflash2_conv_add_kernel<<<B, 256, 0, stream>>>(fd_src, fd_sk, fd_stride, conv_dyn_,
                                                       reinterpret_cast<const float*>(L.ffn_conv_base.data), 1, B, E,
                                                       c_.conv_group_size, ng, h_);
        CUDA_CHECK(cudaGetLastError());
    }

    // Final norm + shared target LM head ONLY on noise positions 1..n_draft!
    const bool need_out_f32 = lm_head.type == GGML_TYPE_F32 || selector_hidden_.type == GGML_TYPE_F32 ||
                              (n_draft <= kMaxMatvecT &&
                               (lm_head.type == GGML_TYPE_BF16 || selector_hidden_.type == GGML_TYPE_BF16));
    const bool sel_q8       = q8_dot_type(selector_hidden_.type);
    rms_norm(h_ + E, reinterpret_cast<const float*>(output_norm_.data), need_out_f32 ? xn_ : nullptr, n_draft, E,
             c_.rms_norm_eps, stream, xn_q8_.q, xn_q8_.ds, xn_bf16_);
    const float df_scale = (c_.logit_scale != 0.0f) ? c_.logit_scale : 1.0f;
    gemm_->run_head(lm_head, Act{need_out_f32 ? xn_ : nullptr, xn_q8_, xn_bf16_}, n_draft, draft_logits_, df_scale,
                    c_.logit_softcap);

    // DFlash-2 Selector Lattice Walk (100% GPU-resident!)
    gemm_->run(selector_hidden_, Act{need_out_f32 ? xn_ : nullptr, sel_q8 ? xn_q8_ : ActQ8{}, xn_bf16_}, n_draft,
               sel_gate_);
    dflash_topk_stage1_kernel<<<dim3(kTopkParts, n_draft), 128, 0, stream>>>(
        draft_logits_, V, c_.selector_top_k, topk_pv_, topk_pi_);
    dflash_topk_stage2_kernel<<<n_draft, 256, 0, stream>>>(topk_pv_, topk_pi_, c_.selector_top_k, top_vals_, top_ids_);
    dflash2_selector_walk_kernel<<<1, 256, 0, stream>>>(
        d_params, top_ids_, top_vals_, sel_gate_, reinterpret_cast<const uint16_t*>(selector_prev_.data),
        reinterpret_cast<const uint16_t*>(selector_next_.data), n_draft, c_.selector_rank, c_.selector_top_k, sample,
        d_draft_ids, d_q_ids, d_q_probs);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace glimmer
