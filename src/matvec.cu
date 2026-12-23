#include "matvec.h"

#include "common.h"
#include "cuda_util.h"
#include "device.cuh"
#include "ggml_types.h"
#include "mmq.cuh"
#include "quant_dot.cuh"

#include <cublas_v2.h>

namespace glimmer {

namespace {

constexpr int kThreads = 256;

// Fused T=1 Q + K + V + Gate projection in ONE launch using high-throughput repacked Chunk<Q4_K> (NR=2, 8 rows/block).
__global__ void __launch_bounds__(128) matvec_qkvg_q4k_t1_kernel(
    const uint8_t* __restrict__ Wq, const uint16_t* __restrict__ Wqd, const uint8_t* __restrict__ Wk,
    const uint16_t* __restrict__ Wkd, const uint8_t* __restrict__ Wv, const uint16_t* __restrict__ Wvd,
    const uint8_t* __restrict__ Wg, const uint16_t* __restrict__ Wgd, uint64_t row_bytes, uint64_t d_stride,
    int64_t rq, int64_t rk, int64_t rv, int64_t rg, const int8_t* __restrict__ xq, const float2* __restrict__ xds,
    float* __restrict__ yq, float* __restrict__ yk, float* __restrict__ yv, float* __restrict__ yg, int n_chunks) {
    const int       warp = threadIdx.x >> 5;
    const int       lane = threadIdx.x & 31;
    int64_t         gr   = (static_cast<int64_t>(blockIdx.x) * 4 + warp) * 2;
    const uint8_t*  W    = nullptr;
    const uint16_t* Wd   = nullptr;
    float*          y    = nullptr;
    int64_t         rows = 0;
    if (gr < rq) {
        W = Wq; Wd = Wqd; y = yq; rows = rq;
    } else if (gr < rq + rk) {
        gr -= rq; W = Wk; Wd = Wkd; y = yk; rows = rk;
    } else if (gr < rq + rk + rv) {
        gr -= (rq + rk); W = Wv; Wd = Wvd; y = yv; rows = rv;
    } else {
        gr -= (rq + rk + rv); W = Wg; Wd = Wgd; y = yg; rows = rg;
    }
    if (gr >= rows) return;

    const uint8_t*  row0  = W + static_cast<uint64_t>(gr) * row_bytes;
    const uint8_t*  row1  = W + static_cast<uint64_t>(gr + 1) * row_bytes;
    const uint16_t* drow0 = Wd + static_cast<uint64_t>(gr) * d_stride;
    const uint16_t* drow1 = Wd + static_cast<uint64_t>(gr + 1) * d_stride;
    float           a0 = 0.0f, a1 = 0.0f;
    for (int c = lane; c < n_chunks; c += 32) {
        Chunk<GGML_TYPE_Q4_K> w0, w1;
        w0.load(row0, drow0, c);
        w1.load(row1, drow1, c);
        a0 += w0.dot(xq, xds);
        a1 += w1.dot(xq, xds);
    }
    a0 = warp_sum(a0);
    a1 = warp_sum(a1);
    if (lane == 0) {
        y[gr]     = a0;
        y[gr + 1] = a1;
    }
}

// ---------------------------------------------------------------------------------------------
// Generic Q6_K / Q8_0 / Q4_K Small-T Matvec + High-Throughput MMQ (T >= 9)

template <uint32_t TYPE, int L, int NT, bool SMEM>
__global__ void __launch_bounds__(kThreads) matvec_q8_kernel(const uint8_t* __restrict__ W,
                                                             const uint16_t* __restrict__ Wd, uint64_t row_bytes,
                                                             uint64_t d_stride, int64_t rows,
                                                             const int8_t* __restrict__ xq,
                                                             const float2* __restrict__ xds, float* __restrict__ y,
                                                             int n_chunks, int T) {
    constexpr int kRowsPerBlock = kThreads / L;
    const size_t  K             = static_cast<size_t>(n_chunks) * Chunk<TYPE>::kValues;
    const int8_t* aq            = xq;
    const float2* ads           = xds;
    if constexpr (SMEM) {
        extern __shared__ __align__(16) uint8_t smem[];
        int8_t*       sq   = reinterpret_cast<int8_t*>(smem);
        float2*       sds  = reinterpret_cast<float2*>(smem + static_cast<size_t>(T) * K);
        const int4*   src4 = reinterpret_cast<const int4*>(xq);
        int4*         dst4 = reinterpret_cast<int4*>(sq);
        const size_t  n4   = static_cast<size_t>(T) * K / 16;
        for (size_t i = threadIdx.x; i < n4; i += kThreads) dst4[i] = src4[i];
        const size_t nds = static_cast<size_t>(T) * (K / 32);
        for (size_t i = threadIdx.x; i < nds; i += kThreads) sds[i] = xds[i];
        __syncthreads();
        aq  = sq;
        ads = sds;
    }
    const int64_t r   = static_cast<int64_t>(blockIdx.x) * kRowsPerBlock + threadIdx.x / L;
    const int     sub = threadIdx.x % L;
    float         acc[NT];
#pragma unroll
    for (int i = 0; i < NT; ++i) acc[i] = 0.0f;
    if (r < rows) {
        const int       n_sb = static_cast<int>(K / QK_K);
        const uint8_t*  row  = W + static_cast<uint64_t>(r) * row_bytes;
        const uint16_t* drow = Wd != nullptr ? Wd + static_cast<uint64_t>(r) * d_stride : nullptr;
        for (int c = sub; c < n_chunks; c += L) {
            Chunk<TYPE> w;
            w.load(row, drow, c, n_sb);
#pragma unroll
            for (int i = 0; i < NT; ++i) {
                if (NT == 1 || i < T) acc[i] += w.dot(aq + i * K, ads + i * (K / 32));
            }
        }
    }
#pragma unroll
    for (int i = 0; i < NT; ++i) {
        float a = acc[i];
#pragma unroll
        for (int o = L / 2; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        if (sub == 0 && r < rows && (NT == 1 || i < T)) {
            y[i * rows + r] = a;
        }
    }
}

template <uint32_t TYPE, int WPR, int NT>
__global__ void __launch_bounds__(kThreads) matvec_f_kernel(const uint8_t* __restrict__ W, uint64_t row_bytes,
                                                            int64_t rows, const float* __restrict__ x,
                                                            int64_t x_stride, float* __restrict__ y, int K, int T) {
    constexpr int kRowsPerBlock = kThreads / 32 / WPR;
    constexpr int kVec          = TYPE == GGML_TYPE_F32 ? 4 : 8;
    __shared__ float partial[NT][kThreads / 32];
    const int        warp = threadIdx.x / 32;
    const int        lane = threadIdx.x % 32;
    const int64_t    r    = static_cast<int64_t>(blockIdx.x) * kRowsPerBlock + warp / WPR;
    const int        t    = (warp % WPR) * 32 + lane;
    float            acc[NT];
#pragma unroll
    for (int i = 0; i < NT; ++i) acc[i] = 0.0f;
    if (r < rows) {
        const uint8_t* row = W + static_cast<uint64_t>(r) * row_bytes;
        for (int k = t * kVec; k < K; k += WPR * 32 * kVec) {
            const uint4 w = *reinterpret_cast<const uint4*>(row + static_cast<size_t>(k) * (kVec == 8 ? 2 : 4));
#pragma unroll
            for (int i = 0; i < NT; ++i) {
                if (NT > 1 && i >= T) continue;
                const float* xi = x + i * x_stride;
                const float4 a  = __ldg(reinterpret_cast<const float4*>(xi + k));
                if constexpr (TYPE == GGML_TYPE_BF16) {
                    const float4 b = __ldg(reinterpret_cast<const float4*>(xi + k + 4));
                    acc[i] += __uint_as_float(w.x << 16) * bf16_round(a.x) +
                              __uint_as_float(w.x & 0xffff0000u) * bf16_round(a.y) +
                              __uint_as_float(w.y << 16) * bf16_round(a.z) +
                              __uint_as_float(w.y & 0xffff0000u) * bf16_round(a.w) +
                              __uint_as_float(w.z << 16) * bf16_round(b.x) +
                              __uint_as_float(w.z & 0xffff0000u) * bf16_round(b.y) +
                              __uint_as_float(w.w << 16) * bf16_round(b.z) +
                              __uint_as_float(w.w & 0xffff0000u) * bf16_round(b.w);
                } else {
                    acc[i] += __uint_as_float(w.x) * a.x + __uint_as_float(w.y) * a.y + __uint_as_float(w.z) * a.z +
                              __uint_as_float(w.w) * a.w;
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < NT; ++i) {
        float a = warp_sum(acc[i]);
        if constexpr (WPR > 1) {
            if (lane == 0) partial[i][warp] = a;
            __syncthreads();
            if (lane == 0 && warp % WPR == 0) {
                for (int w = 1; w < WPR; ++w) a += partial[i][warp + w];
            }
        }
        if (lane == 0 && warp % WPR == 0 && r < rows && (NT == 1 || i < T)) {
            y[i * rows + r] = a;
        }
    }
}

// High-throughput MMQ dense kernel parameterized by WARPS (8 -> 128 rows/block for prefill, 2 -> 32 rows/block
// or 1 -> 16 rows/block for small-T DFlash-2 verify!) with optional Split-K along blockIdx.z.
template <uint32_t TYPE, int NT, int WARPS, bool SPLIT_K = false>
__global__ void __launch_bounds__(WARPS * 32, WARPS <= 2 ? 4 : 2) mmq_dense_kernel(
    const uint8_t* __restrict__ W, const uint16_t* __restrict__ Wd, uint64_t row_bytes, uint64_t d_stride,
    int64_t rows, int K, const int8_t* __restrict__ xq, const float2* __restrict__ xds, int T,
    float* __restrict__ y, int sk_count) {
    extern __shared__ __align__(16) uint8_t smem[];
    constexpr int                           kBlockRows = 16 * WARPS;
    const int                               t0         = blockIdx.x * 8 * NT;
    const int                               nt         = min(8 * NT, T - t0);
    const int                               n_sb       = K / mmq::kSlab;
    int                                     sb0        = 0;
    int                                     sb1        = n_sb;
    if constexpr (SPLIT_K) {
        const int sk   = static_cast<int>(blockIdx.z);
        const int step = (n_sb + sk_count - 1) / sk_count;
        sb0            = sk * step;
        sb1            = min(n_sb, sb0 + step);
    }

    const int       lane        = threadIdx.x % 32;
    const int64_t   r0          = static_cast<int64_t>(blockIdx.y) * kBlockRows + (threadIdx.x >> 5) * 16 + (lane >> 2);
    const int64_t   r1          = r0 + 8;
    const uint8_t*  rowp[1][2]  = {{r0 < rows ? W + static_cast<uint64_t>(r0) * row_bytes : nullptr,
                                    r1 < rows ? W + static_cast<uint64_t>(r1) * row_bytes : nullptr}};
    const uint16_t* drowp[1][2] = {
        {Wd != nullptr && r0 < rows ? Wd + static_cast<uint64_t>(r0) * d_stride : nullptr,
         Wd != nullptr && r1 < rows ? Wd + static_cast<uint64_t>(r1) * d_stride : nullptr}};
    auto stage = [&](int sb, int8_t* sq, float2* sds) {
        mmq::stage_q8<NT>([&](int j) { return j < nt ? t0 + j : -1; }, xq, xds, K, sb, sq, sds);
    };
    float acc[1][NT][4];
    mmq::tile_range<TYPE, 1, NT, (WARPS == 1)>(rowp, drowp, n_sb, sb0, sb1, (nt + 7) / 8, smem, stage, acc);

    const size_t base = SPLIT_K ? (static_cast<size_t>(blockIdx.z) * static_cast<size_t>(T) * rows) : 0;
    const int    t    = lane & 3;
#pragma unroll
    for (int n = 0; n < NT; ++n) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int     j = 8 * n + 2 * t + (i & 1);
            const int64_t r = i < 2 ? r0 : r1;
            if (j < nt && r < rows) y[base + static_cast<size_t>(t0 + j) * rows + r] = acc[0][n][i];
        }
    }
}

__global__ void __launch_bounds__(256) splitk_reduce_kernel(const float* __restrict__ partial, float* __restrict__ out,
                                                            size_t n_elems, int sk) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_elems) return;
    float s = partial[i];
    for (int k = 1; k < sk; ++k) s += partial[static_cast<size_t>(k) * n_elems + i];
    out[i] = s;
}

// Fused batched Q + K + V + Gate Q4_K MMQ using register-direct repacked WFrag<Q4_K> (1 launch instead of 4!).
// Requires rq, rk, rv, rg to be multiples of 16 * WARPS so each CTA owns a single output tensor cleanly.
template <int NT, int WARPS>
__global__ void __launch_bounds__(WARPS * 32, WARPS <= 2 ? 4 : 2) mmq_dense_qkvg_q4k_kernel(
    const uint8_t* __restrict__ Wq, const uint16_t* __restrict__ Wqd, const uint8_t* __restrict__ Wk,
    const uint16_t* __restrict__ Wkd, const uint8_t* __restrict__ Wv, const uint16_t* __restrict__ Wvd,
    const uint8_t* __restrict__ Wg, const uint16_t* __restrict__ Wgd, uint64_t row_bytes, uint64_t d_stride,
    int64_t rq, int64_t rk, int64_t rv, int64_t rg, int K, const int8_t* __restrict__ xq,
    const float2* __restrict__ xds, int T, float* __restrict__ yq, float* __restrict__ yk, float* __restrict__ yv,
    float* __restrict__ yg) {
    extern __shared__ __align__(16) uint8_t smem[];
    constexpr int                           kBlockRows = 16 * WARPS;
    int64_t                                 gr_base    = static_cast<int64_t>(blockIdx.y) * kBlockRows;
    const uint8_t*                          W          = nullptr;
    const uint16_t*                         Wd         = nullptr;
    float*                                  y          = nullptr;
    int64_t                                 rows       = 0;
    if (gr_base < rq) {
        W = Wq; Wd = Wqd; y = yq; rows = rq;
    } else if (gr_base < rq + rk) {
        gr_base -= rq; W = Wk; Wd = Wkd; y = yk; rows = rk;
    } else if (gr_base < rq + rk + rv) {
        gr_base -= (rq + rk); W = Wv; Wd = Wvd; y = yv; rows = rv;
    } else {
        gr_base -= (rq + rk + rv); W = Wg; Wd = Wgd; y = yg; rows = rg;
    }

    const int       t0          = blockIdx.x * 8 * NT;
    const int       nt          = min(8 * NT, T - t0);
    const int       n_sb        = K / mmq::kSlab;
    const int       lane        = threadIdx.x % 32;
    const int64_t   r0          = gr_base + (threadIdx.x >> 5) * 16 + (lane >> 2);
    const int64_t   r1          = r0 + 8;
    const uint8_t*  rowp[1][2]  = {{r0 < rows ? W + static_cast<uint64_t>(r0) * row_bytes : nullptr,
                                    r1 < rows ? W + static_cast<uint64_t>(r1) * row_bytes : nullptr}};
    const uint16_t* drowp[1][2] = {{r0 < rows ? Wd + static_cast<uint64_t>(r0) * d_stride : nullptr,
                                    r1 < rows ? Wd + static_cast<uint64_t>(r1) * d_stride : nullptr}};
    auto            stage       = [&](int sb, int8_t* sq, float2* sds) {
        mmq::stage_q8<NT>([&](int j) { return j < nt ? t0 + j : -1; }, xq, xds, K, sb, sq, sds);
    };
    float acc[1][NT][4];
    mmq::tile_range<GGML_TYPE_Q4_K, 1, NT, (WARPS == 1)>(rowp, drowp, n_sb, 0, n_sb, (nt + 7) / 8, smem, stage, acc);

    const int t = lane & 3;
#pragma unroll
    for (int n = 0; n < NT; ++n) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int     j = 8 * n + 2 * t + (i & 1);
            const int64_t r = i < 2 ? r0 : r1;
            if (j < nt && r < rows) y[static_cast<size_t>(t0 + j) * rows + r] = acc[0][n][i];
        }
    }
}

// Fused batched Q + K + V Q4_K MMQ for DFlash-2 (1 launch instead of 3 + Split-K reduces!).
template <int NT, int WARPS>
__global__ void __launch_bounds__(WARPS * 32, WARPS <= 2 ? 4 : 2) mmq_dense_qkv_q4k_kernel(
    const uint8_t* __restrict__ Wq, const uint16_t* __restrict__ Wqd, const uint8_t* __restrict__ Wk,
    const uint16_t* __restrict__ Wkd, const uint8_t* __restrict__ Wv, const uint16_t* __restrict__ Wvd,
    uint64_t row_bytes, uint64_t d_stride, int64_t rq, int64_t rk, int64_t rv, int K, const int8_t* __restrict__ xq,
    const float2* __restrict__ xds, int T, float* __restrict__ yq, float* __restrict__ yk, float* __restrict__ yv) {
    extern __shared__ __align__(16) uint8_t smem[];
    constexpr int                           kBlockRows = 16 * WARPS;
    int64_t                                 gr_base    = static_cast<int64_t>(blockIdx.y) * kBlockRows;
    const uint8_t*                          W          = nullptr;
    const uint16_t*                         Wd         = nullptr;
    float*                                  y          = nullptr;
    int64_t                                 rows       = 0;
    if (gr_base < rq) {
        W = Wq; Wd = Wqd; y = yq; rows = rq;
    } else if (gr_base < rq + rk) {
        gr_base -= rq; W = Wk; Wd = Wkd; y = yk; rows = rk;
    } else {
        gr_base -= (rq + rk); W = Wv; Wd = Wvd; y = yv; rows = rv;
    }

    const int       t0          = blockIdx.x * 8 * NT;
    const int       nt          = min(8 * NT, T - t0);
    const int       n_sb        = K / mmq::kSlab;
    const int       lane        = threadIdx.x % 32;
    const int64_t   r0          = gr_base + (threadIdx.x >> 5) * 16 + (lane >> 2);
    const int64_t   r1          = r0 + 8;
    const uint8_t*  rowp[1][2]  = {{r0 < rows ? W + static_cast<uint64_t>(r0) * row_bytes : nullptr,
                                    r1 < rows ? W + static_cast<uint64_t>(r1) * row_bytes : nullptr}};
    const uint16_t* drowp[1][2] = {{r0 < rows ? Wd + static_cast<uint64_t>(r0) * d_stride : nullptr,
                                    r1 < rows ? Wd + static_cast<uint64_t>(r1) * d_stride : nullptr}};
    auto            stage       = [&](int sb, int8_t* sq, float2* sds) {
        mmq::stage_q8<NT>([&](int j) { return j < nt ? t0 + j : -1; }, xq, xds, K, sb, sq, sds);
    };
    float acc[1][NT][4];
    mmq::tile_range<GGML_TYPE_Q4_K, 1, NT, (WARPS == 1)>(rowp, drowp, n_sb, 0, n_sb, (nt + 7) / 8, smem, stage, acc);

    const int t = lane & 3;
#pragma unroll
    for (int n = 0; n < NT; ++n) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int     j = 8 * n + 2 * t + (i & 1);
            const int64_t r = i < 2 ? r0 : r1;
            if (j < nt && r < rows) y[static_cast<size_t>(t0 + j) * rows + r] = acc[0][n][i];
        }
    }
}

// Fused T <= 16 Q4_K gate + up + SwiGLU + q8 quantize kernel (727-748 GB/s cold HBM vs 556 GB/s separate!).
// Stages x_q8 ONCE for both W_gate and W_up and quantizes silu(g)*u directly to out_q8 via shared memory —
// completely eliminating intermediate [T, 19968] FP32 ffn_gate/ffn_up/ffn_mid traffic and swiglu_mul launch!
template <int NT, int WARPS>
__global__ void __launch_bounds__(WARPS * 32, WARPS <= 2 ? 4 : 2) mmq_gate_up_swiglu_q4k_t16_kernel(
    const uint8_t* __restrict__ Wg, const uint16_t* __restrict__ Wgd, uint64_t rb_g, uint64_t ds_g,
    const uint8_t* __restrict__ Wu, const uint16_t* __restrict__ Wud, uint64_t rb_u, uint64_t ds_u, int64_t rows, int K,
    const int8_t* __restrict__ xq, const float2* __restrict__ xds, int T, int8_t* __restrict__ out_q,
    float2* __restrict__ out_ds) {
    extern __shared__ __align__(16) uint8_t smem[];
    constexpr int                           kBlockRows = 16 * WARPS;
    int8_t*                                 sq         = reinterpret_cast<int8_t*>(smem);
    float2*                                 sds        = reinterpret_cast<float2*>(smem + static_cast<size_t>(8 * NT) * mmq::kSlabStride);
    const int                               t0         = blockIdx.x * 8 * NT;
    const int                               nt         = min(8 * NT, T - t0);
    const int                               n_sb       = K / mmq::kSlab;
    const int                               warp       = threadIdx.x >> 5;
    const int                               lane       = threadIdx.x & 31;
    const int                               g          = lane >> 2;
    const int                               t          = lane & 3;
    const int64_t                           rbase      = static_cast<int64_t>(blockIdx.y) * kBlockRows;
    const int64_t                           r0         = rbase + warp * 16 + g;
    const int64_t                           r1         = r0 + 8;
    const uint8_t*                          rg0        = r0 < rows ? Wg + static_cast<uint64_t>(r0) * rb_g : nullptr;
    const uint8_t*                          rg1        = r1 < rows ? Wg + static_cast<uint64_t>(r1) * rb_g : nullptr;
    const uint16_t*                         dg0        = r0 < rows ? Wgd + static_cast<uint64_t>(r0) * ds_g : nullptr;
    const uint16_t*                         dg1        = r1 < rows ? Wgd + static_cast<uint64_t>(r1) * ds_g : nullptr;
    const uint8_t*                          ru0        = r0 < rows ? Wu + static_cast<uint64_t>(r0) * rb_u : nullptr;
    const uint8_t*                          ru1        = r1 < rows ? Wu + static_cast<uint64_t>(r1) * rb_u : nullptr;
    const uint16_t*                         du0        = r0 < rows ? Wud + static_cast<uint64_t>(r0) * ds_u : nullptr;
    const uint16_t*                         du1        = r1 < rows ? Wud + static_cast<uint64_t>(r1) * ds_u : nullptr;

    float acc_g[NT][4], acc_u[NT][4];
#pragma unroll
    for (int n = 0; n < NT; ++n) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc_g[n][i] = 0.0f;
            acc_u[n][i] = 0.0f;
        }
    }
    const mmq::Slab x{sq, sds};
    const int       n_active = (nt + 7) >> 3;

    for (int sb = 0; sb < n_sb; ++sb) {
        mmq::stage_q8<NT>([&](int j) { return j < nt ? t0 + j : -1; }, xq, xds, K, sb, sq, sds);
        __syncthreads();
        mmq::WFrag<GGML_TYPE_Q4_K> wg;
        wg.load(rg0, rg1, dg0, dg1, sb, n_sb, t);
        wg.template mma<NT>(x, n_active, g, t, acc_g);
        mmq::WFrag<GGML_TYPE_Q4_K> wu;
        wu.load(ru0, ru1, du0, du1, sb, n_sb, t);
        wu.template mma<NT>(x, n_active, g, t, acc_u);
        __syncthreads();
    }

    // Repurpose smem as [8*NT][16*WARPS] float so warps quantize contiguous 32-element q8 blocks directly.
    float* sm_out = reinterpret_cast<float*>(smem);
#pragma unroll
    for (int n = 0; n < NT; ++n) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int j  = 8 * n + 2 * t + (i & 1);
            const int lr = warp * 16 + g + (i < 2 ? 0 : 8);
            if (j < nt) sm_out[j * kBlockRows + lr] = siluf_(acc_g[n][i]) * acc_u[n][i];
        }
    }
    __syncthreads();
    for (int j = warp; j < nt; j += WARPS) {
        for (int grp = 0; grp < kBlockRows; grp += 32) {
            const int64_t r = rbase + grp + lane;
            if (r < rows) {
                const size_t idx = static_cast<size_t>(t0 + j) * rows + r;
                store_q8_block(sm_out[j * kBlockRows + grp + lane], static_cast<int>(idx), out_q, out_ds);
            }
        }
    }
}

__global__ void quantize_act_kernel(const float* __restrict__ x, int n, int8_t* __restrict__ q,
                                    float2* __restrict__ ds) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) store_q8_block(x[i], i, q, ds);
}

__global__ void to_bf16_kernel(const float* __restrict__ x, int n, __nv_bfloat16* __restrict__ y) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2bfloat16_rn(x[i]);
}

int sm_count() {
    static int n[16] = {};
    int        dev   = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    if (dev >= 16) throw std::runtime_error("sm_count: device index out of range");
    if (n[dev] == 0) CUDA_CHECK(cudaDeviceGetAttribute(&n[dev], cudaDevAttrMultiProcessorCount, dev));
    return n[dev];
}

template <uint32_t TYPE>
void launch_matmul_q8(const DeviceTensor& W, const ActQ8& x, int T, float* y, cudaStream_t stream,
                      float* split_buf = nullptr, size_t split_cap = 0) {
    const int64_t K    = W.ne[0];
    const int64_t rows = W.rows();
    if (x.q == nullptr || x.ds == nullptr) {
        throw std::runtime_error(strfmt("matmul: %s weights need q8 activations", ggml_type_name(TYPE).c_str()));
    }
    if (K % mmq::kSlab != 0) {
        throw std::runtime_error(strfmt("matmul: %s rows of %lld values not multiple of 256",
                                        ggml_type_name(TYPE).c_str(), static_cast<long long>(K)));
    }
    const int n_sm = sm_count();
    const int n_sb = static_cast<int>(K / mmq::kSlab);
    auto      pick_sk = [&](int64_t base_blocks, int target_mult) -> int {
        if (split_buf == nullptr || base_blocks <= 0) return 1;
        const size_t n_elems = static_cast<size_t>(T) * static_cast<size_t>(rows);
        if (n_elems == 0 || split_cap < 2 * n_elems) return 1;
        const int target_blocks = target_mult * n_sm;
        if (base_blocks >= target_blocks) return 1;
        int sk = static_cast<int>((target_blocks + base_blocks - 1) / base_blocks);
        sk     = std::min(sk, static_cast<int>(split_cap / n_elems));
        sk     = std::min(sk, std::max(1, n_sb / 4));
        sk     = std::min(sk, 8);
        return std::max(1, sk);
    };

    auto go = [&](auto nt_c, auto w_c, int sk) {
        constexpr int NT    = decltype(nt_c)::value;
        constexpr int WARPS = decltype(w_c)::value;
        const int64_t rb    = (rows + 16 * WARPS - 1) / (16 * WARPS);
        const int     tb    = (T + 8 * NT - 1) / (8 * NT);
        if (sk > 1) {
            const dim3 grid(static_cast<unsigned>(tb), static_cast<unsigned>(rb), static_cast<unsigned>(sk));
            mmq_dense_kernel<TYPE, NT, WARPS, true><<<grid, WARPS * 32, mmq::smem_bytes(NT), stream>>>(
                W.data, W.scales, W.payload_row_bytes(), W.scale_row_elems(), rows, static_cast<int>(K), x.q, x.ds, T,
                split_buf, sk);
            const size_t n_elems = static_cast<size_t>(T) * static_cast<size_t>(rows);
            splitk_reduce_kernel<<<static_cast<unsigned>((n_elems + 255) / 256), 256, 0, stream>>>(
                split_buf, y, n_elems, sk);
        } else {
            const dim3 grid(static_cast<unsigned>(tb), static_cast<unsigned>(rb));
            mmq_dense_kernel<TYPE, NT, WARPS, false><<<grid, WARPS * 32, mmq::smem_bytes(NT), stream>>>(
                W.data, W.scales, W.payload_row_bytes(), W.scale_row_elems(), rows, static_cast<int>(K), x.q, x.ds, T,
                y, 1);
        }
    };

    // Small-row projections (attn_k / attn_v = 256 rows): 1 warp/block (16 rows/block, zero __syncthreads) + Split-K!
    if (rows <= 1024) {
        const int64_t rb1 = (rows + 15) / 16;
        if (T >= 64) {
            go(std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{}, 1);
        } else {
            const int tb = (T + 15) / 16;
            go(std::integral_constant<int, 2>{}, std::integral_constant<int, 1>{}, pick_sk(tb * rb1, 4));
        }
        return;
    }
    // Small-T (DFlash-2 T=15/16 verify & draft!): WARPS=2 (32 rows/block) hits 801 GB/s cold HBM on lm_head
    // and saturates all 128 SMs via Split-K on narrow projections (SK=8 for large-K ffn_down, SK=4 for attn_o)!
    if (T <= 32) {
        const int64_t rb2 = (rows + 31) / 32;
        if (T <= 16) {
            const int sk_mult = (n_sb >= 64) ? 12 : 6;
            const int sk      = (rb2 >= 4 * n_sm) ? 1 : pick_sk(rb2, sk_mult);
            go(std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{}, sk);
        } else {
            const int64_t rb4 = (rows + 63) / 64;
            if (rb4 >= 6 * n_sm) {
                go(std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{}, 1);
            } else {
                go(std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{}, pick_sk(2 * rb2, 5));
            }
        }
        return;
    }
    const int64_t row_blocks = (rows + 127) / 128;
    if (T >= 64 && (T + 63) / 64 * row_blocks >= 2 * n_sm) {
        go(std::integral_constant<int, 8>{}, std::integral_constant<int, 8>{}, 1);
    } else if (T >= 32 && (T + 31) / 32 * row_blocks >= 2 * n_sm) {
        go(std::integral_constant<int, 4>{}, std::integral_constant<int, 8>{}, 1);
    } else {
        go(std::integral_constant<int, 2>{}, std::integral_constant<int, 8>{}, 1);
    }
}

template <class F>
void with_nt(int T, F&& go) {
    if (T == 1) go(std::integral_constant<int, 1>{});
    else if (T == 2) go(std::integral_constant<int, 2>{});
    else if (T <= 4) go(std::integral_constant<int, 4>{});
    else go(std::integral_constant<int, 8>{});
}

// Generic T=1 high-bandwidth GEMV (Q6_K / Q8_0): 4 warps/block (128 threads), 2 rows/warp -> 8 rows/block.
template <uint32_t TYPE>
__global__ void __launch_bounds__(128) matvec_q8_t1_nr2_kernel(const uint8_t* __restrict__ W,
                                                               const uint16_t* __restrict__ Wd, uint64_t row_bytes,
                                                               uint64_t d_stride, int64_t rows,
                                                               const int8_t* __restrict__ xq,
                                                               const float2* __restrict__ xds, float* __restrict__ y,
                                                               int n_chunks) {
    const int     warp = threadIdx.x >> 5;
    const int     lane = threadIdx.x & 31;
    const int64_t r0   = (static_cast<int64_t>(blockIdx.x) * 4 + warp) * 2;
    const int64_t r1   = r0 + 1;
    if (r0 >= rows) return;
    const bool      has1  = r1 < rows;
    const uint8_t*  row0  = W + static_cast<uint64_t>(r0) * row_bytes;
    const uint8_t*  row1  = has1 ? W + static_cast<uint64_t>(r1) * row_bytes : row0;
    const uint16_t* drow0 = Wd != nullptr ? Wd + static_cast<uint64_t>(r0) * d_stride : nullptr;
    const uint16_t* drow1 = (Wd != nullptr && has1) ? Wd + static_cast<uint64_t>(r1) * d_stride : drow0;

    const int       n_sb  = n_chunks >> 2;
    float a0 = 0.0f, a1 = 0.0f;
    for (int c = lane; c < n_chunks; c += 32) {
        Chunk<TYPE> w0, w1;
        w0.load(row0, drow0, c, n_sb);
        if (has1) w1.load(row1, drow1, c, n_sb);
        a0 += w0.dot(xq, xds);
        if (has1) a1 += w1.dot(xq, xds);
    }
    a0 = warp_sum(a0);
    a1 = warp_sum(a1);
    if (lane == 0) {
        y[r0] = a0;
        if (has1) y[r1] = a1;
    }
}

template <uint32_t TYPE>
__global__ void __launch_bounds__(128) matvec_q8_t1_smallrow_kernel(const uint8_t* __restrict__ W,
                                                                    const uint16_t* __restrict__ Wd, uint64_t row_bytes,
                                                                    uint64_t d_stride, int64_t rows,
                                                                    const int8_t* __restrict__ xq,
                                                                    const float2* __restrict__ xds,
                                                                    float* __restrict__ y, int n_chunks) {
    const int64_t r = blockIdx.x;
    if (r >= rows) return;
    const uint8_t*  row  = W + static_cast<uint64_t>(r) * row_bytes;
    const uint16_t* drow = Wd != nullptr ? Wd + static_cast<uint64_t>(r) * d_stride : nullptr;
    const int       n_sb = n_chunks >> 2;
    float           acc  = 0.0f;
    for (int c = threadIdx.x; c < n_chunks; c += 128) {
        Chunk<TYPE> w;
        w.load(row, drow, c, n_sb);
        acc += w.dot(xq, xds);
    }
    __shared__ float sm[4];
    const float      total = block_sum(acc, sm);
    if (threadIdx.x == 0) y[r] = total;
}

template <uint32_t TYPE>
__global__ void __launch_bounds__(256) matvec_gate_up_swiglu_q8_kernel(
    const uint8_t* __restrict__ Wg, const uint16_t* __restrict__ Wgd, uint64_t row_bytes_g, uint64_t d_stride_g,
    const uint8_t* __restrict__ Wu, const uint16_t* __restrict__ Wud, uint64_t row_bytes_u, uint64_t d_stride_u,
    int64_t rows, const int8_t* __restrict__ xq, const float2* __restrict__ xds, int8_t* __restrict__ out_q,
    float2* __restrict__ out_ds, int n_chunks) {
    __shared__ float sm_mid[32];
    const int        warp  = threadIdx.x >> 5;
    const int        lane  = threadIdx.x & 31;
    const int64_t    rbase = static_cast<int64_t>(blockIdx.x) * 32;

#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int     local_r = p * 8 + warp;
        const int64_t r       = rbase + local_r;
        if (r < rows) {
            const uint8_t*  rg  = Wg + static_cast<uint64_t>(r) * row_bytes_g;
            const uint8_t*  ru  = Wu + static_cast<uint64_t>(r) * row_bytes_u;
            const uint16_t* dg  = Wgd != nullptr ? Wgd + static_cast<uint64_t>(r) * d_stride_g : nullptr;
            const uint16_t* du  = Wud != nullptr ? Wud + static_cast<uint64_t>(r) * d_stride_u : nullptr;
            const int n_sb = n_chunks >> 2;
            float     ag   = 0.0f;
            float     au   = 0.0f;
            for (int c = lane; c < n_chunks; c += 32) {
                Chunk<TYPE> wg, wu;
                wg.load(rg, dg, c, n_sb);
                wu.load(ru, du, c, n_sb);
                ag += wg.dot(xq, xds);
                au += wu.dot(xq, xds);
            }
            ag = warp_sum(ag);
            au = warp_sum(au);
            if (lane == 0) sm_mid[local_r] = siluf_(ag) * au;
        }
    }
    __syncthreads();
    if (warp == 0) {
        const int64_t r = rbase + lane;
        const float   v = r < rows ? sm_mid[lane] : 0.0f;
        store_q8_block(v, static_cast<int>(r), out_q, out_ds);
    }
}

template <uint32_t TYPE>
void launch_q8(const DeviceTensor& W, const ActQ8& x, int T, float* y, cudaStream_t stream) {
    const int64_t K        = W.ne[0];
    const int64_t rows     = W.rows();
    const int     n_chunks = static_cast<int>(K / Chunk<TYPE>::kValues);
    if (K % Chunk<TYPE>::kValues != 0 || n_chunks < 4) {
        throw std::runtime_error(strfmt("matvec: %s rows of %lld values unsupported",
                                        ggml_type_name(TYPE).c_str(), static_cast<long long>(K)));
    }
    if (T == 1 && n_chunks >= 32) {
        if (rows <= 512) {
            matvec_q8_t1_smallrow_kernel<TYPE><<<static_cast<unsigned>(rows), 128, 0, stream>>>(
                W.data, W.scales, W.payload_row_bytes(), W.scale_row_elems(), rows, x.q, x.ds, y, n_chunks);
            return;
        }
        const unsigned grid = static_cast<unsigned>((rows + 7) / 8);
        matvec_q8_t1_nr2_kernel<TYPE><<<grid, 128, 0, stream>>>(
            W.data, W.scales, W.payload_row_bytes(), W.scale_row_elems(), rows, x.q, x.ds, y, n_chunks);
        return;
    }
    const size_t smem_bytes =
        static_cast<size_t>(T) * (static_cast<size_t>(K) + static_cast<size_t>(K / 32) * sizeof(float2));
    const bool use_smem = T > 1 && K % 32 == 0 && smem_bytes <= 24576;
    auto       go       = [&](auto lanes) {
        constexpr int L    = decltype(lanes)::value;
        const auto    grid = static_cast<unsigned>((rows + kThreads / L - 1) / (kThreads / L));
        with_nt(T, [&](auto nt) {
            constexpr int NT = decltype(nt)::value;
            if (use_smem) {
                matvec_q8_kernel<TYPE, L, NT, true><<<grid, kThreads, smem_bytes, stream>>>(
                    W.data, W.scales, W.payload_row_bytes(), W.scale_row_elems(), rows, x.q, x.ds, y, n_chunks, T);
            } else {
                matvec_q8_kernel<TYPE, L, NT, false><<<grid, kThreads, 0, stream>>>(
                    W.data, W.scales, W.payload_row_bytes(), W.scale_row_elems(), rows, x.q, x.ds, y, n_chunks, T);
            }
        });
    };
    if (n_chunks >= 32) go(std::integral_constant<int, 32>{});
    else if (n_chunks >= 16) go(std::integral_constant<int, 16>{});
    else if (n_chunks >= 8) go(std::integral_constant<int, 8>{});
    else go(std::integral_constant<int, 4>{});
}

template <uint32_t TYPE>
void launch_f(const DeviceTensor& W, const float* x, int64_t x_stride, int T, float* y, cudaStream_t stream) {
    const int64_t K    = W.ne[0];
    const int64_t rows = W.rows();
    with_nt(T, [&](auto nt) {
        constexpr int NT = decltype(nt)::value;
        if (rows < 2048) {
            matvec_f_kernel<TYPE, 8, NT><<<static_cast<unsigned>(rows), kThreads, 0, stream>>>(
                W.data, W.row_bytes(), rows, x, x_stride, y, static_cast<int>(K), T);
        } else {
            matvec_f_kernel<TYPE, 1, NT><<<static_cast<unsigned>((rows + 7) / 8), kThreads, 0, stream>>>(
                W.data, W.row_bytes(), rows, x, x_stride, y, static_cast<int>(K), T);
        }
    });
}

} // namespace

void quantize_act(const float* x, int n, ActQ8 out, cudaStream_t stream) {
    quantize_act_kernel<<<(n + kThreads - 1) / kThreads, kThreads, 0, stream>>>(x, n, out.q, out.ds);
    CUDA_CHECK(cudaGetLastError());
}

void to_bf16(const float* x, int n, uint16_t* out, cudaStream_t stream) {
    to_bf16_kernel<<<(n + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        x, n, reinterpret_cast<__nv_bfloat16*>(out));
    CUDA_CHECK(cudaGetLastError());
}

void matvec(const DeviceTensor& W, const Act& x, float* y, cudaStream_t stream, int T, int64_t x_stride) {
    if (T < 1 || T > kMaxMatvecT) {
        throw std::runtime_error(strfmt("matvec: %d vectors (1..%d)", T, kMaxMatvecT));
    }
    if (x_stride == 0) x_stride = W.ne[0];
    switch (W.type) {
        case GGML_TYPE_F32:  launch_f<GGML_TYPE_F32>(W, x.f, x_stride, T, y, stream); break;
        case GGML_TYPE_BF16: launch_f<GGML_TYPE_BF16>(W, x.f, x_stride, T, y, stream); break;
        case GGML_TYPE_Q8_0: launch_q8<GGML_TYPE_Q8_0>(W, x.q8, T, y, stream); break;
        case GGML_TYPE_Q4_K: launch_q8<GGML_TYPE_Q4_K>(W, x.q8, T, y, stream); break;
        case GGML_TYPE_Q6_K: launch_q8<GGML_TYPE_Q6_K>(W, x.q8, T, y, stream); break;
        default:
            throw std::runtime_error(strfmt("matvec: unsupported weight type %s", ggml_type_name(W.type).c_str()));
    }
    CUDA_CHECK(cudaGetLastError());
}

void matmul_q8(const DeviceTensor& W, const ActQ8& x, int T, float* y, cudaStream_t stream) {
    if (T <= kMaxMatvecT) {
        matvec(W, Act{nullptr, x, nullptr}, y, stream, T);
        return;
    }
    switch (W.type) {
        case GGML_TYPE_Q8_0: launch_matmul_q8<GGML_TYPE_Q8_0>(W, x, T, y, stream); break;
        case GGML_TYPE_Q4_K: launch_matmul_q8<GGML_TYPE_Q4_K>(W, x, T, y, stream); break;
        case GGML_TYPE_Q6_K: launch_matmul_q8<GGML_TYPE_Q6_K>(W, x, T, y, stream); break;
        default:
            throw std::runtime_error(strfmt("matmul: %s weights are not quantized", ggml_type_name(W.type).c_str()));
    }
    CUDA_CHECK(cudaGetLastError());
}

void matvec_qkvg_q4k_t1(const DeviceTensor& Wq, const DeviceTensor& Wk, const DeviceTensor& Wv, const DeviceTensor& Wg,
                        const ActQ8& x, float* yq, float* yk, float* yv, float* yg, cudaStream_t stream) {
    const int64_t  rq       = Wq.rows();
    const int64_t  rk       = Wk.rows();
    const int64_t  rv       = Wv.rows();
    const int64_t  rg       = Wg.rows();
    const int      n_chunks = static_cast<int>(Wq.ne[0] / Chunk<GGML_TYPE_Q4_K>::kValues);
    const unsigned grid     = static_cast<unsigned>((rq + rk + rv + rg + 7) / 8);
    matvec_qkvg_q4k_t1_kernel<<<grid, 128, 0, stream>>>(Wq.data, Wq.scales, Wk.data, Wk.scales, Wv.data, Wv.scales,
                                                        Wg.data, Wg.scales, Wq.payload_row_bytes(),
                                                        Wq.scale_row_elems(), rq, rk, rv, rg, x.q, x.ds, yq, yk, yv, yg,
                                                        n_chunks);
    CUDA_CHECK(cudaGetLastError());
}

void matmul_qkvg_q4k(const DeviceTensor& Wq, const DeviceTensor& Wk, const DeviceTensor& Wv, const DeviceTensor& Wg,
                     const ActQ8& x, int T, float* yq, float* yk, float* yv, float* yg, cudaStream_t stream) {
    const int64_t rq   = Wq.rows();
    const int64_t rk   = Wk.rows();
    const int64_t rv   = Wv.rows();
    const int64_t rg   = Wg.rows();
    const int64_t rtot = rq + rk + rv + rg;
    const int     K    = static_cast<int>(Wq.ne[0]);
    const auto    rb   = Wq.payload_row_bytes();
    const auto    ds   = Wq.scale_row_elems();
    if (T <= 16) {
        // WARPS=2 (32 rows/block) beat WARPS=1 by +10% on cold HBM (679 vs 621 GB/s) with ZERO Split-K!
        constexpr int NT = 2, WARPS = 2;
        const dim3    grid(static_cast<unsigned>((T + 15) / 16), static_cast<unsigned>(rtot / (16 * WARPS)));
        mmq_dense_qkvg_q4k_kernel<NT, WARPS><<<grid, WARPS * 32, mmq::smem_bytes(NT), stream>>>(
            Wq.data, Wq.scales, Wk.data, Wk.scales, Wv.data, Wv.scales, Wg.data, Wg.scales, rb, ds, rq, rk, rv, rg, K,
            x.q, x.ds, T, yq, yk, yv, yg);
    } else if (T >= 64) {
        constexpr int NT = 8, WARPS = 8;
        const dim3    grid(static_cast<unsigned>((T + 63) / 64), static_cast<unsigned>(rtot / (16 * WARPS)));
        mmq_dense_qkvg_q4k_kernel<NT, WARPS><<<grid, WARPS * 32, mmq::smem_bytes(NT), stream>>>(
            Wq.data, Wq.scales, Wk.data, Wk.scales, Wv.data, Wv.scales, Wg.data, Wg.scales, rb, ds, rq, rk, rv, rg, K,
            x.q, x.ds, T, yq, yk, yv, yg);
    } else {
        constexpr int NT = 2, WARPS = 2;
        const dim3    grid(static_cast<unsigned>((T + 15) / 16), static_cast<unsigned>(rtot / (16 * WARPS)));
        mmq_dense_qkvg_q4k_kernel<NT, WARPS><<<grid, WARPS * 32, mmq::smem_bytes(NT), stream>>>(
            Wq.data, Wq.scales, Wk.data, Wk.scales, Wv.data, Wv.scales, Wg.data, Wg.scales, rb, ds, rq, rk, rv, rg, K,
            x.q, x.ds, T, yq, yk, yv, yg);
    }
    CUDA_CHECK(cudaGetLastError());
}

void matmul_qkv_q4k(const DeviceTensor& Wq, const DeviceTensor& Wk, const DeviceTensor& Wv, const ActQ8& x, int T,
                    float* yq, float* yk, float* yv, cudaStream_t stream) {
    const int64_t rq   = Wq.rows();
    const int64_t rk   = Wk.rows();
    const int64_t rv   = Wv.rows();
    const int64_t rtot = rq + rk + rv;
    const int     K    = static_cast<int>(Wq.ne[0]);
    const auto    rb   = Wq.payload_row_bytes();
    const auto    ds   = Wq.scale_row_elems();
    constexpr int NT = 2, WARPS = 2;
    const dim3    grid(static_cast<unsigned>((T + 15) / 16), static_cast<unsigned>(rtot / (16 * WARPS)));
    mmq_dense_qkv_q4k_kernel<NT, WARPS><<<grid, WARPS * 32, mmq::smem_bytes(NT), stream>>>(
        Wq.data, Wq.scales, Wk.data, Wk.scales, Wv.data, Wv.scales, rb, ds, rq, rk, rv, K, x.q, x.ds, T, yq, yk, yv);
    CUDA_CHECK(cudaGetLastError());
}

void matmul_gate_up_swiglu_q4k_t16(const DeviceTensor& W_gate, const DeviceTensor& W_up, const ActQ8& x, int T,
                                   ActQ8 out_q8, cudaStream_t stream) {
    const int64_t rows = W_gate.rows();
    const int     K    = static_cast<int>(W_gate.ne[0]);
    constexpr int NT = 2, WARPS = 4;
    const size_t  smem_b = std::max(mmq::smem_bytes(NT), static_cast<size_t>(8 * NT * 16 * WARPS) * sizeof(float));
    const dim3    grid(static_cast<unsigned>((T + 8 * NT - 1) / (8 * NT)),
                       static_cast<unsigned>((rows + 16 * WARPS - 1) / (16 * WARPS)));
    mmq_gate_up_swiglu_q4k_t16_kernel<NT, WARPS><<<grid, WARPS * 32, smem_b, stream>>>(
        W_gate.data, W_gate.scales, W_gate.payload_row_bytes(), W_gate.scale_row_elems(), W_up.data, W_up.scales,
        W_up.payload_row_bytes(), W_up.scale_row_elems(), rows, K, x.q, x.ds, T, out_q8.q, out_q8.ds);
    CUDA_CHECK(cudaGetLastError());
}

void matvec_gate_up_swiglu_q8(const DeviceTensor& W_gate, const DeviceTensor& W_up, const ActQ8& x, ActQ8 out_q8,
                              cudaStream_t stream) {
    const int64_t  K    = W_gate.ne[0];
    const int64_t  rows = W_gate.rows();
    const unsigned grid = static_cast<unsigned>((rows + 31) / 32);
    auto           go   = [&](auto type_c) {
        constexpr uint32_t TYPE     = decltype(type_c)::value;
        const int          n_chunks = static_cast<int>(K / Chunk<TYPE>::kValues);
        matvec_gate_up_swiglu_q8_kernel<TYPE><<<grid, 256, 0, stream>>>(
            W_gate.data, W_gate.scales, W_gate.payload_row_bytes(), W_gate.scale_row_elems(), W_up.data, W_up.scales,
            W_up.payload_row_bytes(), W_up.scale_row_elems(), rows, x.q, x.ds, out_q8.q, out_q8.ds, n_chunks);
    };
    switch (W_gate.type) {
        case GGML_TYPE_Q6_K: go(std::integral_constant<uint32_t, GGML_TYPE_Q6_K>{}); break;
        case GGML_TYPE_Q8_0: go(std::integral_constant<uint32_t, GGML_TYPE_Q8_0>{}); break;
        case GGML_TYPE_Q4_K: go(std::integral_constant<uint32_t, GGML_TYPE_Q4_K>{}); break;
        default: throw std::runtime_error("matvec_gate_up_swiglu_q8: unsupported type");
    }
    CUDA_CHECK(cudaGetLastError());
}

#define CUBLAS_CHECK(call)                                                                                      \
    do {                                                                                                        \
        const cublasStatus_t st_ = (call);                                                                      \
        if (st_ != CUBLAS_STATUS_SUCCESS) {                                                                     \
            throw std::runtime_error(strfmt("%s:%d: %s failed: %s", __FILE__, __LINE__, #call,                  \
                                            cublasGetStatusString(st_)));                                       \
        }                                                                                                       \
    } while (0)

Gemm::Gemm(cudaStream_t stream) : stream_(stream) {
    cublasHandle_t h = nullptr;
    CUBLAS_CHECK(cublasCreate(&h));
    handle_ = h;
    CUBLAS_CHECK(cublasSetStream(h, stream));
    // Pre-allocate 4 MiB cuBLAS workspace so cublasGemmEx never allocates during CUDA Graph capture.
    CUDA_CHECK(cudaMalloc(&cublas_ws_, 4ull << 20));
    CUBLAS_CHECK(cublasSetWorkspace(h, cublas_ws_, 4ull << 20));
    // Pre-allocate 8 MiB deterministic Split-K reduction buffer (zero mallocs during CUDA Graph capture!).
    split_cap_ = 2ull << 20; // 2,097,152 floats = 8 MiB
    CUDA_CHECK(cudaMalloc(&split_, split_cap_ * sizeof(float)));
}

Gemm::~Gemm() {
    cublasDestroy(static_cast<cublasHandle_t>(handle_));
    cudaFree(cublas_ws_);
    cudaFree(split_);
}

void Gemm::run(const DeviceTensor& W, const Act& x, int T, float* y) {
    const int64_t K    = W.ne[0];
    const int64_t rows = W.rows();
    if (W.type != GGML_TYPE_F32 && W.type != GGML_TYPE_BF16) {
        if (T <= kMaxMatvecT) {
            matvec(W, Act{nullptr, x.q8, nullptr}, y, stream_, T);
            return;
        }
        switch (W.type) {
            case GGML_TYPE_Q8_0: launch_matmul_q8<GGML_TYPE_Q8_0>(W, x.q8, T, y, stream_, split_, split_cap_); break;
            case GGML_TYPE_Q4_K: launch_matmul_q8<GGML_TYPE_Q4_K>(W, x.q8, T, y, stream_, split_, split_cap_); break;
            case GGML_TYPE_Q6_K: launch_matmul_q8<GGML_TYPE_Q6_K>(W, x.q8, T, y, stream_, split_, split_cap_); break;
            default:
                throw std::runtime_error(strfmt("matmul: %s weights are not quantized", ggml_type_name(W.type).c_str()));
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (T <= kMaxMatvecT && x.f != nullptr) {
        matvec(W, x, y, stream_, T);
        return;
    }
    const bool         bf16  = W.type == GGML_TYPE_BF16;
    const void*        xp    = bf16 ? static_cast<const void*>(x.bf16) : static_cast<const void*>(x.f);
    const cudaDataType dtype = bf16 ? CUDA_R_16BF : CUDA_R_32F;
    auto* const        h     = static_cast<cublasHandle_t>(handle_);
    const float        alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(rows), T, static_cast<int>(K), &alpha,
                              W.data, dtype, static_cast<int>(K), xp, dtype, static_cast<int>(K), &beta, y, CUDA_R_32F,
                              static_cast<int>(rows), CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}

} // namespace glimmer
