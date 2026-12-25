#include "matvec.h"

#include "common.h"
#include "cuda_util.h"
#include "device.cuh"
#include "ggml_types.h"
#include "layers.h"
#include "mmq.cuh"
#include "quant_dot.cuh"

#include <cublas_v2.h>

namespace glimmer {

namespace {

constexpr int kThreads = 256;

// Fused T=1 Q + K + V + Gate projection in ONE launch: L=32 Chunk<Q4_K> main + 100%-active Tile512 tail, NR=4 (STACK:0!).
__global__ void __launch_bounds__(128) matvec_qkvg_q4k_t1_kernel(
    const uint8_t* __restrict__ Wq, const uint16_t* __restrict__ Wqd, const uint8_t* __restrict__ Wk,
    const uint16_t* __restrict__ Wkd, const uint8_t* __restrict__ Wv, const uint16_t* __restrict__ Wvd,
    const uint8_t* __restrict__ Wg, const uint16_t* __restrict__ Wgd, uint64_t row_bytes, uint64_t d_stride,
    int64_t rq, int64_t rk, int64_t rv, int64_t rg, const int8_t* __restrict__ xq, const float2* __restrict__ xds,
    float* __restrict__ yq, float* __restrict__ yk, float* __restrict__ yv, float* __restrict__ yg, int n_chunks) {
    const int       warp = threadIdx.x >> 5;
    const int       lane = threadIdx.x & 31;
    int64_t         gr   = (static_cast<int64_t>(blockIdx.x) * 4 + warp) * 4;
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

    const uint8_t*  row0   = W + static_cast<uint64_t>(gr) * row_bytes;
    const uint8_t*  row1   = W + static_cast<uint64_t>(gr + 1) * row_bytes;
    const uint8_t*  row2   = W + static_cast<uint64_t>(gr + 2) * row_bytes;
    const uint8_t*  row3   = W + static_cast<uint64_t>(gr + 3) * row_bytes;
    const uint16_t* drow0  = Wd + static_cast<uint64_t>(gr) * d_stride;
    const uint16_t* drow1  = Wd + static_cast<uint64_t>(gr + 1) * d_stride;
    const uint16_t* drow2  = Wd + static_cast<uint64_t>(gr + 2) * d_stride;
    const uint16_t* drow3  = Wd + static_cast<uint64_t>(gr + 3) * d_stride;
    const int       rem    = n_chunks & 31;
    const bool      t512   = (rem != 0) && ((rem & 7) == 0);
    const int       c_main = t512 ? (n_chunks - rem) : n_chunks;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int c = lane; c < c_main; c += 32) {
        const int    b  = c >> 2;
        const int    j  = c & 3;
        const int4*  x4 = reinterpret_cast<const int4*>(xq + b * QK_K + 64 * j);
        const int4   x0 = x4[0], x1 = x4[1], x2 = x4[2], x3 = x4[3];
        const float2 da = xds[b * 8 + 2 * j];
        const float2 de = xds[b * 8 + 2 * j + 1];
        {
            Chunk<GGML_TYPE_Q4_K> w0, w1;
            w0.load(row0, drow0, c);
            w1.load(row1, drow1, c);
            a0 += w0.dot_preloaded(x0, x1, x2, x3, da, de);
            a1 += w1.dot_preloaded(x0, x1, x2, x3, da, de);
        }
        {
            Chunk<GGML_TYPE_Q4_K> w2, w3;
            w2.load(row2, drow2, c);
            w3.load(row3, drow3, c);
            a2 += w2.dot_preloaded(x0, x1, x2, x3, da, de);
            a3 += w3.dot_preloaded(x0, x1, x2, x3, da, de);
        }
    }
    if (t512) {
        const int sb_off = lane >> 4;
        const int j      = (lane >> 2) & 3;
        const int part   = lane & 3;
        const int xq_off = QK_K * sb_off + 64 * j + 8 * part;
        const int ds_off = 8 * sb_off + 2 * j;
        const int sb_end = n_chunks >> 2;
#pragma unroll 1
        for (int base_sb = (c_main >> 2); base_sb < sb_end; base_sb += 2) {
            const int8_t* xb    = xq + static_cast<size_t>(base_sb) * QK_K + xq_off;
            const int2    xl    = *reinterpret_cast<const int2*>(xb);
            const int2    xh    = *reinterpret_cast<const int2*>(xb + 32);
            const float2  da    = xds[base_sb * 8 + ds_off];
            const float2  de    = xds[base_sb * 8 + ds_off + 1];
            const size_t  q_off = static_cast<size_t>(base_sb) * 128 + 8 * lane;
            const int     h_idx = base_sb + sb_off;
            a0 = Chunk<GGML_TYPE_Q4_K>::dot_tile512_preloaded(*reinterpret_cast<const uint2*>(row0 + q_off),
                                                              reinterpret_cast<const uint4*>(drow0)[h_idx], j, xl, xh,
                                                              da, de, a0);
            a1 = Chunk<GGML_TYPE_Q4_K>::dot_tile512_preloaded(*reinterpret_cast<const uint2*>(row1 + q_off),
                                                              reinterpret_cast<const uint4*>(drow1)[h_idx], j, xl, xh,
                                                              da, de, a1);
            a2 = Chunk<GGML_TYPE_Q4_K>::dot_tile512_preloaded(*reinterpret_cast<const uint2*>(row2 + q_off),
                                                              reinterpret_cast<const uint4*>(drow2)[h_idx], j, xl, xh,
                                                              da, de, a2);
            a3 = Chunk<GGML_TYPE_Q4_K>::dot_tile512_preloaded(*reinterpret_cast<const uint2*>(row3 + q_off),
                                                              reinterpret_cast<const uint4*>(drow3)[h_idx], j, xl, xh,
                                                              da, de, a3);
        }
    }
    a0 = warp_sum(a0);
    a1 = warp_sum(a1);
    a2 = warp_sum(a2);
    a3 = warp_sum(a3);
    if (lane == 0) {
        y[gr]     = a0;
        y[gr + 1] = a1;
        y[gr + 2] = a2;
        y[gr + 3] = a3;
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

// High-throughput MMQ dense kernel parameterized by WARPS (8 -> 128 rows/block for prefill, 4 -> 64 rows/block
// or 2 -> 32 rows/block or 1 -> 16 rows/block for small-T DFlash-2 verify!) with optional Split-K & scale/softcap.
template <uint32_t TYPE, int NT, int WARPS, bool SPLIT_K = false, bool APPLY_SCALE = false, int STAGES = 2>
__global__ void __launch_bounds__(
    WARPS * 32, (STAGES >= 3) ? (WARPS <= 2 ? 4 : 2) : (WARPS <= 2 ? 4 : (WARPS == 4 && NT <= 2 ? 3 : 2)))
mmq_dense_kernel(
    const uint8_t* __restrict__ W, const uint16_t* __restrict__ Wd, uint64_t row_bytes, uint64_t d_stride,
    int64_t rows, int K, const int8_t* __restrict__ xq, const float2* __restrict__ xds, int T,
    float* __restrict__ y, int sk_count, float scale = 1.0f, float softcap = 0.0f) {
    extern __shared__ __align__(16) uint8_t smem[];
    constexpr int                           kBlockRows = 16 * WARPS;
    const int                               t0         = blockIdx.x * 8 * NT;
    const int                               nt         = min(8 * NT, T - t0);
    const int                               n_sb       = K / mmq::kSlab;
    int                                     sb0        = 0;
    int                                     sb1        = n_sb;
    if constexpr (SPLIT_K) {
        const int sk = static_cast<int>(blockIdx.z);
        sb0          = (sk * n_sb) / sk_count;
        sb1          = ((sk + 1) * n_sb) / sk_count;
    }

    const int     lane  = threadIdx.x % 32;
    const int64_t rbase = static_cast<int64_t>(blockIdx.y) * kBlockRows;
    const int64_t r0    = rbase + (threadIdx.x >> 5) * 16 + (lane >> 2);
    const int64_t r1    = r0 + 8;
    float         acc[1][NT][4];
    if constexpr (TYPE == GGML_TYPE_Q4_K && WARPS <= 4) {
        mmq::tile_range_q4k_async<NT, WARPS, STAGES>(W, Wd, row_bytes, d_stride, rbase, rows, K, xq, xds, t0, nt, sb0,
                                                     sb1, smem, acc[0]);
    } else if constexpr (TYPE == GGML_TYPE_Q4_K) {
        const uint8_t*  rowp[2]  = {r0 < rows ? W + static_cast<uint64_t>(r0) * row_bytes : nullptr,
                                    r1 < rows ? W + static_cast<uint64_t>(r1) * row_bytes : nullptr};
        const uint16_t* drowp[2] = {Wd != nullptr && r0 < rows ? Wd + static_cast<uint64_t>(r0) * d_stride : nullptr,
                                    Wd != nullptr && r1 < rows ? Wd + static_cast<uint64_t>(r1) * d_stride : nullptr};
        mmq::tile_range_q4k_act_async<NT, WARPS>(rowp, drowp, n_sb, sb0, sb1, K, xq, xds, t0, nt, smem, acc[0]);
    } else {
        const uint8_t*  rowp[1][2]  = {{r0 < rows ? W + static_cast<uint64_t>(r0) * row_bytes : nullptr,
                                        r1 < rows ? W + static_cast<uint64_t>(r1) * row_bytes : nullptr}};
        const uint16_t* drowp[1][2] = {
            {Wd != nullptr && r0 < rows ? Wd + static_cast<uint64_t>(r0) * d_stride : nullptr,
             Wd != nullptr && r1 < rows ? Wd + static_cast<uint64_t>(r1) * d_stride : nullptr}};
        auto stage = [&](int sb, int8_t* sq, float2* sds) {
            mmq::stage_q8<NT>([&](int j) { return j < nt ? t0 + j : -1; }, xq, xds, K, sb, sq, sds);
        };
        mmq::tile_range<TYPE, 1, NT, (WARPS == 1)>(rowp, drowp, n_sb, sb0, sb1, (nt + 7) / 8, smem, stage, acc);
    }

    const size_t base = SPLIT_K ? (static_cast<size_t>(blockIdx.z) * static_cast<size_t>(T) * rows) : 0;
    const int    t    = lane & 3;
#pragma unroll
    for (int n = 0; n < NT; ++n) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int     j = 8 * n + 2 * t + (i & 1);
            const int64_t r = i < 2 ? r0 : r1;
            if (j < nt && r < rows) {
                float v = acc[0][n][i];
                if constexpr (APPLY_SCALE) {
                    v *= scale;
                    if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
                }
                y[base + static_cast<size_t>(t0 + j) * rows + r] = v;
            }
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
__global__ void __launch_bounds__(WARPS * 32, WARPS <= 2 ? 4 : (WARPS == 4 && NT <= 2 ? 3 : 2)) mmq_dense_qkvg_q4k_kernel(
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

    const int     t0   = blockIdx.x * 8 * NT;
    const int     nt   = min(8 * NT, T - t0);
    const int     n_sb = K / mmq::kSlab;
    const int     lane = threadIdx.x % 32;
    const int64_t r0   = gr_base + (threadIdx.x >> 5) * 16 + (lane >> 2);
    const int64_t r1   = r0 + 8;
    float         acc[1][NT][4];
    if constexpr (WARPS <= 4) {
        mmq::tile_range_q4k_async<NT, WARPS>(W, Wd, row_bytes, d_stride, gr_base, rows, K, xq, xds, t0, nt, 0, n_sb,
                                             smem, acc[0]);
    } else {
        const uint8_t*  rowp[2]  = {r0 < rows ? W + static_cast<uint64_t>(r0) * row_bytes : nullptr,
                                    r1 < rows ? W + static_cast<uint64_t>(r1) * row_bytes : nullptr};
        const uint16_t* drowp[2] = {r0 < rows ? Wd + static_cast<uint64_t>(r0) * d_stride : nullptr,
                                    r1 < rows ? Wd + static_cast<uint64_t>(r1) * d_stride : nullptr};
        mmq::tile_range_q4k_act_async<NT, WARPS>(rowp, drowp, n_sb, 0, n_sb, K, xq, xds, t0, nt, smem, acc[0]);
    }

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
__global__ void __launch_bounds__(WARPS * 32, WARPS <= 2 ? 4 : (WARPS == 4 && NT <= 2 ? 3 : 2)) mmq_dense_qkv_q4k_kernel(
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

    const int     t0   = blockIdx.x * 8 * NT;
    const int     nt   = min(8 * NT, T - t0);
    const int     n_sb = K / mmq::kSlab;
    const int     lane = threadIdx.x % 32;
    const int64_t r0   = gr_base + (threadIdx.x >> 5) * 16 + (lane >> 2);
    const int64_t r1   = r0 + 8;
    float         acc[1][NT][4];
    if constexpr (WARPS <= 4) {
        mmq::tile_range_q4k_async<NT, WARPS>(W, Wd, row_bytes, d_stride, gr_base, rows, K, xq, xds, t0, nt, 0, n_sb,
                                             smem, acc[0]);
    } else {
        const uint8_t*  rowp[2]  = {r0 < rows ? W + static_cast<uint64_t>(r0) * row_bytes : nullptr,
                                    r1 < rows ? W + static_cast<uint64_t>(r1) * row_bytes : nullptr};
        const uint16_t* drowp[2] = {r0 < rows ? Wd + static_cast<uint64_t>(r0) * d_stride : nullptr,
                                    r1 < rows ? Wd + static_cast<uint64_t>(r1) * d_stride : nullptr};
        mmq::tile_range_q4k_act_async<NT, WARPS>(rowp, drowp, n_sb, 0, n_sb, K, xq, xds, t0, nt, smem, acc[0]);
    }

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

// Fused batched K + V Q4_K MMQ for DFlash-2 inject (1 launch instead of 2!).
template <int NT, int WARPS>
__global__ void __launch_bounds__(WARPS * 32, WARPS <= 2 ? 4 : 2) mmq_dense_kv_q4k_kernel(
    const uint8_t* __restrict__ Wk, const uint16_t* __restrict__ Wkd, const uint8_t* __restrict__ Wv,
    const uint16_t* __restrict__ Wvd, uint64_t row_bytes, uint64_t d_stride, int64_t rk, int64_t rv, int K,
    const int8_t* __restrict__ xq, const float2* __restrict__ xds, int T, float* __restrict__ yk,
    float* __restrict__ yv) {
    extern __shared__ __align__(16) uint8_t smem[];
    constexpr int                           kBlockRows = 16 * WARPS;
    int64_t                                 gr_base    = static_cast<int64_t>(blockIdx.y) * kBlockRows;
    const uint8_t*                          W          = nullptr;
    const uint16_t*                         Wd         = nullptr;
    float*                                  y          = nullptr;
    int64_t                                 rows       = 0;
    if (gr_base < rk) {
        W = Wk; Wd = Wkd; y = yk; rows = rk;
    } else {
        gr_base -= rk; W = Wv; Wd = Wvd; y = yv; rows = rv;
    }

    const int     t0   = blockIdx.x * 8 * NT;
    const int     nt   = min(8 * NT, T - t0);
    const int     n_sb = K / mmq::kSlab;
    const int     lane = threadIdx.x % 32;
    const int64_t r0   = gr_base + (threadIdx.x >> 5) * 16 + (lane >> 2);
    const int64_t r1   = r0 + 8;
    float         acc[1][NT][4];
    if constexpr (WARPS <= 4) {
        mmq::tile_range_q4k_async<NT, WARPS>(W, Wd, row_bytes, d_stride, gr_base, rows, K, xq, xds, t0, nt, 0, n_sb,
                                             smem, acc[0]);
    } else {
        const uint8_t*  rowp[2]  = {r0 < rows ? W + static_cast<uint64_t>(r0) * row_bytes : nullptr,
                                    r1 < rows ? W + static_cast<uint64_t>(r1) * row_bytes : nullptr};
        const uint16_t* drowp[2] = {r0 < rows ? Wd + static_cast<uint64_t>(r0) * d_stride : nullptr,
                                    r1 < rows ? Wd + static_cast<uint64_t>(r1) * d_stride : nullptr};
        mmq::tile_range_q4k_act_async<NT, WARPS>(rowp, drowp, n_sb, 0, n_sb, K, xq, xds, t0, nt, smem, acc[0]);
    }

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

// Fused 5-layer K + V Q4_K MMQ for DFlash-2 inject_dev (10 matrices = 10,240 rows in ONE launch!).
template <int NT, int WARPS>
__global__ void __launch_bounds__(WARPS * 32, WARPS <= 2 ? 4 : 3) mmq_dense_kv5_q4k_kernel(
    const KvProj5Q4K p, int64_t rows_per_mat, uint64_t row_bytes, uint64_t d_stride, int K,
    const int8_t* __restrict__ xq, const float2* __restrict__ xds, int T, float* __restrict__ y_all) {
    extern __shared__ __align__(16) uint8_t smem[];
    constexpr int                           kBlockRows = 16 * WARPS;
    const int64_t                           gr_total   = static_cast<int64_t>(blockIdx.y) * kBlockRows;
    const int                               mat_idx    = static_cast<int>(gr_total / rows_per_mat);
    const int64_t                           gr_base    = gr_total - static_cast<int64_t>(mat_idx) * rows_per_mat;
    const uint8_t*                          W          = p.w[mat_idx];
    const uint16_t*                         Wd         = p.wd[mat_idx];
    float* y = y_all + static_cast<size_t>(mat_idx) * static_cast<size_t>(T) * static_cast<size_t>(rows_per_mat);

    const int     t0   = blockIdx.x * 8 * NT;
    const int     nt   = min(8 * NT, T - t0);
    const int     n_sb = K / mmq::kSlab;
    const int     lane = threadIdx.x & 31;
    const int64_t r0   = gr_base + (threadIdx.x >> 5) * 16 + (lane >> 2);
    const int64_t r1   = r0 + 8;
    float         acc[NT][4];
    mmq::tile_range_q4k_async<NT, WARPS>(W, Wd, row_bytes, d_stride, gr_base, rows_per_mat, K, xq, xds, t0, nt, 0, n_sb,
                                         smem, acc);

    const int t = lane & 3;
#pragma unroll
    for (int n = 0; n < NT; ++n) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int     j = 8 * n + 2 * t + (i & 1);
            const int64_t r = i < 2 ? r0 : r1;
            if (j < nt && r < rows_per_mat) y[static_cast<size_t>(t0 + j) * rows_per_mat + r] = acc[n][i];
        }
    }
}

// Race-free 2-stage cp.async BF16 Tensor-Core GEMM for skinny T <= 16 (DFlash-2 conv_proj & selector_hidden, STACK:0!).
__device__ __forceinline__ int swz64_bf16(int row, int col) {
    return col ^ ((row & 7) << 3);
}

__device__ __forceinline__ void ldmatrix_x4_bf16(uint32_t& d0, uint32_t& d1, uint32_t& d2, uint32_t& d3,
                                                 const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                 : "r"(addr));
}

__device__ __forceinline__ void mma_bf16_m16n8k16(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                  uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <int WARPS, bool SPLIT_K>
__global__ void __launch_bounds__(WARPS * 32, 6) mmq_bf16_tc_t16_kernel(
    const uint16_t* __restrict__ W, int64_t rows, int K, const uint16_t* __restrict__ X, int T, float* __restrict__ Y,
    int sk_count) {
    constexpr int kRows = 16 * WARPS;
    constexpr int kSlab = 64;
    __shared__ __align__(16) uint16_t sx[2][16][kSlab];
    __shared__ __align__(16) uint16_t sw[2][kRows][kSlab];

    const int n_sb = K / kSlab;
    int       sb0  = 0;
    int       sb1  = n_sb;
    if constexpr (SPLIT_K) {
        const int sk = static_cast<int>(blockIdx.z);
        sb0          = (sk * n_sb) / sk_count;
        sb1          = ((sk + 1) * n_sb) / sk_count;
    }

    const int     tid   = threadIdx.x;
    const int     warp  = tid >> 5;
    const int     lane  = tid & 31;
    const int64_t rbase = static_cast<int64_t>(blockIdx.y) * kRows;

    auto issue = [&](int st, int sb) {
        const int k0 = sb * kSlab;
#pragma unroll
        for (int i = tid; i < 16 * (kSlab / 8); i += WARPS * 32) {
            const int       t   = i >> 3;
            const int       c8  = (i & 7) << 3;
            const bool      ok  = (t < T);
            const uint16_t* src = ok ? (X + static_cast<size_t>(t) * K + k0 + c8) : X;
            mmq::cp_async16_cg(&sx[st][t][swz64_bf16(t, c8)], src, ok);
        }
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int       idx = u * (WARPS * 32) + tid;
            const int       lr  = idx >> 3;
            const int       c8  = (idx & 7) << 3;
            const int64_t   r   = rbase + lr;
            const bool      ok  = (r < rows);
            const uint16_t* src = ok ? (W + static_cast<size_t>(r) * K + k0 + c8) : W;
            mmq::cp_async16_cg(&sw[st][lr][swz64_bf16(lr, c8)], src, ok);
        }
        mmq::cp_async_commit();
    };

    float acc[2][4] = {};
    if (sb0 < sb1) {
        issue(0, sb0);

        const int w_row     = warp * 16 + (lane & 15);
        const int w_col_off = (lane >> 4) << 3;
        const int x_row     = (lane & 7) | ((lane >> 1) & 8);
        const int x_col_off = lane & 8;

        for (int sb = sb0; sb < sb1; ++sb) {
            const int cur  = (sb - sb0) & 1;
            const int next = cur ^ 1;
            mmq::cp_async_wait<0>();
            if constexpr (WARPS == 1) __syncwarp();
            else __syncthreads();
            if (sb + 1 < sb1) issue(next, sb + 1);

#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const int kd = kk * 16;
                uint32_t  a0, a1, a2, a3, b0, b1, b2, b3;
                ldmatrix_x4_bf16(a0, a1, a2, a3, &sw[cur][w_row][swz64_bf16(w_row, kd + w_col_off)]);
                ldmatrix_x4_bf16(b0, b1, b2, b3, &sx[cur][x_row][swz64_bf16(x_row, kd + x_col_off)]);
                mma_bf16_m16n8k16(acc[0], a0, a1, a2, a3, b0, b1);
                mma_bf16_m16n8k16(acc[1], a0, a1, a2, a3, b2, b3);
            }
        }
    }

    const int     g    = lane >> 2;
    const int     lt   = lane & 3;
    const int64_t r0   = rbase + warp * 16 + g;
    const int64_t r1   = r0 + 8;
    const size_t  base = SPLIT_K ? (static_cast<size_t>(blockIdx.z) * static_cast<size_t>(T) * rows) : 0;
#pragma unroll
    for (int n = 0; n < 2; ++n) {
        const int t0 = 8 * n + 2 * lt;
        const int t1 = t0 + 1;
        if (t0 < T && r0 < rows) Y[base + static_cast<size_t>(t0) * rows + r0] = acc[n][0];
        if (t1 < T && r0 < rows) Y[base + static_cast<size_t>(t1) * rows + r0] = acc[n][1];
        if (t0 < T && r1 < rows) Y[base + static_cast<size_t>(t0) * rows + r1] = acc[n][2];
        if (t1 < T && r1 < rows) Y[base + static_cast<size_t>(t1) * rows + r1] = acc[n][3];
    }
}

// High-T (T > 32, e.g. T = 512 pp512!) Split-Warp Q4_K gate + up + SwiGLU + q8 quantize kernel:
// 2 * HALF_WARPS = 8 warps (256 threads) x 2 CTAs/SM = 16 warps/SM sharing one 44 KB 2-stage cp.async ActQ8 ring (REG:128 STACK:0!).
template <int NT, int HALF_WARPS>
__global__ void __launch_bounds__(2 * HALF_WARPS * 32, 2) mmq_gate_up_swiglu_q4k_high_t_kernel(
    const uint8_t* __restrict__ Wg, const uint16_t* __restrict__ Wgd, uint64_t rb_g, uint64_t ds_g,
    const uint8_t* __restrict__ Wu, const uint16_t* __restrict__ Wud, uint64_t rb_u, uint64_t ds_u, int64_t rows, int K,
    const int8_t* __restrict__ xq, const float2* __restrict__ xds, int T, int8_t* __restrict__ out_q,
    float2* __restrict__ out_ds) {
    extern __shared__ __align__(16) uint8_t smem[];
    constexpr int                           kTotalWarps = 2 * HALF_WARPS;
    constexpr int                           kBlockRows  = 16 * HALF_WARPS;
    const int                               t0          = blockIdx.x * 8 * NT;
    const int                               nt          = min(8 * NT, T - t0);
    const int                               n_sb        = K / mmq::kSlab;
    const int                               warp        = threadIdx.x >> 5;
    const int                               lane        = threadIdx.x & 31;
    const int                               g           = lane >> 2;
    const int                               t           = lane & 3;
    const bool                              is_up       = (warp >= HALF_WARPS);
    const int                               sub_warp    = is_up ? (warp - HALF_WARPS) : warp;
    const int64_t                           rbase       = static_cast<int64_t>(blockIdx.y) * kBlockRows;
    const int64_t                           r0          = rbase + sub_warp * 16 + g;
    const int64_t                           r1          = r0 + 8;

    const uint8_t*  W   = is_up ? Wu : Wg;
    const uint16_t* Wd  = is_up ? Wud : Wgd;
    const uint64_t  rb  = is_up ? rb_u : rb_g;
    const uint64_t  ds  = is_up ? ds_u : ds_g;
    const uint8_t*  rowp[2]  = {r0 < rows ? W + static_cast<uint64_t>(r0) * rb : nullptr,
                                r1 < rows ? W + static_cast<uint64_t>(r1) * rb : nullptr};
    const uint16_t* drowp[2] = {r0 < rows ? Wd + static_cast<uint64_t>(r0) * ds : nullptr,
                                r1 < rows ? Wd + static_cast<uint64_t>(r1) * ds : nullptr};

    float acc[NT][4];
    mmq::tile_range_q4k_act_async<NT, kTotalWarps>(rowp, drowp, n_sb, 0, n_sb, K, xq, xds, t0, nt, smem, acc);
    __syncthreads();

    float* sm_out = reinterpret_cast<float*>(smem);
    if (!is_up) {
#pragma unroll
        for (int n = 0; n < NT; ++n) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int j  = 8 * n + 2 * t + (i & 1);
                const int lr = sub_warp * 16 + g + (i < 2 ? 0 : 8);
                if (j < nt) sm_out[j * kBlockRows + lr] = siluf_(acc[n][i]);
            }
        }
    }
    __syncthreads();
    if (is_up) {
#pragma unroll
        for (int n = 0; n < NT; ++n) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int j  = 8 * n + 2 * t + (i & 1);
                const int lr = sub_warp * 16 + g + (i < 2 ? 0 : 8);
                if (j < nt) sm_out[j * kBlockRows + lr] *= acc[n][i];
            }
        }
    }
    __syncthreads();
    for (int j = warp; j < nt; j += kTotalWarps) {
#pragma unroll
        for (int grp = 0; grp < kBlockRows; grp += 32) {
            const int64_t r = rbase + grp + lane;
            if (r < rows) {
                const size_t idx = static_cast<size_t>(t0 + j) * rows + r;
                store_q8_block(sm_out[j * kBlockRows + grp + lane], static_cast<int>(idx), out_q, out_ds);
            }
        }
    }
}

// Split-Warp Q4_K gate + up + SwiGLU + q8 quantize kernel (2*HALF_WARPS warps: half compute Gate, half compute Up in parallel!).
// Halves per-thread registers (~84 regs, STACK:0) and doubles SM active warps (12 warps/SM @ NT=2,HALF_WARPS=2!).
template <int NT, int HALF_WARPS>
__global__ void __launch_bounds__(2 * HALF_WARPS * 32, 3) mmq_gate_up_swiglu_q4k_kernel(
    const uint8_t* __restrict__ Wg, const uint16_t* __restrict__ Wgd, uint64_t rb_g, uint64_t ds_g,
    const uint8_t* __restrict__ Wu, const uint16_t* __restrict__ Wud, uint64_t rb_u, uint64_t ds_u, int64_t rows, int K,
    const int8_t* __restrict__ xq, const float2* __restrict__ xds, int T, int8_t* __restrict__ out_q,
    float2* __restrict__ out_ds) {
    extern __shared__ __align__(16) uint8_t smem[];
    constexpr int                           kTotalWarps = 2 * HALF_WARPS;
    constexpr int                           kBlockRows  = 16 * HALF_WARPS;
    const int                               t0          = blockIdx.x * 8 * NT;
    const int                               nt          = min(8 * NT, T - t0);
    const int                               n_sb        = K / mmq::kSlab;
    const int                               warp        = threadIdx.x >> 5;
    const int                               lane        = threadIdx.x & 31;
    const int                               g           = lane >> 2;
    const int                               t           = lane & 3;
    const bool                              is_up       = (warp >= HALF_WARPS);
    const int                               sub_warp    = is_up ? (warp - HALF_WARPS) : warp;
    const int64_t                           rbase       = static_cast<int64_t>(blockIdx.y) * kBlockRows;

    float acc[NT][4];
    mmq::tile_range_q4k_split2_async<NT, HALF_WARPS>(Wg, Wgd, rb_g, ds_g, Wu, Wud, rb_u, ds_u, rbase, rows, K, xq, xds,
                                                     t0, nt, 0, n_sb, smem, acc);
    __syncthreads();

    // Combine silu(gate) * up via shared memory [8*NT][kBlockRows] and quantize contiguous 32-element q8 blocks.
    float* sm_out = reinterpret_cast<float*>(smem);
    if (!is_up) {
#pragma unroll
        for (int n = 0; n < NT; ++n) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int j  = 8 * n + 2 * t + (i & 1);
                const int lr = sub_warp * 16 + g + (i < 2 ? 0 : 8);
                if (j < nt) sm_out[j * kBlockRows + lr] = siluf_(acc[n][i]);
            }
        }
    }
    __syncthreads();
    if (is_up) {
#pragma unroll
        for (int n = 0; n < NT; ++n) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int j  = 8 * n + 2 * t + (i & 1);
                const int lr = sub_warp * 16 + g + (i < 2 ? 0 : 8);
                if (j < nt) sm_out[j * kBlockRows + lr] *= acc[n][i];
            }
        }
    }
    __syncthreads();
    for (int j = warp; j < nt; j += kTotalWarps) {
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
int launch_matmul_q8(const DeviceTensor& W, const ActQ8& x, int T, float* y, cudaStream_t stream,
                     float* split_buf = nullptr, size_t split_cap = 0, bool defer_splitk_reduce = false) {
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

    int chosen_sk = 1;
    auto go_st = [&](auto nt_c, auto w_c, auto st_c, int sk) {
        constexpr int NT     = decltype(nt_c)::value;
        constexpr int WARPS  = decltype(w_c)::value;
        constexpr int STAGES = decltype(st_c)::value;
        const size_t  smem_b = (TYPE == GGML_TYPE_Q4_K)
                                   ? (WARPS <= 4 ? mmq::smem_bytes_q4k_nstage(NT, WARPS, STAGES, 1)
                                                 : 2 * mmq::smem_bytes(NT))
                                   : mmq::smem_bytes(NT);
        const int64_t rb     = (rows + 16 * WARPS - 1) / (16 * WARPS);
        const int     tb     = (T + 8 * NT - 1) / (8 * NT);
        chosen_sk            = sk;
        if (sk > 1) {
            const dim3 grid(static_cast<unsigned>(tb), static_cast<unsigned>(rb), static_cast<unsigned>(sk));
            mmq_dense_kernel<TYPE, NT, WARPS, true, false, STAGES><<<grid, WARPS * 32, smem_b, stream>>>(
                W.data, W.scales, W.payload_row_bytes(), W.scale_row_elems(), rows, static_cast<int>(K), x.q, x.ds, T,
                split_buf, sk);
            if (!defer_splitk_reduce) {
                const size_t n_elems = static_cast<size_t>(T) * static_cast<size_t>(rows);
                splitk_reduce_kernel<<<static_cast<unsigned>((n_elems + 255) / 256), 256, 0, stream>>>(
                    split_buf, y, n_elems, sk);
            }
        } else {
            const dim3 grid(static_cast<unsigned>(tb), static_cast<unsigned>(rb));
            mmq_dense_kernel<TYPE, NT, WARPS, false, false, STAGES><<<grid, WARPS * 32, smem_b, stream>>>(
                W.data, W.scales, W.payload_row_bytes(), W.scale_row_elems(), rows, static_cast<int>(K), x.q, x.ds, T,
                y, 1);
        }
    };
    auto go = [&](auto nt_c, auto w_c, int sk) {
        go_st(nt_c, w_c, std::integral_constant<int, 2>{}, sk);
    };

    // Small-row projections (attn_k / attn_v = 256..1024 rows): 1 warp/block (16 rows/block, zero __syncthreads) + Split-K!
    if (rows <= 1024) {
        const int64_t rb1 = (rows + 15) / 16;
        if (T >= 64) {
            go(std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{}, 1);
        } else {
            const int tb = (T + 15) / 16;
            go(std::integral_constant<int, 2>{}, std::integral_constant<int, 1>{}, pick_sk(tb * rb1, 4));
        }
        return chosen_sk;
    }
    // Small-T (DFlash-2 T=15/16 verify & draft!):
    if (T <= 32) {
        const int64_t rb2 = (rows + 31) / 32;
        const int64_t rb4 = (rows + 63) / 64;
        if (T <= 16) {
            if constexpr (TYPE == GGML_TYPE_Q4_K) {
                if (rows >= 32768) {
                    // lm_head (202,048 x 6,656): 3-stage cp.async NT=1, WARPS=4 (893 GB/s cold GDDR6X!)
                    go_st(std::integral_constant<int, 1>{}, std::integral_constant<int, 4>{},
                          std::integral_constant<int, 3>{}, 1);
                    return chosen_sk;
                }
                if (n_sb >= 64) {
                    // ffn_down (6,656 x 19,968, n_sb=78) & fc (6,656 x 33,280): 3-stage cp.async NT=1, WARPS=2 (4 CTAs/SM, sk=3 -> 796 GB/s!)
                    const int tb1 = (T + 7) / 8;
                    go_st(std::integral_constant<int, 1>{}, std::integral_constant<int, 2>{},
                          std::integral_constant<int, 3>{}, pick_sk(tb1 * rb2, 9));
                    return chosen_sk;
                }
                if ((rows % 64) == 0) {
                    go(std::integral_constant<int, 2>{}, std::integral_constant<int, 4>{}, pick_sk(rb4, 2));
                    return chosen_sk;
                }
                const int sk = (rb2 >= 4 * n_sm) ? 1 : pick_sk(rb2, 3);
                go(std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{}, sk);
                return chosen_sk;
            }
            const int sk_mult = (n_sb >= 64) ? 10 : 6;
            const int sk      = (rb2 >= 4 * n_sm) ? 1 : pick_sk(rb2, sk_mult);
            go(std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{}, sk);
        } else {
            if (rb4 >= 6 * n_sm) {
                go(std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{}, 1);
            } else {
                go(std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{}, pick_sk(2 * rb2, 5));
            }
        }
        return chosen_sk;
    }
    const int64_t row_blocks = (rows + 127) / 128;
    if (T >= 64 && (T + 63) / 64 * row_blocks >= 2 * n_sm) {
        go(std::integral_constant<int, 8>{}, std::integral_constant<int, 8>{}, 1);
    } else if (T >= 32 && (T + 31) / 32 * row_blocks >= 2 * n_sm) {
        go(std::integral_constant<int, 4>{}, std::integral_constant<int, 8>{}, 1);
    } else {
        go(std::integral_constant<int, 2>{}, std::integral_constant<int, 8>{}, 1);
    }
    return chosen_sk;
}

template <class F>
void with_nt(int T, F&& go) {
    if (T == 1) go(std::integral_constant<int, 1>{});
    else if (T == 2) go(std::integral_constant<int, 2>{});
    else if (T <= 4) go(std::integral_constant<int, 4>{});
    else go(std::integral_constant<int, 8>{});
}

// High-MLP T=1 L=32 Chunk<Q4_K> main + 100%-active Tile512 tail NR=4 GEMV for Q4_K (REG <= 80 -> 24 warps/SM, STACK:0!).
template <bool APPLY_SCALE = false>
__global__ void __launch_bounds__(128, 6) matvec_q4k_t1_nr4_kernel(
    const uint8_t* __restrict__ W, const uint16_t* __restrict__ Wd, uint64_t row_bytes, uint64_t d_stride,
    int64_t rows, const int8_t* __restrict__ xq, const float2* __restrict__ xds, float* __restrict__ y, int n_chunks,
    float scale = 1.0f, float softcap = 0.0f) {
    const int     warp = threadIdx.x >> 5;
    const int     lane = threadIdx.x & 31;
    const int64_t r0   = (static_cast<int64_t>(blockIdx.x) * 4 + warp) * 4;
    if (r0 >= rows) return;
    const bool      has1  = (r0 + 1) < rows;
    const bool      has2  = (r0 + 2) < rows;
    const bool      has3  = (r0 + 3) < rows;
    const uint8_t*  row0  = W + static_cast<uint64_t>(r0) * row_bytes;
    const uint16_t* drow0 = Wd + static_cast<uint64_t>(r0) * d_stride;

    const int  rem    = n_chunks & 31;
    const bool t512   = (rem != 0) && ((rem & 7) == 0);
    const int  c_main = t512 ? (n_chunks - rem) : n_chunks;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int c = lane; c < c_main; c += 32) {
        const int    b  = c >> 2;
        const int    j  = c & 3;
        const int4*  x4 = reinterpret_cast<const int4*>(xq + b * QK_K + 64 * j);
        const int4   x0 = x4[0], x1 = x4[1], x2 = x4[2], x3 = x4[3];
        const float2 da = xds[b * 8 + 2 * j];
        const float2 de = xds[b * 8 + 2 * j + 1];
        {
            Chunk<GGML_TYPE_Q4_K> w0, w1;
            w0.load(row0, drow0, c);
            if (has1) w1.load(row0 + row_bytes, drow0 + d_stride, c);
            a0 += w0.dot_preloaded(x0, x1, x2, x3, da, de);
            if (has1) a1 += w1.dot_preloaded(x0, x1, x2, x3, da, de);
        }
        if (has2) {
            Chunk<GGML_TYPE_Q4_K> w2, w3;
            w2.load(row0 + 2 * row_bytes, drow0 + 2 * d_stride, c);
            if (has3) w3.load(row0 + 3 * row_bytes, drow0 + 3 * d_stride, c);
            a2 += w2.dot_preloaded(x0, x1, x2, x3, da, de);
            if (has3) a3 += w3.dot_preloaded(x0, x1, x2, x3, da, de);
        }
    }
    if (t512) {
        const int sb_off = lane >> 4;
        const int j      = (lane >> 2) & 3;
        const int part   = lane & 3;
        const int xq_off = QK_K * sb_off + 64 * j + 8 * part;
        const int ds_off = 8 * sb_off + 2 * j;
        const int sb_end = n_chunks >> 2;
#pragma unroll 1
        for (int base_sb = (c_main >> 2); base_sb < sb_end; base_sb += 2) {
            const int8_t* xb    = xq + static_cast<size_t>(base_sb) * QK_K + xq_off;
            const int2    xl    = *reinterpret_cast<const int2*>(xb);
            const int2    xh    = *reinterpret_cast<const int2*>(xb + 32);
            const float2  da    = xds[base_sb * 8 + ds_off];
            const float2  de    = xds[base_sb * 8 + ds_off + 1];
            const size_t  q_off = static_cast<size_t>(base_sb) * 128 + 8 * lane;
            const int     h_idx = base_sb + sb_off;
            a0 = Chunk<GGML_TYPE_Q4_K>::dot_tile512_preloaded(*reinterpret_cast<const uint2*>(row0 + q_off),
                                                              reinterpret_cast<const uint4*>(drow0)[h_idx], j, xl, xh,
                                                              da, de, a0);
            if (has1)
                a1 = Chunk<GGML_TYPE_Q4_K>::dot_tile512_preloaded(
                    *reinterpret_cast<const uint2*>(row0 + row_bytes + q_off),
                    reinterpret_cast<const uint4*>(drow0 + d_stride)[h_idx], j, xl, xh, da, de, a1);
            if (has2)
                a2 = Chunk<GGML_TYPE_Q4_K>::dot_tile512_preloaded(
                    *reinterpret_cast<const uint2*>(row0 + 2 * row_bytes + q_off),
                    reinterpret_cast<const uint4*>(drow0 + 2 * d_stride)[h_idx], j, xl, xh, da, de, a2);
            if (has3)
                a3 = Chunk<GGML_TYPE_Q4_K>::dot_tile512_preloaded(
                    *reinterpret_cast<const uint2*>(row0 + 3 * row_bytes + q_off),
                    reinterpret_cast<const uint4*>(drow0 + 3 * d_stride)[h_idx], j, xl, xh, da, de, a3);
        }
    }
    a0 = warp_sum(a0);
    a1 = warp_sum(a1);
    a2 = warp_sum(a2);
    a3 = warp_sum(a3);
    if (lane == 0) {
        auto post = [&](float v) {
            if constexpr (APPLY_SCALE) {
                v *= scale;
                if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
            }
            return v;
        };
        y[r0] = post(a0);
        if (has1) y[r0 + 1] = post(a1);
        if (has2) y[r0 + 2] = post(a2);
        if (has3) y[r0 + 3] = post(a3);
    }
}

// High-bandwidth T=1 L=32 NR=2 GEMV (REG: 56 -> 36 warps/SM, 8 rows/block + optional fused scale/softcap for 202K head).
template <uint32_t TYPE, bool APPLY_SCALE = false>
__global__ void __launch_bounds__(128) matvec_q8_t1_nr2_kernel(const uint8_t* __restrict__ W,
                                                               const uint16_t* __restrict__ Wd, uint64_t row_bytes,
                                                               uint64_t d_stride, int64_t rows,
                                                               const int8_t* __restrict__ xq,
                                                               const float2* __restrict__ xds, float* __restrict__ y,
                                                               int n_chunks, float scale = 1.0f, float softcap = 0.0f) {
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

    const int n_sb = n_chunks >> 2;
    float     a0 = 0.0f, a1 = 0.0f;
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
        if constexpr (APPLY_SCALE) {
            a0 *= scale;
            if (softcap > 0.0f) a0 = softcap * tanhf(a0 / softcap);
            if (has1) {
                a1 *= scale;
                if (softcap > 0.0f) a1 = softcap * tanhf(a1 / softcap);
            }
        }
        y[r0] = a0;
        if (has1) y[r1] = a1;
    }
}

// Single-pass 512-thread (16 warps x NR=2 = 32 rows/block!) T=1 SwiGLU Q4_K GEMV (zero outer loop drain, REG <= 64 -> 32 warps/SM, STACK:0!).
__global__ void __launch_bounds__(512, 2) matvec_gate_up_swiglu_q4k_nr2_kernel(
    const uint8_t* __restrict__ Wg, const uint16_t* __restrict__ Wgd, uint64_t row_bytes_g, uint64_t d_stride_g,
    const uint8_t* __restrict__ Wu, const uint16_t* __restrict__ Wud, uint64_t row_bytes_u, uint64_t d_stride_u,
    int64_t rows, const int8_t* __restrict__ xq, const float2* __restrict__ xds, int8_t* __restrict__ out_q,
    float2* __restrict__ out_ds, int n_chunks) {
    __shared__ float sm_mid[32];
    const int        warp   = threadIdx.x >> 5; // 0..15
    const int        lane   = threadIdx.x & 31;
    const int64_t    rbase  = static_cast<int64_t>(blockIdx.x) * 32;
    const int        rem    = n_chunks & 31;
    const bool       t512   = (rem != 0) && ((rem & 7) == 0);
    const int        c_main = t512 ? (n_chunks - rem) : n_chunks;
    const int        lr0    = warp * 2;
    const int        lr1    = lr0 + 1;
    const int64_t    r0     = rbase + lr0;
    const int64_t    r1     = rbase + lr1;

    if (r0 < rows) {
        const bool      has1 = r1 < rows;
        const uint8_t*  rg0  = Wg + static_cast<uint64_t>(r0) * row_bytes_g;
        const uint8_t*  ru0  = Wu + static_cast<uint64_t>(r0) * row_bytes_u;
        const uint16_t* dg0  = Wgd + static_cast<uint64_t>(r0) * d_stride_g;
        const uint16_t* du0  = Wud + static_cast<uint64_t>(r0) * d_stride_u;
        float           ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
        for (int c = lane; c < c_main; c += 32) {
            const int    b  = c >> 2;
            const int    j  = c & 3;
            const int4*  x4 = reinterpret_cast<const int4*>(xq + b * QK_K + 64 * j);
            const int4   x0 = x4[0], x1 = x4[1], x2 = x4[2], x3 = x4[3];
            const float2 da = xds[b * 8 + 2 * j];
            const float2 de = xds[b * 8 + 2 * j + 1];
            {
                Chunk<GGML_TYPE_Q4_K> wg0, wu0;
                wg0.load(rg0, dg0, c);
                wu0.load(ru0, du0, c);
                ag0 += wg0.dot_preloaded(x0, x1, x2, x3, da, de);
                au0 += wu0.dot_preloaded(x0, x1, x2, x3, da, de);
            }
            if (has1) {
                Chunk<GGML_TYPE_Q4_K> wg1, wu1;
                wg1.load(rg0 + row_bytes_g, dg0 + d_stride_g, c);
                wu1.load(ru0 + row_bytes_u, du0 + d_stride_u, c);
                ag1 += wg1.dot_preloaded(x0, x1, x2, x3, da, de);
                au1 += wu1.dot_preloaded(x0, x1, x2, x3, da, de);
            }
        }
        if (t512) {
            const int sb_off = lane >> 4;
            const int j      = (lane >> 2) & 3;
            const int part   = lane & 3;
            const int xq_off = QK_K * sb_off + 64 * j + 8 * part;
            const int ds_off = 8 * sb_off + 2 * j;
            const int sb_end = n_chunks >> 2;
#pragma unroll 1
            for (int base_sb = (c_main >> 2); base_sb < sb_end; base_sb += 2) {
                const int8_t* xb    = xq + static_cast<size_t>(base_sb) * QK_K + xq_off;
                const int2    xl    = *reinterpret_cast<const int2*>(xb);
                const int2    xh    = *reinterpret_cast<const int2*>(xb + 32);
                const float2  da    = xds[base_sb * 8 + ds_off];
                const float2  de    = xds[base_sb * 8 + ds_off + 1];
                const size_t  q_off = static_cast<size_t>(base_sb) * 128 + 8 * lane;
                const int     h_idx = base_sb + sb_off;
                ag0 = Chunk<GGML_TYPE_Q4_K>::dot_tile512_preloaded(*reinterpret_cast<const uint2*>(rg0 + q_off),
                                                                   reinterpret_cast<const uint4*>(dg0)[h_idx], j, xl,
                                                                   xh, da, de, ag0);
                au0 = Chunk<GGML_TYPE_Q4_K>::dot_tile512_preloaded(*reinterpret_cast<const uint2*>(ru0 + q_off),
                                                                   reinterpret_cast<const uint4*>(du0)[h_idx], j, xl,
                                                                   xh, da, de, au0);
                if (has1) {
                    ag1 = Chunk<GGML_TYPE_Q4_K>::dot_tile512_preloaded(
                        *reinterpret_cast<const uint2*>(rg0 + row_bytes_g + q_off),
                        reinterpret_cast<const uint4*>(dg0 + d_stride_g)[h_idx], j, xl, xh, da, de, ag1);
                    au1 = Chunk<GGML_TYPE_Q4_K>::dot_tile512_preloaded(
                        *reinterpret_cast<const uint2*>(ru0 + row_bytes_u + q_off),
                        reinterpret_cast<const uint4*>(du0 + d_stride_u)[h_idx], j, xl, xh, da, de, au1);
                }
            }
        }
        ag0 = warp_sum(ag0);
        au0 = warp_sum(au0);
        ag1 = warp_sum(ag1);
        au1 = warp_sum(au1);
        if (lane == 0) {
            sm_mid[lr0] = siluf_(ag0) * au0;
            sm_mid[lr1] = has1 ? (siluf_(ag1) * au1) : 0.0f;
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

// High-bandwidth L=32 NR=2 T=1 SwiGLU GEMV (STACK:0, 128 threads = 4 warps -> 8 blocks/SM = 1,024 blocks capacity > 624 single-wave!):
// 4 passes of NR=2 (8 rows/pass * 4 passes = 32 rows/block), preloading x once per 4 chunks + 32-lane cooperative tail512!
template <uint32_t TYPE>
__global__ void __launch_bounds__(128) matvec_gate_up_swiglu_q8_kernel(
    const uint8_t* __restrict__ Wg, const uint16_t* __restrict__ Wgd, uint64_t row_bytes_g, uint64_t d_stride_g,
    const uint8_t* __restrict__ Wu, const uint16_t* __restrict__ Wud, uint64_t row_bytes_u, uint64_t d_stride_u,
    int64_t rows, const int8_t* __restrict__ xq, const float2* __restrict__ xds, int8_t* __restrict__ out_q,
    float2* __restrict__ out_ds, int n_chunks) {
    __shared__ float sm_mid[32];
    const int        warp  = threadIdx.x >> 5; // 0..3
    const int        lane  = threadIdx.x & 31;
    const int64_t    rbase = static_cast<int64_t>(blockIdx.x) * 32;
    const int        n_sb  = n_chunks >> 2;

    for (int p = 0; p < 4; ++p) {
        const int     lr0  = (p * 4 + warp) * 2;
        const int     lr1  = lr0 + 1;
        const int64_t r0   = rbase + lr0;
        const int64_t r1   = rbase + lr1;
        if (r0 < rows) {
            const bool      has1 = r1 < rows;
            const uint8_t*  rg0  = Wg + static_cast<uint64_t>(r0) * row_bytes_g;
            const uint8_t*  ru0  = Wu + static_cast<uint64_t>(r0) * row_bytes_u;
            const uint16_t* dg0  = Wgd != nullptr ? Wgd + static_cast<uint64_t>(r0) * d_stride_g : nullptr;
            const uint16_t* du0  = Wud != nullptr ? Wud + static_cast<uint64_t>(r0) * d_stride_u : nullptr;
            const uint8_t*  rg1  = has1 ? (Wg + static_cast<uint64_t>(r1) * row_bytes_g) : rg0;
            const uint8_t*  ru1  = has1 ? (Wu + static_cast<uint64_t>(r1) * row_bytes_u) : ru0;
            const uint16_t* dg1  = (Wgd != nullptr && has1) ? (Wgd + static_cast<uint64_t>(r1) * d_stride_g) : dg0;
            const uint16_t* du1  = (Wud != nullptr && has1) ? (Wud + static_cast<uint64_t>(r1) * d_stride_u) : du0;
            float           ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
            if constexpr (TYPE == GGML_TYPE_Q4_K) {
                const bool tail8  = ((n_chunks & 31) == 8);
                const int  c_main = tail8 ? (n_chunks - 8) : n_chunks;
                for (int c = lane; c < c_main; c += 32) {
                    const int    b  = c >> 2;
                    const int    j  = c & 3;
                    const int4*  x4 = reinterpret_cast<const int4*>(xq + b * QK_K + 64 * j);
                    const int4   x0 = x4[0], x1 = x4[1], x2 = x4[2], x3 = x4[3];
                    const float2 da = xds[b * 8 + 2 * j];
                    const float2 de = xds[b * 8 + 2 * j + 1];
                    Chunk<GGML_TYPE_Q4_K> wg0, wu0;
                    wg0.load(rg0, dg0, c, n_sb);
                    wu0.load(ru0, du0, c, n_sb);
                    ag0 += wg0.dot_preloaded(x0, x1, x2, x3, da, de);
                    au0 += wu0.dot_preloaded(x0, x1, x2, x3, da, de);
                    if (has1) {
                        Chunk<GGML_TYPE_Q4_K> wg1, wu1;
                        wg1.load(rg1, dg1, c, n_sb);
                        wu1.load(ru1, du1, c, n_sb);
                        ag1 += wg1.dot_preloaded(x0, x1, x2, x3, da, de);
                        au1 += wu1.dot_preloaded(x0, x1, x2, x3, da, de);
                    }
                }
                if (tail8) {
                    const int base_sb = c_main >> 2;
                    ag0 += Chunk<GGML_TYPE_Q4_K>::dot_tail512_lane(rg0, dg0, xq, xds, base_sb, lane);
                    au0 += Chunk<GGML_TYPE_Q4_K>::dot_tail512_lane(ru0, du0, xq, xds, base_sb, lane);
                    if (has1) {
                        ag1 += Chunk<GGML_TYPE_Q4_K>::dot_tail512_lane(rg1, dg1, xq, xds, base_sb, lane);
                        au1 += Chunk<GGML_TYPE_Q4_K>::dot_tail512_lane(ru1, du1, xq, xds, base_sb, lane);
                    }
                }
            } else {
                for (int c = lane; c < n_chunks; c += 32) {
                    Chunk<TYPE> wg0, wu0;
                    wg0.load(rg0, dg0, c, n_sb);
                    wu0.load(ru0, du0, c, n_sb);
                    ag0 += wg0.dot(xq, xds);
                    au0 += wu0.dot(xq, xds);
                    if (has1) {
                        Chunk<TYPE> wg1, wu1;
                        wg1.load(rg1, dg1, c, n_sb);
                        wu1.load(ru1, du1, c, n_sb);
                        ag1 += wg1.dot(xq, xds);
                        au1 += wu1.dot(xq, xds);
                    }
                }
            }
            ag0 = warp_sum(ag0);
            au0 = warp_sum(au0);
            ag1 = warp_sum(ag1);
            au1 = warp_sum(au1);
            if (lane == 0) {
                sm_mid[lr0] = siluf_(ag0) * au0;
                sm_mid[lr1] = has1 ? (siluf_(ag1) * au1) : 0.0f;
            }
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
        if constexpr (TYPE == GGML_TYPE_Q4_K) {
            const unsigned grid = static_cast<unsigned>((rows + 15) / 16);
            matvec_q4k_t1_nr4_kernel<false><<<grid, 128, 0, stream>>>(
                W.data, W.scales, W.payload_row_bytes(), W.scale_row_elems(), rows, x.q, x.ds, y, n_chunks);
            return;
        }
        const unsigned grid = static_cast<unsigned>((rows + 7) / 8);
        matvec_q8_t1_nr2_kernel<TYPE, false><<<grid, 128, 0, stream>>>(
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
    const unsigned grid     = static_cast<unsigned>((rq + rk + rv + rg + 15) / 16);
    matvec_qkvg_q4k_t1_kernel<<<grid, 128, 0, stream>>>(Wq.data, Wq.scales, Wk.data, Wk.scales, Wv.data, Wv.scales,
                                                        Wg.data, Wg.scales, Wq.payload_row_bytes(),
                                                        Wq.scale_row_elems(), rq, rk, rv, rg, x.q, x.ds, yq, yk, yv, yg,
                                                        n_chunks);
    CUDA_CHECK(cudaGetLastError());
}

void matvec_head_t1(const DeviceTensor& W, const ActQ8& x, float* y, float scale, float softcap, cudaStream_t stream) {
    if (W.type == GGML_TYPE_Q4_K && W.ne[0] % Chunk<GGML_TYPE_Q4_K>::kValues == 0) {
        const int64_t  rows     = W.rows();
        const int      n_chunks = static_cast<int>(W.ne[0] / Chunk<GGML_TYPE_Q4_K>::kValues);
        const unsigned grid     = static_cast<unsigned>((rows + 15) / 16);
        if (scale != 1.0f || softcap > 0.0f) {
            matvec_q4k_t1_nr4_kernel<true><<<grid, 128, 0, stream>>>(
                W.data, W.scales, W.payload_row_bytes(), W.scale_row_elems(), rows, x.q, x.ds, y, n_chunks, scale,
                softcap);
        } else {
            matvec_q4k_t1_nr4_kernel<false><<<grid, 128, 0, stream>>>(
                W.data, W.scales, W.payload_row_bytes(), W.scale_row_elems(), rows, x.q, x.ds, y, n_chunks, 1.0f, 0.0f);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    auto go = [&](auto type_c) {
        constexpr uint32_t TYPE     = decltype(type_c)::value;
        const int64_t      rows     = W.rows();
        const int          n_chunks = static_cast<int>(W.ne[0] / Chunk<TYPE>::kValues);
        if (n_chunks >= 32 && (W.ne[0] % Chunk<TYPE>::kValues == 0)) {
            const unsigned grid = static_cast<unsigned>((rows + 7) / 8);
            if (scale != 1.0f || softcap > 0.0f) {
                matvec_q8_t1_nr2_kernel<TYPE, true><<<grid, 128, 0, stream>>>(
                    W.data, W.scales, W.payload_row_bytes(), W.scale_row_elems(), rows, x.q, x.ds, y, n_chunks, scale,
                    softcap);
            } else {
                matvec_q8_t1_nr2_kernel<TYPE, false><<<grid, 128, 0, stream>>>(
                    W.data, W.scales, W.payload_row_bytes(), W.scale_row_elems(), rows, x.q, x.ds, y, n_chunks, 1.0f,
                    0.0f);
            }
            CUDA_CHECK(cudaGetLastError());
            return true;
        }
        return false;
    };
    bool handled = false;
    switch (W.type) {
        case GGML_TYPE_Q6_K: handled = go(std::integral_constant<uint32_t, GGML_TYPE_Q6_K>{}); break;
        case GGML_TYPE_Q8_0: handled = go(std::integral_constant<uint32_t, GGML_TYPE_Q8_0>{}); break;
        default: break;
    }
    if (!handled) {
        matvec(W, Act{nullptr, x, nullptr}, y, stream, 1);
        if (scale != 1.0f || softcap > 0.0f) {
            logit_scale_softcap(y, static_cast<int>(W.rows()), scale, softcap, stream);
        }
    }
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
    if (T <= 16 && (rq % 64 == 0) && (rk % 64 == 0) && (rv % 64 == 0) && (rg % 64 == 0)) {
        // 3-CTA/SM (12 warps/SM) single-wave NT=2, WARPS=4 (136 CTAs, 828 GB/s cold GDDR6X!)
        constexpr int NT = 2, WARPS = 4;
        const dim3    grid(static_cast<unsigned>((T + 15) / 16), static_cast<unsigned>(rtot / (16 * WARPS)));
        mmq_dense_qkvg_q4k_kernel<NT, WARPS><<<grid, WARPS * 32, mmq::smem_bytes_q4k_2stage(NT, WARPS, 1), stream>>>(
            Wq.data, Wq.scales, Wk.data, Wk.scales, Wv.data, Wv.scales, Wg.data, Wg.scales, rb, ds, rq, rk, rv, rg, K,
            x.q, x.ds, T, yq, yk, yv, yg);
    } else if (T <= 32) {
        constexpr int NT = 2, WARPS = 2;
        const dim3    grid(static_cast<unsigned>((T + 15) / 16), static_cast<unsigned>(rtot / (16 * WARPS)));
        mmq_dense_qkvg_q4k_kernel<NT, WARPS><<<grid, WARPS * 32, mmq::smem_bytes_q4k_2stage(NT, WARPS, 1), stream>>>(
            Wq.data, Wq.scales, Wk.data, Wk.scales, Wv.data, Wv.scales, Wg.data, Wg.scales, rb, ds, rq, rk, rv, rg, K,
            x.q, x.ds, T, yq, yk, yv, yg);
    } else if (T >= 64) {
        constexpr int NT = 8, WARPS = 8;
        const dim3    grid(static_cast<unsigned>((T + 63) / 64), static_cast<unsigned>(rtot / (16 * WARPS)));
        mmq_dense_qkvg_q4k_kernel<NT, WARPS><<<grid, WARPS * 32, 2 * mmq::smem_bytes(NT), stream>>>(
            Wq.data, Wq.scales, Wk.data, Wk.scales, Wv.data, Wv.scales, Wg.data, Wg.scales, rb, ds, rq, rk, rv, rg, K,
            x.q, x.ds, T, yq, yk, yv, yg);
    } else {
        constexpr int NT = 4, WARPS = 4;
        const dim3    grid(static_cast<unsigned>((T + 31) / 32), static_cast<unsigned>(rtot / (16 * WARPS)));
        mmq_dense_qkvg_q4k_kernel<NT, WARPS><<<grid, WARPS * 32, mmq::smem_bytes_q4k_2stage(NT, WARPS, 1), stream>>>(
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
    if (T <= 16 && (rq % 64 == 0) && (rk % 64 == 0) && (rv % 64 == 0)) {
        constexpr int NT = 2, WARPS = 4;
        const dim3    grid(static_cast<unsigned>((T + 15) / 16), static_cast<unsigned>(rtot / (16 * WARPS)));
        mmq_dense_qkv_q4k_kernel<NT, WARPS><<<grid, WARPS * 32, mmq::smem_bytes_q4k_2stage(NT, WARPS, 1), stream>>>(
            Wq.data, Wq.scales, Wk.data, Wk.scales, Wv.data, Wv.scales, rb, ds, rq, rk, rv, K, x.q, x.ds, T, yq, yk, yv);
    } else {
        constexpr int NT = 2, WARPS = 2;
        const dim3    grid(static_cast<unsigned>((T + 15) / 16), static_cast<unsigned>(rtot / (16 * WARPS)));
        mmq_dense_qkv_q4k_kernel<NT, WARPS><<<grid, WARPS * 32, mmq::smem_bytes_q4k_2stage(NT, WARPS, 1), stream>>>(
            Wq.data, Wq.scales, Wk.data, Wk.scales, Wv.data, Wv.scales, rb, ds, rq, rk, rv, K, x.q, x.ds, T, yq, yk, yv);
    }
    CUDA_CHECK(cudaGetLastError());
}

void matmul_kv_q4k(const DeviceTensor& Wk, const DeviceTensor& Wv, const ActQ8& x, int T, float* yk, float* yv,
                   cudaStream_t stream) {
    const int64_t rk   = Wk.rows();
    const int64_t rv   = Wv.rows();
    const int64_t rtot = rk + rv;
    const int     K    = static_cast<int>(Wk.ne[0]);
    const auto    rb   = Wk.payload_row_bytes();
    const auto    ds   = Wk.scale_row_elems();
    constexpr int NT = 2, WARPS = 1;
    const dim3    grid(static_cast<unsigned>((T + 15) / 16), static_cast<unsigned>(rtot / (16 * WARPS)));
    mmq_dense_kv_q4k_kernel<NT, WARPS><<<grid, WARPS * 32, mmq::smem_bytes_q4k_2stage(NT, WARPS, 1), stream>>>(
        Wk.data, Wk.scales, Wv.data, Wv.scales, rb, ds, rk, rv, K, x.q, x.ds, T, yk, yv);
    CUDA_CHECK(cudaGetLastError());
}

void matmul_kv5_q4k(const KvProj5Q4K& p, int64_t rows_per_mat, uint64_t row_bytes, uint64_t d_stride, int K,
                    const ActQ8& x, int T, float* y_all, cudaStream_t stream) {
    const int64_t rtot = 10 * rows_per_mat;
    constexpr int NT = 2, WARPS = 2;
    const dim3    grid(static_cast<unsigned>((T + 15) / 16), static_cast<unsigned>(rtot / (16 * WARPS)));
    mmq_dense_kv5_q4k_kernel<NT, WARPS><<<grid, WARPS * 32, mmq::smem_bytes_q4k_2stage(NT, WARPS, 1), stream>>>(
        p, rows_per_mat, row_bytes, d_stride, K, x.q, x.ds, T, y_all);
    CUDA_CHECK(cudaGetLastError());
}

void matmul_gate_up_swiglu_q4k(const DeviceTensor& W_gate, const DeviceTensor& W_up, const ActQ8& x, int T,
                               ActQ8 out_q8, cudaStream_t stream) {
    const int64_t rows = W_gate.rows();
    const int     K    = static_cast<int>(W_gate.ne[0]);
    if (T <= 16) {
        constexpr int NT         = 1;
        constexpr int HALF_WARPS = 2;
        const size_t  smem_b     = std::max(mmq::smem_bytes_q4k_split2_2stage(NT, HALF_WARPS),
                                            static_cast<size_t>(8 * NT * 16 * HALF_WARPS) * sizeof(float));
        const dim3    grid(static_cast<unsigned>((T + 8 * NT - 1) / (8 * NT)),
                           static_cast<unsigned>((rows + 16 * HALF_WARPS - 1) / (16 * HALF_WARPS)));
        mmq_gate_up_swiglu_q4k_kernel<NT, HALF_WARPS><<<grid, 2 * HALF_WARPS * 32, smem_b, stream>>>(
            W_gate.data, W_gate.scales, W_gate.payload_row_bytes(), W_gate.scale_row_elems(), W_up.data, W_up.scales,
            W_up.payload_row_bytes(), W_up.scale_row_elems(), rows, K, x.q, x.ds, T, out_q8.q, out_q8.ds);
    } else if (T <= 32) {
        constexpr int NT         = 2;
        constexpr int HALF_WARPS = 2;
        const size_t  smem_b     = std::max(mmq::smem_bytes_q4k_split2_2stage(NT, HALF_WARPS),
                                            static_cast<size_t>(8 * NT * 16 * HALF_WARPS) * sizeof(float));
        const dim3    grid(static_cast<unsigned>((T + 8 * NT - 1) / (8 * NT)),
                           static_cast<unsigned>((rows + 16 * HALF_WARPS - 1) / (16 * HALF_WARPS)));
        mmq_gate_up_swiglu_q4k_kernel<NT, HALF_WARPS><<<grid, 2 * HALF_WARPS * 32, smem_b, stream>>>(
            W_gate.data, W_gate.scales, W_gate.payload_row_bytes(), W_gate.scale_row_elems(), W_up.data, W_up.scales,
            W_up.payload_row_bytes(), W_up.scale_row_elems(), rows, K, x.q, x.ds, T, out_q8.q, out_q8.ds);
    } else if (T >= 64) {
        constexpr int NT         = 8;
        constexpr int HALF_WARPS = 4;
        const size_t  smem_b     = std::max(2 * mmq::smem_bytes(NT),
                                            static_cast<size_t>(8 * NT * 16 * HALF_WARPS) * sizeof(float));
        const dim3    grid(static_cast<unsigned>((T + 8 * NT - 1) / (8 * NT)),
                           static_cast<unsigned>((rows + 16 * HALF_WARPS - 1) / (16 * HALF_WARPS)));
        mmq_gate_up_swiglu_q4k_high_t_kernel<NT, HALF_WARPS><<<grid, 2 * HALF_WARPS * 32, smem_b, stream>>>(
            W_gate.data, W_gate.scales, W_gate.payload_row_bytes(), W_gate.scale_row_elems(), W_up.data, W_up.scales,
            W_up.payload_row_bytes(), W_up.scale_row_elems(), rows, K, x.q, x.ds, T, out_q8.q, out_q8.ds);
    } else {
        constexpr int NT         = 4;
        constexpr int HALF_WARPS = 4;
        const size_t  smem_b     = std::max(2 * mmq::smem_bytes(NT),
                                            static_cast<size_t>(8 * NT * 16 * HALF_WARPS) * sizeof(float));
        const dim3    grid(static_cast<unsigned>((T + 8 * NT - 1) / (8 * NT)),
                           static_cast<unsigned>((rows + 16 * HALF_WARPS - 1) / (16 * HALF_WARPS)));
        mmq_gate_up_swiglu_q4k_high_t_kernel<NT, HALF_WARPS><<<grid, 2 * HALF_WARPS * 32, smem_b, stream>>>(
            W_gate.data, W_gate.scales, W_gate.payload_row_bytes(), W_gate.scale_row_elems(), W_up.data, W_up.scales,
            W_up.payload_row_bytes(), W_up.scale_row_elems(), rows, K, x.q, x.ds, T, out_q8.q, out_q8.ds);
    }
    CUDA_CHECK(cudaGetLastError());
}

void matvec_gate_up_swiglu_q8(const DeviceTensor& W_gate, const DeviceTensor& W_up, const ActQ8& x, ActQ8 out_q8,
                              cudaStream_t stream, float* /*y_mid*/) {
    const int64_t  K    = W_gate.ne[0];
    const int64_t  rows = W_gate.rows();
    const unsigned grid = static_cast<unsigned>((rows + 31) / 32);
    if (W_gate.type == GGML_TYPE_Q4_K) {
        const int n_chunks = static_cast<int>(K / Chunk<GGML_TYPE_Q4_K>::kValues);
        matvec_gate_up_swiglu_q4k_nr2_kernel<<<grid, 512, 0, stream>>>(
            W_gate.data, W_gate.scales, W_gate.payload_row_bytes(), W_gate.scale_row_elems(), W_up.data, W_up.scales,
            W_up.payload_row_bytes(), W_up.scale_row_elems(), rows, x.q, x.ds, out_q8.q, out_q8.ds, n_chunks);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    auto go = [&](auto type_c) {
        constexpr uint32_t TYPE     = decltype(type_c)::value;
        const int          n_chunks = static_cast<int>(K / Chunk<TYPE>::kValues);
        matvec_gate_up_swiglu_q8_kernel<TYPE><<<grid, 128, 0, stream>>>(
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
    try {
        CUBLAS_CHECK(cublasSetStream(h, stream));
        // Pre-allocate 4 MiB cuBLAS workspace so cublasGemmEx never allocates during CUDA Graph capture.
        CUDA_CHECK(cudaMalloc(&cublas_ws_, 4ull << 20));
        CUBLAS_CHECK(cublasSetWorkspace(h, cublas_ws_, 4ull << 20));
        // Pre-allocate 8 MiB deterministic Split-K reduction buffer (zero mallocs during CUDA Graph capture!).
        split_cap_ = 2ull << 20; // 2,097,152 floats = 8 MiB
        CUDA_CHECK(cudaMalloc(&split_, split_cap_ * sizeof(float)));
    } catch (...) {
        if (split_) cudaFree(split_);
        if (cublas_ws_) cudaFree(cublas_ws_);
        if (handle_) cublasDestroy(static_cast<cublasHandle_t>(handle_));
        throw;
    }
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
    const bool bf16 = W.type == GGML_TYPE_BF16;
    if (bf16 && x.bf16 != nullptr && T > kMaxMatvecT && T <= 16 && (K % 64 == 0) && K >= 256) {
        const size_t n_elems = static_cast<size_t>(T) * static_cast<size_t>(rows);
        const int    n_sb    = static_cast<int>(K / 64);
        if (rows <= 512) {
            const int  max_sk = std::min(8, n_sb);
            const int  sk     = (max_sk > 1 && n_elems > 0 && split_cap_ >= static_cast<size_t>(max_sk) * n_elems) ? max_sk : 1;
            const dim3 grid(1u, static_cast<unsigned>((rows + 15) / 16), static_cast<unsigned>(sk));
            if (sk > 1) {
                mmq_bf16_tc_t16_kernel<1, true><<<grid, 32, 0, stream_>>>(
                    reinterpret_cast<const uint16_t*>(W.data), rows, static_cast<int>(K), x.bf16, T, split_, sk);
                splitk_reduce_kernel<<<static_cast<unsigned>((n_elems + 255) / 256), 256, 0, stream_>>>(
                    split_, y, n_elems, sk);
            } else {
                mmq_bf16_tc_t16_kernel<1, false><<<grid, 32, 0, stream_>>>(
                    reinterpret_cast<const uint16_t*>(W.data), rows, static_cast<int>(K), x.bf16, T, y, 1);
            }
        } else {
            const int  max_sk = std::min(5, n_sb);
            const int  sk     = (max_sk > 1 && n_elems > 0 && split_cap_ >= static_cast<size_t>(max_sk) * n_elems) ? max_sk : 1;
            const dim3 grid(1u, static_cast<unsigned>((rows + 31) / 32), static_cast<unsigned>(sk));
            if (sk > 1) {
                mmq_bf16_tc_t16_kernel<2, true><<<grid, 64, 0, stream_>>>(
                    reinterpret_cast<const uint16_t*>(W.data), rows, static_cast<int>(K), x.bf16, T, split_, sk);
                splitk_reduce_kernel<<<static_cast<unsigned>((n_elems + 255) / 256), 256, 0, stream_>>>(
                    split_, y, n_elems, sk);
            } else {
                mmq_bf16_tc_t16_kernel<2, false><<<grid, 64, 0, stream_>>>(
                    reinterpret_cast<const uint16_t*>(W.data), rows, static_cast<int>(K), x.bf16, T, y, 1);
            }
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const void*        xp    = bf16 ? static_cast<const void*>(x.bf16) : static_cast<const void*>(x.f);
    const cudaDataType dtype = bf16 ? CUDA_R_16BF : CUDA_R_32F;
    auto* const        h     = static_cast<cublasHandle_t>(handle_);
    const float        alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, static_cast<int>(rows), T, static_cast<int>(K), &alpha,
                              W.data, dtype, static_cast<int>(K), xp, dtype, static_cast<int>(K), &beta, y, CUDA_R_32F,
                              static_cast<int>(rows), CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}

void Gemm::run_head(const DeviceTensor& W, const Act& x, int T, float* y, float scale, float softcap) {
    const int64_t K    = W.ne[0];
    const int64_t rows = W.rows();
    if (T == 1 && (W.type == GGML_TYPE_Q4_K || W.type == GGML_TYPE_Q6_K || W.type == GGML_TYPE_Q8_0)) {
        matvec_head_t1(W, x.q8, y, scale, softcap, stream_);
        return;
    }
    if (T > kMaxMatvecT && T <= 16 && W.type == GGML_TYPE_Q4_K && (K % mmq::kSlab == 0) && rows >= 32768) {
        constexpr int NT     = 1;
        constexpr int WARPS  = 4;
        constexpr int STAGES = 3;
        const size_t  smem_b = mmq::smem_bytes_q4k_nstage(NT, WARPS, STAGES, 1);
        const dim3    grid(static_cast<unsigned>((T + 7) / 8), static_cast<unsigned>((rows + 63) / 64));
        if (scale != 1.0f || softcap > 0.0f) {
            mmq_dense_kernel<GGML_TYPE_Q4_K, NT, WARPS, false, true, STAGES><<<grid, WARPS * 32, smem_b, stream_>>>(
                W.data, W.scales, W.payload_row_bytes(), W.scale_row_elems(), rows, static_cast<int>(K), x.q8.q, x.q8.ds,
                T, y, 1, scale, softcap);
        } else {
            mmq_dense_kernel<GGML_TYPE_Q4_K, NT, WARPS, false, false, STAGES><<<grid, WARPS * 32, smem_b, stream_>>>(
                W.data, W.scales, W.payload_row_bytes(), W.scale_row_elems(), rows, static_cast<int>(K), x.q8.q, x.q8.ds,
                T, y, 1, 1.0f, 0.0f);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    run(W, x, T, y);
    if (scale != 1.0f || softcap > 0.0f) {
        logit_scale_softcap(y, T * static_cast<int>(rows), scale, softcap, stream_);
    }
}

int Gemm::run_splitk(const DeviceTensor& W, const Act& x, int T, float* y, const float** out_src, size_t* out_stride) {
    const int64_t rows = W.rows();
    if (W.type != GGML_TYPE_F32 && W.type != GGML_TYPE_BF16 && T > kMaxMatvecT) {
        int sk = 1;
        switch (W.type) {
            case GGML_TYPE_Q8_0:
                sk = launch_matmul_q8<GGML_TYPE_Q8_0>(W, x.q8, T, y, stream_, split_, split_cap_, true);
                break;
            case GGML_TYPE_Q4_K:
                sk = launch_matmul_q8<GGML_TYPE_Q4_K>(W, x.q8, T, y, stream_, split_, split_cap_, true);
                break;
            case GGML_TYPE_Q6_K:
                sk = launch_matmul_q8<GGML_TYPE_Q6_K>(W, x.q8, T, y, stream_, split_, split_cap_, true);
                break;
            default:
                throw std::runtime_error(strfmt("matmul: %s weights are not quantized", ggml_type_name(W.type).c_str()));
        }
        CUDA_CHECK(cudaGetLastError());
        *out_src    = (sk > 1) ? split_ : y;
        *out_stride = (sk > 1) ? (static_cast<size_t>(T) * static_cast<size_t>(rows)) : 0;
        return sk;
    }
    run(W, x, T, y);
    *out_src    = y;
    *out_stride = 0;
    return 1;
}

} // namespace glimmer
