#pragma once

// Products of GGUF-quantized weight rows with batches of q8 activations (ActQ8 in matvec.h) on the int8
// tensor cores (mma.sync m16n8k32, m16n8k16 for Q6_K's 16-value scales): the core of the batched matmuls
// and of the grouped expert FFN. A block of kWarps warps owns kRows rows, 16 per warp, and up to 8 * NT
// tokens; K runs in slabs of 256 values (one K-quant superblock) whose activations the block stages in
// shared memory. Each weight is loaded once per block and used for every staged token.
//
// Fragments (PTX ISA, mma .s8): with g = lane / 4 and t = lane % 4 a thread holds rows g and g + 8 of its
// warp's 16 rows and tokens 2t, 2t + 1 of every 8-token tile. The order of k inside an mma is free as long
// as A and B agree: in a k32 step the thread's two registers per row (and per token) are the 8 consecutive
// values 8t .. 8t + 7 of the 32-value sub-block, one 8-byte load on each side.

#include "device.cuh"
#include "ggml_types.h"

#include <cstdint>

namespace glimmer::mmq {

constexpr int kWarps      = 8;
constexpr int kRows       = 16 * kWarps; // weight rows per block
constexpr int kSlab       = 256;         // K values per slab
constexpr int kSlabStride = kSlab + 32;  // bytes per staged token: the pad spreads a half-warp's tokens over the banks

// shared memory of a block staging 8 * NT tokens: q8 values, then (d, s) per 32-value block
constexpr size_t smem_bytes(int NT) {
    return static_cast<size_t>(8 * NT) * kSlabStride + static_cast<size_t>(8 * NT) * (kSlab / 32) * sizeof(float2);
}

// 2-stage cp.async shared-memory ring size for Q4_K MMQ (stages ActQ8 + MAT * 16 * WARPS Q4_K superblocks).
constexpr size_t stage_bytes_q4k(int NT, int WARPS, int MAT = 1) {
    return smem_bytes(NT) + static_cast<size_t>(MAT) * static_cast<size_t>(16 * WARPS) * (128 + 16);
}

constexpr size_t smem_bytes_q4k_2stage(int NT, int WARPS, int MAT = 1) {
    return 2 * stage_bytes_q4k(NT, WARPS, MAT);
}

constexpr size_t smem_bytes_q4k_nstage(int NT, int WARPS, int STAGES, int MAT = 1) {
    return static_cast<size_t>(STAGES) * stage_bytes_q4k(NT, WARPS, MAT);
}

__device__ __forceinline__ void cp_async16_cg(void* smem_dst, const void* gmem_src, bool valid) {
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    const int      src_bytes = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" : : "r"(smem_addr), "l"(gmem_src), "r"(src_bytes));
}

__device__ __forceinline__ void cp_async16_uncond(void* smem_dst, const void* gmem_src) {
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"(smem_addr), "l"(gmem_src));
}

__device__ __forceinline__ void cp_async8_ca(void* smem_dst, const void* gmem_src, bool valid) {
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    const int      src_bytes = valid ? 8 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" : : "r"(smem_addr), "l"(gmem_src), "r"(src_bytes));
}

__device__ __forceinline__ void cp_async8_uncond(void* smem_dst, const void* gmem_src) {
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" : : "r"(smem_addr), "l"(gmem_src));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

// c += a . b over 32 k (A 16 x 32 row-major: a0, a2 row g; a1, a3 row g + 8; B 32 x 8: b0, b1 token g)
__device__ __forceinline__ void mma_k32(int (&c)[4], int a0, int a1, int a2, int a3, int b0, int b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
                 "{%0, %1, %2, %3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// c += a . b over 16 k (a0 row g, a1 row g + 8; b0 token g)
__device__ __forceinline__ void mma_k16(int (&c)[4], int a0, int a1, int b0) {
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5}, {%6}, "
                 "{%0, %1, %2, %3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(b0));
}

// the staged slab of 8 NT tokens: token j's 256 q8 values at q + j * kSlabStride; the (d, s) pair of its 32-value
// block b at ds[b * 8 NT + j] (block-major: a thread's two tokens 2t, 2t + 1 are one 16-byte load, and the
// lanes' loads fall in distinct banks)
struct Slab {
    const int8_t* q;
    const float2* ds;

    // (d, s) of tokens j and j + 1 (j even) in block b
    template <int NT>
    __device__ __forceinline__ float4 ds2(int b, int j) const {
        return *reinterpret_cast<const float4*>(ds + b * 8 * NT + j);
    }
};

// Every thread of the block: stages slab sb of the q8 rows row(j) (j < 8 NT; a negative row: zeros) of the
// activations xq / xds (rows of K values) into sq / sds
template <int NT, class Row>
__device__ __forceinline__ void stage_q8(Row&& row, const int8_t* __restrict__ xq, const float2* __restrict__ xds, int K,
                                         int sb, int8_t* sq, float2* sds) {
    for (int i = threadIdx.x; i < 8 * NT * 16; i += blockDim.x) {
        const int j = i >> 4;
        const int r = row(j);
        int4      v = make_int4(0, 0, 0, 0);
        if (r >= 0) v = reinterpret_cast<const int4*>(xq + static_cast<size_t>(r) * K + sb * kSlab)[i & 15];
        *reinterpret_cast<int4*>(sq + j * kSlabStride + (i & 15) * 16) = v;
    }
    for (int i = threadIdx.x; i < 8 * NT * 8; i += blockDim.x) {
        const int j               = i >> 3;
        const int r               = row(j);
        sds[(i & 7) * 8 * NT + j] = r >= 0 ? xds[static_cast<size_t>(r) * (K / 32) + sb * 8 + (i & 7)]
                                           : make_float2(0.0f, 0.0f);
    }
}

// byte i of a 16-byte header viewed as 4 words (i known at compile time after unrolling)
__device__ __forceinline__ uint32_t byte_of(const uint4& v, int i) {
    const uint32_t w = i < 4 ? v.x : i < 8 ? v.y : i < 12 ? v.z : v.w;
    return (w >> (8 * (i & 3))) & 0xFFu;
}

template <uint32_t TYPE>
struct WFrag;

// a thread's share of one superblock of rows g and g + 8
template <>
struct WFrag<GGML_TYPE_Q4_K> {
    uint4 hdr[2];   // d, dmin | scales[12]
    int2  qs[2][4]; // [row][j]: qs bytes 32 j + 8 t .. + 7: sub-block 2j in the low nibbles, 2j + 1 in the high

    __device__ __forceinline__ void load(const uint8_t* r0, const uint8_t* r1, const uint16_t* d0, const uint16_t* d1,
                                         int sb, int /*n_sb*/, int t) {
        const uint8_t*  rows[2] = {r0, r1};
        const uint16_t* ds[2]   = {d0, d1};
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            if (rows[r] != nullptr) {
                const uint8_t* b = rows[r] + static_cast<size_t>(sb) * 128;
                hdr[r]           = reinterpret_cast<const uint4*>(ds[r])[sb];
#pragma unroll
                for (int j = 0; j < 4; ++j) qs[r][j] = *reinterpret_cast<const int2*>(b + 32 * j + 8 * t);
            } else {
                hdr[r] = make_uint4(0, 0, 0, 0);
#pragma unroll
                for (int j = 0; j < 4; ++j) qs[r][j] = make_int2(0, 0);
            }
        }
    }

    template <int NT>
    __device__ __forceinline__ void mma(const Slab& x, int n_active, int g, int t, float (&acc)[NT][4]) const {
        float d[2], ndmin[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            d[r]     = half_bits_to_f32(static_cast<uint16_t>(hdr[r].x));
            ndmin[r] = -half_bits_to_f32(static_cast<uint16_t>(hdr[r].x >> 16));
        }
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int j = s >> 1;
            int       a[2][2]; // [row][register half]
            float     sc[2], mn[2];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const uint32_t w0 = static_cast<uint32_t>(qs[r][j].x), w1 = static_cast<uint32_t>(qs[r][j].y);
                a[r][0]           = static_cast<int>(((s & 1) ? w0 >> 4 : w0) & 0x0F0F0F0Fu);
                a[r][1]           = static_cast<int>(((s & 1) ? w1 >> 4 : w1) & 0x0F0F0F0Fu);
                // get_scale_min_k4 on scales[12] = bytes 4 .. 15 of the header
                uint32_t scv, mnv;
                if (s < 4) {
                    scv = byte_of(hdr[r], 4 + s) & 63u;
                    mnv = byte_of(hdr[r], 8 + s) & 63u;
                } else {
                    scv = (byte_of(hdr[r], 8 + s) & 0xFu) | ((byte_of(hdr[r], s) >> 6) << 4);
                    mnv = (byte_of(hdr[r], 8 + s) >> 4) | ((byte_of(hdr[r], 4 + s) >> 6) << 4);
                }
                sc[r] = d[r] * static_cast<float>(scv);
                mn[r] = ndmin[r] * static_cast<float>(mnv);
            }
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                if (n < n_active) {
                    const int2 b = *reinterpret_cast<const int2*>(x.q + (8 * n + g) * kSlabStride + 32 * s + 8 * t);
                    int        c[4] = {0, 0, 0, 0};
                    mma_k32(c, a[0][0], a[1][0], a[0][1], a[1][1], b.x, b.y);
                    const float4 xx = x.template ds2<NT>(s, 8 * n + 2 * t); // tokens 2t: (x, y), 2t + 1: (z, w)
                    acc[n][0]       = fmaf(sc[0], xx.x * static_cast<float>(c[0]), fmaf(mn[0], xx.y, acc[n][0]));
                    acc[n][1]       = fmaf(sc[0], xx.z * static_cast<float>(c[1]), fmaf(mn[0], xx.w, acc[n][1]));
                    acc[n][2]       = fmaf(sc[1], xx.x * static_cast<float>(c[2]), fmaf(mn[1], xx.y, acc[n][2]));
                    acc[n][3]       = fmaf(sc[1], xx.z * static_cast<float>(c[3]), fmaf(mn[1], xx.w, acc[n][3]));
                }
            }
        }
    }
};

// Q6_K (repacked: 208 B payload per block, 16-byte aligned; fp16 d in separate array):
// value 128 h + 32 q + l of the superblock is ql[64 h + l + 32 (q & 1)] (low nibble for q < 2) with qh
// bits 2q of qh[32 h + l], minus 32, scaled by scales[8 h + 2 q + l / 16]. A k16 step takes the 16 values of
// one scale: l = 16 hs + 4 t + 0..3 for thread t.
template <>
struct WFrag<GGML_TYPE_Q6_K> {
    int   ql[2][2][2][2]; // [row][h][hs][q & 1]
    int   qh[2][2][2];    // [row][h][hs]
    int   sc[2][4];       // [row]: the 16 int8 scales
    float d[2];

    __device__ __forceinline__ void load(const uint8_t* r0, const uint8_t* r1, const uint16_t* d0, const uint16_t* d1,
                                         int sb, int /*n_sb*/, int t) {
        const uint8_t*  rows[2] = {r0, r1};
        const uint16_t* ds[2]   = {d0, d1};
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            if (rows[r] != nullptr) {
                const uint8_t* b = rows[r] + static_cast<size_t>(sb) * 208;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
#pragma unroll
                    for (int hs = 0; hs < 2; ++hs) {
                        ql[r][h][hs][0] = *reinterpret_cast<const int*>(b + 64 * h + 16 * hs + 4 * t);
                        ql[r][h][hs][1] = *reinterpret_cast<const int*>(b + 64 * h + 32 + 16 * hs + 4 * t);
                        qh[r][h][hs]    = *reinterpret_cast<const int*>(b + 128 + 32 * h + 16 * hs + 4 * t);
                    }
                }
                const uint4 s4 = *reinterpret_cast<const uint4*>(b + 192);
                sc[r][0]       = static_cast<int>(s4.x);
                sc[r][1]       = static_cast<int>(s4.y);
                sc[r][2]       = static_cast<int>(s4.z);
                sc[r][3]       = static_cast<int>(s4.w);
                d[r]           = half_bits_to_f32(ds[r][sb]);
            } else {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
#pragma unroll
                    for (int hs = 0; hs < 2; ++hs) {
                        ql[r][h][hs][0] = ql[r][h][hs][1] = qh[r][h][hs] = 0;
                    }
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) sc[r][i] = 0;
                d[r] = 0.0f;
            }
        }
    }

    template <int NT>
    __device__ __forceinline__ void mma(const Slab& x, int n_active, int g, int t, float (&acc)[NT][4]) const {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
#pragma unroll
                for (int hs = 0; hs < 2; ++hs) {
                    int   a[2];
                    float s[2];
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        const uint32_t lo = static_cast<uint32_t>(ql[r][h][hs][q & 1]) >> (4 * (q >> 1));
                        const uint32_t hi = static_cast<uint32_t>(qh[r][h][hs]) >> (2 * q);
                        const uint32_t v  = (lo & 0x0F0F0F0Fu) | ((hi << 4) & 0x30303030u);
                        a[r]              = static_cast<int>(__vsub4(v, 0x20202020u));
                        const int is      = 8 * h + 2 * q + hs;
                        s[r]              = d[r] * static_cast<float>(static_cast<int8_t>(sc[r][is >> 2] >> (8 * (is & 3))));
                    }
#pragma unroll
                    for (int n = 0; n < NT; ++n) {
                        if (n < n_active) {
                            const int b = *reinterpret_cast<const int*>(x.q + (8 * n + g) * kSlabStride + 128 * h +
                                                                        32 * q + 16 * hs + 4 * t);
                            int       c[4] = {0, 0, 0, 0};
                            mma_k16(c, a[0], a[1], b);
                            const float4 xx = x.template ds2<NT>(4 * h + q, 8 * n + 2 * t);
                            acc[n][0] += s[0] * xx.x * static_cast<float>(c[0]);
                            acc[n][1] += s[0] * xx.z * static_cast<float>(c[1]);
                            acc[n][2] += s[1] * xx.x * static_cast<float>(c[2]);
                            acc[n][3] += s[1] * xx.z * static_cast<float>(c[3]);
                        }
                    }
                }
            }
        }
    }
};

// Q8_0 (repacked: 32 B qs payload per block, 32-byte aligned; fp16 d in separate array): 8 blocks per superblock
template <>
struct WFrag<GGML_TYPE_Q8_0> {
    int   q[2][8][2]; // [row][block]: bytes 8t .. 8t + 7
    float d[2][8];

    __device__ __forceinline__ void load(const uint8_t* r0, const uint8_t* r1, const uint16_t* d0, const uint16_t* d1,
                                         int sb, int /*n_sb*/, int t) {
        const uint8_t*  rows[2] = {r0, r1};
        const uint16_t* ds[2]   = {d0, d1};
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            if (rows[r] != nullptr) {
                const uint8_t*  b  = rows[r] + static_cast<size_t>(sb) * 256;
                const uint16_t* db = ds[r] + static_cast<size_t>(sb) * 8;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int2 q2 = *reinterpret_cast<const int2*>(b + 32 * i + 8 * t);
                    q[r][i][0]    = q2.x;
                    q[r][i][1]    = q2.y;
                    d[r][i]       = half_bits_to_f32(db[i]);
                }
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    d[r][i]    = 0.0f;
                    q[r][i][0] = q[r][i][1] = 0;
                }
            }
        }
    }

    template <int NT>
    __device__ __forceinline__ void mma(const Slab& x, int n_active, int g, int t, float (&acc)[NT][4]) const {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                if (n < n_active) {
                    const int2 b = *reinterpret_cast<const int2*>(x.q + (8 * n + g) * kSlabStride + 32 * i + 8 * t);
                    int        c[4] = {0, 0, 0, 0};
                    mma_k32(c, q[0][i][0], q[1][i][0], q[0][i][1], q[1][i][1], b.x, b.y);
                    const float4 xx = x.template ds2<NT>(i, 8 * n + 2 * t);
                    acc[n][0] += d[0][i] * xx.x * static_cast<float>(c[0]);
                    acc[n][1] += d[0][i] * xx.z * static_cast<float>(c[1]);
                    acc[n][2] += d[1][i] * xx.x * static_cast<float>(c[2]);
                    acc[n][3] += d[1][i] * xx.z * static_cast<float>(c[3]);
                }
            }
        }
    }
};

template <uint32_t TYPE, int MAT, int NT, bool SINGLE_WARP = false, class Stage>
__device__ __forceinline__ void tile_range(const uint8_t* const (&rows)[MAT][2],
                                           const uint16_t* const (&drows)[MAT][2], int n_sb, int sb0, int sb1,
                                           int n_active, uint8_t* smem, Stage&& stage, float (&acc)[MAT][NT][4]) {
    const int lane = threadIdx.x % 32;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    int8_t*   sq   = reinterpret_cast<int8_t*>(smem);
    float2*   sds  = reinterpret_cast<float2*>(smem + static_cast<size_t>(8 * NT) * kSlabStride);
#pragma unroll
    for (int m = 0; m < MAT; ++m) {
#pragma unroll
        for (int n = 0; n < NT; ++n) {
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[m][n][i] = 0.0f;
        }
    }
    const Slab x{sq, sds};
    for (int sb = sb0; sb < sb1; ++sb) {
        stage(sb, sq, sds);
        if constexpr (SINGLE_WARP) __syncwarp();
        else __syncthreads();
        WFrag<TYPE> w[MAT];
#pragma unroll
        for (int m = 0; m < MAT; ++m) {
            w[m].load(rows[m][0], rows[m][1], drows[m][0], drows[m][1], sb, n_sb, t);
        }
#pragma unroll
        for (int m = 0; m < MAT; ++m) w[m].template mma<NT>(x, n_active, g, t, acc[m]);
        if constexpr (SINGLE_WARP) __syncwarp();
        else __syncthreads();
    }
}

template <uint32_t TYPE, int MAT, int NT, bool SINGLE_WARP = false, class Stage>
__device__ __forceinline__ void tile(const uint8_t* const (&rows)[MAT][2], const uint16_t* const (&drows)[MAT][2],
                                     int K, int n_active, uint8_t* smem, Stage&& stage,
                                     float (&acc)[MAT][NT][4]) {
    const int n_sb = K / kSlab;
    tile_range<TYPE, MAT, NT, SINGLE_WARP>(rows, drows, n_sb, 0, n_sb, n_active, smem, stage, acc);
}

// ---------------------------------------------------------------------------------------------
// 2-Stage cp.async Weight + Activation Ring with Superblock Integer Scale Accumulation for Q4_K
//
// Stages ActQ8 (xq via 16B cp.async.cg, xds via 8B cp.async.ca) AND Q4_K weights (qs via 128B coalesced
// 8-thread cp.async.cg with 0-conflict XOR swizzle `c16 ^ ((lr & 3) << 1)`, hdr via 16B cp.async.cg)
// directly from L2/HBM into a 2-stage shared-memory ring with zero staging registers and 1 barrier/slab.

template <int NT, int WARPS>
__device__ __forceinline__ void stage_act_q8_async(int t0, int nt, const int8_t* __restrict__ xq,
                                                   const float2* __restrict__ xds, int K, int sb, int8_t* sq,
                                                   float2* sds) {
    constexpr int kThreads = 32 * WARPS;
    constexpr int kQTotal  = 8 * NT * 16;
    constexpr int kDsTotal = 8 * NT * 8;
#pragma unroll
    for (int base = 0; base < kQTotal; base += kThreads) {
        const int i = base + static_cast<int>(threadIdx.x);
        if (kQTotal % kThreads == 0 || i < kQTotal) {
            const int     j   = i >> 4;
            const int     c16 = i & 15;
            const bool    ok  = (j < nt);
            const int8_t* src = ok ? (xq + static_cast<size_t>(t0 + j) * K + sb * kSlab + c16 * 16) : xq;
            cp_async16_cg(sq + j * kSlabStride + c16 * 16, src, ok);
        }
    }
#pragma unroll
    for (int base = 0; base < kDsTotal; base += kThreads) {
        const int i = base + static_cast<int>(threadIdx.x);
        if (kDsTotal % kThreads == 0 || i < kDsTotal) {
            const int     j   = i >> 3;
            const int     b   = i & 7;
            const bool    ok  = (j < nt);
            const float2* src = ok ? (xds + static_cast<size_t>(t0 + j) * (K / 32) + sb * 8 + b) : xds;
            cp_async8_ca(sds + b * 8 * NT + j, src, ok);
        }
    }
}

template <int WARPS>
__device__ __forceinline__ void stage_w_q4k_async(uint8_t* sm_qs, uint4* sm_hdr, const uint8_t* __restrict__ W,
                                                  const uint16_t* __restrict__ Wd, uint64_t row_bytes,
                                                  uint64_t d_stride, int64_t rbase, int64_t rows, int sb) {
    constexpr int kThreads = 32 * WARPS;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int      idx     = u * kThreads + static_cast<int>(threadIdx.x);
        const int      lr      = idx >> 3;
        const int      c16     = idx & 7;
        const int      swz_c16 = c16 ^ ((lr & 3) << 1);
        const int64_t  r       = rbase + lr;
        const bool     ok      = (r < rows);
        const uint8_t* src =
            ok ? (W + static_cast<uint64_t>(r) * row_bytes + static_cast<size_t>(sb) * 128 + c16 * 16) : W;
        cp_async16_cg(sm_qs + lr * 128 + swz_c16 * 16, src, ok);
    }
    if (static_cast<int>(threadIdx.x) < 16 * WARPS) {
        const int      lr  = static_cast<int>(threadIdx.x);
        const int64_t  r   = rbase + lr;
        const bool     ok  = (r < rows);
        const uint8_t* src = ok ? (reinterpret_cast<const uint8_t*>(Wd + static_cast<uint64_t>(r) * d_stride) +
                                   static_cast<size_t>(sb) * 16)
                                : reinterpret_cast<const uint8_t*>(Wd);
        cp_async16_cg(&sm_hdr[lr], src, ok);
    }
}

__device__ __forceinline__ void unpack_q4k_sc_mn_pair(const uint4& h, int j, uint32_t& sc2, uint32_t& mn2) {
    if (j < 2) {
        sc2 = (h.y >> (16 * j)) & 0x3F3Fu;
        mn2 = (h.z >> (16 * j)) & 0x3F3Fu;
    } else {
        const int sh = 16 * (j - 2);
        sc2          = ((h.w >> sh) & 0x0F0Fu) | (((h.y >> sh) & 0xC0C0u) >> 2);
        mn2          = ((h.w >> (sh + 4)) & 0x0F0Fu) | (((h.z >> sh) & 0xC0C0u) >> 2);
    }
}

template <int NT, int WARPS, bool FULL_TILE = false>
__device__ __forceinline__ void mma_q4k_stage(const int8_t* sq, const float2* sds, const uint8_t* sm_qs,
                                              const uint4* sm_hdr, int n_active, int warp, int g, int t,
                                              float (&acc)[NT][4]) {
    const Slab  x{sq, sds};
    const int   lr0    = warp * 16 + g;
    const int   lr1    = lr0 + 8;
    const uint4 hdr0   = sm_hdr[lr0];
    const uint4 hdr1   = sm_hdr[lr1];
    const float d0     = half_bits_to_f32(static_cast<uint16_t>(hdr0.x));
    const float ndmin0 = -half_bits_to_f32(static_cast<uint16_t>(hdr0.x >> 16));
    const float d1     = half_bits_to_f32(static_cast<uint16_t>(hdr1.x));
    const float ndmin1 = -half_bits_to_f32(static_cast<uint16_t>(hdr1.x >> 16));

    float sd[NT][4] = {};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int q_off = ((2 * j + (t >> 1)) ^ ((g & 3) << 1)) * 16 + (t & 1) * 8;
        const int2 q0   = *reinterpret_cast<const int2*>(sm_qs + lr0 * 128 + q_off);
        const int2 q1   = *reinterpret_cast<const int2*>(sm_qs + lr1 * 128 + q_off);

        uint32_t sc2_0, mn2_0, sc2_1, mn2_1;
        unpack_q4k_sc_mn_pair(hdr0, j, sc2_0, mn2_0);
        unpack_q4k_sc_mn_pair(hdr1, j, sc2_1, mn2_1);

#pragma unroll
        for (int hi = 0; hi < 2; ++hi) {
            const int s   = 2 * j + hi;
            const int sh4 = hi * 4;
            const int a00 = static_cast<int>((static_cast<uint32_t>(q0.x) >> sh4) & 0x0F0F0F0Fu);
            const int a01 = static_cast<int>((static_cast<uint32_t>(q0.y) >> sh4) & 0x0F0F0F0Fu);
            const int a10 = static_cast<int>((static_cast<uint32_t>(q1.x) >> sh4) & 0x0F0F0F0Fu);
            const int a11 = static_cast<int>((static_cast<uint32_t>(q1.y) >> sh4) & 0x0F0F0F0Fu);

            const int   sh8 = hi * 8;
            const int   sc0 = static_cast<int>((sc2_0 >> sh8) & 0xFFu);
            const int   sc1 = static_cast<int>((sc2_1 >> sh8) & 0xFFu);
            const float mn0 = ndmin0 * static_cast<float>((mn2_0 >> sh8) & 0xFFu);
            const float mn1 = ndmin1 * static_cast<float>((mn2_1 >> sh8) & 0xFFu);

#pragma unroll
            for (int n = 0; n < NT; ++n) {
                if (FULL_TILE || n < n_active) {
                    const int2 b = *reinterpret_cast<const int2*>(x.q + (8 * n + g) * kSlabStride + 32 * s + 8 * t);
                    int        c[4] = {0, 0, 0, 0};
                    mma_k32(c, a00, a10, a01, a11, b.x, b.y);
                    const float4 xx = x.template ds2<NT>(s, 8 * n + 2 * t);
                    sd[n][0]        = fmaf(static_cast<float>(sc0 * c[0]), xx.x, sd[n][0]);
                    sd[n][1]        = fmaf(static_cast<float>(sc0 * c[1]), xx.z, sd[n][1]);
                    sd[n][2]        = fmaf(static_cast<float>(sc1 * c[2]), xx.x, sd[n][2]);
                    sd[n][3]        = fmaf(static_cast<float>(sc1 * c[3]), xx.z, sd[n][3]);
                    acc[n][0]       = fmaf(mn0, xx.y, acc[n][0]);
                    acc[n][1]       = fmaf(mn0, xx.w, acc[n][1]);
                    acc[n][2]       = fmaf(mn1, xx.y, acc[n][2]);
                    acc[n][3]       = fmaf(mn1, xx.w, acc[n][3]);
                }
            }
        }
    }
#pragma unroll
    for (int n = 0; n < NT; ++n) {
        acc[n][0] = fmaf(d0, sd[n][0], acc[n][0]);
        acc[n][1] = fmaf(d0, sd[n][1], acc[n][1]);
        acc[n][2] = fmaf(d1, sd[n][2], acc[n][2]);
        acc[n][3] = fmaf(d1, sd[n][3], acc[n][3]);
    }
}

template <int NT, int WARPS, int STAGES = 2>
__device__ __forceinline__ void tile_range_q4k_async(const uint8_t* __restrict__ W, const uint16_t* __restrict__ Wd,
                                                     uint64_t row_bytes, uint64_t d_stride, int64_t rbase, int64_t rows,
                                                     int K, const int8_t* __restrict__ xq,
                                                     const float2* __restrict__ xds, int t0, int nt, int sb0, int sb1,
                                                     uint8_t* smem, float (&acc)[NT][4]) {
    constexpr int    kBlockRows  = 16 * WARPS;
    constexpr int    kThreads    = 32 * WARPS;
    constexpr size_t kActQOff    = 0;
    constexpr size_t kActDsOff   = static_cast<size_t>(8 * NT) * kSlabStride;
    constexpr size_t kWQsOff     = smem_bytes(NT);
    constexpr size_t kWHdrOff    = kWQsOff + static_cast<size_t>(kBlockRows) * 128;
    constexpr size_t kStageBytes = stage_bytes_q4k(NT, WARPS, 1);

#pragma unroll
    for (int n = 0; n < NT; ++n) {
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[n][i] = 0.0f;
    }
    if (sb0 >= sb1) return;

    const int tid      = static_cast<int>(threadIdx.x);
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int g        = lane >> 2;
    const int t        = lane & 3;
    const int n_active = (nt + 7) >> 3;
    const int n_iters  = sb1 - sb0;

    if (rbase + kBlockRows <= rows && n_active == NT) {
        const uint8_t* w_src[4];
        size_t         w_dst[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int idx     = u * kThreads + tid;
            const int lr      = idx >> 3;
            const int c16     = idx & 7;
            const int swz_c16 = c16 ^ ((lr & 3) << 1);
            w_src[u]          = W + static_cast<uint64_t>(rbase + lr) * row_bytes + c16 * 16;
            w_dst[u]          = kWQsOff + lr * 128 + swz_c16 * 16;
        }
        const uint8_t* h_src = (tid < kBlockRows)
                                   ? reinterpret_cast<const uint8_t*>(Wd + static_cast<uint64_t>(rbase + tid) * d_stride)
                                   : nullptr;
        const size_t   h_dst = kWHdrOff + tid * 16;
        const bool     full_act = (nt == 8 * NT);

        auto issue_fast = [&](uint8_t* base, int sb) {
            if (full_act) {
                constexpr int kQTotal  = 8 * NT * 16;
                constexpr int kDsTotal = 8 * NT * 8;
#pragma unroll
                for (int b = 0; b < kQTotal; b += kThreads) {
                    const int i = b + tid;
                    if (kQTotal % kThreads == 0 || i < kQTotal) {
                        const int j   = i >> 4;
                        const int c16 = i & 15;
                        cp_async16_uncond(base + kActQOff + j * kSlabStride + c16 * 16,
                                          xq + static_cast<size_t>(t0 + j) * K + sb * kSlab + c16 * 16);
                    }
                }
#pragma unroll
                for (int b = 0; b < kDsTotal; b += kThreads) {
                    const int i = b + tid;
                    if (kDsTotal % kThreads == 0 || i < kDsTotal) {
                        const int j   = i >> 3;
                        const int blk = i & 7;
                        cp_async8_uncond(base + kActDsOff + (blk * 8 * NT + j) * sizeof(float2),
                                         xds + static_cast<size_t>(t0 + j) * (K / 32) + sb * 8 + blk);
                    }
                }
            } else {
                stage_act_q8_async<NT, WARPS>(t0, nt, xq, xds, K, sb, reinterpret_cast<int8_t*>(base + kActQOff),
                                              reinterpret_cast<float2*>(base + kActDsOff));
            }
            const size_t w_off = static_cast<size_t>(sb) * 128;
#pragma unroll
            for (int u = 0; u < 4; ++u) cp_async16_uncond(base + w_dst[u], w_src[u] + w_off);
            if (tid < kBlockRows) cp_async16_uncond(base + h_dst, h_src + static_cast<size_t>(sb) * 16);
            cp_async_commit();
        };

        if constexpr (STAGES == 3) {
#pragma unroll
            for (int pf = 0; pf < 2; ++pf) {
                if (pf < n_iters) issue_fast(smem + static_cast<size_t>(pf) * kStageBytes, sb0 + pf);
            }
            int rd_st = 0;
            int wr_st = 2;
            for (int it = 0; it < n_iters; ++it) {
                if (it + 2 < n_iters) cp_async_wait<1>();
                else cp_async_wait<0>();
                if constexpr (WARPS == 1) __syncwarp();
                else __syncthreads();
                if (it + 2 < n_iters) {
                    issue_fast(smem + static_cast<size_t>(wr_st) * kStageBytes, sb0 + it + 2);
                    wr_st = (wr_st == 2) ? 0 : (wr_st + 1);
                }
                uint8_t* const stage_cur = smem + static_cast<size_t>(rd_st) * kStageBytes;
                mma_q4k_stage<NT, WARPS, true>(reinterpret_cast<const int8_t*>(stage_cur + kActQOff),
                                               reinterpret_cast<const float2*>(stage_cur + kActDsOff),
                                               stage_cur + kWQsOff,
                                               reinterpret_cast<const uint4*>(stage_cur + kWHdrOff), NT, warp, g, t,
                                               acc);
                rd_st = (rd_st == 2) ? 0 : (rd_st + 1);
            }
            return;
        }

        issue_fast(smem, sb0);
        for (int sb = sb0; sb < sb1; ++sb) {
            const bool     odd        = ((sb - sb0) & 1) != 0;
            uint8_t* const stage_cur  = smem + (odd ? kStageBytes : 0);
            uint8_t* const stage_next = smem + (odd ? 0 : kStageBytes);
            cp_async_wait<0>();
            if constexpr (WARPS == 1) __syncwarp();
            else __syncthreads();
            if (sb + 1 < sb1) issue_fast(stage_next, sb + 1);
            mma_q4k_stage<NT, WARPS, true>(reinterpret_cast<const int8_t*>(stage_cur + kActQOff),
                                           reinterpret_cast<const float2*>(stage_cur + kActDsOff), stage_cur + kWQsOff,
                                           reinterpret_cast<const uint4*>(stage_cur + kWHdrOff), NT, warp, g, t, acc);
        }
        return;
    }

    auto issue_stage = [&](uint8_t* base, int sb) {
        stage_act_q8_async<NT, WARPS>(t0, nt, xq, xds, K, sb, reinterpret_cast<int8_t*>(base + kActQOff),
                                      reinterpret_cast<float2*>(base + kActDsOff));
        stage_w_q4k_async<WARPS>(base + kWQsOff, reinterpret_cast<uint4*>(base + kWHdrOff), W, Wd, row_bytes, d_stride,
                                 rbase, rows, sb);
        cp_async_commit();
    };

    if constexpr (STAGES == 3) {
#pragma unroll
        for (int pf = 0; pf < 2; ++pf) {
            if (pf < n_iters) issue_stage(smem + static_cast<size_t>(pf) * kStageBytes, sb0 + pf);
        }
        int rd_st = 0;
        int wr_st = 2;
        for (int it = 0; it < n_iters; ++it) {
            if (it + 2 < n_iters) cp_async_wait<1>();
            else cp_async_wait<0>();
            if constexpr (WARPS == 1) __syncwarp();
            else __syncthreads();
            if (it + 2 < n_iters) {
                issue_stage(smem + static_cast<size_t>(wr_st) * kStageBytes, sb0 + it + 2);
                wr_st = (wr_st == 2) ? 0 : (wr_st + 1);
            }
            uint8_t* const stage_cur = smem + static_cast<size_t>(rd_st) * kStageBytes;
            mma_q4k_stage<NT, WARPS>(reinterpret_cast<const int8_t*>(stage_cur + kActQOff),
                                     reinterpret_cast<const float2*>(stage_cur + kActDsOff), stage_cur + kWQsOff,
                                     reinterpret_cast<const uint4*>(stage_cur + kWHdrOff), n_active, warp, g, t, acc);
            rd_st = (rd_st == 2) ? 0 : (rd_st + 1);
        }
        return;
    }

    issue_stage(smem, sb0);

    for (int sb = sb0; sb < sb1; ++sb) {
        const bool     odd        = ((sb - sb0) & 1) != 0;
        uint8_t* const stage_cur  = smem + (odd ? kStageBytes : 0);
        uint8_t* const stage_next = smem + (odd ? 0 : kStageBytes);

        cp_async_wait<0>();
        if constexpr (WARPS == 1) __syncwarp();
        else __syncthreads();

        if (sb + 1 < sb1) {
            issue_stage(stage_next, sb + 1);
        }

        mma_q4k_stage<NT, WARPS>(reinterpret_cast<const int8_t*>(stage_cur + kActQOff),
                                 reinterpret_cast<const float2*>(stage_cur + kActDsOff), stage_cur + kWQsOff,
                                 reinterpret_cast<const uint4*>(stage_cur + kWHdrOff), n_active, warp, g, t, acc);
    }
}

// Split-Warp 2-Matrix (SwiGLU Gate | Up) 2-stage cp.async ring:
// 4 warps (128 threads) own 32 output rows: warps 0..1 compute Wg[0..31], warps 2..3 compute Wu[0..31] IN PARALLEL
// sharing one ActQ8 buffer!
constexpr size_t stage_bytes_q4k_split2(int NT, int HALF_WARPS) {
    return smem_bytes(NT) + 2 * static_cast<size_t>(16 * HALF_WARPS) * (128 + 16);
}

constexpr size_t smem_bytes_q4k_split2_2stage(int NT, int HALF_WARPS) {
    return 2 * stage_bytes_q4k_split2(NT, HALF_WARPS);
}

template <int NT, int HALF_WARPS>
__device__ __forceinline__ void tile_range_q4k_split2_async(
    const uint8_t* __restrict__ Wg, const uint16_t* __restrict__ Wgd, uint64_t rb_g, uint64_t ds_g,
    const uint8_t* __restrict__ Wu, const uint16_t* __restrict__ Wud, uint64_t rb_u, uint64_t ds_u, int64_t rbase,
    int64_t rows, int K, const int8_t* __restrict__ xq, const float2* __restrict__ xds, int t0, int nt, int sb0,
    int sb1, uint8_t* smem, float (&acc)[NT][4]) {
    constexpr int    kTotalWarps = 2 * HALF_WARPS;
    constexpr int    kHalfRows   = 16 * HALF_WARPS;
    constexpr int    kThreads    = 32 * kTotalWarps;
    constexpr size_t kActQOff    = 0;
    constexpr size_t kActDsOff   = static_cast<size_t>(8 * NT) * kSlabStride;
    constexpr size_t kWgQsOff    = smem_bytes(NT);
    constexpr size_t kWuQsOff    = kWgQsOff + static_cast<size_t>(kHalfRows) * 128;
    constexpr size_t kWgHdrOff   = kWuQsOff + static_cast<size_t>(kHalfRows) * 128;
    constexpr size_t kWuHdrOff   = kWgHdrOff + static_cast<size_t>(kHalfRows) * 16;
    constexpr size_t kStageBytes = stage_bytes_q4k_split2(NT, HALF_WARPS);

#pragma unroll
    for (int n = 0; n < NT; ++n) {
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[n][i] = 0.0f;
    }
    if (sb0 >= sb1) return;

    const int  tid      = static_cast<int>(threadIdx.x);
    const int  warp     = tid >> 5;
    const int  lane     = tid & 31;
    const int  g        = lane >> 2;
    const int  t        = lane & 3;
    const bool is_up    = (warp >= HALF_WARPS);
    const int  sub_warp = is_up ? (warp - HALF_WARPS) : warp;
    const int  n_active = (nt + 7) >> 3;

    if (rbase + kHalfRows <= rows && n_active == NT) {
        const uint8_t* w_src[4];
        size_t         w_dst[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int      idx     = u * kThreads + tid;
            const int      tot_lr  = idx >> 3;
            const int      c16     = idx & 7;
            const bool     up_mat  = (tot_lr >= kHalfRows);
            const int      lr      = up_mat ? (tot_lr - kHalfRows) : tot_lr;
            const int      swz_c16 = c16 ^ ((lr & 3) << 1);
            const uint8_t* W       = up_mat ? Wu : Wg;
            const uint64_t rb      = up_mat ? rb_u : rb_g;
            w_src[u]               = W + static_cast<uint64_t>(rbase + lr) * rb + c16 * 16;
            w_dst[u]               = (up_mat ? kWuQsOff : kWgQsOff) + lr * 128 + swz_c16 * 16;
        }
        const uint8_t* h_src = nullptr;
        size_t         h_dst = 0;
        if (tid < 2 * kHalfRows) {
            const bool      up_mat = (tid >= kHalfRows);
            const int       lr     = up_mat ? (tid - kHalfRows) : tid;
            const uint16_t* Wd     = up_mat ? Wud : Wgd;
            const uint64_t  ds     = up_mat ? ds_u : ds_g;
            h_src                  = reinterpret_cast<const uint8_t*>(Wd + static_cast<uint64_t>(rbase + lr) * ds);
            h_dst                  = (up_mat ? kWuHdrOff : kWgHdrOff) + lr * 16;
        }
        const bool full_act = (nt == 8 * NT);

        auto issue_fast = [&](uint8_t* base, int sb) {
            if (full_act) {
                constexpr int kQTotal  = 8 * NT * 16;
                constexpr int kDsTotal = 8 * NT * 8;
#pragma unroll
                for (int b = 0; b < kQTotal; b += kThreads) {
                    const int i = b + tid;
                    if (kQTotal % kThreads == 0 || i < kQTotal) {
                        const int j   = i >> 4;
                        const int c16 = i & 15;
                        cp_async16_uncond(base + kActQOff + j * kSlabStride + c16 * 16,
                                          xq + static_cast<size_t>(t0 + j) * K + sb * kSlab + c16 * 16);
                    }
                }
#pragma unroll
                for (int b = 0; b < kDsTotal; b += kThreads) {
                    const int i = b + tid;
                    if (kDsTotal % kThreads == 0 || i < kDsTotal) {
                        const int j   = i >> 3;
                        const int blk = i & 7;
                        cp_async8_uncond(base + kActDsOff + (blk * 8 * NT + j) * sizeof(float2),
                                         xds + static_cast<size_t>(t0 + j) * (K / 32) + sb * 8 + blk);
                    }
                }
            } else {
                stage_act_q8_async<NT, kTotalWarps>(t0, nt, xq, xds, K, sb, reinterpret_cast<int8_t*>(base + kActQOff),
                                                    reinterpret_cast<float2*>(base + kActDsOff));
            }
            const size_t w_off = static_cast<size_t>(sb) * 128;
#pragma unroll
            for (int u = 0; u < 4; ++u) cp_async16_uncond(base + w_dst[u], w_src[u] + w_off);
            if (tid < 2 * kHalfRows) cp_async16_uncond(base + h_dst, h_src + static_cast<size_t>(sb) * 16);
            cp_async_commit();
        };

        issue_fast(smem, sb0);
        for (int sb = sb0; sb < sb1; ++sb) {
            const bool     odd        = ((sb - sb0) & 1) != 0;
            uint8_t* const stage_cur  = smem + (odd ? kStageBytes : 0);
            uint8_t* const stage_next = smem + (odd ? 0 : kStageBytes);
            cp_async_wait<0>();
            __syncthreads();
            if (sb + 1 < sb1) issue_fast(stage_next, sb + 1);
            mma_q4k_stage<NT, HALF_WARPS, true>(
                reinterpret_cast<const int8_t*>(stage_cur + kActQOff),
                reinterpret_cast<const float2*>(stage_cur + kActDsOff), stage_cur + (is_up ? kWuQsOff : kWgQsOff),
                reinterpret_cast<const uint4*>(stage_cur + (is_up ? kWuHdrOff : kWgHdrOff)), NT, sub_warp, g, t, acc);
        }
        return;
    }

    auto issue_stage = [&](uint8_t* base, int sb) {
        stage_act_q8_async<NT, kTotalWarps>(t0, nt, xq, xds, K, sb, reinterpret_cast<int8_t*>(base + kActQOff),
                                            reinterpret_cast<float2*>(base + kActDsOff));
        // Cooperatively load kHalfRows of Wg (first half of idx) and kHalfRows of Wu (second half of idx): 4 loads/thread!
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int      idx     = u * kThreads + static_cast<int>(threadIdx.x);
            const int      tot_lr  = idx >> 3; // 0 .. 2*kHalfRows - 1
            const int      c16     = idx & 7;
            const bool     up_mat  = (tot_lr >= kHalfRows);
            const int      lr      = up_mat ? (tot_lr - kHalfRows) : tot_lr;
            const int      swz_c16 = c16 ^ ((lr & 3) << 1);
            const int64_t  r       = rbase + lr;
            const bool     ok      = (r < rows);
            const uint8_t* W       = up_mat ? Wu : Wg;
            const uint64_t rb      = up_mat ? rb_u : rb_g;
            uint8_t*       dst_qs  = base + (up_mat ? kWuQsOff : kWgQsOff);
            const uint8_t* src =
                ok ? (W + static_cast<uint64_t>(r) * rb + static_cast<size_t>(sb) * 128 + c16 * 16) : W;
            cp_async16_cg(dst_qs + lr * 128 + swz_c16 * 16, src, ok);
        }
        if (static_cast<int>(threadIdx.x) < 2 * kHalfRows) {
            const int       tot_lr = static_cast<int>(threadIdx.x);
            const bool      up_mat = (tot_lr >= kHalfRows);
            const int       lr     = up_mat ? (tot_lr - kHalfRows) : tot_lr;
            const int64_t   r      = rbase + lr;
            const bool      ok     = (r < rows);
            const uint16_t* Wd     = up_mat ? Wud : Wgd;
            const uint64_t  ds     = up_mat ? ds_u : ds_g;
            uint4*          dst_h  = reinterpret_cast<uint4*>(base + (up_mat ? kWuHdrOff : kWgHdrOff));
            const uint8_t*  src    = ok ? (reinterpret_cast<const uint8_t*>(Wd + static_cast<uint64_t>(r) * ds) +
                                       static_cast<size_t>(sb) * 16)
                                        : reinterpret_cast<const uint8_t*>(Wd);
            cp_async16_cg(&dst_h[lr], src, ok);
        }
        cp_async_commit();
    };

    issue_stage(smem, sb0);

    for (int sb = sb0; sb < sb1; ++sb) {
        const bool     odd        = ((sb - sb0) & 1) != 0;
        uint8_t* const stage_cur  = smem + (odd ? kStageBytes : 0);
        uint8_t* const stage_next = smem + (odd ? 0 : kStageBytes);

        cp_async_wait<0>();
        __syncthreads();

        if (sb + 1 < sb1) {
            issue_stage(stage_next, sb + 1);
        }

        const auto*    sq     = reinterpret_cast<const int8_t*>(stage_cur + kActQOff);
        const auto*    sds    = reinterpret_cast<const float2*>(stage_cur + kActDsOff);
        const uint8_t* my_qs  = stage_cur + (is_up ? kWuQsOff : kWgQsOff);
        const auto*    my_hdr = reinterpret_cast<const uint4*>(stage_cur + (is_up ? kWuHdrOff : kWgHdrOff));
        mma_q4k_stage<NT, HALF_WARPS>(sq, sds, my_qs, my_hdr, n_active, sub_warp, g, t, acc);
    }
}

// High-T (T >= 64, NT = 8, WARPS = 8) 2-stage cp.async ActQ8 ring + register WFrag<Q4_K> (44.0 KB smem -> 2 CTAs/SM = 512 threads/SM, 1 barrier/slab!).
template <int NT, int WARPS>
__device__ __forceinline__ void tile_range_q4k_act_async(const uint8_t* const (&rows)[2],
                                                         const uint16_t* const (&drows)[2], int n_sb, int sb0, int sb1,
                                                         int K, const int8_t* __restrict__ xq,
                                                         const float2* __restrict__ xds, int t0, int nt, uint8_t* smem,
                                                         float (&acc)[NT][4]) {
    constexpr size_t kActDsOff = static_cast<size_t>(8 * NT) * kSlabStride;
    constexpr size_t kActBytes = smem_bytes(NT);

#pragma unroll
    for (int n = 0; n < NT; ++n) {
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[n][i] = 0.0f;
    }
    if (sb0 >= sb1) return;

    const int lane     = static_cast<int>(threadIdx.x) & 31;
    const int g        = lane >> 2;
    const int t        = lane & 3;
    const int n_active = (nt + 7) >> 3;

    stage_act_q8_async<NT, WARPS>(t0, nt, xq, xds, K, sb0, reinterpret_cast<int8_t*>(smem),
                                  reinterpret_cast<float2*>(smem + kActDsOff));
    cp_async_commit();

    for (int sb = sb0; sb < sb1; ++sb) {
        const bool     odd      = ((sb - sb0) & 1) != 0;
        uint8_t* const act_cur  = smem + (odd ? kActBytes : 0);
        uint8_t* const act_next = smem + (odd ? 0 : kActBytes);

        // Issue global weight loads BEFORE cp_async_wait + __syncthreads so they overlap barrier & ActQ8 issue (0 extra regs!).
        WFrag<GGML_TYPE_Q4_K> w;
        w.load(rows[0], rows[1], drows[0], drows[1], sb, n_sb, t);

        cp_async_wait<0>();
        __syncthreads();

        if (sb + 1 < sb1) {
            stage_act_q8_async<NT, WARPS>(t0, nt, xq, xds, K, sb + 1, reinterpret_cast<int8_t*>(act_next),
                                          reinterpret_cast<float2*>(act_next + kActDsOff));
            cp_async_commit();
        }

        const Slab x{reinterpret_cast<const int8_t*>(act_cur), reinterpret_cast<const float2*>(act_cur + kActDsOff)};
        w.template mma<NT>(x, n_active, g, t, acc);
    }
}

} // namespace glimmer::mmq
