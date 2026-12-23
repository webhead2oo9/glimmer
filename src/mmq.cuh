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
        WFrag<TYPE> w[MAT];
#pragma unroll
        for (int m = 0; m < MAT; ++m) {
            w[m].load(rows[m][0], rows[m][1], drows[m][0], drows[m][1], sb, n_sb, t);
        }
        stage(sb, sq, sds);
        if constexpr (SINGLE_WARP) __syncwarp();
        else __syncthreads();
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

} // namespace glimmer::mmq
