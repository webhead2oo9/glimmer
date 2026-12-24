#pragma once

// Dot products of GGUF-quantized weight rows with q8 activations (ActQ8 in matvec.h).
// Q4_K stays in its 16-byte-aligned GGUF layout; Q6_K (208 B payload + 2 B d) and Q8_0 (32 B payload + 2 B d)
// have their fp16 block scales split out at load so every payload load is 16-byte aligned. A lane takes one
// chunk of a row at a time (64 values; Q8_0: 32): Chunk<TYPE> holds the chunk's weights in registers, so one
// load can serve the activations of several tokens.

#include "device.cuh"
#include "ggml_types.h"

#include <cstdint>

namespace glimmer {

template <uint32_t TYPE>
struct Chunk;

template <>
struct Chunk<GGML_TYPE_Q4_K> {
    static constexpr int kValues = 64;

    // chunk c: sub-blocks 2j and 2j + 1 of block b; qs byte i holds value 64j + i (low nibble) and 64j + 32 + i
    int   b, j;
    uint4 qa, qb;               // the chunk's 32 qs bytes
    float sc0, sc1, mn0, mn1;   // pre-scaled d*sc and dmin*mn for sub-blocks 2j and 2j + 1

    // Tensor-split repacked Q4_K: 128-byte aligned qs payload in row, 16-byte uint4 hdrs in d_row.
    __device__ __forceinline__ void load(const uint8_t* __restrict__ row, const uint16_t* __restrict__ d_row,
                                         int c, int /*n_sb*/ = 0) {
        b                  = c >> 2;
        j                  = c & 3;
        const uint8_t* blk = row + static_cast<size_t>(b) * 128;
        const uint4    hdr = reinterpret_cast<const uint4*>(d_row)[b];
        qa                 = *reinterpret_cast<const uint4*>(blk + 32 * j);
        qb                 = *reinterpret_cast<const uint4*>(blk + 16 + 32 * j);
        const uint32_t A = hdr.y, B = hdr.z, C = hdr.w; // scales[0..3], [4..7], [8..11]
        uint32_t       sc2, mn2;
        if (j < 2) {
            sc2 = (A >> (16 * j)) & 0x3F3Fu;
            mn2 = (B >> (16 * j)) & 0x3F3Fu;
        } else {
            const int s = 16 * (j - 2);
            sc2         = ((C >> s) & 0x0F0Fu) | (((A >> s) & 0xC0C0u) >> 2);
            mn2         = ((C >> (s + 4)) & 0x0F0Fu) | (((B >> s) & 0xC0C0u) >> 2);
        }
        const float d    = half_bits_to_f32(static_cast<uint16_t>(hdr.x));
        const float dmin = half_bits_to_f32(static_cast<uint16_t>(hdr.x >> 16));
        sc0              = d * static_cast<float>(sc2 & 0xFF);
        sc1              = d * static_cast<float>(sc2 >> 8);
        mn0              = dmin * static_cast<float>(mn2 & 0xFF);
        mn1              = dmin * static_cast<float>(mn2 >> 8);
    }

    __device__ __forceinline__ float dot_preloaded(const int4& x0, const int4& x1, const int4& x2, const int4& x3,
                                                   const float2& a, const float2& e) const {
        int lo = 0, hi = 0;
        lo = __dp4a(static_cast<int>(qa.x & 0x0F0F0F0Fu), x0.x, lo);
        lo = __dp4a(static_cast<int>(qa.y & 0x0F0F0F0Fu), x0.y, lo);
        lo = __dp4a(static_cast<int>(qa.z & 0x0F0F0F0Fu), x0.z, lo);
        lo = __dp4a(static_cast<int>(qa.w & 0x0F0F0F0Fu), x0.w, lo);
        lo = __dp4a(static_cast<int>(qb.x & 0x0F0F0F0Fu), x1.x, lo);
        lo = __dp4a(static_cast<int>(qb.y & 0x0F0F0F0Fu), x1.y, lo);
        lo = __dp4a(static_cast<int>(qb.z & 0x0F0F0F0Fu), x1.z, lo);
        lo = __dp4a(static_cast<int>(qb.w & 0x0F0F0F0Fu), x1.w, lo);
        hi = __dp4a(static_cast<int>((qa.x >> 4) & 0x0F0F0F0Fu), x2.x, hi);
        hi = __dp4a(static_cast<int>((qa.y >> 4) & 0x0F0F0F0Fu), x2.y, hi);
        hi = __dp4a(static_cast<int>((qa.z >> 4) & 0x0F0F0F0Fu), x2.z, hi);
        hi = __dp4a(static_cast<int>((qa.w >> 4) & 0x0F0F0F0Fu), x2.w, hi);
        hi = __dp4a(static_cast<int>((qb.x >> 4) & 0x0F0F0F0Fu), x3.x, hi);
        hi = __dp4a(static_cast<int>((qb.y >> 4) & 0x0F0F0F0Fu), x3.y, hi);
        hi = __dp4a(static_cast<int>((qb.z >> 4) & 0x0F0F0F0Fu), x3.z, hi);
        hi = __dp4a(static_cast<int>((qb.w >> 4) & 0x0F0F0F0Fu), x3.w, hi);
        return (sc0 * a.x * static_cast<float>(lo) + sc1 * e.x * static_cast<float>(hi)) - (mn0 * a.y + mn1 * e.y);
    }

    __device__ __forceinline__ float dot(const int8_t* __restrict__ xq, const float2* __restrict__ xds) const {
        const int4*  x4 = reinterpret_cast<const int4*>(xq + b * QK_K + 64 * j);
        const float2 a  = xds[b * 8 + 2 * j];
        const float2 e  = xds[b * 8 + 2 * j + 1];
        return dot_preloaded(x4[0], x4[1], x4[2], x4[3], a, e);
    }

    // Fast 32-lane cooperative tail for trailing 2 superblocks (512 values = 8 chunks, e.g. K = 6656 -> chunks 96..103):
    // All 32 lanes stay 100% active, each loading 1 uint2 (8 qs bytes = 16 weights) and doing 4 dp4a instead of 24 idle lanes!
    static __device__ __forceinline__ float dot_tail512_lane(const uint8_t* __restrict__ row,
                                                             const uint16_t* __restrict__ d_row,
                                                             const int8_t* __restrict__ xq,
                                                             const float2* __restrict__ xds, int base_sb, int lane) {
        const int      sb    = base_sb + (lane >> 4); // 0 or 1 -> 2 superblocks across 32 lanes
        const int      sub16 = lane & 15;             // 0..15 within superblock
        const int      j     = sub16 >> 2;            // 0..3 (64-value sub-chunk pair)
        const int      part  = sub16 & 3;             // 0..3 (8-byte slice within 32-byte qs sub-chunk)
        const uint8_t* blk   = row + static_cast<size_t>(sb) * 128;
        const uint4    hdr   = reinterpret_cast<const uint4*>(d_row)[sb];
        const uint2    q2    = *reinterpret_cast<const uint2*>(blk + 32 * j + 8 * part);

        const uint32_t A = hdr.y, B = hdr.z, C = hdr.w;
        uint32_t       sc2, mn2;
        if (j < 2) {
            sc2 = (A >> (16 * j)) & 0x3F3Fu;
            mn2 = (B >> (16 * j)) & 0x3F3Fu;
        } else {
            const int s = 16 * (j - 2);
            sc2         = ((C >> s) & 0x0F0Fu) | (((A >> s) & 0xC0C0u) >> 2);
            mn2         = ((C >> (s + 4)) & 0x0F0Fu) | (((B >> s) & 0xC0C0u) >> 2);
        }
        const float d    = half_bits_to_f32(static_cast<uint16_t>(hdr.x));
        const float dmin = half_bits_to_f32(static_cast<uint16_t>(hdr.x >> 16));
        const float sc0  = d * static_cast<float>(sc2 & 0xFF);
        const float sc1  = d * static_cast<float>(sc2 >> 8);

        const int2   xl = *reinterpret_cast<const int2*>(xq + sb * QK_K + 64 * j + 8 * part);
        const int2   xh = *reinterpret_cast<const int2*>(xq + sb * QK_K + 64 * j + 32 + 8 * part);
        const float2 a  = xds[sb * 8 + 2 * j];
        const float2 e  = xds[sb * 8 + 2 * j + 1];

        int lo = 0, hi = 0;
        lo = __dp4a(static_cast<int>(q2.x & 0x0F0F0F0Fu), xl.x, lo);
        lo = __dp4a(static_cast<int>(q2.y & 0x0F0F0F0Fu), xl.y, lo);
        hi = __dp4a(static_cast<int>((q2.x >> 4) & 0x0F0F0F0Fu), xh.x, hi);
        hi = __dp4a(static_cast<int>((q2.y >> 4) & 0x0F0F0F0Fu), xh.y, hi);

        float res = sc0 * a.x * static_cast<float>(lo) + sc1 * e.x * static_cast<float>(hi);
        if (part == 0) {
            const float mn0 = dmin * static_cast<float>(mn2 & 0xFF);
            const float mn1 = dmin * static_cast<float>(mn2 >> 8);
            res -= (mn0 * a.y + mn1 * e.y);
        }
        return res;
    }

    // Branchless single-lane step for Tile512 (32 lanes = 2 superblocks = 512 weights, 1 contiguous 256B uint2 load/row):
    // Pre-scales dmin by -0.25f so all 4 `part` lanes (0..3) accumulate without branch divergence!
    static __device__ __forceinline__ float dot_tile512_preloaded(const uint2& q2, const uint4& hdr, int j,
                                                                  const int2& xl, const int2& xh, const float2& da,
                                                                  const float2& de, float acc) {
        uint32_t sc2, mn2;
        if (j < 2) {
            sc2 = (hdr.y >> (16 * j)) & 0x3F3Fu;
            mn2 = (hdr.z >> (16 * j)) & 0x3F3Fu;
        } else {
            const int s = 16 * (j - 2);
            sc2         = ((hdr.w >> s) & 0x0F0Fu) | (((hdr.y >> s) & 0xC0C0u) >> 2);
            mn2         = ((hdr.w >> (s + 4)) & 0x0F0Fu) | (((hdr.z >> s) & 0xC0C0u) >> 2);
        }
        int lo = 0, hi = 0;
        lo = __dp4a(static_cast<int>(q2.x & 0x0F0F0F0Fu), xl.x, lo);
        lo = __dp4a(static_cast<int>(q2.y & 0x0F0F0F0Fu), xl.y, lo);
        hi = __dp4a(static_cast<int>((q2.x >> 4) & 0x0F0F0F0Fu), xh.x, hi);
        hi = __dp4a(static_cast<int>((q2.y >> 4) & 0x0F0F0F0Fu), xh.y, hi);

        const float d      = half_bits_to_f32(static_cast<uint16_t>(hdr.x));
        const float ndmin4 = -0.25f * half_bits_to_f32(static_cast<uint16_t>(hdr.x >> 16));
        const int   sc0    = static_cast<int>(sc2 & 0xFFu);
        const int   sc1    = static_cast<int>(sc2 >> 8);
        const float dot_d  = da.x * static_cast<float>(sc0 * lo) + de.x * static_cast<float>(sc1 * hi);
        const float dot_m  = static_cast<float>(mn2 & 0xFFu) * da.y + static_cast<float>(mn2 >> 8) * de.y;
        return fmaf(d, dot_d, fmaf(ndmin4, dot_m, acc));
    }
};

template <>
struct Chunk<GGML_TYPE_Q6_K> {
    static constexpr int kValues = 64;

    // chunk c: l = 16p .. 16p + 15 of half h of block b, i.e. values 128h + 32q + l for the quarters q = 0..3
    int   b, h, p_;
    uint4 ql, ql2, qh; // low nibbles of quarters 0 | 2, of quarters 1 | 3, high bits (16-byte aligned loads)
    float s0, s1, s2, s3; // d * scale[q] for the 4 quarters

    __device__ __forceinline__ void load(const uint8_t* __restrict__ row, const uint16_t* __restrict__ d_row, int c,
                                         int /*n_sb*/ = 0) {
        b                  = c >> 2;
        h                  = (c >> 1) & 1;
        const int      p   = c & 1;
        const uint8_t* blk = row + static_cast<size_t>(b) * 208;
        ql                 = *reinterpret_cast<const uint4*>(blk + 64 * h + 16 * p);
        ql2                = *reinterpret_cast<const uint4*>(blk + 64 * h + 32 + 16 * p);
        qh                 = *reinterpret_cast<const uint4*>(blk + 128 + 32 * h + 16 * p);
        const uint2 s8     = *reinterpret_cast<const uint2*>(blk + 192 + 8 * h);
        const int   sc     = static_cast<int>(__byte_perm(s8.x, s8.y, p ? 0x7531u : 0x6420u));
        const float d      = half_bits_to_f32(d_row[b]);
        s0                 = d * static_cast<float>(static_cast<int8_t>(sc));
        s1                 = d * static_cast<float>(static_cast<int8_t>(sc >> 8));
        s2                 = d * static_cast<float>(static_cast<int8_t>(sc >> 16));
        s3                 = d * static_cast<float>(static_cast<int8_t>(sc >> 24));
        p_                 = p;
    }

    __device__ __forceinline__ float dot(const int8_t* __restrict__ xq, const float2* __restrict__ xds) const {
        const int8_t*  xb       = xq + b * QK_K + 128 * h + 16 * p_;
        const int4     x0       = *reinterpret_cast<const int4*>(xb);
        const int4     x1       = *reinterpret_cast<const int4*>(xb + 32);
        const int4     x2       = *reinterpret_cast<const int4*>(xb + 64);
        const int4     x3       = *reinterpret_cast<const int4*>(xb + 96);
        const int      xa[4][4] = {{x0.x, x0.y, x0.z, x0.w},
                                   {x1.x, x1.y, x1.z, x1.w},
                                   {x2.x, x2.y, x2.z, x2.w},
                                   {x3.x, x3.y, x3.z, x3.w}};
        const uint32_t loa[4]   = {ql.x, ql.y, ql.z, ql.w};
        const uint32_t lo2a[4]  = {ql2.x, ql2.y, ql2.z, ql2.w};
        const uint32_t hia[4]   = {qh.x, qh.y, qh.z, qh.w};

        int dot[4] = {0, 0, 0, 0}; // (q - 32) . x per quarter
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t lo  = loa[i];
            const uint32_t lo2 = lo2a[i];
            const uint32_t hi  = hia[i];
            const int      q0  = static_cast<int>(__vsub4((lo & 0x0F0F0F0Fu) | ((hi << 4) & 0x30303030u), 0x20202020u));
            const int      q1  = static_cast<int>(__vsub4((lo2 & 0x0F0F0F0Fu) | ((hi << 2) & 0x30303030u), 0x20202020u));
            const int      q2  = static_cast<int>(__vsub4(((lo >> 4) & 0x0F0F0F0Fu) | (hi & 0x30303030u), 0x20202020u));
            const int      q3 =
                static_cast<int>(__vsub4(((lo2 >> 4) & 0x0F0F0F0Fu) | ((hi >> 2) & 0x30303030u), 0x20202020u));
            dot[0] = __dp4a(q0, xa[0][i], dot[0]);
            dot[1] = __dp4a(q1, xa[1][i], dot[1]);
            dot[2] = __dp4a(q2, xa[2][i], dot[2]);
            dot[3] = __dp4a(q3, xa[3][i], dot[3]);
        }
        const float2* ds = xds + b * 8 + 4 * h; // the x block of quarter q is ds[q]
        return s0 * ds[0].x * static_cast<float>(dot[0]) + s1 * ds[1].x * static_cast<float>(dot[1]) +
               s2 * ds[2].x * static_cast<float>(dot[2]) + s3 * ds[3].x * static_cast<float>(dot[3]);
    }
};

template <>
struct Chunk<GGML_TYPE_Q8_0> {
    static constexpr int kValues = 32;

    int   c_;
    int4  q0, q1; // 32-byte aligned block payload
    float d;

    __device__ __forceinline__ void load(const uint8_t* __restrict__ row, const uint16_t* __restrict__ d_row, int c,
                                         int /*n_sb*/ = 0) {
        c_                = c;
        const int4* blk   = reinterpret_cast<const int4*>(row + static_cast<size_t>(c) * 32);
        q0                = blk[0];
        q1                = blk[1];
        d                 = half_bits_to_f32(d_row[c]);
    }

    __device__ __forceinline__ float dot(const int8_t* __restrict__ xq, const float2* __restrict__ xds) const {
        const int4* x4 = reinterpret_cast<const int4*>(xq + 32 * c_);
        const int4  x0 = x4[0], x1 = x4[1];
        int         s  = 0;
        s = __dp4a(q0.x, x0.x, s);
        s = __dp4a(q0.y, x0.y, s);
        s = __dp4a(q0.z, x0.z, s);
        s = __dp4a(q0.w, x0.w, s);
        s = __dp4a(q1.x, x1.x, s);
        s = __dp4a(q1.y, x1.y, s);
        s = __dp4a(q1.z, x1.z, s);
        s = __dp4a(q1.w, x1.w, s);
        return d * xds[c_].x * static_cast<float>(s);
    }
};

// sum of the chunks c = first, first + step, ... of a row of n_values (type known at run time; warp-uniform)
__device__ __forceinline__ float row_dot_q8(uint32_t type, const uint8_t* __restrict__ row,
                                            const uint16_t* __restrict__ d_row, int n_values, int first, int step,
                                            const int8_t* __restrict__ xq, const float2* __restrict__ xds) {
    float acc = 0.0f;
    switch (type) {
        case GGML_TYPE_Q4_K:
            for (int c = first; c < n_values / 64; c += step) {
                Chunk<GGML_TYPE_Q4_K> w;
                w.load(row, d_row, c, n_values / QK_K);
                acc += w.dot(xq, xds);
            }
            break;
        case GGML_TYPE_Q6_K:
            for (int c = first; c < n_values / 64; c += step) {
                Chunk<GGML_TYPE_Q6_K> w;
                w.load(row, d_row, c);
                acc += w.dot(xq, xds);
            }
            break;
        case GGML_TYPE_Q8_0:
            for (int c = first; c < n_values / 32; c += step) {
                Chunk<GGML_TYPE_Q8_0> w;
                w.load(row, d_row, c);
                acc += w.dot(xq, xds);
            }
            break;
        default: break; // rejected on the host
    }
    return acc;
}

// the q8 dot types
inline bool q8_dot_type(uint32_t type) {
    return type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q8_0;
}

} // namespace glimmer
