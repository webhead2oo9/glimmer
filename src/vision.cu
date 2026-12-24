#include "vision.h"

#include "common.h"
#include "cuda_util.h"
#include "ggml_types.h"
#include "gguf.h"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <vector>

namespace glimmer {
namespace {

#define CUBLAS_CHECK(call)                                                                                     \
    do {                                                                                                       \
        const cublasStatus_t st_ = (call);                                                                     \
        if (st_ != CUBLAS_STATUS_SUCCESS) {                                                                    \
            throw std::runtime_error(glimmer::strfmt("%s:%d: %s failed (cublas status %d)", __FILE__, __LINE__, \
                                                     #call, static_cast<int>(st_)));                           \
        }                                                                                                      \
    } while (0)

struct DeviceGuard {
    int prev = 0;
    explicit DeviceGuard(int target) {
        CUDA_CHECK(cudaGetDevice(&prev));
        if (prev != target) CUDA_CHECK(cudaSetDevice(target));
    }
    ~DeviceGuard() {
        int cur = 0;
        if (cudaGetDevice(&cur) == cudaSuccess && cur != prev) {
            cudaSetDevice(prev);
        }
    }
};

struct DevAlloc {
    void* ptr = nullptr;
    DevAlloc() = default;
    explicit DevAlloc(size_t bytes) {
        if (bytes > 0) CUDA_CHECK(cudaMalloc(&ptr, bytes));
    }
    ~DevAlloc() {
        if (ptr) cudaFree(ptr);
    }
    DevAlloc(const DevAlloc&)            = delete;
    DevAlloc& operator=(const DevAlloc&) = delete;
    template <typename T>
    T* as() const {
        return static_cast<T*>(ptr);
    }
};

inline uint16_t fp32_to_bf16_host(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    const uint32_t bias = 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + bias) >> 16);
}

void unpack_tensor_f32(const GgufTensor& t, float* dst) {
    const int64_t cols = t.ne[0];
    const int64_t rows = t.ne[1] * t.ne[2] * t.ne[3];
    if (t.type == GGML_TYPE_F32) {
        std::memcpy(dst, t.data, static_cast<size_t>(rows) * cols * sizeof(float));
        return;
    }
    const size_t rb = static_cast<size_t>(t.row_bytes());
    for (int64_t r = 0; r < rows; ++r) {
        dequantize_row(t.type, t.data + static_cast<size_t>(r) * rb, dst + r * cols, cols);
    }
}

void unpack_tensor_bf16(const GgufTensor& t, uint16_t* dst, std::vector<float>& scratch) {
    const int64_t cols = t.ne[0];
    const int64_t rows = t.ne[1] * t.ne[2] * t.ne[3];
    if (t.type == GGML_TYPE_BF16) {
        std::memcpy(dst, t.data, static_cast<size_t>(rows) * cols * sizeof(uint16_t));
        return;
    }
    scratch.resize(static_cast<size_t>(cols));
    const size_t rb = static_cast<size_t>(t.row_bytes());
    for (int64_t r = 0; r < rows; ++r) {
        dequantize_row(t.type, t.data + static_cast<size_t>(r) * rb, scratch.data(), cols);
        uint16_t* out = dst + r * cols;
        for (int64_t c = 0; c < cols; ++c) out[c] = fp32_to_bf16_host(scratch[static_cast<size_t>(c)]);
    }
}

size_t align256(size_t n) { return (n + 255u) & ~size_t(255u); }

// --- CUDA kernels for Muse-Glimmer-1.5 ViT ---

__device__ __forceinline__ float vit_warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ float vit_block_sum_256(float v, float* smem) {
    v = vit_warp_sum(v);
    if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = v;
    __syncthreads();
    v = threadIdx.x < 8 ? smem[threadIdx.x] : 0.0f;
    if (threadIdx.x < 32) v = vit_warp_sum(v);
    if (threadIdx.x == 0) smem[0] = v;
    __syncthreads();
    return smem[0];
}

// Extract normalized patches in CHW order matching ggml [kx, ky, c, out_ch]:
// patches[t, (c * P + ky) * P + kx] = (rgb[((py*P+ky)*W + (px*P+kx))*3 + c] / 255.0f - mean[c]) * inv_std[c]
// grid: n_tok, block: 256
__global__ void vit_extract_patches_kernel(const uint8_t* __restrict__ rgb, float* __restrict__ patches, int grid_w,
                                           int W, int P, float m0, float m1, float m2, float is0, float is1,
                                           float is2) {
    const int   t      = blockIdx.x;
    const int   py     = t / grid_w;
    const int   px     = t - py * grid_w;
    const int   P2     = P * P;
    const int   dim    = 3 * P2;
    const float mean[] = {m0, m1, m2};
    const float istd[] = {is0, is1, is2};
    float*      dst    = patches + static_cast<size_t>(t) * dim;

    for (int idx = threadIdx.x; idx < dim; idx += blockDim.x) {
        const int c   = idx / P2;
        const int rem = idx - c * P2;
        const int ky  = rem / P;
        const int kx  = rem - ky * P;
        const int y   = py * P + ky;
        const int x   = px * P + kx;
        const float v = static_cast<float>(rgb[(static_cast<size_t>(y) * W + x) * 3 + c]) * (1.0f / 255.0f);
        dst[idx]      = (v - mean[c]) * istd[c];
    }
}

// Bilinear-interpolate learned pos_embd [pos_grid, pos_grid, E] -> [pos_w_out, pos_h_out, E],
// add to x_raw[orig], and gather in sparse window order sp_perm[i] -> x[i].
// Matches ggml_interpolate(..., GGML_SCALE_MODE_BILINEAR) (pixel_offset = 0.5, non-antialias) bit-for-bit.
// grid: n_tok, block: 256
__global__ void vit_pos_add_sp_perm_kernel(const float* __restrict__ x_raw, const float* __restrict__ pos_embd,
                                           const int32_t* __restrict__ sp_perm, float* __restrict__ x_out,
                                           int pos_grid, int pos_w_out, int pos_h_out, int E) {
    const int i    = blockIdx.x;
    const int orig = sp_perm[i];
    const int i0   = orig % pos_w_out;
    const int i1   = orig / pos_w_out;

    const float sf0 = static_cast<float>(pos_w_out) / static_cast<float>(pos_grid);
    const float sf1 = static_cast<float>(pos_h_out) / static_cast<float>(pos_grid);
    const float fx  = (static_cast<float>(i0) + 0.5f) / sf0 - 0.5f;
    const float fy  = (static_cast<float>(i1) + 0.5f) / sf1 - 0.5f;

    int x0 = static_cast<int>(floorf(fx));
    int x1 = x0 + 1;
    x0     = max(0, min(x0, pos_grid - 1));
    x1     = max(0, min(x1, pos_grid - 1));
    const float dx = fmaxf(0.0f, fminf(fx - static_cast<float>(x0), 1.0f));

    int y0 = static_cast<int>(floorf(fy));
    int y1 = y0 + 1;
    y0     = max(0, min(y0, pos_grid - 1));
    y1     = max(0, min(y1, pos_grid - 1));
    const float dy = fmaxf(0.0f, fminf(fy - static_cast<float>(y0), 1.0f));

    const float w00 = (1.0f - dx) * (1.0f - dy);
    const float w10 = dx * (1.0f - dy);
    const float w01 = (1.0f - dx) * dy;
    const float w11 = dx * dy;

    const float* p00 = pos_embd + static_cast<size_t>(y0 * pos_grid + x0) * E;
    const float* p10 = pos_embd + static_cast<size_t>(y0 * pos_grid + x1) * E;
    const float* p01 = pos_embd + static_cast<size_t>(y1 * pos_grid + x0) * E;
    const float* p11 = pos_embd + static_cast<size_t>(y1 * pos_grid + x1) * E;
    const float* src = x_raw + static_cast<size_t>(orig) * E;
    float*       dst = x_out + static_cast<size_t>(i) * E;

    for (int d = threadIdx.x; d < E; d += blockDim.x) {
        const float pe = w00 * p00[d] + w10 * p10[d] + w01 * p01[d] + w11 * p11[d];
        dst[d]         = src[d] + pe;
    }
}

// In-place FP32 LayerNorm (pre_ln / post_ln): x[row] = (x - mean) * rsqrt(var + eps) * w + b
// grid: N, block: 256
__global__ void vit_layernorm_inplace_f32_kernel(float* __restrict__ x, const float* __restrict__ w,
                                                 const float* __restrict__ b, int dim, float eps) {
    __shared__ float smem[8];
    const int        row = blockIdx.x;
    float*           xr  = x + static_cast<size_t>(row) * dim;

    float sum = 0.0f;
    for (int d = threadIdx.x; d < dim; d += 256) sum += xr[d];
    const float mean = vit_block_sum_256(sum, smem) / static_cast<float>(dim);

    float var = 0.0f;
    for (int d = threadIdx.x; d < dim; d += 256) {
        const float diff = xr[d] - mean;
        var += diff * diff;
    }
    const float inv = rsqrtf(vit_block_sum_256(var, smem) / static_cast<float>(dim) + eps);
    for (int d = threadIdx.x; d < dim; d += 256) {
        xr[d] = (xr[d] - mean) * inv * w[d] + b[d];
    }
}

// LayerNorm FP32 -> BF16 (ln1 / ln2)
// grid: N, block: 256
__global__ void vit_layernorm_f32_to_bf16_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                                 const float* __restrict__ b, __nv_bfloat16* __restrict__ y, int dim,
                                                 float eps) {
    __shared__ float smem[8];
    const int        row = blockIdx.x;
    const float*     xr  = x + static_cast<size_t>(row) * dim;
    __nv_bfloat16*   yr  = y + static_cast<size_t>(row) * dim;

    float sum = 0.0f;
    for (int d = threadIdx.x; d < dim; d += 256) sum += xr[d];
    const float mean = vit_block_sum_256(sum, smem) / static_cast<float>(dim);

    float var = 0.0f;
    for (int d = threadIdx.x; d < dim; d += 256) {
        const float diff = xr[d] - mean;
        var += diff * diff;
    }
    const float inv = rsqrtf(vit_block_sum_256(var, smem) / static_cast<float>(dim) + eps);
    for (int d = threadIdx.x; d < dim; d += 256) {
        yr[d] = __float2bfloat16((xr[d] - mean) * inv * w[d] + b[d]);
    }
}

// Add QKV bias and apply Muse-Glimmer 2D RoPE (NORM adjacent pairs (2k, 2k+1), dims [0..47]=pos_w, [48..95]=pos_h),
// storing BF16 into qkv_bf16 [N, 3*E].
// grid: (n_heads, N), block: 64 (covers d_head/2 = 48 pairs + all 96 V dims)
__global__ void vit_qkv_bias_rope2d_kernel(const float* __restrict__ qkv_f32, const float* __restrict__ bias,
                                           const int32_t* __restrict__ pos_w, const int32_t* __restrict__ pos_h,
                                           __nv_bfloat16* __restrict__ qkv_bf16, int E, int d_head, float rope_theta) {
    const int h    = blockIdx.x;
    const int t    = blockIdx.y;
    const int half = d_head >> 1; // 48
    const int qtr  = half >> 1;   // 24 pairs per spatial axis

    const size_t   row_off = static_cast<size_t>(t) * (3 * E);
    const float*   src     = qkv_f32 + row_off;
    __nv_bfloat16* dst     = qkv_bf16 + row_off;

    const int q_off = 0 * E + h * d_head;
    const int k_off = 1 * E + h * d_head;
    const int v_off = 2 * E + h * d_head;

    // V bias -> BF16
    for (int d = threadIdx.x; d < d_head; d += blockDim.x) {
        dst[v_off + d] = __float2bfloat16(src[v_off + d] + bias[v_off + d]);
    }

    // Q and K bias + 2D NORM RoPE: pair index p in [0..half-1] rotates dims (2*p, 2*p+1)
    if (threadIdx.x < half) {
        const int   p     = threadIdx.x;
        const bool  is_h  = (p >= qtr);
        const int   k_idx = is_h ? (p - qtr) : p; // 0..23
        const float pos   = static_cast<float>(is_h ? pos_h[t] : pos_w[t]);
        const float freq  = powf(rope_theta, -2.0f * static_cast<float>(k_idx) / static_cast<float>(half));
        const float theta = pos * freq;
        const float c     = cosf(theta);
        const float s     = sinf(theta);

        const int d0 = 2 * p;
        const int d1 = d0 + 1;

        const float q0    = src[q_off + d0] + bias[q_off + d0];
        const float q1    = src[q_off + d1] + bias[q_off + d1];
        dst[q_off + d0]   = __float2bfloat16(q0 * c - q1 * s);
        dst[q_off + d1]   = __float2bfloat16(q0 * s + q1 * c);

        const float k0    = src[k_off + d0] + bias[k_off + d0];
        const float k1    = src[k_off + d1] + bias[k_off + d1];
        dst[k_off + d0]   = __float2bfloat16(k0 * c - k1 * s);
        dst[k_off + d1]   = __float2bfloat16(k0 * s + k1 * c);
    }
}

struct AttnTask {
    int q_base;
    int q_end;
    int k_start;
    int k_end;
};

__device__ __forceinline__ void mma_bf16_m16n8k16(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                  uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t pack_f2_bf2(float a, float b) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ uint32_t pack_bf_pair(__nv_bfloat16 a, __nv_bfloat16 b) {
    const __nv_bfloat162 v = __halves2bfloat162(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}

// Ampere/Ada BF16 Tensor-Core FlashAttention-2 for ViT (d_head == 96, Br = 64, Bc = 32, FP32 softmax & acc).
// Handles BOTH sparse window layers (each task covers <= 64 queries in one window [k_start, k_end))
// AND global layers (k_start = 0, k_end = N) with ZERO attention mask memory!
// Grid: (n_tasks, n_heads), Block: 128 (4 warps x 16 query rows = 64 query rows/block).
__global__ void __launch_bounds__(128)
    vit_flash_attn_tc96_kernel(const __nv_bfloat16* __restrict__ qkv, __nv_bfloat16* __restrict__ out,
                               const AttnTask* __restrict__ tasks, int E, float scale) {
    constexpr int kD     = 96;
    constexpr int kDPad  = 104; // +8 BF16 padding avoids smem bank conflicts
    constexpr int kBr    = 64;
    constexpr int kBc    = 32;
    constexpr int kVecs  = kD / 8; // 12 uint4 (8 BF16 each) per row

    __shared__ __align__(16) __nv_bfloat16 qs[kBr][kDPad];
    __shared__ __align__(16) __nv_bfloat16 kvs[kBc][kDPad];

    const AttnTask task     = tasks[blockIdx.x];
    const int      h        = blockIdx.y;
    const int      wid      = threadIdx.x >> 5;
    const int      lane     = threadIdx.x & 31;
    const int      g        = lane >> 2; // 0..7
    const int      lt       = lane & 3;  // 0..3
    const int      n_q      = task.q_end - task.q_base;
    const size_t   stride3E = static_cast<size_t>(3 * E);
    const int      q_head   = h * kD;
    const int      k_head   = E + h * kD;
    const int      v_head   = 2 * E + h * kD;

    // Stage Q [n_q, 96] once into qs[64][104] using 128-bit coalesced loads
    for (int i = threadIdx.x; i < kBr * kVecs; i += 128) {
        const int r = i / kVecs;
        const int p = i - r * kVecs;
        uint4     v = make_uint4(0, 0, 0, 0);
        if (r < n_q) {
            const __nv_bfloat16* qp = qkv + static_cast<size_t>(task.q_base + r) * stride3E + q_head + p * 8;
            v                       = *reinterpret_cast<const uint4*>(qp);
        }
        *reinterpret_cast<uint4*>(&qs[r][p * 8]) = v;
    }
    __syncthreads();

    const int  r0       = wid * 16 + g;
    const int  r1       = wid * 16 + g + 8;
    const bool q0_valid = (r0 < n_q);
    const bool q1_valid = (r1 < n_q);

    float o_acc[kD / 8][4] = {};
    float m0_run           = -1e30f;
    float m1_run           = -1e30f;
    float l0_run           = 0.0f;
    float l1_run           = 0.0f;

    for (int j0 = task.k_start; j0 < task.k_end; j0 += kBc) {
        const int nj = min(kBc, task.k_end - j0);

        // Stage K [nj, 96] into kvs
        for (int i = threadIdx.x; i < kBc * kVecs; i += 128) {
            const int j = i / kVecs;
            const int p = i - j * kVecs;
            uint4     v = make_uint4(0, 0, 0, 0);
            if (j < nj) {
                const __nv_bfloat16* kp = qkv + static_cast<size_t>(j0 + j) * stride3E + k_head + p * 8;
                v                       = *reinterpret_cast<const uint4*>(kp);
            }
            *reinterpret_cast<uint4*>(&kvs[j][p * 8]) = v;
        }
        __syncthreads();

        // QK: Q [16, 96] * K [32, 96]^T -> s[4][4]
        float s[4][4] = {};
#pragma unroll
        for (int kk = 0; kk < kD / 16; ++kk) {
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
                mma_bf16_m16n8k16(s[nt_k], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();

        // Stage V [nj, 96] into kvs overlapped with in-register online softmax
        for (int i = threadIdx.x; i < kBc * kVecs; i += 128) {
            const int j = i / kVecs;
            const int p = i - j * kVecs;
            uint4     v = make_uint4(0, 0, 0, 0);
            if (j < nj) {
                const __nv_bfloat16* vp = qkv + static_cast<size_t>(j0 + j) * stride3E + v_head + p * 8;
                v                       = *reinterpret_cast<const uint4*>(vp);
            }
            *reinterpret_cast<uint4*>(&kvs[j][p * 8]) = v;
        }

        float mx0 = -1e30f;
        float mx1 = -1e30f;
#pragma unroll
        for (int nt_k = 0; nt_k < 4; ++nt_k) {
            const int  k_a = nt_k * 8 + 2 * lt;
            const int  k_b = k_a + 1;
            const bool va  = (k_a < nj);
            const bool vb  = (k_b < nj);
            s[nt_k][0]     = (q0_valid && va) ? (s[nt_k][0] * scale) : -1e30f;
            s[nt_k][1]     = (q0_valid && vb) ? (s[nt_k][1] * scale) : -1e30f;
            s[nt_k][2]     = (q1_valid && va) ? (s[nt_k][2] * scale) : -1e30f;
            s[nt_k][3]     = (q1_valid && vb) ? (s[nt_k][3] * scale) : -1e30f;
            mx0            = fmaxf(mx0, fmaxf(s[nt_k][0], s[nt_k][1]));
            mx1            = fmaxf(mx1, fmaxf(s[nt_k][2], s[nt_k][3]));
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, 2));

        const float m0_new = fmaxf(m0_run, mx0);
        const float m1_new = fmaxf(m1_run, mx1);
        const float a0_sc  = (m0_run > -1e29f) ? expf(m0_run - m0_new) : 0.0f;
        const float a1_sc  = (m1_run > -1e29f) ? expf(m1_run - m1_new) : 0.0f;

        float l0_blk = 0.0f, l1_blk = 0.0f;
        float pf[4][4];
#pragma unroll
        for (int nt_k = 0; nt_k < 4; ++nt_k) {
            pf[nt_k][0] = (s[nt_k][0] > -1e29f) ? expf(s[nt_k][0] - m0_new) : 0.0f;
            pf[nt_k][1] = (s[nt_k][1] > -1e29f) ? expf(s[nt_k][1] - m0_new) : 0.0f;
            pf[nt_k][2] = (s[nt_k][2] > -1e29f) ? expf(s[nt_k][2] - m1_new) : 0.0f;
            pf[nt_k][3] = (s[nt_k][3] > -1e29f) ? expf(s[nt_k][3] - m1_new) : 0.0f;
            l0_blk += pf[nt_k][0] + pf[nt_k][1];
            l1_blk += pf[nt_k][2] + pf[nt_k][3];
        }
        l0_blk += __shfl_xor_sync(0xFFFFFFFFu, l0_blk, 1);
        l0_blk += __shfl_xor_sync(0xFFFFFFFFu, l0_blk, 2);
        l1_blk += __shfl_xor_sync(0xFFFFFFFFu, l1_blk, 1);
        l1_blk += __shfl_xor_sync(0xFFFFFFFFu, l1_blk, 2);
        l0_run = l0_run * a0_sc + l0_blk;
        l1_run = l1_run * a1_sc + l1_blk;
        m0_run = m0_new;
        m1_run = m1_new;

#pragma unroll
        for (int dt = 0; dt < kD / 8; ++dt) {
            o_acc[dt][0] *= a0_sc;
            o_acc[dt][1] *= a0_sc;
            o_acc[dt][2] *= a1_sc;
            o_acc[dt][3] *= a1_sc;
        }

        const uint32_t pa0[2] = {pack_f2_bf2(pf[0][0], pf[0][1]), pack_f2_bf2(pf[2][0], pf[2][1])};
        const uint32_t pa1[2] = {pack_f2_bf2(pf[0][2], pf[0][3]), pack_f2_bf2(pf[2][2], pf[2][3])};
        const uint32_t pa2[2] = {pack_f2_bf2(pf[1][0], pf[1][1]), pack_f2_bf2(pf[3][0], pf[3][1])};
        const uint32_t pa3[2] = {pack_f2_bf2(pf[1][2], pf[1][3]), pack_f2_bf2(pf[3][2], pf[3][3])};

        __syncthreads();

        // PV: P [16, 32] * V [32, 96] -> o_acc[12][4]
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const int k0 = kk * 16;
#pragma unroll
            for (int dt = 0; dt < kD / 8; ++dt) {
                const int      dc = dt * 8 + g;
                const uint32_t b0 = pack_bf_pair(kvs[k0 + 2 * lt][dc], kvs[k0 + 2 * lt + 1][dc]);
                const uint32_t b1 = pack_bf_pair(kvs[k0 + 2 * lt + 8][dc], kvs[k0 + 2 * lt + 9][dc]);
                mma_bf16_m16n8k16(o_acc[dt], pa0[kk], pa1[kk], pa2[kk], pa3[kk], b0, b1);
            }
        }
        __syncthreads();
    }

    if (q0_valid) {
        const float    inv0 = l0_run > 0.0f ? (1.0f / l0_run) : 0.0f;
        __nv_bfloat16* dst0 = out + static_cast<size_t>(task.q_base + r0) * E + q_head;
#pragma unroll
        for (int dt = 0; dt < kD / 8; ++dt) {
            dst0[dt * 8 + 2 * lt]     = __float2bfloat16(o_acc[dt][0] * inv0);
            dst0[dt * 8 + 2 * lt + 1] = __float2bfloat16(o_acc[dt][1] * inv0);
        }
    }
    if (q1_valid) {
        const float    inv1 = l1_run > 0.0f ? (1.0f / l1_run) : 0.0f;
        __nv_bfloat16* dst1 = out + static_cast<size_t>(task.q_base + r1) * E + q_head;
#pragma unroll
        for (int dt = 0; dt < kD / 8; ++dt) {
            dst1[dt * 8 + 2 * lt]     = __float2bfloat16(o_acc[dt][2] * inv1);
            dst1[dt * 8 + 2 * lt + 1] = __float2bfloat16(o_acc[dt][3] * inv1);
        }
    }
}

// Residual add + bias: x[r, d] += y_f32[r, d] + bias[d]
__global__ void vit_add_bias_res_f32_kernel(float* __restrict__ x, const float* __restrict__ y,
                                            const float* __restrict__ bias, int N, int dim) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t n = static_cast<size_t>(N) * dim;
    if (i >= n) return;
    x[i] += y[i] + bias[i % dim];
}

// Exact erf GELU + optional bias: y_bf16[i] = gelu_erf(x_f32[i] + bias[i % dim])
__global__ void vit_bias_gelu_erf_f32_to_bf16_kernel(const float* __restrict__ x, const float* __restrict__ bias,
                                                     __nv_bfloat16* __restrict__ y, int N, int dim) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t n = static_cast<size_t>(N) * dim;
    if (i >= n) return;
    const float v = x[i] + (bias ? bias[i % dim] : 0.0f);
    y[i]          = __float2bfloat16(0.5f * v * (1.0f + erff(v * 0.7071067811865475244f)));
}

// Fused inv_perm + 2x2 pixel-shuffle downsample (channel-outer: out[o, c*4 + s] = x[inv_perm[ds_perm[o*4+s]], c])
// Matches llama.cpp muse-glimmer.cpp lines 117-123 bit-for-bit!
// grid: n_out, block: 256
__global__ void vit_unperm_pixelshuffle_bf16_kernel(const float* __restrict__ x_sp,
                                                    const int32_t* __restrict__ inv_perm,
                                                    __nv_bfloat16* __restrict__ out_bf16, int grid_w, int out_w, int ds,
                                                    int E) {
    const int o   = blockIdx.x;
    const int oy  = o / out_w;
    const int ox  = o - oy * out_w;
    const int ds2 = ds * ds;

    int sp_idx[4];
    for (int ry = 0; ry < ds; ++ry) {
        for (int rx = 0; rx < ds; ++rx) {
            const int raster = (oy * ds + ry) * grid_w + (ox * ds + rx);
            sp_idx[ry * ds + rx] = inv_perm[raster];
        }
    }

    __nv_bfloat16* dst = out_bf16 + static_cast<size_t>(o) * (ds2 * E);
    for (int c = threadIdx.x; c < E; c += blockDim.x) {
        for (int s = 0; s < ds2; ++s) {
            dst[c * ds2 + s] = __float2bfloat16(x_sp[static_cast<size_t>(sp_idx[s]) * E + c]);
        }
    }
}

void gemm_bf16_to_f32(cublasHandle_t handle, const __nv_bfloat16* X, const __nv_bfloat16* W, float* Y, int N, int M,
                      int K) {
    const float alpha = 1.0f;
    const float beta  = 0.0f;
    CUBLAS_CHECK(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, M, N, K, &alpha, W, CUDA_R_16BF, K, X, CUDA_R_16BF, K,
                              &beta, Y, CUDA_R_32F, M, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

void gemm_f32(cublasHandle_t handle, const float* X, const float* W, float* Y, int N, int M, int K) {
    const float alpha = 1.0f;
    const float beta  = 0.0f;
    CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, M, N, K, &alpha, W, K, X, K, &beta, Y, M));
}

int choose_vision_device(int requested) {
    int n_dev = 0;
    CUDA_CHECK(cudaGetDeviceCount(&n_dev));
    if (n_dev <= 0) throw std::runtime_error("no CUDA devices available for vision encoder");
    if (requested >= 0) {
        if (requested >= n_dev) {
            throw std::runtime_error(strfmt("vision device %d out of range (found %d GPUs)", requested, n_dev));
        }
        return requested;
    }
    // Auto: prefer GPU 1 (idle RTX 3060) if it has >= 4.5 GiB free so GPU 0 (RTX 4090) keeps 100% of its VRAM!
    int prev = 0;
    CUDA_CHECK(cudaGetDevice(&prev));
    size_t best_free = 0;
    int    best_dev  = 0;
    for (int d = n_dev - 1; d >= 0; --d) {
        CUDA_CHECK(cudaSetDevice(d));
        size_t fr = 0, tot = 0;
        CUDA_CHECK(cudaMemGetInfo(&fr, &tot));
        if (d > 0 && fr >= (4500ull << 20)) {
            CUDA_CHECK(cudaSetDevice(prev));
            return d;
        }
        if (fr > best_free) {
            best_free = fr;
            best_dev  = d;
        }
    }
    CUDA_CHECK(cudaSetDevice(prev));
    return best_dev;
}

} // namespace

VisionEncoder::VisionEncoder(const std::filesystem::path& mmproj_path, const Options& opts)
    : max_tokens_(std::clamp(opts.max_tokens, 1, 4096)) {
    const auto t0 = std::chrono::steady_clock::now();
    GgufFile   f(mmproj_path);

    if (f.has("clip.vision.projector_type")) {
        const std::string ptype = f.get_str("clip.vision.projector_type");
        if (ptype == "muse-glimmer-1.5") {
            swap_pos_wh_ = false;
        } else if (ptype == "muse-glimmer") {
            swap_pos_wh_ = true;
        } else {
            throw std::runtime_error(
                strfmt("unsupported mmproj projector_type '%s' (expected muse-glimmer-1.5)", ptype.c_str()));
        }
    }

    uint32_t u = 0;
    if (f.find_u32("clip.vision.patch_size", u)) patch_size_ = static_cast<int>(u);
    if (f.find_u32("clip.vision.spatial_merge_size", u)) merge_size_ = static_cast<int>(u);
    if (f.find_u32("clip.vision.embedding_length", u)) n_embd_ = static_cast<int>(u);
    if (f.find_u32("clip.vision.feed_forward_length", u)) n_ff_ = static_cast<int>(u);
    if (f.find_u32("clip.vision.block_count", u)) n_layers_ = static_cast<int>(u);
    if (f.find_u32("clip.vision.attention.head_count", u)) n_heads_ = static_cast<int>(u);
    if (f.find_u32("clip.vision.projection_dim", u)) proj_dim_ = static_cast<int>(u);
    if (f.has("clip.vision.attention.layer_norm_epsilon")) {
        eps_ = f.get_f32("clip.vision.attention.layer_norm_epsilon");
    }
    if (f.has("clip.vision.image_mean")) {
        const auto m = f.get_float_arr("clip.vision.image_mean");
        for (int i = 0; i < 3 && i < static_cast<int>(m.size()); ++i) mean_[i] = m[i];
    }
    if (f.has("clip.vision.image_std")) {
        const auto s = f.get_float_arr("clip.vision.image_std");
        for (int i = 0; i < 3 && i < static_cast<int>(s.size()); ++i) std_[i] = s[i];
    }

    d_head_ = n_embd_ / n_heads_;
    if (d_head_ != 96) {
        throw std::runtime_error(strfmt("Muse-Glimmer vision requires d_head=96, got %d", d_head_));
    }

    const GgufTensor& t_patch0 = f.tensor("v.patch_embd.weight");
    const GgufTensor* t_patch1 = f.find_tensor("v.patch_embd.weight.1");
    const GgufTensor& t_pos    = f.tensor("v.position_embd.weight");
    const GgufTensor& t_pre_w  = f.tensor("v.pre_ln.weight");
    const GgufTensor& t_pre_b  = f.tensor("v.pre_ln.bias");
    const GgufTensor& t_post_w = f.tensor("v.post_ln.weight");
    const GgufTensor& t_post_b = f.tensor("v.post_ln.bias");
    const GgufTensor& t_mm0    = f.tensor("mm.0.weight");
    const GgufTensor& t_mm1    = f.tensor("mm.1.weight");
    const GgufTensor& t_mm2    = f.tensor("mm.2.weight");

    pos_grid_  = static_cast<int>(std::lround(std::sqrt(static_cast<double>(t_pos.ne[1]))));
    mm_hidden_ = static_cast<int>(t_mm0.ne[1]);
    proj_dim_  = static_cast<int>(t_mm2.ne[1]);

    device_ = choose_vision_device(opts.device);
    DeviceGuard dg(device_);

    // Plan single contiguous VRAM weight arena on device_
    const size_t E        = static_cast<size_t>(n_embd_);
    const size_t FF       = static_cast<size_t>(n_ff_);
    const size_t P_elems  = static_cast<size_t>(3 * patch_size_ * patch_size_);
    const size_t ds2      = static_cast<size_t>(merge_size_ * merge_size_);
    const size_t MM       = static_cast<size_t>(mm_hidden_);
    const size_t PD       = static_cast<size_t>(proj_dim_);

    size_t total_bytes = 0;
    auto   reserve     = [&](size_t bytes) -> size_t {
        const size_t off = total_bytes;
        total_bytes += align256(bytes);
        return off;
    };

    const size_t off_patch_w  = reserve(E * P_elems * sizeof(float));
    const size_t off_pos      = reserve(static_cast<size_t>(pos_grid_ * pos_grid_) * E * sizeof(float));
    const size_t off_pre_w    = reserve(E * sizeof(float));
    const size_t off_pre_b    = reserve(E * sizeof(float));
    const size_t off_post_w   = reserve(E * sizeof(float));
    const size_t off_post_b   = reserve(E * sizeof(float));
    const size_t off_mm0      = reserve(MM * (ds2 * E) * sizeof(uint16_t));
    const size_t off_mm1      = reserve(MM * MM * sizeof(uint16_t));
    const size_t off_mm2      = reserve(PD * MM * sizeof(uint16_t));

    struct LayerOffs {
        size_t qkv_w, qkv_b, out_w, out_b, up_w, up_b, down_w, down_b, ln1_w, ln1_b, ln2_w, ln2_b;
    };
    std::vector<LayerOffs> loffs(static_cast<size_t>(n_layers_));
    for (int il = 0; il < n_layers_; ++il) {
        LayerOffs& o = loffs[static_cast<size_t>(il)];
        o.qkv_w      = reserve(3 * E * E * sizeof(uint16_t));
        o.qkv_b      = reserve(3 * E * sizeof(float));
        o.out_w      = reserve(E * E * sizeof(uint16_t));
        o.out_b      = reserve(E * sizeof(float));
        o.up_w       = reserve(FF * E * sizeof(uint16_t));
        o.up_b       = reserve(FF * sizeof(float));
        o.down_w     = reserve(E * FF * sizeof(uint16_t));
        o.down_b     = reserve(E * sizeof(float));
        o.ln1_w      = reserve(E * sizeof(float));
        o.ln1_b      = reserve(E * sizeof(float));
        o.ln2_w      = reserve(E * sizeof(float));
        o.ln2_b      = reserve(E * sizeof(float));
    }

    size_t free_vram = 0, tot_vram = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_vram, &tot_vram));
    if (total_bytes + (512ull << 20) > free_vram) {
        throw std::runtime_error(strfmt("vision encoder needs %.2f GiB on GPU %d (only %.2f GiB free)",
                                        total_bytes / kGiB, device_, free_vram / kGiB));
    }

    // Unpack weights on CPU in parallel, then upload cleanly to GPU weight_arena_
    std::vector<uint8_t> staging(total_bytes);

    {
        float* patch_dst = reinterpret_cast<float*>(staging.data() + off_patch_w);
        unpack_tensor_f32(t_patch0, patch_dst);
        if (t_patch1 != nullptr) {
            std::vector<float> p1(E * P_elems);
            unpack_tensor_f32(*t_patch1, p1.data());
            for (size_t i = 0; i < E * P_elems; ++i) patch_dst[i] += p1[i];
        }
        unpack_tensor_f32(t_pos, reinterpret_cast<float*>(staging.data() + off_pos));
        unpack_tensor_f32(t_pre_w, reinterpret_cast<float*>(staging.data() + off_pre_w));
        unpack_tensor_f32(t_pre_b, reinterpret_cast<float*>(staging.data() + off_pre_b));
        unpack_tensor_f32(t_post_w, reinterpret_cast<float*>(staging.data() + off_post_w));
        unpack_tensor_f32(t_post_b, reinterpret_cast<float*>(staging.data() + off_post_b));
        std::vector<float> tmp;
        unpack_tensor_bf16(t_mm0, reinterpret_cast<uint16_t*>(staging.data() + off_mm0), tmp);
        unpack_tensor_bf16(t_mm1, reinterpret_cast<uint16_t*>(staging.data() + off_mm1), tmp);
        unpack_tensor_bf16(t_mm2, reinterpret_cast<uint16_t*>(staging.data() + off_mm2), tmp);
    }

    const int                n_threads = std::min(8, std::max(1, n_layers_));
    std::vector<std::thread> workers;
    std::exception_ptr       worker_err;
    std::mutex               err_mtx;
    for (int tid = 0; tid < n_threads; ++tid) {
        workers.emplace_back([&, tid]() {
            try {
                std::vector<float> scratch;
                for (int il = tid; il < n_layers_; il += n_threads) {
                    const std::string p = strfmt("v.blk.%d.", il);
                    const LayerOffs&  o = loffs[static_cast<size_t>(il)];

                    uint16_t* qkv_w = reinterpret_cast<uint16_t*>(staging.data() + o.qkv_w);
                    float*    qkv_b = reinterpret_cast<float*>(staging.data() + o.qkv_b);
                    unpack_tensor_bf16(f.tensor(p + "attn_q.weight"), qkv_w + 0 * E * E, scratch);
                    unpack_tensor_bf16(f.tensor(p + "attn_k.weight"), qkv_w + 1 * E * E, scratch);
                    unpack_tensor_bf16(f.tensor(p + "attn_v.weight"), qkv_w + 2 * E * E, scratch);
                    unpack_tensor_f32(f.tensor(p + "attn_q.bias"), qkv_b + 0 * E);
                    unpack_tensor_f32(f.tensor(p + "attn_k.bias"), qkv_b + 1 * E);
                    unpack_tensor_f32(f.tensor(p + "attn_v.bias"), qkv_b + 2 * E);

                    unpack_tensor_bf16(f.tensor(p + "attn_out.weight"),
                                       reinterpret_cast<uint16_t*>(staging.data() + o.out_w), scratch);
                    unpack_tensor_f32(f.tensor(p + "attn_out.bias"), reinterpret_cast<float*>(staging.data() + o.out_b));

                    unpack_tensor_bf16(f.tensor(p + "ffn_up.weight"),
                                       reinterpret_cast<uint16_t*>(staging.data() + o.up_w), scratch);
                    unpack_tensor_f32(f.tensor(p + "ffn_up.bias"), reinterpret_cast<float*>(staging.data() + o.up_b));

                    unpack_tensor_bf16(f.tensor(p + "ffn_down.weight"),
                                       reinterpret_cast<uint16_t*>(staging.data() + o.down_w), scratch);
                    unpack_tensor_f32(f.tensor(p + "ffn_down.bias"),
                                      reinterpret_cast<float*>(staging.data() + o.down_b));

                    unpack_tensor_f32(f.tensor(p + "ln1.weight"), reinterpret_cast<float*>(staging.data() + o.ln1_w));
                    unpack_tensor_f32(f.tensor(p + "ln1.bias"), reinterpret_cast<float*>(staging.data() + o.ln1_b));
                    unpack_tensor_f32(f.tensor(p + "ln2.weight"), reinterpret_cast<float*>(staging.data() + o.ln2_w));
                    unpack_tensor_f32(f.tensor(p + "ln2.bias"), reinterpret_cast<float*>(staging.data() + o.ln2_b));
                }
            } catch (...) {
                std::lock_guard<std::mutex> lk(err_mtx);
                if (!worker_err) worker_err = std::current_exception();
            }
        });
    }
    for (auto& th : workers) th.join();
    if (worker_err) std::rethrow_exception(worker_err);

    cublasHandle_t h = nullptr;
    try {
        CUDA_CHECK(cudaMalloc(&weight_arena_, total_bytes));
        CUDA_CHECK(cudaMemcpy(weight_arena_, staging.data(), total_bytes, cudaMemcpyHostToDevice));
        vram_bytes_ = total_bytes;

        cudaStream_t st = nullptr;
        CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
        stream_ = st;

        CUBLAS_CHECK(cublasCreate(&h));
        cublas_ = h;
        CUBLAS_CHECK(cublasSetStream(h, st));
        constexpr size_t kCublasWs = 32ull << 20;
        CUDA_CHECK(cudaMalloc(&cublas_ws_, kCublasWs));
        CUBLAS_CHECK(cublasSetWorkspace(h, cublas_ws_, kCublasWs));
    } catch (...) {
        if (cublas_) {
            cublasDestroy(static_cast<cublasHandle_t>(cublas_));
            cublas_ = nullptr;
        }
        if (cublas_ws_) {
            cudaFree(cublas_ws_);
            cublas_ws_ = nullptr;
        }
        if (stream_) {
            cudaStreamDestroy(static_cast<cudaStream_t>(stream_));
            stream_ = nullptr;
        }
        if (weight_arena_) {
            cudaFree(weight_arena_);
            weight_arena_ = nullptr;
        }
        throw;
    }

    auto ptr = [&](size_t off) -> void* { return weight_arena_ + off; };
    d_patch_w_  = static_cast<float*>(ptr(off_patch_w));
    d_pos_embd_ = static_cast<float*>(ptr(off_pos));
    d_pre_ln_w_ = static_cast<float*>(ptr(off_pre_w));
    d_pre_ln_b_ = static_cast<float*>(ptr(off_pre_b));
    d_post_ln_w_ = static_cast<float*>(ptr(off_post_w));
    d_post_ln_b_ = static_cast<float*>(ptr(off_post_b));
    d_mm0_w_    = ptr(off_mm0);
    d_mm1_w_    = ptr(off_mm1);
    d_mm2_w_    = ptr(off_mm2);

    layers_.resize(static_cast<size_t>(n_layers_));
    for (int il = 0; il < n_layers_; ++il) {
        const LayerOffs& o = loffs[static_cast<size_t>(il)];
        LayerDev&        L = layers_[static_cast<size_t>(il)];
        L.qkv_w            = ptr(o.qkv_w);
        L.qkv_b            = static_cast<float*>(ptr(o.qkv_b));
        L.out_w            = ptr(o.out_w);
        L.out_b            = static_cast<float*>(ptr(o.out_b));
        L.up_w             = ptr(o.up_w);
        L.up_b             = static_cast<float*>(ptr(o.up_b));
        L.down_w           = ptr(o.down_w);
        L.down_b           = static_cast<float*>(ptr(o.down_b));
        L.ln1_w            = static_cast<float*>(ptr(o.ln1_w));
        L.ln1_b            = static_cast<float*>(ptr(o.ln1_b));
        L.ln2_w            = static_cast<float*>(ptr(o.ln2_w));
        L.ln2_b            = static_cast<float*>(ptr(o.ln2_b));
    }

    load_seconds_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

VisionEncoder::~VisionEncoder() {
    int prev = 0;
    cudaGetDevice(&prev);
    cudaSetDevice(device_);
    if (cublas_) cublasDestroy(static_cast<cublasHandle_t>(cublas_));
    if (cublas_ws_) cudaFree(cublas_ws_);
    if (stream_) cudaStreamDestroy(static_cast<cudaStream_t>(stream_));
    if (weight_arena_) cudaFree(weight_arena_);
    cudaSetDevice(prev);
}

EncodedImage VisionEncoder::encode_bytes(std::span<const uint8_t> bytes) {
    const uint64_t h = hash_bytes64(bytes) ^ (static_cast<uint64_t>(max_tokens_) * 0x9E3779B97F4A7C15ull);
    {
        std::lock_guard<std::mutex> lk(cache_mtx_);
        for (auto it = cache_.begin(); it != cache_.end(); ++it) {
            if (it->hash == h) {
                cache_.splice(cache_.begin(), cache_, it);
                return it->img;
            }
        }
    }
    const RgbImage rgb = decode_image_bytes(bytes);
    EncodedImage   enc = encode_rgb(rgb, h);
    {
        std::lock_guard<std::mutex> lk(cache_mtx_);
        cache_.push_front({h, enc});
        constexpr size_t kMaxCache = 16;
        while (cache_.size() > kMaxCache) cache_.pop_back();
    }
    return enc;
}

EncodedImage VisionEncoder::encode_url(std::string_view url, bool allow_file) {
    const auto bytes = fetch_image_url(url, allow_file);
    return encode_bytes(bytes);
}

EncodedImage VisionEncoder::encode_rgb(const RgbImage& img, uint64_t hash) {
    int            grid_w = 0, grid_h = 0;
    const RgbImage resized = resize_for_glimmer(img, grid_w, grid_h);
    if (hash == 0) hash = hash_bytes64(resized.rgb) ^ (static_cast<uint64_t>(max_tokens_) * 0x9E3779B97F4A7C15ull);
    return run_vit(resized, grid_w, grid_h, hash);
}

EncodedImage VisionEncoder::run_vit(const RgbImage& resized, int grid_w, int grid_h, uint64_t hash) {
    std::lock_guard<std::mutex> enc_lk(encode_mtx_);
    const auto                  t0 = std::chrono::steady_clock::now();
    DeviceGuard                 dg(device_);
    cudaStream_t                st = static_cast<cudaStream_t>(stream_);
    cublasHandle_t              cb = static_cast<cublasHandle_t>(cublas_);

    const int n_tok   = grid_w * grid_h;
    const int out_w   = grid_w / merge_size_;
    const int out_h   = grid_h / merge_size_;
    const int n_out   = out_w * out_h;
    const int E       = n_embd_;
    const int FF      = n_ff_;
    const int P_dim   = 3 * patch_size_ * patch_size_;
    const int ds2     = merge_size_ * merge_size_;
    const int MM      = mm_hidden_;
    const int PD      = proj_dim_;

    // Precompute sparse window grouping (pos_grid x pos_grid windows) + 1-indexed 2D RoPE positions + tasks
    const int            win    = pos_grid_;
    const int            nwin_h = (grid_h + win - 1) / win;
    const int            nwin_w = (grid_w + win - 1) / win;
    std::vector<int32_t> sp_perm;
    sp_perm.reserve(static_cast<size_t>(n_tok));
    std::vector<int> sp_slens;
    for (int wy = 0; wy < nwin_h; ++wy) {
        for (int wx = 0; wx < nwin_w; ++wx) {
            int cnt = 0;
            for (int hh = 0; hh < win; ++hh) {
                for (int ww = 0; ww < win; ++ww) {
                    const int gy = wy * win + hh;
                    const int gx = wx * win + ww;
                    if (gy < grid_h && gx < grid_w) {
                        sp_perm.push_back(gy * grid_w + gx);
                        ++cnt;
                    }
                }
            }
            if (cnt > 0) sp_slens.push_back(cnt);
        }
    }
    std::vector<int32_t> pos_w(static_cast<size_t>(n_tok));
    std::vector<int32_t> pos_h(static_cast<size_t>(n_tok));
    std::vector<int32_t> inv_perm(static_cast<size_t>(n_tok));
    for (int i = 0; i < n_tok; ++i) {
        const int orig = sp_perm[static_cast<size_t>(i)];
        pos_w[static_cast<size_t>(i)]    = (orig % grid_w) + 1;
        pos_h[static_cast<size_t>(i)]    = (orig / grid_w) + 1;
        inv_perm[static_cast<size_t>(orig)] = i;
    }

    std::vector<AttnTask> sparse_tasks, global_tasks;
    {
        int off = 0;
        for (int s : sp_slens) {
            for (int q = 0; q < s; q += 64) {
                sparse_tasks.push_back({off + q, off + std::min(q + 64, s), off, off + s});
            }
            off += s;
        }
        for (int q = 0; q < n_tok; q += 64) {
            global_tasks.push_back({q, std::min(q + 64, n_tok), 0, n_tok});
        }
    }

    // Transient activations on GPU device_ (released automatically on return via DevAlloc)
    DevAlloc d_rgb(resized.rgb.size());
    DevAlloc d_patches(static_cast<size_t>(n_tok) * P_dim * sizeof(float));
    DevAlloc d_x_raw(static_cast<size_t>(n_tok) * E * sizeof(float));
    DevAlloc d_x(static_cast<size_t>(n_tok) * E * sizeof(float));
    DevAlloc d_norm_bf16(static_cast<size_t>(n_tok) * E * sizeof(__nv_bfloat16));
    DevAlloc d_qkv_bf16(static_cast<size_t>(n_tok) * 3 * E * sizeof(__nv_bfloat16));
    DevAlloc d_attn_bf16(static_cast<size_t>(n_tok) * E * sizeof(__nv_bfloat16));
    // Shared large FP32 scratch: max(n_tok * 3*E, n_tok * FF, n_out * max(MM, PD))
    const size_t scratch_f32_elems = std::max<size_t>(
        {static_cast<size_t>(n_tok) * 3 * E, static_cast<size_t>(n_tok) * FF,
         static_cast<size_t>(n_out) * static_cast<size_t>(std::max(MM, PD))});
    DevAlloc d_scratch_f32(scratch_f32_elems * sizeof(float));
    // Shared large BF16 scratch: max(n_tok * FF, n_out * ds2 * E, n_out * MM)
    const size_t scratch_bf16_elems = std::max<size_t>(
        {static_cast<size_t>(n_tok) * FF, static_cast<size_t>(n_out) * ds2 * E,
         static_cast<size_t>(n_out) * MM});
    DevAlloc d_scratch_bf16(scratch_bf16_elems * sizeof(__nv_bfloat16));

    DevAlloc d_sp_perm(static_cast<size_t>(n_tok) * sizeof(int32_t));
    DevAlloc d_inv_perm(static_cast<size_t>(n_tok) * sizeof(int32_t));
    DevAlloc d_pos_w(static_cast<size_t>(n_tok) * sizeof(int32_t));
    DevAlloc d_pos_h(static_cast<size_t>(n_tok) * sizeof(int32_t));
    DevAlloc d_sparse_tasks(sparse_tasks.size() * sizeof(AttnTask));
    DevAlloc d_global_tasks(global_tasks.size() * sizeof(AttnTask));

    CUDA_CHECK(cudaMemcpyAsync(d_rgb.ptr, resized.rgb.data(), resized.rgb.size(), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_sp_perm.ptr, sp_perm.data(), sp_perm.size() * sizeof(int32_t), cudaMemcpyHostToDevice,
                               st));
    CUDA_CHECK(cudaMemcpyAsync(d_inv_perm.ptr, inv_perm.data(), inv_perm.size() * sizeof(int32_t),
                               cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_pos_w.ptr, pos_w.data(), pos_w.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_pos_h.ptr, pos_h.data(), pos_h.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_sparse_tasks.ptr, sparse_tasks.data(), sparse_tasks.size() * sizeof(AttnTask),
                               cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_global_tasks.ptr, global_tasks.data(), global_tasks.size() * sizeof(AttnTask),
                               cudaMemcpyHostToDevice, st));

    // 1. Patch extract + Conv2D (pre-summed w0 + w1)
    vit_extract_patches_kernel<<<n_tok, 256, 0, st>>>(d_rgb.as<uint8_t>(), d_patches.as<float>(), grid_w,
                                                      resized.width, patch_size_, mean_[0], mean_[1], mean_[2],
                                                      1.0f / std_[0], 1.0f / std_[1], 1.0f / std_[2]);
    CUDA_CHECK(cudaGetLastError());
    gemm_f32(cb, d_patches.as<float>(), d_patch_w_, d_x_raw.as<float>(), n_tok, E, P_dim);

    // 2. Bilinear pos_embd + sparse window permutation
    const int pos_w_out = swap_pos_wh_ ? grid_h : grid_w;
    const int pos_h_out = swap_pos_wh_ ? grid_w : grid_h;
    vit_pos_add_sp_perm_kernel<<<n_tok, 256, 0, st>>>(d_x_raw.as<float>(), d_pos_embd_, d_sp_perm.as<int32_t>(),
                                                      d_x.as<float>(), pos_grid_, pos_w_out, pos_h_out, E);
    CUDA_CHECK(cudaGetLastError());

    // 3. pre_ln
    vit_layernorm_inplace_f32_kernel<<<n_tok, 256, 0, st>>>(d_x.as<float>(), d_pre_ln_w_, d_pre_ln_b_, E, eps_);
    CUDA_CHECK(cudaGetLastError());

    // 4. 50 Transformer layers (3 sparse window + 1 global repeating, plus last layer global)
    const float kq_scale = 1.0f / std::sqrt(static_cast<float>(d_head_));
    const int   grid_e   = static_cast<int>((static_cast<size_t>(n_tok) * E + 255) / 256);
    const int   grid_ff  = static_cast<int>((static_cast<size_t>(n_tok) * FF + 255) / 256);

    for (int il = 0; il < n_layers_; ++il) {
        const LayerDev& L         = layers_[static_cast<size_t>(il)];
        const bool      is_global = (il == n_layers_ - 1) || ((il + 1) % sparse_factor_ == 0);

        // ln1 -> BF16
        vit_layernorm_f32_to_bf16_kernel<<<n_tok, 256, 0, st>>>(d_x.as<float>(), L.ln1_w, L.ln1_b,
                                                                d_norm_bf16.as<__nv_bfloat16>(), E, eps_);
        // Fused QKV GEMM -> FP32 scratch
        gemm_bf16_to_f32(cb, d_norm_bf16.as<__nv_bfloat16>(), static_cast<const __nv_bfloat16*>(L.qkv_w),
                         d_scratch_f32.as<float>(), n_tok, 3 * E, E);
        // Bias + 2D RoPE -> BF16 QKV
        vit_qkv_bias_rope2d_kernel<<<dim3(n_heads_, n_tok), 64, 0, st>>>(
            d_scratch_f32.as<float>(), L.qkv_b, d_pos_w.as<int32_t>(), d_pos_h.as<int32_t>(),
            d_qkv_bf16.as<__nv_bfloat16>(), E, d_head_, rope_theta_);
        // Windowed or Global Bidirectional BF16 Tensor-Core FlashAttention-2
        const AttnTask* tasks   = is_global ? d_global_tasks.as<AttnTask>() : d_sparse_tasks.as<AttnTask>();
        const int       n_tasks = static_cast<int>(is_global ? global_tasks.size() : sparse_tasks.size());
        vit_flash_attn_tc96_kernel<<<dim3(n_tasks, n_heads_), 128, 0, st>>>(
            d_qkv_bf16.as<__nv_bfloat16>(), d_attn_bf16.as<__nv_bfloat16>(), tasks, E, kq_scale);
        // Output projection + bias + residual
        gemm_bf16_to_f32(cb, d_attn_bf16.as<__nv_bfloat16>(), static_cast<const __nv_bfloat16*>(L.out_w),
                         d_scratch_f32.as<float>(), n_tok, E, E);
        vit_add_bias_res_f32_kernel<<<grid_e, 256, 0, st>>>(d_x.as<float>(), d_scratch_f32.as<float>(), L.out_b, n_tok,
                                                            E);

        // ln2 -> BF16
        vit_layernorm_f32_to_bf16_kernel<<<n_tok, 256, 0, st>>>(d_x.as<float>(), L.ln2_w, L.ln2_b,
                                                                d_norm_bf16.as<__nv_bfloat16>(), E, eps_);
        // FFN up + bias + exact erf GELU -> BF16
        gemm_bf16_to_f32(cb, d_norm_bf16.as<__nv_bfloat16>(), static_cast<const __nv_bfloat16*>(L.up_w),
                         d_scratch_f32.as<float>(), n_tok, FF, E);
        vit_bias_gelu_erf_f32_to_bf16_kernel<<<grid_ff, 256, 0, st>>>(
            d_scratch_f32.as<float>(), L.up_b, d_scratch_bf16.as<__nv_bfloat16>(), n_tok, FF);
        // FFN down + bias + residual
        gemm_bf16_to_f32(cb, d_scratch_bf16.as<__nv_bfloat16>(), static_cast<const __nv_bfloat16*>(L.down_w),
                         d_scratch_f32.as<float>(), n_tok, E, FF);
        vit_add_bias_res_f32_kernel<<<grid_e, 256, 0, st>>>(d_x.as<float>(), d_scratch_f32.as<float>(), L.down_b, n_tok,
                                                            E);
    }
    CUDA_CHECK(cudaGetLastError());

    // 5. post_ln (token-wise, commutes with inv_perm)
    vit_layernorm_inplace_f32_kernel<<<n_tok, 256, 0, st>>>(d_x.as<float>(), d_post_ln_w_, d_post_ln_b_, E, eps_);

    // 6. Un-permute + 2x2 pixel-shuffle (channel-outer [6144, n_out]) -> BF16
    vit_unperm_pixelshuffle_bf16_kernel<<<n_out, 256, 0, st>>>(d_x.as<float>(), d_inv_perm.as<int32_t>(),
                                                               d_scratch_bf16.as<__nv_bfloat16>(), grid_w, out_w,
                                                               merge_size_, E);

    // 7. 3-Linear Projector MLP: mm.0 (6144->4096) -> erf GELU -> mm.1 (4096->4096) -> erf GELU -> mm.2 (4096->6656)
    const int grid_mm = static_cast<int>((static_cast<size_t>(n_out) * MM + 255) / 256);
    gemm_bf16_to_f32(cb, d_scratch_bf16.as<__nv_bfloat16>(), static_cast<const __nv_bfloat16*>(d_mm0_w_),
                     d_scratch_f32.as<float>(), n_out, MM, ds2 * E);
    vit_bias_gelu_erf_f32_to_bf16_kernel<<<grid_mm, 256, 0, st>>>(
        d_scratch_f32.as<float>(), nullptr, d_scratch_bf16.as<__nv_bfloat16>(), n_out, MM);

    gemm_bf16_to_f32(cb, d_scratch_bf16.as<__nv_bfloat16>(), static_cast<const __nv_bfloat16*>(d_mm1_w_),
                     d_scratch_f32.as<float>(), n_out, MM, MM);
    vit_bias_gelu_erf_f32_to_bf16_kernel<<<grid_mm, 256, 0, st>>>(
        d_scratch_f32.as<float>(), nullptr, d_scratch_bf16.as<__nv_bfloat16>(), n_out, MM);

    gemm_bf16_to_f32(cb, d_scratch_bf16.as<__nv_bfloat16>(), static_cast<const __nv_bfloat16*>(d_mm2_w_),
                     d_scratch_f32.as<float>(), n_out, PD, MM);
    CUDA_CHECK(cudaGetLastError());

    EncodedImage out;
    out.nx       = out_w;
    out.ny       = out_h;
    out.proj_dim = PD;
    out.hash     = hash;
    out.embd.resize(static_cast<size_t>(n_out) * PD);
    CUDA_CHECK(cudaMemcpyAsync(out.embd.data(), d_scratch_f32.ptr, out.embd.size() * sizeof(float),
                               cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
    out.encode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[vision] GPU %d: %dx%d -> %dx%d (%d vis tok) in %.1f ms\n", device_, resized.width,
                 resized.height, out_w, out_h, n_out, out.encode_ms);
    return out;
}

} // namespace glimmer
