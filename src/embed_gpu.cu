#include "embed_gpu.h"

#include "common.h"
#include "cuda_util.h"
#include "device.cuh"
#include "ggml_types.h"
#include "gguf.h"
#include "host_io.h"

#include <algorithm>
#include <chrono>

namespace glimmer {

namespace {

bool gpu_dequant_type(uint32_t type) {
    switch (type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q6_K: return true;
        default:             return false;
    }
}

__device__ __forceinline__ uint16_t load_u16(const uint8_t* p) {
    return static_cast<uint16_t>(p[0] | (p[1] << 8));
}

__device__ __forceinline__ const uint8_t* table_row(const TableView& t, uint32_t row) {
    const uint32_t k = row / t.rows_per_piece;
    return t.piece[k] + static_cast<uint64_t>(row - k * t.rows_per_piece) * t.row_bytes;
}

__device__ float dequant_elem(uint32_t type, const uint8_t* row, uint32_t e) {
    switch (type) {
        case GGML_TYPE_F32: return reinterpret_cast<const float*>(row)[e];
        case GGML_TYPE_F16: return half_bits_to_f32(load_u16(row + 2 * e));
        case GGML_TYPE_BF16: return bf16_bits_to_f32(load_u16(row + 2 * e));
        case GGML_TYPE_Q8_0: {
            const uint8_t* blk = row + (e / 32) * sizeof(BlockQ8_0);
            return __fmul_rn(static_cast<float>(static_cast<int8_t>(blk[2 + e % 32])), half_bits_to_f32(load_u16(blk)));
        }
        case GGML_TYPE_Q5_0: {
            const uint8_t* blk = row + (e / 32) * sizeof(BlockQ5_0);
            const uint32_t j   = e % 32;
            const uint32_t qh  = blk[2] | (blk[3] << 8) | (blk[4] << 16) | (static_cast<uint32_t>(blk[5]) << 24);
            const uint8_t* qs  = blk + 6;
            const int32_t  x   = j < 16 ? ((qs[j] & 0x0F) | (((qh >> j) << 4) & 0x10)) - 16
                                        : ((qs[j - 16] >> 4) | ((qh >> (j - 4)) & 0x10)) - 16;
            return __fmul_rn(static_cast<float>(x), half_bits_to_f32(load_u16(blk)));
        }
        case GGML_TYPE_Q4_K: {
            const uint8_t* blk = row + (e / QK_K) * sizeof(BlockQ4_K);
            const uint32_t j   = e % QK_K;
            const uint32_t sub = j / 64;
            const uint32_t hi  = (j / 32) % 2;
            const uint32_t is  = 2 * sub + hi;
            const uint8_t* sc  = blk + 4;
            uint32_t       s, m;
            if (is < 4) {
                s = sc[is] & 63;
                m = sc[is + 4] & 63;
            } else {
                s = (sc[is + 4] & 0xF) | ((sc[is - 4] >> 6) << 4);
                m = (sc[is + 4] >> 4) | ((sc[is] >> 6) << 4);
            }
            const float    d1 = __fmul_rn(half_bits_to_f32(load_u16(blk)), static_cast<float>(s));
            const float    m1 = __fmul_rn(half_bits_to_f32(load_u16(blk + 2)), static_cast<float>(m));
            const uint32_t q  = (blk[16 + 32 * sub + j % 32] >> (4 * hi)) & 0xF;
            return __fsub_rn(__fmul_rn(d1, static_cast<float>(q)), m1);
        }
        case GGML_TYPE_Q6_K: {
            const uint8_t* blk     = row + (e / QK_K) * sizeof(BlockQ6_K);
            const uint32_t j       = e % QK_K;
            const uint32_t n       = j / 128;
            const uint32_t quarter = (j % 128) / 32;
            const uint32_t l       = j % 32;
            const uint8_t* ql      = blk + 64 * n;
            const uint8_t* qh      = blk + 128 + 32 * n;
            const int8_t*  sc      = reinterpret_cast<const int8_t*>(blk + 192 + 8 * n);
            const uint32_t lo      = quarter % 2 ? ql[l + 32] : ql[l];
            const uint32_t q4      = quarter < 2 ? (lo & 0xF) : (lo >> 4);
            const uint32_t q2      = (qh[l] >> (2 * quarter)) & 3;
            const int32_t  q       = static_cast<int32_t>(q4 | (q2 << 4)) - 32;
            const float    ds      = __fmul_rn(half_bits_to_f32(load_u16(blk + 208)), static_cast<float>(sc[l / 16 + 2 * quarter]));
            return __fmul_rn(ds, static_cast<float>(q));
        }
        default: return 0.0f;
    }
}

template <bool ALIGN16, bool APPLY_NORM>
__global__ void embed_tokens_norm_kernel(const TableView table, uint32_t type, uint32_t row_elems,
                                         const int32_t* __restrict__ seq, const int32_t* __restrict__ pos, float eps,
                                         float* __restrict__ out, const float* __restrict__ img_embd,
                                         const int32_t* __restrict__ img_idx) {
    extern __shared__ __align__(16) uint8_t s_raw[];
    __shared__ float                        scratch[8];
    const int                               i   = blockIdx.x;
    const int                               p   = (pos != nullptr ? *pos : 0) + i;
    const int32_t                           mid = (img_idx != nullptr && img_embd != nullptr) ? img_idx[p] : -1;
    float*                                  o   = out + static_cast<size_t>(i) * row_elems;

    if (mid >= 0) {
        const float* src = img_embd + static_cast<size_t>(mid) * row_elems;
        if constexpr (APPLY_NORM) {
            float ss = 0.0f;
            for (uint32_t e = threadIdx.x; e < row_elems; e += blockDim.x) {
                const float v = src[e];
                o[e]          = v;
                ss += v * v;
            }
            ss                = block_sum(ss, scratch);
            const float scale = rsqrtf(ss / static_cast<float>(row_elems) + eps);
            for (uint32_t e = threadIdx.x; e < row_elems; e += blockDim.x) {
                o[e] *= scale;
            }
        } else {
            for (uint32_t e = threadIdx.x; e < row_elems; e += blockDim.x) {
                o[e] = src[e];
            }
        }
        return;
    }

    const int32_t  token = seq[p];
    const uint8_t* src   = table_row(table, static_cast<uint32_t>(token));
    if constexpr (ALIGN16) {
        const uint4* src4 = reinterpret_cast<const uint4*>(src);
        uint4*       dst4 = reinterpret_cast<uint4*>(s_raw);
        for (uint32_t w = threadIdx.x; w < table.row_bytes / 16; w += blockDim.x) dst4[w] = src4[w];
    } else {
        const uint32_t* src1 = reinterpret_cast<const uint32_t*>(src);
        uint32_t*       dst1 = reinterpret_cast<uint32_t*>(s_raw);
        for (uint32_t w = threadIdx.x; w < table.row_bytes / 4; w += blockDim.x) dst1[w] = src1[w];
    }
    __syncthreads();

    if constexpr (APPLY_NORM) {
        float ss = 0.0f;
        for (uint32_t e = threadIdx.x; e < row_elems; e += blockDim.x) {
            const float v = dequant_elem(type, s_raw, e);
            o[e]          = v;
            ss += v * v;
        }
        ss                = block_sum(ss, scratch);
        const float scale = rsqrtf(ss / static_cast<float>(row_elems) + eps);
        for (uint32_t e = threadIdx.x; e < row_elems; e += blockDim.x) {
            o[e] *= scale;
        }
    } else {
        for (uint32_t e = threadIdx.x; e < row_elems; e += blockDim.x) {
            o[e] = dequant_elem(type, s_raw, e);
        }
    }
}

} // namespace

constexpr uint64_t kMaxPieceBytes = 16ull << 30;

PinnedTable::PinnedTable(const GgufFile& f, const GgufTensor& t, int io_threads)
    : type_(t.type),
      row_elems_(static_cast<uint32_t>(t.ne[0])),
      row_bytes_(t.row_bytes()),
      n_rows_(static_cast<uint64_t>(t.ne[1]) * static_cast<uint64_t>(t.ne[2]) * static_cast<uint64_t>(t.ne[3])) {
    if (!gpu_dequant_type(type_)) {
        throw std::runtime_error(strfmt("%s: GPU gather cannot dequantize %s", t.name.c_str(),
                                        ggml_type_name(type_).c_str()));
    }
    const uint64_t rpp      = std::clamp<uint64_t>(kMaxPieceBytes / row_bytes_, 1, n_rows_);
    const uint64_t n_pieces = (n_rows_ + rpp - 1) / rpp;
    if (n_pieces > TableView::kMaxPieces) {
        throw std::runtime_error("PinnedTable: too many pieces");
    }
    view_.rows_per_piece = static_cast<uint32_t>(rpp);
    view_.row_bytes      = static_cast<uint32_t>(row_bytes_);
    bases_.reserve(static_cast<size_t>(n_pieces));
    const auto t0 = std::chrono::steady_clock::now();
    try {
        for (uint64_t k = 0; k < n_pieces; ++k) {
            const uint64_t         rows = std::min(rpp, n_rows_ - k * rpp);
            const AlignedFileRange r    = align_file_range(t.file_offset + k * rpp * row_bytes_, rows * row_bytes_);
            uint8_t*               base = nullptr;
            CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&base), r.bytes(),
                                     cudaHostAllocMapped | cudaHostAllocPortable));
            bases_.push_back(base);
            read_unbuffered(f.path(), r, base, io_threads);
            uint8_t* dbase = nullptr;
            CUDA_CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&dbase), base, 0));
            view_.piece[k] = dbase + r.lead;
        }
    } catch (...) {
        for (uint8_t* b : bases_) cudaFreeHost(b);
        throw;
    }
    seconds_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

PinnedTable::~PinnedTable() {
    for (uint8_t* b : bases_) cudaFreeHost(b);
}

void embed_tokens_norm_gpu(const PinnedTable& table, const int32_t* seq, const int32_t* pos, int n, float eps,
                           float* out, cudaStream_t stream, bool apply_norm, const float* img_embd,
                           const int32_t* img_idx) {
    if (n <= 0) return;
    if (table.row_bytes() % 4 != 0 || table.row_bytes() > 48 * 1024) {
        throw std::runtime_error(strfmt("embed_tokens_norm_gpu: %llu-byte rows unsupported",
                                        static_cast<unsigned long long>(table.row_bytes())));
    }
    bool aligned16 = (table.row_bytes() % 16 == 0);
    for (size_t k = 0; k < table.n_pieces(); ++k) {
        aligned16 = aligned16 && (reinterpret_cast<uintptr_t>(table.view().piece[k]) % 16 == 0);
    }
    if (aligned16) {
        if (apply_norm) {
            embed_tokens_norm_kernel<true, true><<<n, 256, table.row_bytes(), stream>>>(
                table.view(), table.type(), table.row_elems(), seq, pos, eps, out, img_embd, img_idx);
        } else {
            embed_tokens_norm_kernel<true, false><<<n, 256, table.row_bytes(), stream>>>(
                table.view(), table.type(), table.row_elems(), seq, pos, eps, out, img_embd, img_idx);
        }
    } else {
        if (apply_norm) {
            embed_tokens_norm_kernel<false, true><<<n, 256, table.row_bytes(), stream>>>(
                table.view(), table.type(), table.row_elems(), seq, pos, eps, out, img_embd, img_idx);
        } else {
            embed_tokens_norm_kernel<false, false><<<n, 256, table.row_bytes(), stream>>>(
                table.view(), table.type(), table.row_elems(), seq, pos, eps, out, img_embd, img_idx);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace glimmer
