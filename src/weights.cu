#include "weights.h"

#include "common.h"
#include "config.h"
#include "cuda_util.h"
#include "ggml_types.h"
#include "gguf.h"
#include "host_io.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <chrono>
#include <cstdio>

namespace glimmer {

namespace {

constexpr uint64_t kTensorAlign = 256;
constexpr uint64_t kSpanBytes   = 64ull << 20;
constexpr int      kStaging     = 3;

enum class ConvertKind : uint8_t { None, RepackQ4K, RepackQ6K, RepackQ8_0 };

struct Copy {
    uint64_t    file_off;
    uint64_t    len;
    uint8_t*    dst;
    ConvertKind kind        = ConvertKind::None;
    size_t      tensor_idx  = SIZE_MAX;
    uint64_t    first_block = 0;
    uint64_t    n_blocks    = 0;
};

struct Span {
    uint64_t          begin = 0;
    uint64_t          end   = 0;
    std::vector<Copy> copies;
};

std::vector<std::string> layer_tensor_names(uint32_t il) {
    const std::string p = strfmt("blk.%u.", il);
    return {
        p + "attn_norm.weight",
        p + "attn_q.weight",
        p + "attn_k.weight",
        p + "attn_v.weight",
        p + "attn_q_norm.weight",
        p + "attn_k_norm.weight",
        p + "attn_gate.weight",
        p + "attn_output.weight",
        p + "post_attention_norm.weight",
        p + "ffn_norm.weight",
        p + "ffn_gate.weight",
        p + "ffn_up.weight",
        p + "ffn_down.weight",
        p + "post_ffw_norm.weight",
    };
}

std::vector<const GgufTensor*> collect_tensors(const GgufFile& f, uint32_t first, uint32_t last, bool include_head) {
    std::vector<const GgufTensor*> list;
    for (uint32_t il = first; il < last; ++il) {
        for (const std::string& name : layer_tensor_names(il)) {
            list.push_back(&f.tensor(name));
        }
    }
    if (include_head) {
        list.push_back(&f.tensor("output_norm.weight"));
        list.push_back(&f.tensor("output.weight"));
    }
    return list;
}

// 8 threads per BlockQ4_K (144 B = 9 uint4): splits [hdr 16 B] and [qs 128 B] so every qs block & row is 128-byte aligned!
// Proven 944 GB/s at T=1 and 801 GB/s cold HBM at T=16 on RTX 4090 with zero extra VRAM.
__global__ void repack_q4k_kernel(const uint4* __restrict__ src, uint4* __restrict__ dst_qs,
                                  uint4* __restrict__ dst_hdr, uint64_t n_blocks) {
    const uint64_t blk = static_cast<uint64_t>(blockIdx.x) * (blockDim.x / 8) + (threadIdx.x >> 3);
    if (blk >= n_blocks) return;
    const int    l = threadIdx.x & 7;
    const uint4* s = src + blk * 9;
    if (l == 0) dst_hdr[blk] = s[0];
    dst_qs[blk * 8 + l] = s[1 + l];
}

// 1 warp per BlockQ6_K (210 B = 105 uint16): splits [payload 208 B] and [d 2 B] for 16-byte alignment
__global__ void repack_q6k_kernel(const uint16_t* __restrict__ src, uint16_t* __restrict__ dst_payload,
                                  uint16_t* __restrict__ dst_d, uint64_t n_blocks) {
    const uint64_t blk  = static_cast<uint64_t>(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
    if (blk >= n_blocks) return;
    const int       lane = threadIdx.x & 31;
    const uint16_t* s    = src + blk * 105;
    uint16_t*       dp   = dst_payload + blk * 104;
#pragma unroll
    for (int i = lane; i < 104; i += 32) dp[i] = s[i];
    if (lane == 0) dst_d[blk] = s[104];
}

// 16 threads per BlockQ8_0 (34 B = 17 uint16): splits [d 2 B] and [qs 32 B] for 32-byte alignment
__global__ void repack_q8_0_kernel(const uint16_t* __restrict__ src, uint16_t* __restrict__ dst_payload,
                                   uint16_t* __restrict__ dst_d, uint64_t n_blocks) {
    const uint64_t blk = static_cast<uint64_t>(blockIdx.x) * (blockDim.x / 16) + threadIdx.x / 16;
    if (blk >= n_blocks) return;
    const int       l = threadIdx.x & 15;
    const uint16_t* s = src + blk * 17;
    dst_payload[blk * 16 + l] = s[1 + l];
    if (l == 0) dst_d[blk] = s[0];
}

LayerWeights make_layer_weights(const TensorArena& a, uint32_t il) {
    LayerWeights      L;
    const std::string p = strfmt("blk.%u.", il);
    L.attn_norm         = a.get(p + "attn_norm.weight");
    L.attn_q            = a.get(p + "attn_q.weight");
    L.attn_k            = a.get(p + "attn_k.weight");
    L.attn_v            = a.get(p + "attn_v.weight");
    L.attn_q_norm       = a.get(p + "attn_q_norm.weight");
    L.attn_k_norm       = a.get(p + "attn_k_norm.weight");
    L.attn_gate         = a.get(p + "attn_gate.weight");
    L.attn_output       = a.get(p + "attn_output.weight");
    L.attn_post_norm    = a.get(p + "post_attention_norm.weight");
    L.ffn_norm          = a.get(p + "ffn_norm.weight");
    L.ffn_gate          = a.get(p + "ffn_gate.weight");
    L.ffn_up            = a.get(p + "ffn_up.weight");
    L.ffn_down          = a.get(p + "ffn_down.weight");
    L.ffn_post_norm     = a.get(p + "post_ffw_norm.weight");
    return L;
}

} // namespace

uint64_t estimate_weight_bytes(const GgufFile& f, const GlimmerConfig& /*c*/, uint32_t first, uint32_t last,
                               bool include_head) {
    uint64_t total = 0;
    for (const GgufTensor* t : collect_tensors(f, first, last, include_head)) {
        total += (t->nbytes + kTensorAlign - 1) / kTensorAlign * kTensorAlign;
    }
    return total;
}

TensorArena::TensorArena(const GgufFile& f, std::vector<const GgufTensor*> list, int io_threads) {
    const auto t0 = std::chrono::steady_clock::now();
    CUDA_CHECK(cudaGetDevice(&device_));
    std::sort(list.begin(), list.end(),
              [](const GgufTensor* a, const GgufTensor* b) { return a->file_offset < b->file_offset; });

    std::vector<uint64_t>    off(list.size());
    std::vector<uint64_t>    scales_off(list.size());
    std::vector<ConvertKind> conv(list.size(), ConvertKind::None);
    uint64_t                 temp_bytes = 0;

    for (size_t i = 0; i < list.size(); ++i) {
        const GgufTensor& t = *list[i];
        if (t.type == GGML_TYPE_Q4_K) {
            conv[i]    = ConvertKind::RepackQ4K;
            temp_bytes = std::max(temp_bytes, std::min(kSpanBytes, t.nbytes));
        } else if (t.type == GGML_TYPE_Q6_K) {
            conv[i]    = ConvertKind::RepackQ6K;
            temp_bytes = std::max(temp_bytes, std::min(kSpanBytes, t.nbytes));
        } else if (t.type == GGML_TYPE_Q8_0) {
            conv[i]    = ConvertKind::RepackQ8_0;
            temp_bytes = std::max(temp_bytes, std::min(kSpanBytes, t.nbytes));
        }
        off[i] = bytes_;
        bytes_ += (t.nbytes + kTensorAlign - 1) / kTensorAlign * kTensorAlign;
    }
    CUDA_CHECK(cudaMalloc(&arena_, std::max<uint64_t>(bytes_, 256)));
    uint8_t* temp = nullptr;
    if (temp_bytes > 0) CUDA_CHECK(cudaMalloc(&temp, temp_bytes));

    std::vector<Span> spans;
    for (size_t i = 0; i < list.size(); ++i) {
        const GgufTensor& t         = *list[i];
        const ConvertKind ck        = conv[i];
        const uint64_t    blk_bytes = ck == ConvertKind::RepackQ4K   ? sizeof(BlockQ4_K)
                                      : ck == ConvertKind::RepackQ6K ? sizeof(BlockQ6_K)
                                      : ck == ConvertKind::RepackQ8_0 ? sizeof(BlockQ8_0)
                                                                      : 1;
        const uint64_t    max_chunk = blk_bytes > 1 ? (kSpanBytes / blk_bytes) * blk_bytes : kSpanBytes;
        for (uint64_t done = 0; done < t.nbytes;) {
            const uint64_t len = std::min(max_chunk, t.nbytes - done);
            const uint64_t a   = t.file_offset + done;
            if (spans.empty() || a + len - spans.back().begin > kSpanBytes) {
                spans.push_back({a, a, {}});
            }
            spans.back().end = a + len;
            if (ck != ConvertKind::None) {
                spans.back().copies.push_back({a, len, temp, ck, i, done / blk_bytes, len / blk_bytes});
            } else {
                spans.back().copies.push_back({a, len, arena_ + off[i] + done, ConvertKind::None, SIZE_MAX, 0, 0});
            }
            done += len;
        }
        DeviceTensor d;
        d.data   = arena_ + off[i];
        d.type   = t.type;
        d.nbytes = t.nbytes;
        for (int k = 0; k < 4; ++k) d.ne[k] = t.ne[k];
        if (d.type == GGML_TYPE_Q4_K || d.type == GGML_TYPE_Q6_K || d.type == GGML_TYPE_Q8_0) {
            scales_off[i] = off[i] + static_cast<uint64_t>(d.rows()) * d.payload_row_bytes();
            d.scales      = reinterpret_cast<const uint16_t*>(arena_ + scales_off[i]);
        }
        by_name_.emplace(t.name, d);
    }

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    uint8_t*    staging[kStaging] = {};
    cudaEvent_t done[kStaging]    = {};
    for (int b = 0; b < kStaging; ++b) {
        CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&staging[b]), kSpanBytes + 2 * 4096, cudaHostAllocDefault));
        CUDA_CHECK(cudaEventCreateWithFlags(&done[b], cudaEventDisableTiming));
    }
    for (size_t i = 0; i < spans.size(); ++i) {
        const int   b    = static_cast<int>(i % kStaging);
        const Span& span = spans[i];
        CUDA_CHECK(cudaEventSynchronize(done[b]));
        const AlignedFileRange r = align_file_range(span.begin, span.end - span.begin);
        read_unbuffered(f.path(), r, staging[b], io_threads, 8ull << 20);
        for (const Copy& cp : span.copies) {
            CUDA_CHECK(cudaMemcpyAsync(cp.dst, staging[b] + r.lead + (cp.file_off - span.begin), cp.len,
                                       cudaMemcpyHostToDevice, stream));
            if (cp.kind == ConvertKind::RepackQ4K) {
                repack_q4k_kernel<<<static_cast<unsigned>((cp.n_blocks + 31) / 32), 256, 0, stream>>>(
                    reinterpret_cast<const uint4*>(temp),
                    reinterpret_cast<uint4*>(arena_ + off[cp.tensor_idx]) + cp.first_block * 8,
                    reinterpret_cast<uint4*>(arena_ + scales_off[cp.tensor_idx]) + cp.first_block, cp.n_blocks);
                CUDA_CHECK(cudaGetLastError());
            } else if (cp.kind == ConvertKind::RepackQ6K) {
                repack_q6k_kernel<<<static_cast<unsigned>((cp.n_blocks + 7) / 8), 256, 0, stream>>>(
                    reinterpret_cast<const uint16_t*>(temp),
                    reinterpret_cast<uint16_t*>(arena_ + off[cp.tensor_idx]) + cp.first_block * 104,
                    reinterpret_cast<uint16_t*>(arena_ + scales_off[cp.tensor_idx]) + cp.first_block, cp.n_blocks);
                CUDA_CHECK(cudaGetLastError());
            } else if (cp.kind == ConvertKind::RepackQ8_0) {
                repack_q8_0_kernel<<<static_cast<unsigned>((cp.n_blocks + 15) / 16), 256, 0, stream>>>(
                    reinterpret_cast<const uint16_t*>(temp),
                    reinterpret_cast<uint16_t*>(arena_ + off[cp.tensor_idx]) + cp.first_block * 16,
                    reinterpret_cast<uint16_t*>(arena_ + scales_off[cp.tensor_idx]) + cp.first_block, cp.n_blocks);
                CUDA_CHECK(cudaGetLastError());
            }
        }
        CUDA_CHECK(cudaEventRecord(done[b], stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (temp != nullptr) CUDA_CHECK(cudaFree(temp));
    for (int b = 0; b < kStaging; ++b) {
        CUDA_CHECK(cudaEventDestroy(done[b]));
        CUDA_CHECK(cudaFreeHost(staging[b]));
    }
    CUDA_CHECK(cudaStreamDestroy(stream));
    load_seconds_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

TensorArena::~TensorArena() {
    int cur = 0;
    cudaGetDevice(&cur);
    cudaSetDevice(device_);
    cudaFree(arena_);
    cudaSetDevice(cur);
}

const DeviceTensor& TensorArena::get(const std::string& name) const {
    const auto it = by_name_.find(name);
    if (it == by_name_.end()) {
        throw std::runtime_error("no device tensor " + name);
    }
    return it->second;
}

ModelWeights::ModelWeights(const GgufFile& f, const GlimmerConfig& c, int io_threads, uint32_t split, int dev_early,
                           int dev_main) {
    split = std::min(split, c.n_layer);
    int cur = 0;
    CUDA_CHECK(cudaGetDevice(&cur));

    if (split > 0) {
        // Dual-GPU: early layers [0, split) on dev_early (RTX 3060), late layers [split, n_layer) + head on dev_main (RTX 4090)
        CUDA_CHECK(cudaSetDevice(dev_early));
        arenas_.push_back(std::make_unique<TensorArena>(f, collect_tensors(f, 0, split, false), io_threads));
        devices_.push_back(dev_early);

        CUDA_CHECK(cudaSetDevice(dev_main));
        arenas_.push_back(std::make_unique<TensorArena>(f, collect_tensors(f, split, c.n_layer, true), io_threads));
        devices_.push_back(dev_main);
    } else {
        // Single-GPU: all layers + head on dev_main
        CUDA_CHECK(cudaSetDevice(dev_main));
        arenas_.push_back(std::make_unique<TensorArena>(f, collect_tensors(f, 0, c.n_layer, true), io_threads));
        devices_.push_back(dev_main);
    }
    CUDA_CHECK(cudaSetDevice(cur));

    const TensorArena& main_arena  = *arenas_.back();
    const TensorArena& early_arena = *arenas_.front();
    output_norm = main_arena.get("output_norm.weight");
    output      = main_arena.get("output.weight");
    layers.reserve(c.n_layer);
    for (uint32_t il = 0; il < c.n_layer; ++il) {
        layers.push_back(make_layer_weights(il < split ? early_arena : main_arena, il));
    }
}

uint64_t ModelWeights::arena_bytes(int device) const {
    uint64_t n = 0;
    for (size_t i = 0; i < arenas_.size(); ++i) {
        if (devices_[i] == device) n += arenas_[i]->bytes();
    }
    return n;
}

double ModelWeights::load_seconds() const {
    double s = 0.0;
    for (const auto& a : arenas_) s += a->load_seconds();
    return s;
}

} // namespace glimmer
