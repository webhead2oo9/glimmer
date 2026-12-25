#include "engine.h"

#include "common.h"
#include "cuda_util.h"
#include "dumper.h"
#include "gguf.h"
#include "quant_dot.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#if defined(_MSC_VER) || defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace glimmer {

namespace {

__global__ void copy_tap_kernel(const float* __restrict__ h, float* __restrict__ tap, int T, int E, int n_tap,
                                int slot) {
    const int t = blockIdx.y;
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < T && e < E) {
        tap[(static_cast<size_t>(t) * n_tap + slot) * E + e] = h[static_cast<size_t>(t) * E + e];
    }
}

// Per-32-element symmetric 8-bit + FP16-scale host-RAM KV snapshot compressor/decompressor (--cache-ram-fp8).
// Keeps 100% FP16 KV in VRAM while cutting PCIe H2D/D2H traffic and DDR5 footprint by 1.882x (34 B vs 64 B)!
__global__ void __launch_bounds__(256) kv_fp8_compress_batch_kernel(const __half* __restrict__ src_base,
                                                                    size_t src_stride_elems,
                                                                    uint8_t* __restrict__ dst_base,
                                                                    size_t dst_stride_bytes, size_t n_blocks) {
    const size_t blk = static_cast<size_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
    if (blk >= n_blocks) return;
    const uint32_t b     = blockIdx.y;
    const __half*  src   = src_base + static_cast<size_t>(b) * src_stride_elems;
    uint8_t*       dst   = dst_base + static_cast<size_t>(b) * dst_stride_bytes;
    auto*          dst_q = reinterpret_cast<int8_t*>(dst);
    auto*          dst_d = reinterpret_cast<__half*>(dst + n_blocks * kKvBlock);
    const int      lane  = threadIdx.x & 31;
    const float    v     = __half2float(src[blk * 32 + lane]);
    float          amax  = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const __half dh  = __float2half_rn(amax * (1.0f / 127.0f));
    const float  dr  = __half2float(dh);
    const float  inv = (dr > 0.0f) ? (1.0f / dr) : 0.0f;
    const int    qi  = max(-127, min(127, __float2int_rn(v * inv)));
    dst_q[blk * 32 + lane] = static_cast<int8_t>(qi);
    if (lane == 0) dst_d[blk] = dh;
}

__global__ void __launch_bounds__(256) kv_fp8_decompress_batch_kernel(const uint8_t* __restrict__ src_base,
                                                                      size_t src_stride_bytes,
                                                                      __half* __restrict__ dst_base,
                                                                      size_t dst_stride_elems, size_t n_blocks) {
    const size_t idx4 = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    const size_t blk  = idx4 >> 3;
    if (blk >= n_blocks) return;
    const uint32_t b     = blockIdx.y;
    const uint8_t* src   = src_base + static_cast<size_t>(b) * src_stride_bytes;
    const auto*    src_q = reinterpret_cast<const int8_t*>(src);
    const auto*    src_d = reinterpret_cast<const __half*>(src + n_blocks * kKvBlock);
    __half*        dst   = dst_base + static_cast<size_t>(b) * dst_stride_elems;
    const float    d     = __half2float(src_d[blk]);
    const uint32_t raw   = reinterpret_cast<const uint32_t*>(src_q)[idx4];
    const int8_t*  q     = reinterpret_cast<const int8_t*>(&raw);
    uint2          out;
    __half2*       h2 = reinterpret_cast<__half2*>(&out);
    h2[0]             = __floats2half2_rn(static_cast<float>(q[0]) * d, static_cast<float>(q[1]) * d);
    h2[1]             = __floats2half2_rn(static_cast<float>(q[2]) * d, static_cast<float>(q[3]) * d);
    reinterpret_cast<uint2*>(dst)[idx4] = out;
}

__global__ void __launch_bounds__(256) kv_strided_copy_kernel(uint8_t* __restrict__ dst_base, size_t dst_stride,
                                                              const uint8_t* __restrict__ src_base, size_t src_stride,
                                                              size_t len_bytes, uint32_t batch) {
    const uint32_t b = blockIdx.y;
    if (b >= batch) return;
    uint8_t*       dst = dst_base + static_cast<size_t>(b) * dst_stride;
    const uint8_t* src = src_base + static_cast<size_t>(b) * src_stride;
    const size_t   n16 = len_bytes >> 4;
    for (size_t i = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x; i < n16;
         i += static_cast<size_t>(gridDim.x) * 256) {
        reinterpret_cast<uint4*>(dst)[i] = reinterpret_cast<const uint4*>(src)[i];
    }
    const size_t rem_start = n16 << 4;
    for (size_t i = rem_start + static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x; i < len_bytes;
         i += static_cast<size_t>(gridDim.x) * 256) {
        dst[i] = src[i];
    }
}

template <typename QPtr>
void run_attn_prefill_auto(QPtr q, KvCache kv, int T, int nh, int nhk, int hd, const int32_t* pos, int n_swa,
                           float scale, bool need_ao_f32, float* attn_out, const float* gate, int8_t* out_q,
                           float2* out_ds, cudaStream_t stream, int host_pos, float* scratch) {
    if constexpr (requires {
                      attention_prefill(q, kv, T, nh, nhk, hd, pos, n_swa, scale, attn_out, stream, host_pos, scratch,
                                        gate, out_q, out_ds);
                  }) {
        attention_prefill(q, kv, T, nh, nhk, hd, pos, n_swa, scale, need_ao_f32 ? attn_out : nullptr, stream, host_pos,
                          scratch, gate, out_q, out_ds);
    } else {
        attention_prefill(q, kv, T, nh, nhk, hd, pos, n_swa, scale, attn_out, stream, host_pos, scratch);
        attn_gate_mul(attn_out, gate, T * nh * hd, out_q, out_ds, stream);
    }
}

template <typename QPtr>
void run_attn_decode_auto(QPtr q, const float* gate, KvCache kv, int nh, int nhk, int hd, const int32_t* pos,
                          int n_swa, float scale, float* scratch, bool need_ao_f32, float* attn_out, int8_t* out_q,
                          float2* out_ds, cudaStream_t stream) {
    constexpr bool kHasGatedPrefill = requires {
        attention_prefill(q, kv, 1, nh, nhk, hd, pos, n_swa, scale, attn_out, stream, -1, scratch, gate, out_q,
                          out_ds);
    };
    attention_decode(q, gate, kv, nh, nhk, hd, pos, n_swa, scale, scratch,
                     (kHasGatedPrefill && !need_ao_f32) ? nullptr : attn_out, out_q, out_ds, stream);
}

__global__ void copy_draft_to_seq_dev_kernel(int32_t* __restrict__ seq, const int32_t* __restrict__ draft,
                                             const int32_t* __restrict__ d_pos, int B) {
    const int i = threadIdx.x;
    if (i < B) seq[*d_pos + i] = draft[i];
}

template <class F>
cudaGraphExec_t capture_graph(cudaStream_t stream, F&& enqueue) {
    cudaGraph_t graph = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    try {
        enqueue();
    } catch (...) {
        cudaStreamEndCapture(stream, &graph);
        if (graph) cudaGraphDestroy(graph);
        throw;
    }
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    cudaGraphExec_t   exec = nullptr;
    const cudaError_t err  = cudaGraphInstantiate(&exec, graph, 0);
    cudaGraphDestroy(graph);
    CUDA_CHECK(err);
    return exec;
}

uint64_t kv_layer_bytes(const GlimmerConfig& c, bool is_swa, int max_ctx, int swa_ring, bool kv_q8) {
    const uint64_t cells = static_cast<uint64_t>(is_swa ? swa_ring : max_ctx);
    const uint64_t elems = cells * c.kv_dim();
    if (kv_q8) {
        // K + V int8 + K + V fp16 scales (1 per 32 elems)
        return 2 * (elems + (elems / kKvBlock) * sizeof(__half));
    }
    return 2 * elems * sizeof(__half);
}

uint64_t estimate_scratch_bytes(const GlimmerConfig& c, int chunk, bool is_main) {
    // T=1 step + T=chunk batch buffers + attention scratch + head/sampling on main
    const auto bufs = [&](int T) -> uint64_t {
        const uint64_t t = static_cast<uint64_t>(T);
        uint64_t       b = 0;
        b += t * c.n_embd * 4 * 3;                    // h, xn, proj_out
        b += t * (c.n_embd + (c.n_embd / 32) * 8);    // xn_q8
        b += t * c.q_dim() * 4 * 3;                   // q, gate, attn_out
        b += t * (c.q_dim() + (c.q_dim() / 32) * 8);  // attn_q8
        b += t * c.kv_dim() * 4 * 2;                  // k, v
        b += t * c.n_ff * 4 * 3;                      // ffn_gate, ffn_up, ffn_mid
        b += t * (c.n_ff + (c.n_ff / 32) * 8);        // ffn_q8
        return b;
    };
    uint64_t total = bufs(1) + bufs(std::max(chunk, 1));
    total += attention_scratch_floats(static_cast<int>(c.n_head), static_cast<int>(c.head_dim)) * sizeof(float);
    if (is_main) {
        total += static_cast<uint64_t>(c.n_vocab) * sizeof(float) * 2; // logits + sample copy
        total += 16ull << 20;
    }
    total += 320ull << 20; // CUDA context + cuBLAS workspace margin
    return total;
}

} // namespace

uint32_t Engine::choose_split(const GgufFile& f, const Options& o) const {
    if (o.split == 0) return 0;
    if (o.split > 0) return std::min<uint32_t>(static_cast<uint32_t>(o.split), c_.n_layer);

    int n_dev = 0;
    CUDA_CHECK(cudaGetDeviceCount(&n_dev));

    int cur = 0;
    CUDA_CHECK(cudaGetDevice(&cur));
    CUDA_CHECK(cudaSetDevice(o.dev_main));
    size_t free_main = 0, total_main = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_main, &total_main));
    CUDA_CHECK(cudaSetDevice(cur));

    const uint64_t reserve_bytes = static_cast<uint64_t>(std::max(o.vram_reserve_mb, 256)) << 20;
    const uint64_t budget_main   = free_main > reserve_bytes ? (free_main - reserve_bytes) : 0;

    // Start with output head + scratch on main GPU (+ ~1.95 GiB if DFlash-2 enabled), then pack layers from n_layer-1 down to 0
    uint64_t used_main =
        estimate_weight_bytes(f, c_, c_.n_layer, c_.n_layer, true) + estimate_scratch_bytes(c_, o.chunk, true);
    if (!o.dflash_path.empty()) {
        used_main += 2200ull << 20; // 1.75 GiB DFlash2 weights + 80 MiB SWA KV + ~350 MiB verify/tap/logits_blk scratch
    }

    uint32_t split = c_.n_layer;
    for (int il = static_cast<int>(c_.n_layer) - 1; il >= 0; --il) {
        const uint64_t lw = estimate_weight_bytes(f, c_, static_cast<uint32_t>(il), static_cast<uint32_t>(il + 1), false);
        const uint64_t lk = kv_layer_bytes(c_, c_.is_swa[il] != 0, o.max_ctx, o.swa_ring, o.kv_q8);
        if (used_main + lw + lk <= budget_main) {
            used_main += lw + lk;
            split = static_cast<uint32_t>(il);
        } else {
            break;
        }
    }

    if (split == 0) return 0; // Entire model + KV fits on dev_main alone!
    if (n_dev < 2 || o.dev_early == o.dev_main) {
        throw std::runtime_error(
            strfmt("model + %d ctx does not fit on single GPU %d (free %.2f GiB, needed %u early layers offloaded); "
                   "pass --kv q8 or smaller --ctx",
                   o.max_ctx, o.dev_main, free_main / kGiB, split));
    }

    // Verify early layers [0, split) fit on dev_early
    CUDA_CHECK(cudaSetDevice(o.dev_early));
    size_t free_early = 0, total_early = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_early, &total_early));
    CUDA_CHECK(cudaSetDevice(cur));

    uint64_t need_early = estimate_weight_bytes(f, c_, 0, split, false) + estimate_scratch_bytes(c_, o.chunk, false);
    for (uint32_t il = 0; il < split; ++il) {
        need_early += kv_layer_bytes(c_, c_.is_swa[il] != 0, o.max_ctx, o.swa_ring, o.kv_q8);
    }
    if (need_early + (256ull << 20) > free_early) {
        throw std::runtime_error(
            strfmt("early layers [0..%u) need %.2f GiB on GPU %d (free %.2f GiB); try --kv q8 or lower --vram-reserve",
                   split, need_early / kGiB, o.dev_early, free_early / kGiB));
    }
    return split;
}

Engine::Engine(const GgufFile& f, const GlimmerConfig& c, const Options& o)
    : c_(c),
      max_ctx_(o.max_ctx),
      chunk_(std::max(o.chunk, 1)),
      swa_ring_(o.swa_ring),
      kv_q8_(o.kv_q8),
      ram_cache_fp8_(o.ram_cache_fp8 && !o.kv_q8),
      use_graphs_(o.use_graphs),
      tok_embd_(f, f.tensor("token_embd.weight"), o.io_threads) {
    if (max_ctx_ <= 0) throw std::runtime_error("max_ctx must be > 0");
    if ((swa_ring_ & (swa_ring_ - 1)) != 0 || swa_ring_ < static_cast<int>(c_.n_swa) + chunk_) {
        // Auto-bump swa_ring to next power of 2 >= n_swa + chunk
        int r = 1;
        while (r < static_cast<int>(c_.n_swa) + chunk_) r <<= 1;
        swa_ring_ = r;
    }

    try {
        split_   = choose_split(f, o);
        weights_ = std::make_unique<ModelWeights>(f, c_, o.io_threads, split_, o.dev_early, o.dev_main);

        if (split_ > 0) {
            shards_.resize(2);
            shards_[0].device = o.dev_early;
            shards_[0].first  = 0;
            shards_[0].last   = split_;
            shards_[1].device = o.dev_main;
            shards_[1].first  = split_;
            shards_[1].last   = c_.n_layer;
        } else {
            shards_.resize(1);
            shards_[0].device = o.dev_main;
            shards_[0].first  = 0;
            shards_[0].last   = c_.n_layer;
        }

        // Shared mapped pinned sequence token array (accessible from both GPUs and host)
        CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&h_seq_),
                                 static_cast<size_t>(max_ctx_ + 2) * sizeof(int32_t),
                                 cudaHostAllocMapped | cudaHostAllocPortable));
        CUDA_CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_seq_), h_seq_, 0));

        for (Shard& s : shards_) {
            CUDA_CHECK(cudaSetDevice(s.device));
            CUDA_CHECK(cudaStreamCreateWithFlags(&s.stream, cudaStreamNonBlocking));
            CUDA_CHECK(cudaStreamCreateWithFlags(&s.dma_stream, cudaStreamNonBlocking));
            CUDA_CHECK(cudaEventCreateWithFlags(&s.ev_done, cudaEventDisableTiming));
            for (int b = 0; b < kDmaSlots; ++b) {
                CUDA_CHECK(cudaEventCreateWithFlags(&s.dma_ev[b], cudaEventDisableTiming));
                CUDA_CHECK(cudaEventCreateWithFlags(&s.stage_ev[b], cudaEventDisableTiming));
            }
            s.gemm = std::make_unique<Gemm>(s.stream);

            const uint32_t nl = s.last - s.first;
            s.kv.resize(nl);
            uint32_t n_swa_l = 0;
            for (uint32_t i = 0; i < nl; ++i) {
                if (c_.is_swa[s.first + i] != 0) ++n_swa_l;
            }
            const size_t swa_elems = static_cast<size_t>(swa_ring_) * c_.kv_dim();
            int8_t*      swa_q8_v  = (kv_q8_ && n_swa_l > 0) ? alloc_as<int8_t>(2 * static_cast<size_t>(n_swa_l) * swa_elems) : nullptr;
            __half*      swa_q8_s  = (kv_q8_ && n_swa_l > 0) ? alloc_as<__half>(2 * static_cast<size_t>(n_swa_l) * (swa_elems / kKvBlock)) : nullptr;
            __half*      swa_fp16  = (!kv_q8_ && n_swa_l > 0) ? alloc_as<__half>(2 * static_cast<size_t>(n_swa_l) * swa_elems) : nullptr;
            size_t       swa_idx   = 0;

            for (uint32_t i = 0; i < nl; ++i) {
                const uint32_t il     = s.first + i;
                const bool     is_swa = c_.is_swa[il] != 0;
                const size_t   cells  = static_cast<size_t>(is_swa ? swa_ring_ : max_ctx_);
                const size_t   elems  = cells * c_.kv_dim();
                KvCache&       kv     = s.kv[i];
                kv.q8                 = kv_q8_;
                kv.ring_cap           = is_swa ? swa_ring_ : 0;
                if (kv_q8_) {
                    if (is_swa) {
                        const size_t se = swa_elems / kKvBlock;
                        kv.k            = swa_q8_v + (2 * swa_idx) * swa_elems;
                        kv.v            = swa_q8_v + (2 * swa_idx + 1) * swa_elems;
                        kv.ks           = swa_q8_s + (2 * swa_idx) * se;
                        kv.vs           = swa_q8_s + (2 * swa_idx + 1) * se;
                        ++swa_idx;
                    } else {
                        kv.k  = alloc_as<int8_t>(elems);
                        kv.v  = alloc_as<int8_t>(elems);
                        kv.ks = alloc_as<__half>(elems / kKvBlock);
                        kv.vs = alloc_as<__half>(elems / kKvBlock);
                    }
                    s.kv_bytes += 2 * (elems + (elems / kKvBlock) * sizeof(__half));
                } else {
                    if (is_swa) {
                        kv.k = swa_fp16 + (2 * swa_idx) * swa_elems;
                        kv.v = swa_fp16 + (2 * swa_idx + 1) * swa_elems;
                        ++swa_idx;
                    } else {
                        kv.k = alloc_as<__half>(elems);
                        kv.v = alloc_as<__half>(elems);
                    }
                    s.kv_bytes += 2 * elems * sizeof(__half);
                }
            }
            s.attn_scratch = alloc_f32(attention_scratch_floats(static_cast<int>(c_.n_head), static_cast<int>(c_.head_dim)));
            s.d_pos        = alloc_as<int32_t>(1);
            CUDA_CHECK(cudaMemsetAsync(s.d_pos, 0, sizeof(int32_t), s.stream));

            s.step  = alloc_bufs(1);
            s.batch = alloc_bufs(chunk_);
        }

        // Main shard (last shard: RTX 4090) owns logits, argmax, sampling
        Shard& main = shards_.back();
        CUDA_CHECK(cudaSetDevice(main.device));
        d_n_prompt_     = alloc_as<int32_t>(1);
        d_last_         = alloc_as<int32_t>(1);
        CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&h_last_), sizeof(int32_t), cudaHostAllocDefault));
        logits_         = alloc_f32(c_.n_vocab);
        argmax_v_       = alloc_f32(kArgmaxParts);
        argmax_i_       = alloc_as<int32_t>(kArgmaxParts);
        d_sample_       = alloc_as<SampleParams>(1);
        sample_scratch_ = alloc_as<uint8_t>(sample_scratch_bytes(static_cast<int>(c_.n_vocab), 1));

        // Dual-GPU mapped pinned handoff buffers (1 decode vector + 2 pipelined prefill chunks)
        if (shards_.size() > 1) {
            const size_t step_n  = c_.n_embd;
            const size_t chunk_n = static_cast<size_t>(chunk_) * c_.n_embd;
            CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&h_xfer_), (step_n + 2 * chunk_n) * sizeof(float),
                                     cudaHostAllocMapped | cudaHostAllocPortable));
            CUDA_CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_xfer_), h_xfer_, 0));
            fwd_[0] = d_xfer_ + step_n;
            fwd_[1] = d_xfer_ + step_n + chunk_n;

            CUDA_CHECK(cudaSetDevice(shards_[0].device));
            CUDA_CHECK(cudaEventCreateWithFlags(&ev_step_, cudaEventDisableTiming));
            for (int i = 0; i < 2; ++i) CUDA_CHECK(cudaEventCreateWithFlags(&ev_fwd_w_[i], cudaEventDisableTiming));
            CUDA_CHECK(cudaSetDevice(shards_[1].device));
            for (int i = 0; i < 2; ++i) CUDA_CHECK(cudaEventCreateWithFlags(&ev_fwd_r_[i], cudaEventDisableTiming));
        }

        // Optional DFlash-2 speculative drafter (resident on main GPU)
        std::memset(tap_slot_, -1, sizeof(tap_slot_));
        if (!o.dflash_path.empty()) {
            CUDA_CHECK(cudaSetDevice(main.device));
            dflash_         = std::make_unique<DFlash>(o.dflash_path, main.device, chunk_, o.io_threads);
            const auto& dc  = dflash_->config();
            dflash_n_draft_ = std::clamp(o.dflash_n_draft, 1, dc.block_size - 1);
            n_tap_layers_   = static_cast<int>(dc.target_layers.size());
            for (int k = 0; k < n_tap_layers_; ++k) {
                if (dc.target_layers[k] < 64) tap_slot_[dc.target_layers[k]] = static_cast<int8_t>(k);
            }
            const size_t max_t  = static_cast<size_t>(std::max(chunk_, dc.block_size));
            d_target_feats_     = alloc_f32(max_t * n_tap_layers_ * c_.n_embd);
            logits_blk_         = alloc_f32(static_cast<size_t>(dc.block_size) * c_.n_vocab);
            sample_scratch_blk_ = alloc_as<uint8_t>(sample_scratch_bytes(static_cast<int>(c_.n_vocab), dc.block_size));
            d_draft_ids_        = alloc_as<int32_t>(dc.block_size);
            d_verify_out_       = alloc_as<int32_t>(dc.block_size);
            d_accepted_         = alloc_as<uint8_t>(dc.block_size);
            d_q_ids_            = alloc_as<int32_t>(static_cast<size_t>(dc.block_size) * dc.selector_top_k);
            d_q_probs_          = alloc_f32(static_cast<size_t>(dc.block_size) * dc.selector_top_k);
            d_df_params_        = alloc_as<DFlashStepParams>(1);
            CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&h_draft_ids_), dc.block_size * sizeof(int32_t),
                                     cudaHostAllocDefault));
            CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&h_verify_out_), dc.block_size * sizeof(int32_t),
                                     cudaHostAllocDefault));
            CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&h_accepted_), dc.block_size * sizeof(uint8_t),
                                     cudaHostAllocDefault));
            if (shards_.size() > 1) {
                CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&h_tap_xfer_),
                                         max_t * n_tap_layers_ * c_.n_embd * sizeof(float),
                                         cudaHostAllocMapped | cudaHostAllocPortable));
                CUDA_CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_tap_xfer_), h_tap_xfer_, 0));
            }
        }

        if (o.ram_cache_gb > 0.0) {
            ram_cache_cap_bytes_ = static_cast<uint64_t>(o.ram_cache_gb * kGiB);
            dma_chunk_bytes_     = 8ull << 20; // 8 x 8 MiB = 64 MiB pinned 8-slot DMA ring
            for (int b = 0; b < kDmaSlots; ++b) {
                CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&dma_pin_[b]), dma_chunk_bytes_, cudaHostAllocPortable));
            }
            const size_t ffn_b = static_cast<size_t>(chunk_) * c_.n_ff * sizeof(float);
            if (ffn_b < static_cast<size_t>(kDmaSlots / 2) * dma_chunk_bytes_) {
                for (Shard& s : shards_) {
                    CUDA_CHECK(cudaSetDevice(s.device));
                    s.dma_dev_stage = alloc_as<uint8_t>(kDmaSlots * dma_chunk_bytes_);
                }
            }
            constexpr int kHelpers = 3; // caller + 3 helpers = 4 parallel DDR5 memcpy threads (~55-65 GB/s!)
            dma_workers_.reserve(kHelpers);
            for (int w = 0; w < kHelpers; ++w) {
                const int tid = w + 1;
                dma_workers_.emplace_back([this, tid]() {
                    uint64_t seen = 0;
                    for (;;) {
                        const uint64_t g = dma_work_gen_.load(std::memory_order_acquire);
                        if (g != seen) {
                            seen                   = g;
                            const CopyOp* ops      = dma_ops_;
                            const size_t  n_ops    = dma_ops_count_;
                            const size_t  total    = dma_total_bytes_;
                            constexpr int kThreads = kHelpers + 1;
                            const size_t  b0       = (total * static_cast<size_t>(tid)) / kThreads;
                            const size_t  b1       = (total * static_cast<size_t>(tid + 1)) / kThreads;
                            size_t        cur      = 0;
                            for (size_t i = 0; i < n_ops; ++i) {
                                const size_t next = cur + ops[i].len;
                                if (next > b0 && cur < b1) {
                                    const size_t s = (b0 > cur) ? (b0 - cur) : 0;
                                    const size_t e = (b1 < next) ? (b1 - cur) : ops[i].len;
                                    std::memcpy(ops[i].dst + s, ops[i].src + s, e - s);
                                }
                                cur = next;
                                if (cur >= b1) break;
                            }
                            dma_work_done_.fetch_add(1, std::memory_order_release);
                            continue;
                        }
                        if (dma_stop_.load(std::memory_order_relaxed)) return;
                        if (dma_burst_.load(std::memory_order_acquire)) {
#if defined(_MSC_VER) || defined(__x86_64__) || defined(_M_X64)
                            _mm_pause();
#endif
                            continue;
                        }
                        std::unique_lock<std::mutex> lk(dma_mu_);
                        dma_cv_.wait(lk, [&]() {
                            return dma_stop_.load(std::memory_order_relaxed) ||
                                   dma_burst_.load(std::memory_order_acquire) ||
                                   dma_work_gen_.load(std::memory_order_acquire) != seen;
                        });
                        if (dma_stop_.load(std::memory_order_relaxed)) return;
                    }
                });
            }
        }

        CUDA_CHECK(cudaSetDevice(shards_.back().device));
        reset();
    } catch (...) {
        cleanup();
        throw;
    }
}

void Engine::cleanup() noexcept {
    if (!dma_workers_.empty()) {
        {
            std::lock_guard<std::mutex> lk(dma_mu_);
            dma_stop_.store(true, std::memory_order_release);
            dma_burst_.store(false, std::memory_order_release);
        }
        dma_cv_.notify_all();
        for (std::thread& t : dma_workers_) {
            if (t.joinable()) t.join();
        }
        dma_workers_.clear();
    }
    destroy_graphs();
    dflash_.reset();
    for (int i = 0; i < 2; ++i) {
        if (ev_fwd_w_[i]) {
            cudaEventDestroy(ev_fwd_w_[i]);
            ev_fwd_w_[i] = nullptr;
        }
        if (ev_fwd_r_[i]) {
            cudaEventDestroy(ev_fwd_r_[i]);
            ev_fwd_r_[i] = nullptr;
        }
    }
    for (int b = 0; b < kDmaSlots; ++b) {
        if (dma_pin_[b]) {
            cudaFreeHost(dma_pin_[b]);
            dma_pin_[b] = nullptr;
        }
    }
    if (ev_step_) {
        cudaEventDestroy(ev_step_);
        ev_step_ = nullptr;
    }
    for (Shard& s : shards_) {
        cudaSetDevice(s.device);
        s.gemm.reset();
        for (int b = 0; b < kDmaSlots; ++b) {
            if (s.dma_ev[b]) {
                cudaEventDestroy(s.dma_ev[b]);
                s.dma_ev[b] = nullptr;
            }
            if (s.stage_ev[b]) {
                cudaEventDestroy(s.stage_ev[b]);
                s.stage_ev[b] = nullptr;
            }
        }
        if (s.ev_done) {
            cudaEventDestroy(s.ev_done);
            s.ev_done = nullptr;
        }
        if (s.dma_stream) {
            cudaStreamDestroy(s.dma_stream);
            s.dma_stream = nullptr;
        }
        if (s.stream) {
            cudaStreamDestroy(s.stream);
            s.stream = nullptr;
        }
    }
    if (!shards_.empty()) {
        cudaSetDevice(shards_[0].device);
        if (d_mm_embd_) {
            cudaFree(d_mm_embd_);
            d_mm_embd_ = nullptr;
        }
        if (d_mm_idx_) {
            cudaFree(d_mm_idx_);
            d_mm_idx_ = nullptr;
        }
    }
    for (const auto& [dev, p] : allocs_) {
        if (p) {
            cudaSetDevice(dev);
            cudaFree(p);
        }
    }
    allocs_.clear();
    weights_.reset();
    if (h_tap_xfer_) {
        cudaFreeHost(h_tap_xfer_);
        h_tap_xfer_ = nullptr;
    }
    if (h_draft_ids_) {
        cudaFreeHost(h_draft_ids_);
        h_draft_ids_ = nullptr;
    }
    if (h_verify_out_) {
        cudaFreeHost(h_verify_out_);
        h_verify_out_ = nullptr;
    }
    if (h_accepted_) {
        cudaFreeHost(h_accepted_);
        h_accepted_ = nullptr;
    }
    if (h_last_) {
        cudaFreeHost(h_last_);
        h_last_ = nullptr;
    }
    if (h_xfer_) {
        cudaFreeHost(h_xfer_);
        h_xfer_ = nullptr;
    }
    if (h_seq_) {
        cudaFreeHost(h_seq_);
        h_seq_ = nullptr;
    }
    cudaSetDevice(0);
}

Engine::~Engine() {
    cleanup();
}

void Engine::destroy_graphs() {
    if (g_early_) { cudaGraphExecDestroy(g_early_); g_early_ = nullptr; }
    if (g_main_greedy_) { cudaGraphExecDestroy(g_main_greedy_); g_main_greedy_ = nullptr; }
    if (g_main_sample_) { cudaGraphExecDestroy(g_main_sample_); g_main_sample_ = nullptr; }
    if (g_dflash_greedy_) { cudaGraphExecDestroy(g_dflash_greedy_); g_dflash_greedy_ = nullptr; }
    if (g_dflash_sample_) { cudaGraphExecDestroy(g_dflash_sample_); g_dflash_sample_ = nullptr; }
}

float* Engine::alloc_f32(size_t n) {
    return alloc_as<float>(n);
}

template <typename T>
T* Engine::alloc_as(size_t n) {
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    void* p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)));
    allocs_.emplace_back(dev, p);
    return static_cast<T*>(p);
}

ActQ8 Engine::alloc_q8(size_t n) {
    return {alloc_as<int8_t>(n), alloc_as<float2>(n / 32)};
}

Engine::Buffers Engine::alloc_bufs(int T) {
    const size_t t = static_cast<size_t>(T);
    Buffers      b;
    b.h        = alloc_f32(t * c_.n_embd);
    b.xn       = alloc_f32(t * c_.n_embd);
    b.xn_q8    = alloc_q8(t * c_.n_embd);
    b.q        = alloc_f32(t * c_.q_dim());
    b.k        = alloc_f32(t * c_.kv_dim());
    b.v        = alloc_f32(t * c_.kv_dim());
    b.gate     = alloc_f32(t * c_.q_dim());
    b.attn_out = alloc_f32(t * c_.q_dim());
    b.attn_q8  = alloc_q8(t * c_.q_dim());
    b.proj_out = alloc_f32(t * c_.n_embd);
    b.ffn_gate = alloc_f32(t * c_.n_ff);
    b.ffn_up   = alloc_f32(t * c_.n_ff);
    b.ffn_mid  = alloc_f32(t * c_.n_ff);
    b.ffn_q8   = alloc_q8(t * c_.n_ff);
    return b;
}

uint64_t Engine::kv_bytes(int dev) const {
    uint64_t total = 0;
    for (const Shard& s : shards_) {
        if (s.device == dev) total += s.kv_bytes;
    }
    return total;
}

void Engine::reset() {
    cached_tokens_.clear();
    cached_spans_.clear();
    kv_len_           = 0;
    gpu_swa_floor_    = 0;
    gpu_df_swa_floor_ = 0;
    active_snap_id_   = 0;
    if (dflash_) dflash_->reset();
    for (Shard& s : shards_) {
        CUDA_CHECK(cudaSetDevice(s.device));
        CUDA_CHECK(cudaMemsetAsync(s.d_pos, 0, sizeof(int32_t), s.stream));
    }
    CUDA_CHECK(cudaSetDevice(shards_.back().device));
}

uint8_t* Engine::shard_stage_slot(Shard& s, int slot) const {
    if (s.dma_dev_stage != nullptr) {
        return s.dma_dev_stage + static_cast<size_t>(slot) * dma_chunk_bytes_;
    }
    // Zero-VRAM reuse of transient prefill FFN buffers (each >= 40.9 MiB at chunk=512 >= 8 x 4 MiB)!
    constexpr int kHalfSlots = kDmaSlots / 2;
    uint8_t*      base       = reinterpret_cast<uint8_t*>((slot < kHalfSlots) ? s.batch.ffn_gate : s.batch.ffn_up);
    return base + static_cast<size_t>(slot % kHalfSlots) * dma_chunk_bytes_;
}

void Engine::parallel_memcpy(std::span<const CopyOp> ops, size_t total_bytes) {
    if (ops.empty() || total_bytes == 0) return;
    if (dma_workers_.empty() || total_bytes < (256ull << 10)) {
        for (const CopyOp& op : ops) {
            if (op.len > 0) std::memcpy(op.dst, op.src, op.len);
        }
        return;
    }
    const int kHelpers  = static_cast<int>(dma_workers_.size());
    const int n_threads = kHelpers + 1;
    dma_ops_            = ops.data();
    dma_ops_count_      = ops.size();
    dma_total_bytes_    = total_bytes;
    dma_work_done_.store(0, std::memory_order_relaxed);
    if (dma_burst_.load(std::memory_order_relaxed)) {
        dma_work_gen_.fetch_add(1, std::memory_order_release);
    } else {
        {
            std::lock_guard<std::mutex> lk(dma_mu_);
            dma_work_gen_.fetch_add(1, std::memory_order_release);
        }
        dma_cv_.notify_all();
    }

    const size_t b1  = total_bytes / static_cast<size_t>(n_threads);
    size_t       cur = 0;
    for (const CopyOp& op : ops) {
        const size_t next = cur + op.len;
        if (next > 0 && cur < b1) {
            const size_t e = (b1 < next) ? (b1 - cur) : op.len;
            std::memcpy(op.dst, op.src, e);
        }
        cur = next;
        if (cur >= b1) break;
    }

    while (dma_work_done_.load(std::memory_order_acquire) < kHelpers) {
#if defined(_MSC_VER) || defined(__x86_64__) || defined(_M_X64)
        _mm_pause();
#endif
    }
}

size_t Engine::snapshot_bytes(int kv_len, int df_kv_len, bool fp8, int swa_floor, int df_swa_floor,
                              size_t* out_swa_header_bytes) const {
    const size_t row_val_b = (kv_q8_ || fp8) ? static_cast<size_t>(c_.kv_dim())
                                             : static_cast<size_t>(c_.kv_dim()) * sizeof(__half);
    const size_t row_scl_b = (kv_q8_ || fp8) ? (static_cast<size_t>(c_.kv_dim()) / kKvBlock) * sizeof(__half) : 0;
    const size_t n_swa     = ((kv_len >= swa_ring_) || (swa_floor > 0)) ? static_cast<size_t>(swa_ring_)
                                                                        : static_cast<size_t>(kv_len);
    size_t       swa_bytes = 0;
    size_t       glb_bytes = 0;
    for (const Shard& s : shards_) {
        for (const KvCache& kv : s.kv) {
            if (kv.ring_cap == 0) {
                glb_bytes += 2 * static_cast<size_t>(kv_len) * (row_val_b + row_scl_b);
            } else {
                swa_bytes += 2 * n_swa * (row_val_b + row_scl_b);
            }
        }
    }
    if (dflash_ && df_kv_len > 0) {
        const size_t df_cells = ((df_kv_len >= dflash_->ring_cap()) || (df_swa_floor > 0))
                                    ? static_cast<size_t>(dflash_->ring_cap())
                                    : static_cast<size_t>(df_kv_len);
        const size_t df_elems = df_cells * (dflash_->kv_cell_bytes() / sizeof(__half));
        const size_t df_slice =
            fp8 ? (df_elems + (df_elems / kKvBlock) * sizeof(__half)) : (df_cells * dflash_->kv_cell_bytes());
        swa_bytes += dflash_->kv_caches().size() * 2 * df_slice;
    }
    if (out_swa_header_bytes != nullptr) *out_swa_header_bytes = swa_bytes;
    return swa_bytes + glb_bytes;
}

void Engine::dma_d2h_slices(Shard& s, const std::vector<DmaSlice>& slices, bool host_pinned) {
    if (slices.empty()) return;
    size_t total_bytes = 0;
    for (const DmaSlice& sl : slices) total_bytes += sl.len;
    if (total_bytes == 0) return;

    if (host_pinned) {
        CUDA_CHECK(cudaSetDevice(s.device));
        CUDA_CHECK(cudaEventRecord(s.stage_ev[0], s.stream));
        CUDA_CHECK(cudaStreamWaitEvent(s.dma_stream, s.stage_ev[0], 0));
        size_t i = 0;
        while (i < slices.size()) {
            const size_t   len0       = slices[i].len;
            const uint32_t aid0       = slices[i].arena_id;
            const auto*    src0       = static_cast<const uint8_t*>(slices[i].dev);
            uint8_t*       dst0       = slices[i].host;
            size_t         src_stride = 0;
            size_t         dst_stride = 0;
            size_t         batch      = 1;
            while (aid0 != 0 && len0 <= (16ull << 20) && i + batch < slices.size() &&
                   slices[i + batch].arena_id == aid0 && slices[i + batch].len == len0 &&
                   static_cast<const uint8_t*>(slices[i + batch].dev) >=
                       static_cast<const uint8_t*>(slices[i + batch - 1].dev) + len0 &&
                   slices[i + batch].host >= slices[i + batch - 1].host + len0) {
                const size_t ss = static_cast<size_t>(static_cast<const uint8_t*>(slices[i + batch].dev) -
                                                      static_cast<const uint8_t*>(slices[i + batch - 1].dev));
                const size_t ds = static_cast<size_t>(slices[i + batch].host - slices[i + batch - 1].host);
                if (ss > (64ull << 20) || ds > (64ull << 20)) break;
                if (batch == 1) {
                    src_stride = ss;
                    dst_stride = ds;
                } else if (ss != src_stride || ds != dst_stride) {
                    break;
                }
                ++batch;
            }
            if (len0 > 0) {
                if (batch > 1) {
                    CUDA_CHECK(cudaMemcpy2DAsync(dst0, dst_stride, src0, src_stride, len0, batch,
                                                 cudaMemcpyDeviceToHost, s.dma_stream));
                } else {
                    CUDA_CHECK(cudaMemcpyAsync(dst0, src0, len0, cudaMemcpyDeviceToHost, s.dma_stream));
                }
            }
            i += batch;
        }
        CUDA_CHECK(cudaStreamSynchronize(s.dma_stream));
        return;
    }

    struct BurstScope {
        Engine* e;
        BurstScope(Engine* eng) : e(eng) {
            if (!e->dma_workers_.empty()) {
                {
                    std::lock_guard<std::mutex> lk(e->dma_mu_);
                    e->dma_burst_.store(true, std::memory_order_release);
                }
                e->dma_cv_.notify_all();
            }
        }
        ~BurstScope() {
            if (!e->dma_workers_.empty()) {
                std::lock_guard<std::mutex> lk(e->dma_mu_);
                e->dma_burst_.store(false, std::memory_order_release);
            }
        }
    } burst_guard(this);
    const size_t eff_chunk =
        std::clamp<size_t>(((total_bytes + kDmaSlots - 1) / kDmaSlots) & ~size_t(4095), 512ull << 10, dma_chunk_bytes_);

    CUDA_CHECK(cudaSetDevice(s.device));
    CUDA_CHECK(cudaEventRecord(s.stage_ev[0], s.stream));
    CUDA_CHECK(cudaStreamWaitEvent(s.dma_stream, s.stage_ev[0], 0));

    struct DevGather {
        const uint8_t* src;
        size_t         pin_off;
        size_t         len;
    };
    std::vector<CopyOp>    pend[kDmaSlots];
    std::vector<DevGather> dev_ops;
    size_t                 pend_bytes[kDmaSlots] = {};
    bool                   ev_armed[kDmaSlots]   = {};
    for (int b = 0; b < kDmaSlots; ++b) pend[b].reserve(64);
    dev_ops.reserve(64);
    int    slot    = 0;
    size_t pin_pos = 0;

    auto drain = [&](int b) {
        if (!ev_armed[b]) return;
        CUDA_CHECK(cudaEventSynchronize(s.dma_ev[b]));
        parallel_memcpy(pend[b], pend_bytes[b]);
        pend[b].clear();
        pend_bytes[b] = 0;
        ev_armed[b]   = false;
    };
    auto flush_slot = [&]() {
        if (pin_pos == 0) return;
        if (dev_ops.size() <= 2) {
            for (const DevGather& dg : dev_ops) {
                CUDA_CHECK(cudaMemcpyAsync(dma_pin_[slot] + dg.pin_off, dg.src, dg.len, cudaMemcpyDeviceToHost,
                                           s.dma_stream));
            }
        } else {
            uint8_t* dev_buf = shard_stage_slot(s, slot);
            size_t   i       = 0;
            while (i < dev_ops.size()) {
                const size_t   len0       = dev_ops[i].len;
                const uint8_t* src0       = dev_ops[i].src;
                uint8_t*       dst0       = dev_buf + dev_ops[i].pin_off;
                size_t         src_stride = 0;
                size_t         dst_stride = 0;
                uint32_t       batch      = 1;
                while (i + batch < dev_ops.size() && batch < 65535 && dev_ops[i + batch].len == len0 &&
                       dev_ops[i + batch].src >= src0 && (dev_buf + dev_ops[i + batch].pin_off) >= dst0) {
                    const size_t ss = static_cast<size_t>(dev_ops[i + batch].src - dev_ops[i + batch - 1].src);
                    const size_t ds = dev_ops[i + batch].pin_off - dev_ops[i + batch - 1].pin_off;
                    if (batch == 1) {
                        src_stride = ss;
                        dst_stride = ds;
                    } else if (ss != src_stride || ds != dst_stride) {
                        break;
                    }
                    ++batch;
                }
                const unsigned gx = static_cast<unsigned>(std::min<size_t>((len0 + 4095) / 4096, 1024));
                kv_strided_copy_kernel<<<dim3(std::max(1u, gx), batch), 256, 0, s.stream>>>(
                    dst0, dst_stride, src0, src_stride, len0, batch);
                CUDA_CHECK(cudaGetLastError());
                i += batch;
            }
            CUDA_CHECK(cudaEventRecord(s.stage_ev[slot], s.stream));
            CUDA_CHECK(cudaStreamWaitEvent(s.dma_stream, s.stage_ev[slot], 0));
            CUDA_CHECK(cudaMemcpyAsync(dma_pin_[slot], dev_buf, pin_pos, cudaMemcpyDeviceToHost, s.dma_stream));
        }
        CUDA_CHECK(cudaEventRecord(s.dma_ev[slot], s.dma_stream));
        (void)cudaEventQuery(s.dma_ev[slot]); // force immediate WDDM command submission
        dev_ops.clear();
        ev_armed[slot] = true;
        slot           = (slot + 1) & (kDmaSlots - 1);
        pin_pos        = 0;
        drain(slot);
    };

    for (const DmaSlice& sl : slices) {
        size_t off = 0;
        while (off < sl.len) {
            const size_t aligned = (pin_pos + 15) & ~size_t(15);
            if (pin_pos > 0 && aligned >= eff_chunk) flush_slot();
            pin_pos           = (pin_pos + 15) & ~size_t(15);
            const size_t take = std::min(eff_chunk - pin_pos, sl.len - off);
            dev_ops.push_back({static_cast<const uint8_t*>(sl.dev) + off, pin_pos, take});
            pend[slot].push_back({sl.host + off, dma_pin_[slot] + pin_pos, take});
            pend_bytes[slot] += take;
            pin_pos += take;
            off += take;
            if (pin_pos >= eff_chunk) flush_slot();
        }
    }
    flush_slot();
    for (int b = 0; b < kDmaSlots; ++b) drain((slot + b) & (kDmaSlots - 1));
}

void Engine::dma_h2d_slices(Shard& s, const std::vector<DmaSlice>& slices, bool host_pinned) {
    if (slices.empty()) return;
    size_t total_bytes = 0;
    for (const DmaSlice& sl : slices) total_bytes += sl.len;
    if (total_bytes == 0) return;

    if (host_pinned) {
        CUDA_CHECK(cudaSetDevice(s.device));
        CUDA_CHECK(cudaEventRecord(s.stage_ev[0], s.stream));
        CUDA_CHECK(cudaStreamWaitEvent(s.dma_stream, s.stage_ev[0], 0));
        size_t i = 0;
        while (i < slices.size()) {
            const size_t   len0       = slices[i].len;
            const uint32_t aid0       = slices[i].arena_id;
            auto*          dst0       = static_cast<uint8_t*>(slices[i].dev);
            const auto*    src0       = slices[i].host;
            size_t         dst_stride = 0;
            size_t         src_stride = 0;
            size_t         batch      = 1;
            while (aid0 != 0 && len0 <= (16ull << 20) && i + batch < slices.size() &&
                   slices[i + batch].arena_id == aid0 && slices[i + batch].len == len0 &&
                   static_cast<uint8_t*>(slices[i + batch].dev) >=
                       static_cast<uint8_t*>(slices[i + batch - 1].dev) + len0 &&
                   slices[i + batch].host >= slices[i + batch - 1].host + len0) {
                const size_t ds = static_cast<size_t>(static_cast<uint8_t*>(slices[i + batch].dev) -
                                                      static_cast<uint8_t*>(slices[i + batch - 1].dev));
                const size_t ss = static_cast<size_t>(slices[i + batch].host - slices[i + batch - 1].host);
                if (ds > (64ull << 20) || ss > (64ull << 20)) break;
                if (batch == 1) {
                    dst_stride = ds;
                    src_stride = ss;
                } else if (ds != dst_stride || ss != src_stride) {
                    break;
                }
                ++batch;
            }
            if (len0 > 0) {
                if (batch > 1) {
                    CUDA_CHECK(cudaMemcpy2DAsync(dst0, dst_stride, src0, src_stride, len0, batch,
                                                 cudaMemcpyHostToDevice, s.dma_stream));
                } else {
                    CUDA_CHECK(cudaMemcpyAsync(dst0, src0, len0, cudaMemcpyHostToDevice, s.dma_stream));
                }
            }
            i += batch;
        }
        CUDA_CHECK(cudaEventRecord(s.dma_ev[0], s.dma_stream));
        CUDA_CHECK(cudaStreamWaitEvent(s.stream, s.dma_ev[0], 0));
        CUDA_CHECK(cudaStreamSynchronize(s.dma_stream));
        return;
    }

    struct BurstScope {
        Engine* e;
        BurstScope(Engine* eng) : e(eng) {
            if (!e->dma_workers_.empty()) {
                {
                    std::lock_guard<std::mutex> lk(e->dma_mu_);
                    e->dma_burst_.store(true, std::memory_order_release);
                }
                e->dma_cv_.notify_all();
            }
        }
        ~BurstScope() {
            if (!e->dma_workers_.empty()) {
                std::lock_guard<std::mutex> lk(e->dma_mu_);
                e->dma_burst_.store(false, std::memory_order_release);
            }
        }
    } burst_guard(this);
    const size_t eff_chunk =
        std::clamp<size_t>(((total_bytes + kDmaSlots - 1) / kDmaSlots) & ~size_t(4095), 512ull << 10, dma_chunk_bytes_);

    CUDA_CHECK(cudaSetDevice(s.device));
    CUDA_CHECK(cudaEventRecord(s.stage_ev[0], s.stream));
    CUDA_CHECK(cudaStreamWaitEvent(s.dma_stream, s.stage_ev[0], 0));

    struct DevCopy {
        uint8_t* dst;
        size_t   pin_off;
        size_t   len;
    };
    std::vector<CopyOp>  host_ops;
    std::vector<DevCopy> dev_ops;
    host_ops.reserve(64);
    dev_ops.reserve(64);

    bool   busy_h2d[kDmaSlots]   = {};
    bool   busy_stage[kDmaSlots] = {};
    int    slot                  = 0;
    size_t pin_pos               = 0;
    size_t host_bytes            = 0;

    auto flush_slot = [&]() {
        if (pin_pos == 0) return;
        parallel_memcpy(host_ops, host_bytes);
        if (dev_ops.size() <= 2) {
            for (const DevCopy& dc : dev_ops) {
                CUDA_CHECK(cudaMemcpyAsync(dc.dst, dma_pin_[slot] + dc.pin_off, dc.len, cudaMemcpyHostToDevice,
                                           s.dma_stream));
            }
            CUDA_CHECK(cudaEventRecord(s.dma_ev[slot], s.dma_stream));
            (void)cudaEventQuery(s.dma_ev[slot]); // force immediate WDDM command submission
            busy_h2d[slot] = true;
        } else {
            uint8_t* dev_buf = shard_stage_slot(s, slot);
            CUDA_CHECK(cudaMemcpyAsync(dev_buf, dma_pin_[slot], pin_pos, cudaMemcpyHostToDevice, s.dma_stream));
            CUDA_CHECK(cudaEventRecord(s.dma_ev[slot], s.dma_stream));
            (void)cudaEventQuery(s.dma_ev[slot]);
            busy_h2d[slot] = true;

            CUDA_CHECK(cudaStreamWaitEvent(s.stream, s.dma_ev[slot], 0));
            size_t i = 0;
            while (i < dev_ops.size()) {
                const size_t   len0       = dev_ops[i].len;
                uint8_t*       dst0       = dev_ops[i].dst;
                const uint8_t* src0       = dev_buf + dev_ops[i].pin_off;
                size_t         dst_stride = 0;
                size_t         src_stride = 0;
                uint32_t       batch      = 1;
                while (i + batch < dev_ops.size() && batch < 65535 && dev_ops[i + batch].len == len0 &&
                       dev_ops[i + batch].dst >= dst0 && (dev_buf + dev_ops[i + batch].pin_off) >= src0) {
                    const size_t ds = static_cast<size_t>(dev_ops[i + batch].dst - dev_ops[i + batch - 1].dst);
                    const size_t ss = dev_ops[i + batch].pin_off - dev_ops[i + batch - 1].pin_off;
                    if (batch == 1) {
                        dst_stride = ds;
                        src_stride = ss;
                    } else if (ds != dst_stride || ss != src_stride) {
                        break;
                    }
                    ++batch;
                }
                const unsigned gx = static_cast<unsigned>(std::min<size_t>((len0 + 4095) / 4096, 1024));
                kv_strided_copy_kernel<<<dim3(std::max(1u, gx), batch), 256, 0, s.stream>>>(
                    dst0, dst_stride, src0, src_stride, len0, batch);
                CUDA_CHECK(cudaGetLastError());
                i += batch;
            }
            CUDA_CHECK(cudaEventRecord(s.stage_ev[slot], s.stream));
            (void)cudaEventQuery(s.stage_ev[slot]);
            busy_stage[slot] = true;
        }
        host_ops.clear();
        dev_ops.clear();
        host_bytes = 0;
        pin_pos    = 0;
        slot       = (slot + 1) & (kDmaSlots - 1);
    };

    for (const DmaSlice& sl : slices) {
        size_t off = 0;
        while (off < sl.len) {
            size_t aligned = (pin_pos + 15) & ~size_t(15);
            if (pin_pos > 0 && aligned >= eff_chunk) {
                flush_slot();
                aligned = 0;
            }
            if (pin_pos == 0) {
                if (busy_h2d[slot]) {
                    CUDA_CHECK(cudaEventSynchronize(s.dma_ev[slot]));
                    busy_h2d[slot] = false;
                }
                if (busy_stage[slot]) {
                    CUDA_CHECK(cudaStreamWaitEvent(s.dma_stream, s.stage_ev[slot], 0));
                    busy_stage[slot] = false;
                }
            }
            pin_pos           = aligned;
            const size_t take = std::min(eff_chunk - pin_pos, sl.len - off);
            host_ops.push_back({dma_pin_[slot] + pin_pos, sl.host + off, take});
            dev_ops.push_back({static_cast<uint8_t*>(sl.dev) + off, pin_pos, take});
            host_bytes += take;
            pin_pos += take;
            off += take;
            if (pin_pos >= eff_chunk) flush_slot();
        }
    }
    flush_slot();
    CUDA_CHECK(cudaStreamSynchronize(s.dma_stream));
    CUDA_CHECK(cudaStreamSynchronize(s.stream));
}

void Engine::dma_d2h_fp8_slices(Shard& s, const std::vector<Fp8DmaSlice>& slices, bool host_pinned) {
    if (slices.empty()) return;
    constexpr size_t kBlkBytes   = kKvBlock + sizeof(__half); // 34 B per 32 FP16 elements
    size_t           total_bytes = 0;
    for (const Fp8DmaSlice& sl : slices) total_bytes += sl.n_blocks * kBlkBytes;
    if (total_bytes == 0) return;

    if (host_pinned) {
        CUDA_CHECK(cudaSetDevice(s.device));
        struct DirectCompOp {
            const __half* src;
            uint8_t*      host_q;
            uint8_t*      host_d;
            size_t        pin_off;
            size_t        n_blocks;
        };
        std::vector<DirectCompOp> ops;
        ops.reserve(128);
        bool   busy_d2h[kDmaSlots] = {};
        int    slot                = 0;
        size_t pin_pos             = 0;

        auto flush_direct = [&]() {
            if (pin_pos == 0) return;
            uint8_t* dev_buf = shard_stage_slot(s, slot);
            size_t   i       = 0;
            while (i < ops.size()) {
                const size_t  nb0      = ops[i].n_blocks;
                const size_t  qb       = nb0 * kKvBlock;
                const size_t  db       = nb0 * sizeof(__half);
                const __half* src0     = ops[i].src;
                uint8_t*      dst0     = dev_buf + ops[i].pin_off;
                uint8_t*      hq0      = ops[i].host_q;
                uint8_t*      hd0      = ops[i].host_d;
                size_t        s_stride = 0, p_stride = 0, hq_stride = 0, hd_stride = 0;
                uint32_t      batch    = 1;
                while (i + batch < ops.size() && batch < 65535 && ops[i + batch].n_blocks == nb0 &&
                       ops[i + batch].src >= ops[i + batch - 1].src + nb0 * kKvBlock &&
                       ops[i + batch].pin_off >= ops[i + batch - 1].pin_off + qb + db &&
                       ops[i + batch].host_q >= ops[i + batch - 1].host_q + qb &&
                       ops[i + batch].host_d >= ops[i + batch - 1].host_d + db) {
                    const size_t ss = static_cast<size_t>(ops[i + batch].src - ops[i + batch - 1].src);
                    const size_t ps = ops[i + batch].pin_off - ops[i + batch - 1].pin_off;
                    const size_t qs = static_cast<size_t>(ops[i + batch].host_q - ops[i + batch - 1].host_q);
                    const size_t ds = static_cast<size_t>(ops[i + batch].host_d - ops[i + batch - 1].host_d);
                    if (batch == 1) {
                        s_stride  = ss;
                        p_stride  = ps;
                        hq_stride = qs;
                        hd_stride = ds;
                    } else if (ss != s_stride || ps != p_stride || qs != hq_stride || ds != hd_stride) {
                        break;
                    }
                    ++batch;
                }
                const unsigned grid = static_cast<unsigned>((nb0 + 7) / 8);
                kv_fp8_compress_batch_kernel<<<dim3(grid, batch), 256, 0, s.stream>>>(src0, s_stride, dst0, p_stride,
                                                                                      nb0);
                CUDA_CHECK(cudaGetLastError());
                i += batch;
            }
            CUDA_CHECK(cudaEventRecord(s.stage_ev[slot], s.stream));
            CUDA_CHECK(cudaStreamWaitEvent(s.dma_stream, s.stage_ev[slot], 0));
            i = 0;
            while (i < ops.size()) {
                const size_t nb0       = ops[i].n_blocks;
                const size_t qb        = nb0 * kKvBlock;
                const size_t db        = nb0 * sizeof(__half);
                uint8_t*     src0      = dev_buf + ops[i].pin_off;
                uint8_t*     hq0       = ops[i].host_q;
                uint8_t*     hd0       = ops[i].host_d;
                size_t       p_stride  = 0, hq_stride = 0, hd_stride = 0;
                size_t       batch     = 1;
                while (qb <= (16ull << 20) && i + batch < ops.size() && ops[i + batch].n_blocks == nb0 &&
                       ops[i + batch].pin_off >= ops[i + batch - 1].pin_off + qb + db &&
                       ops[i + batch].host_q >= ops[i + batch - 1].host_q + qb &&
                       ops[i + batch].host_d >= ops[i + batch - 1].host_d + db) {
                    const size_t ps = ops[i + batch].pin_off - ops[i + batch - 1].pin_off;
                    const size_t qs = static_cast<size_t>(ops[i + batch].host_q - ops[i + batch - 1].host_q);
                    const size_t ds = static_cast<size_t>(ops[i + batch].host_d - ops[i + batch - 1].host_d);
                    if (ps > (64ull << 20) || qs > (64ull << 20) || ds > (64ull << 20)) break;
                    if (batch == 1) {
                        p_stride  = ps;
                        hq_stride = qs;
                        hd_stride = ds;
                    } else if (ps != p_stride || qs != hq_stride || ds != hd_stride) {
                        break;
                    }
                    ++batch;
                }
                if (batch > 1) {
                    CUDA_CHECK(cudaMemcpy2DAsync(hq0, hq_stride, src0, p_stride, qb, batch, cudaMemcpyDeviceToHost,
                                                 s.dma_stream));
                    CUDA_CHECK(cudaMemcpy2DAsync(hd0, hd_stride, src0 + qb, p_stride, db, batch, cudaMemcpyDeviceToHost,
                                                 s.dma_stream));
                } else {
                    CUDA_CHECK(cudaMemcpyAsync(hq0, src0, qb, cudaMemcpyDeviceToHost, s.dma_stream));
                    CUDA_CHECK(cudaMemcpyAsync(hd0, src0 + qb, db, cudaMemcpyDeviceToHost, s.dma_stream));
                }
                i += batch;
            }
            CUDA_CHECK(cudaEventRecord(s.dma_ev[slot], s.dma_stream));
            busy_d2h[slot] = true;
            ops.clear();
            pin_pos = 0;
            slot    = (slot + 1) & (kDmaSlots - 1);
        };

        for (const Fp8DmaSlice& sl : slices) {
            size_t blk_off = 0;
            while (blk_off < sl.n_blocks) {
                size_t aligned = (pin_pos + 15) & ~size_t(15);
                if (pin_pos > 0 && aligned + 8 * kBlkBytes > dma_chunk_bytes_) {
                    flush_direct();
                    aligned = 0;
                }
                if (pin_pos == 0 && busy_d2h[slot]) {
                    CUDA_CHECK(cudaStreamWaitEvent(s.stream, s.dma_ev[slot], 0));
                    busy_d2h[slot] = false;
                }
                pin_pos            = aligned;
                const size_t avail = dma_chunk_bytes_ - pin_pos;
                size_t       max_b = (avail / kBlkBytes) & ~size_t(7);
                if (max_b == 0) max_b = avail / kBlkBytes;
                const size_t take_blk = std::min(max_b, sl.n_blocks - blk_off);
                const size_t qb       = take_blk * kKvBlock;
                const size_t db       = take_blk * sizeof(__half);
                ops.push_back({sl.dev + blk_off * kKvBlock, sl.host_q + blk_off * kKvBlock,
                               sl.host_d + blk_off * sizeof(__half), pin_pos, take_blk});
                pin_pos += qb + db;
                blk_off += take_blk;
                if (((pin_pos + 15) & ~size_t(15)) + 8 * kBlkBytes > dma_chunk_bytes_) flush_direct();
            }
        }
        flush_direct();
        CUDA_CHECK(cudaStreamSynchronize(s.dma_stream));
        CUDA_CHECK(cudaStreamSynchronize(s.stream));
        return;
    }

    struct BurstScope {
        Engine* e;
        BurstScope(Engine* eng) : e(eng) {
            if (!e->dma_workers_.empty()) {
                {
                    std::lock_guard<std::mutex> lk(e->dma_mu_);
                    e->dma_burst_.store(true, std::memory_order_release);
                }
                e->dma_cv_.notify_all();
            }
        }
        ~BurstScope() {
            if (!e->dma_workers_.empty()) {
                std::lock_guard<std::mutex> lk(e->dma_mu_);
                e->dma_burst_.store(false, std::memory_order_release);
            }
        }
    } burst_guard(this);
    const size_t eff_chunk =
        std::clamp<size_t>(((total_bytes + kDmaSlots - 1) / kDmaSlots) & ~size_t(4095), 512ull << 10, dma_chunk_bytes_);

    CUDA_CHECK(cudaSetDevice(s.device));

    struct CompOp {
        const __half* src;
        size_t        pin_off;
        size_t        n_blocks;
    };
    std::vector<CopyOp> pend[kDmaSlots];
    std::vector<CompOp> comp_ops;
    size_t              pend_bytes[kDmaSlots] = {};
    bool                ev_armed[kDmaSlots]   = {};
    for (int b = 0; b < kDmaSlots; ++b) pend[b].reserve(128);
    comp_ops.reserve(64);
    int    slot    = 0;
    size_t pin_pos = 0;

    auto drain = [&](int b) {
        if (!ev_armed[b]) return;
        CUDA_CHECK(cudaEventSynchronize(s.dma_ev[b]));
        parallel_memcpy(pend[b], pend_bytes[b]);
        pend[b].clear();
        pend_bytes[b] = 0;
        ev_armed[b]   = false;
    };
    auto flush_slot = [&]() {
        if (pin_pos == 0) return;
        uint8_t* dev_buf = shard_stage_slot(s, slot);
        size_t   i       = 0;
        while (i < comp_ops.size()) {
            const size_t  nb0        = comp_ops[i].n_blocks;
            const __half* src0       = comp_ops[i].src;
            uint8_t*      dst0       = dev_buf + comp_ops[i].pin_off;
            size_t        src_stride = 0;
            size_t        dst_stride = 0;
            uint32_t      batch      = 1;
            while (i + batch < comp_ops.size() && batch < 65535 && comp_ops[i + batch].n_blocks == nb0 &&
                   comp_ops[i + batch].src >= src0 && comp_ops[i + batch].pin_off >= comp_ops[i + batch - 1].pin_off) {
                const size_t ss = static_cast<size_t>(comp_ops[i + batch].src - comp_ops[i + batch - 1].src);
                const size_t ds = comp_ops[i + batch].pin_off - comp_ops[i + batch - 1].pin_off;
                if (batch == 1) {
                    src_stride = ss;
                    dst_stride = ds;
                } else if (ss != src_stride || ds != dst_stride) {
                    break;
                }
                ++batch;
            }
            const unsigned grid = static_cast<unsigned>((nb0 + 7) / 8);
            kv_fp8_compress_batch_kernel<<<dim3(grid, batch), 256, 0, s.stream>>>(src0, src_stride, dst0, dst_stride,
                                                                                  nb0);
            CUDA_CHECK(cudaGetLastError());
            i += batch;
        }
        comp_ops.clear();
        CUDA_CHECK(cudaEventRecord(s.stage_ev[slot], s.stream));
        CUDA_CHECK(cudaStreamWaitEvent(s.dma_stream, s.stage_ev[slot], 0));
        CUDA_CHECK(cudaMemcpyAsync(dma_pin_[slot], dev_buf, pin_pos, cudaMemcpyDeviceToHost, s.dma_stream));
        CUDA_CHECK(cudaEventRecord(s.dma_ev[slot], s.dma_stream));
        (void)cudaEventQuery(s.dma_ev[slot]); // force immediate WDDM command submission
        ev_armed[slot] = true;
        slot           = (slot + 1) & (kDmaSlots - 1);
        pin_pos        = 0;
        drain(slot);
    };

    for (const Fp8DmaSlice& sl : slices) {
        size_t blk_off = 0;
        while (blk_off < sl.n_blocks) {
            pin_pos = (pin_pos + 15) & ~size_t(15);
            if (pin_pos + 8 * kBlkBytes > eff_chunk) flush_slot();
            const size_t avail   = eff_chunk - pin_pos;
            size_t       max_blk = (avail / kBlkBytes) & ~size_t(7);
            if (max_blk == 0) max_blk = avail / kBlkBytes;
            const size_t take_blk = std::min(max_blk, sl.n_blocks - blk_off);
            const size_t q_b      = take_blk * kKvBlock;
            const size_t d_b      = take_blk * sizeof(__half);

            comp_ops.push_back({sl.dev + blk_off * kKvBlock, pin_pos, take_blk});
            pend[slot].push_back({sl.host_q + blk_off * kKvBlock, dma_pin_[slot] + pin_pos, q_b});
            pend[slot].push_back({sl.host_d + blk_off * sizeof(__half), dma_pin_[slot] + pin_pos + q_b, d_b});
            pend_bytes[slot] += q_b + d_b;
            pin_pos += q_b + d_b;
            blk_off += take_blk;
            if (((pin_pos + 15) & ~size_t(15)) + 8 * kBlkBytes > eff_chunk) flush_slot();
        }
    }
    flush_slot();
    for (int b = 0; b < kDmaSlots; ++b) drain((slot + b) & (kDmaSlots - 1));
}

void Engine::dma_h2d_fp8_slices(Shard& s, const std::vector<Fp8DmaSlice>& slices, bool host_pinned) {
    if (slices.empty()) return;
    constexpr size_t kBlkBytes   = kKvBlock + sizeof(__half); // 34 B per 32 FP16 elements
    size_t           total_bytes = 0;
    for (const Fp8DmaSlice& sl : slices) total_bytes += sl.n_blocks * kBlkBytes;
    if (total_bytes == 0) return;

    if (host_pinned) {
        CUDA_CHECK(cudaSetDevice(s.device));
        CUDA_CHECK(cudaEventRecord(s.stage_ev[0], s.stream));
        CUDA_CHECK(cudaStreamWaitEvent(s.dma_stream, s.stage_ev[0], 0));
        struct DirectDecompOp {
            __half*        dst;
            const uint8_t* host_q;
            const uint8_t* host_d;
            size_t         pin_off;
            size_t         n_blocks;
        };
        std::vector<DirectDecompOp> ops;
        ops.reserve(128);
        bool   busy_decomp[kDmaSlots] = {};
        int    slot                   = 0;
        size_t pin_pos                = 0;

        auto flush_direct = [&]() {
            if (pin_pos == 0) return;
            uint8_t* dev_buf = shard_stage_slot(s, slot);
            size_t   i       = 0;
            while (i < ops.size()) {
                const size_t   nb0       = ops[i].n_blocks;
                const size_t   qb        = nb0 * kKvBlock;
                const size_t   db        = nb0 * sizeof(__half);
                uint8_t*       dst0      = dev_buf + ops[i].pin_off;
                const uint8_t* hq0       = ops[i].host_q;
                const uint8_t* hd0       = ops[i].host_d;
                size_t         p_stride  = 0, hq_stride = 0, hd_stride = 0;
                size_t         batch     = 1;
                while (qb <= (16ull << 20) && i + batch < ops.size() && ops[i + batch].n_blocks == nb0 &&
                       ops[i + batch].pin_off >= ops[i + batch - 1].pin_off + qb + db &&
                       ops[i + batch].host_q >= ops[i + batch - 1].host_q + qb &&
                       ops[i + batch].host_d >= ops[i + batch - 1].host_d + db) {
                    const size_t ps = ops[i + batch].pin_off - ops[i + batch - 1].pin_off;
                    const size_t qs = static_cast<size_t>(ops[i + batch].host_q - ops[i + batch - 1].host_q);
                    const size_t ds = static_cast<size_t>(ops[i + batch].host_d - ops[i + batch - 1].host_d);
                    if (ps > (64ull << 20) || qs > (64ull << 20) || ds > (64ull << 20)) break;
                    if (batch == 1) {
                        p_stride  = ps;
                        hq_stride = qs;
                        hd_stride = ds;
                    } else if (ps != p_stride || qs != hq_stride || ds != hd_stride) {
                        break;
                    }
                    ++batch;
                }
                if (batch > 1) {
                    CUDA_CHECK(cudaMemcpy2DAsync(dst0, p_stride, hq0, hq_stride, qb, batch, cudaMemcpyHostToDevice,
                                                 s.dma_stream));
                    CUDA_CHECK(cudaMemcpy2DAsync(dst0 + qb, p_stride, hd0, hd_stride, db, batch, cudaMemcpyHostToDevice,
                                                 s.dma_stream));
                } else {
                    CUDA_CHECK(cudaMemcpyAsync(dst0, hq0, qb, cudaMemcpyHostToDevice, s.dma_stream));
                    CUDA_CHECK(cudaMemcpyAsync(dst0 + qb, hd0, db, cudaMemcpyHostToDevice, s.dma_stream));
                }
                i += batch;
            }
            CUDA_CHECK(cudaEventRecord(s.dma_ev[slot], s.dma_stream));
            CUDA_CHECK(cudaStreamWaitEvent(s.stream, s.dma_ev[slot], 0));
            i = 0;
            while (i < ops.size()) {
                const size_t   nb0      = ops[i].n_blocks;
                const size_t   qb       = nb0 * kKvBlock;
                const size_t   db       = nb0 * sizeof(__half);
                const uint8_t* src0     = dev_buf + ops[i].pin_off;
                __half*        dst0     = ops[i].dst;
                size_t         p_stride = 0, d_stride = 0;
                uint32_t       batch    = 1;
                while (i + batch < ops.size() && batch < 65535 && ops[i + batch].n_blocks == nb0 &&
                       ops[i + batch].dst >= ops[i + batch - 1].dst + nb0 * kKvBlock &&
                       ops[i + batch].pin_off >= ops[i + batch - 1].pin_off + qb + db) {
                    const size_t ps = ops[i + batch].pin_off - ops[i + batch - 1].pin_off;
                    const size_t ds = static_cast<size_t>(ops[i + batch].dst - ops[i + batch - 1].dst);
                    if (batch == 1) {
                        p_stride = ps;
                        d_stride = ds;
                    } else if (ps != p_stride || ds != d_stride) {
                        break;
                    }
                    ++batch;
                }
                const unsigned grid = static_cast<unsigned>((nb0 * 8 + 255) / 256);
                kv_fp8_decompress_batch_kernel<<<dim3(grid, batch), 256, 0, s.stream>>>(src0, p_stride, dst0, d_stride,
                                                                                        nb0);
                CUDA_CHECK(cudaGetLastError());
                i += batch;
            }
            CUDA_CHECK(cudaEventRecord(s.stage_ev[slot], s.stream));
            busy_decomp[slot] = true;
            ops.clear();
            pin_pos = 0;
            slot    = (slot + 1) & (kDmaSlots - 1);
        };

        for (const Fp8DmaSlice& sl : slices) {
            size_t blk_off = 0;
            while (blk_off < sl.n_blocks) {
                size_t aligned = (pin_pos + 15) & ~size_t(15);
                if (pin_pos > 0 && aligned + 8 * kBlkBytes > dma_chunk_bytes_) {
                    flush_direct();
                    aligned = 0;
                }
                if (pin_pos == 0 && busy_decomp[slot]) {
                    CUDA_CHECK(cudaStreamWaitEvent(s.dma_stream, s.stage_ev[slot], 0));
                    busy_decomp[slot] = false;
                }
                pin_pos            = aligned;
                const size_t avail = dma_chunk_bytes_ - pin_pos;
                size_t       max_b = (avail / kBlkBytes) & ~size_t(7);
                if (max_b == 0) max_b = avail / kBlkBytes;
                const size_t take_blk = std::min(max_b, sl.n_blocks - blk_off);
                const size_t qb       = take_blk * kKvBlock;
                const size_t db       = take_blk * sizeof(__half);
                ops.push_back({sl.dev + blk_off * kKvBlock, sl.host_q + blk_off * kKvBlock,
                               sl.host_d + blk_off * sizeof(__half), pin_pos, take_blk});
                pin_pos += qb + db;
                blk_off += take_blk;
                if (((pin_pos + 15) & ~size_t(15)) + 8 * kBlkBytes > dma_chunk_bytes_) flush_direct();
            }
        }
        flush_direct();
        CUDA_CHECK(cudaStreamSynchronize(s.dma_stream));
        CUDA_CHECK(cudaStreamSynchronize(s.stream));
        return;
    }

    struct BurstScope {
        Engine* e;
        BurstScope(Engine* eng) : e(eng) {
            if (!e->dma_workers_.empty()) {
                {
                    std::lock_guard<std::mutex> lk(e->dma_mu_);
                    e->dma_burst_.store(true, std::memory_order_release);
                }
                e->dma_cv_.notify_all();
            }
        }
        ~BurstScope() {
            if (!e->dma_workers_.empty()) {
                std::lock_guard<std::mutex> lk(e->dma_mu_);
                e->dma_burst_.store(false, std::memory_order_release);
            }
        }
    } burst_guard(this);
    const size_t eff_chunk =
        std::clamp<size_t>(((total_bytes + kDmaSlots - 1) / kDmaSlots) & ~size_t(4095), 512ull << 10, dma_chunk_bytes_);

    CUDA_CHECK(cudaSetDevice(s.device));
    CUDA_CHECK(cudaEventRecord(s.stage_ev[0], s.stream));
    CUDA_CHECK(cudaStreamWaitEvent(s.dma_stream, s.stage_ev[0], 0));

    struct DecompOp {
        __half* dst;
        size_t  pin_off;
        size_t  n_blocks;
    };
    std::vector<CopyOp>   host_ops;
    std::vector<DecompOp> decomp_ops;
    host_ops.reserve(128);
    decomp_ops.reserve(64);

    bool   busy_h2d[kDmaSlots]    = {};
    bool   busy_decomp[kDmaSlots] = {};
    int    slot                   = 0;
    size_t pin_pos                = 0;
    size_t host_bytes             = 0;

    auto flush_slot = [&]() {
        if (pin_pos == 0) return;
        parallel_memcpy(host_ops, host_bytes);
        uint8_t* dev_buf = shard_stage_slot(s, slot);
        // Overlap PCIe Copy Engine (s.dma_stream) with SM Decompress Engine (s.stream)!
        CUDA_CHECK(cudaMemcpyAsync(dev_buf, dma_pin_[slot], pin_pos, cudaMemcpyHostToDevice, s.dma_stream));
        CUDA_CHECK(cudaEventRecord(s.dma_ev[slot], s.dma_stream));
        (void)cudaEventQuery(s.dma_ev[slot]); // force immediate WDDM command submission
        busy_h2d[slot] = true;

        CUDA_CHECK(cudaStreamWaitEvent(s.stream, s.dma_ev[slot], 0));
        size_t i = 0;
        while (i < decomp_ops.size()) {
            const size_t   nb0        = decomp_ops[i].n_blocks;
            const uint8_t* src0       = dev_buf + decomp_ops[i].pin_off;
            __half*        dst0       = decomp_ops[i].dst;
            size_t         src_stride = 0;
            size_t         dst_stride = 0;
            uint32_t       batch      = 1;
            while (i + batch < decomp_ops.size() && batch < 65535 && decomp_ops[i + batch].n_blocks == nb0 &&
                   decomp_ops[i + batch].dst >= dst0 &&
                   decomp_ops[i + batch].pin_off >= decomp_ops[i + batch - 1].pin_off) {
                const size_t ss = decomp_ops[i + batch].pin_off - decomp_ops[i + batch - 1].pin_off;
                const size_t ds = static_cast<size_t>(decomp_ops[i + batch].dst - decomp_ops[i + batch - 1].dst);
                if (batch == 1) {
                    src_stride = ss;
                    dst_stride = ds;
                } else if (ss != src_stride || ds != dst_stride) {
                    break;
                }
                ++batch;
            }
            const unsigned grid = static_cast<unsigned>((nb0 * 8 + 255) / 256);
            kv_fp8_decompress_batch_kernel<<<dim3(grid, batch), 256, 0, s.stream>>>(src0, src_stride, dst0, dst_stride,
                                                                                    nb0);
            CUDA_CHECK(cudaGetLastError());
            i += batch;
        }
        CUDA_CHECK(cudaEventRecord(s.stage_ev[slot], s.stream));
        (void)cudaEventQuery(s.stage_ev[slot]);
        busy_decomp[slot] = true;

        host_ops.clear();
        decomp_ops.clear();
        host_bytes = 0;
        pin_pos    = 0;
        slot       = (slot + 1) & (kDmaSlots - 1);
    };

    for (const Fp8DmaSlice& sl : slices) {
        size_t blk_off = 0;
        while (blk_off < sl.n_blocks) {
            size_t aligned_pos = (pin_pos + 15) & ~size_t(15);
            if (pin_pos > 0 && aligned_pos + 8 * kBlkBytes > eff_chunk) {
                flush_slot();
                aligned_pos = 0;
            }
            if (pin_pos == 0) {
                if (busy_h2d[slot]) {
                    CUDA_CHECK(cudaEventSynchronize(s.dma_ev[slot]));
                    busy_h2d[slot] = false;
                }
                if (busy_decomp[slot]) {
                    CUDA_CHECK(cudaStreamWaitEvent(s.dma_stream, s.stage_ev[slot], 0));
                    busy_decomp[slot] = false;
                }
            }
            pin_pos            = aligned_pos;
            const size_t avail = eff_chunk - pin_pos;
            size_t       max_b = (avail / kBlkBytes) & ~size_t(7);
            if (max_b == 0) max_b = avail / kBlkBytes;
            const size_t take_blk = std::min(max_b, sl.n_blocks - blk_off);
            const size_t q_b      = take_blk * kKvBlock;
            const size_t d_b      = take_blk * sizeof(__half);

            host_ops.push_back({dma_pin_[slot] + pin_pos, sl.host_q + blk_off * kKvBlock, q_b});
            host_ops.push_back({dma_pin_[slot] + pin_pos + q_b, sl.host_d + blk_off * sizeof(__half), d_b});
            decomp_ops.push_back({sl.dev + blk_off * kKvBlock, pin_pos, take_blk});
            host_bytes += q_b + d_b;
            pin_pos += q_b + d_b;
            blk_off += take_blk;
            if (((pin_pos + 15) & ~size_t(15)) + 8 * kBlkBytes > eff_chunk) flush_slot();
        }
    }
    flush_slot();
    CUDA_CHECK(cudaStreamSynchronize(s.dma_stream));
    CUDA_CHECK(cudaStreamSynchronize(s.stream));
}

void Engine::evict_ram_cache_to(uint64_t target_bytes, uint64_t protect_id1, uint64_t protect_id2) {
    while (ram_cache_used_bytes_ > target_bytes && !ram_cache_.empty()) {
        size_t   victim = SIZE_MAX;
        uint64_t oldest = UINT64_MAX;
        for (size_t i = 0; i < ram_cache_.size(); ++i) {
            if (ram_cache_[i].id == protect_id1 || ram_cache_[i].id == protect_id2) continue;
            if (ram_cache_[i].last_used < oldest) {
                oldest = ram_cache_[i].last_used;
                victim = i;
            }
        }
        if (victim == SIZE_MAX) break;
        ram_cache_used_bytes_ -= ram_cache_[victim].data.capacity();
        ram_cache_.erase(ram_cache_.begin() + static_cast<ptrdiff_t>(victim));
    }
}

void Engine::save_gpu_to_ram_cache(uint64_t protect_id) {
    if (ram_cache_cap_bytes_ == 0 || kv_len_ < 64) return;
    const int    df_len        = dflash_ ? dflash_->kv_len() : 0;
    const int    df_ring       = dflash_ ? dflash_->ring_cap() : 0;
    const bool   use_fp8       = ram_cache_fp8_ && !kv_q8_;
    const int    eff_swa_floor = std::max(gpu_swa_floor_, std::max(0, kv_len_ - swa_ring_));
    const int    eff_df_floor  = (dflash_ && df_len > 0) ? std::max(gpu_df_swa_floor_, std::max(0, df_len - df_ring)) : 0;
    size_t       swa_hdr_bytes = 0;
    const size_t need          = snapshot_bytes(kv_len_, df_len, use_fp8, eff_swa_floor, eff_df_floor, &swa_hdr_bytes);
    if (need > ram_cache_cap_bytes_) return;

    const auto t0 = std::chrono::steady_clock::now();

    // Fast path: reuse active_snap_id_ in-place WITHOUT releasing already-faulted physical RAM pages!
    KvSnapshot* dst              = nullptr;
    uint64_t    reuse_id         = 0;
    bool        preserved_swa    = false;
    bool        preserved_df_swa = false;
    int         old_kv_len       = 0;
    int         old_df_kv_len    = 0;
    int         old_swa_floor    = 0;
    int         old_df_swa_floor = 0;
    int         snap_lcp         = 0;
    if (active_snap_id_ != 0 && active_snap_id_ != protect_id) {
        for (KvSnapshot& s : ram_cache_) {
            if (s.id == active_snap_id_) {
                reuse_id             = s.id;
                old_kv_len           = s.kv_len;
                old_df_kv_len        = s.df_kv_len;
                old_swa_floor        = s.swa_floor;
                old_df_swa_floor     = s.df_swa_floor;
                const int lim        = std::min({old_kv_len, kv_len_, static_cast<int>(s.tokens.size()),
                                                 static_cast<int>(cached_tokens_.size())});
                while (snap_lcp < lim && s.tokens[snap_lcp] == cached_tokens_[snap_lcp]) ++snap_lcp;
                auto has_exact_span = [](const std::vector<ImageSpan>& list, const ImageSpan& x) {
                    for (const ImageSpan& y : list) {
                        if (y.start == x.start && y.count == x.count && y.hash == x.hash) return true;
                    }
                    return false;
                };
                for (const ImageSpan& sp : s.spans) {
                    if (sp.start < snap_lcp && (!has_exact_span(cached_spans_, sp) || sp.start + sp.count > snap_lcp)) {
                        snap_lcp = std::min(snap_lcp, sp.start);
                    }
                }
                for (const ImageSpan& sp : cached_spans_) {
                    if (sp.start < snap_lcp && (!has_exact_span(s.spans, sp) || sp.start + sp.count > snap_lcp)) {
                        snap_lcp = std::min(snap_lcp, sp.start);
                    }
                }
                const bool same_fmt  = (s.fp8 == use_fp8);
                const bool old_full  = (old_kv_len >= swa_ring_) || (old_swa_floor > 0);
                const bool new_full  = (kv_len_ >= swa_ring_) || (eff_swa_floor > 0);
                const bool old_df_ok = !dflash_ || (old_df_kv_len > 0 && ((old_df_kv_len >= df_ring) || (old_df_swa_floor > 0)));
                const bool new_df_ok = !dflash_ || (df_len > 0 && ((df_len >= df_ring) || (eff_df_floor > 0)));
                const bool can_keep_hdr = same_fmt && old_full && new_full && (old_df_ok == new_df_ok);
                if (s.data.capacity() >= need) {
                    dst              = &s;
                    dst->data.sz     = need;
                    preserved_swa    = can_keep_hdr;
                    preserved_df_swa = can_keep_hdr && old_df_ok && new_df_ok;
                } else {
                    const size_t   old_cap      = s.data.capacity();
                    const uint64_t used_without = ram_cache_used_bytes_ - old_cap;
                    if (can_keep_hdr && (used_without + need <= ram_cache_cap_bytes_)) {
                        const uint64_t free_after = ram_cache_cap_bytes_ - (used_without + need);
                        const size_t   slack      = std::min<size_t>(
                            {32ull << 20, static_cast<size_t>(free_after), static_cast<size_t>(ram_cache_cap_bytes_ / 32)});
                        s.data.ensure(need, need + slack, swa_hdr_bytes);
                        ram_cache_used_bytes_ = used_without + s.data.capacity();
                        dst                   = &s;
                        preserved_swa         = true;
                        preserved_df_swa      = old_df_ok && new_df_ok;
                    } else {
                        ram_cache_used_bytes_ = used_without;
                        s.data.release();
                        s.kv_len       = 0;
                        s.df_kv_len    = 0;
                        s.swa_floor    = 0;
                        s.df_swa_floor = 0;
                        s.tokens.clear();
                        s.spans.clear();
                    }
                }
                break;
            }
        }
    }

    if (dst == nullptr) {
        // Evict only for required bytes (never evict a live session solely for growth headroom!), then add up to +32 MiB slack.
        if (ram_cache_used_bytes_ + need > ram_cache_cap_bytes_) {
            evict_ram_cache_to(ram_cache_cap_bytes_ - need, protect_id, reuse_id);
            if (ram_cache_used_bytes_ + need > ram_cache_cap_bytes_) {
                if (reuse_id != 0) {
                    ram_cache_.erase(std::remove_if(ram_cache_.begin(), ram_cache_.end(),
                                                    [&](const KvSnapshot& x) { return x.id == reuse_id; }),
                                     ram_cache_.end());
                }
                return;
            }
        }
        const uint64_t free_after = ram_cache_cap_bytes_ - (ram_cache_used_bytes_ + need);
        const size_t   headroom   = std::min<size_t>(
            {32ull << 20, static_cast<size_t>(free_after), static_cast<size_t>(ram_cache_cap_bytes_ / 32)});
        const size_t final_cap = need + headroom;
        if (reuse_id != 0) {
            for (KvSnapshot& s : ram_cache_) {
                if (s.id == reuse_id) {
                    dst = &s;
                    break;
                }
            }
        }
        if (dst == nullptr) {
            ram_cache_.emplace_back();
            dst     = &ram_cache_.back();
            dst->id = ++next_snap_id_;
        }
        dst->data.ensure(need, final_cap);
        ram_cache_used_bytes_ += dst->data.capacity();
    }

    const bool full_swa  = (kv_len_ >= swa_ring_) || (eff_swa_floor > 0);
    const size_t n_swa   = full_swa ? static_cast<size_t>(swa_ring_) : static_cast<size_t>(kv_len_);
    const int swa_cnt    = full_swa ? std::min(swa_ring_, kv_len_ - eff_swa_floor) : kv_len_;
    const int swa_s0     = (!full_swa || swa_cnt >= swa_ring_) ? 0 : (eff_swa_floor & (swa_ring_ - 1));
    const int swa_c[2]   = {(!full_swa || swa_cnt >= swa_ring_) ? swa_cnt : std::min(swa_cnt, swa_ring_ - swa_s0),
                            (!full_swa || swa_cnt >= swa_ring_) ? 0 : std::max(0, swa_cnt - (swa_ring_ - swa_s0))};
    const int swa_pos[2] = {swa_s0, 0};

    const bool   has_df   = (dflash_ != nullptr && df_len > 0);
    const bool   full_df  = has_df && ((df_len >= df_ring) || (eff_df_floor > 0));
    const size_t df_cells = has_df ? (full_df ? static_cast<size_t>(df_ring) : static_cast<size_t>(df_len)) : 0;
    const int    df_cnt   = has_df ? (full_df ? std::min(df_ring, df_len - eff_df_floor) : df_len) : 0;
    const int    df_s0    = (!full_df || df_cnt >= df_ring) ? 0 : (eff_df_floor & (df_ring - 1));
    const int    df_c[2]  = {(!full_df || df_cnt >= df_ring) ? df_cnt : std::min(df_cnt, df_ring - df_s0),
                             (!full_df || df_cnt >= df_ring) ? 0 : std::max(0, df_cnt - (df_ring - df_s0))};
    const int    df_pos[2] = {df_s0, 0};

    dst->last_used = ++ram_lru_clock_;
    dst->kv_len    = kv_len_;
    dst->df_kv_len = df_len;
    dst->fp8       = use_fp8;
    const int eff_old_swa_floor = std::max(old_swa_floor, std::max(0, old_kv_len - swa_ring_));
    dst->swa_floor =
        (preserved_swa && kv_len_ >= swa_ring_ && eff_swa_floor <= snap_lcp)
            ? std::min(eff_swa_floor, std::max(eff_old_swa_floor, kv_len_ - swa_ring_))
            : eff_swa_floor;
    const int eff_old_df_floor = std::max(old_df_swa_floor, std::max(0, old_df_kv_len - df_ring));
    dst->df_swa_floor =
        has_df ? ((preserved_df_swa && df_len >= df_ring && eff_df_floor <= std::min(old_df_kv_len, snap_lcp))
                      ? std::min(eff_df_floor, std::max(eff_old_df_floor, df_len - df_ring))
                      : eff_df_floor)
               : 0;
    dst->tokens.assign(cached_tokens_.begin(), cached_tokens_.begin() + kv_len_);
    dst->spans.clear();
    for (const ImageSpan& sp : cached_spans_) {
        if (sp.start + sp.count <= kv_len_) dst->spans.push_back(sp);
    }

    size_t off_swa = 0;
    size_t off_glb = swa_hdr_bytes;
    size_t saved_b = 0;

    if (use_fp8) {
        const size_t row_elems = static_cast<size_t>(c_.kv_dim());
        const size_t row_blks  = row_elems / kKvBlock;
        for (Shard& s : shards_) {
            std::vector<Fp8DmaSlice> slices;
            slices.reserve(s.kv.size() * 4 + 20);
            const size_t shard_swa_base = off_swa;
            const size_t full_swa_blks  = n_swa * row_blks;
            const size_t full_swa_qb    = full_swa_blks * kKvBlock;
            const size_t full_swa_db    = full_swa_blks * sizeof(__half);
            const size_t swa_tensor_b   = full_swa_qb + full_swa_db;
            // Loop span 0 across all SWA tensors, then span 1 across all SWA tensors for uniform batch coalescing!
            for (int sp = 0; sp < 2; ++sp) {
                if (swa_c[sp] <= 0) continue;
                const size_t st_slot   = static_cast<size_t>(swa_pos[sp]);
                const size_t sp_blks   = static_cast<size_t>(swa_c[sp]) * row_blks;
                const size_t slot_blks = st_slot * row_blks;
                size_t       cur_off   = shard_swa_base;
                for (const KvCache& kv : s.kv) {
                    if (kv.ring_cap == 0) continue;
                    uint8_t* bk = dst->data.data() + cur_off;
                    slices.push_back({static_cast<__half*>(kv.k) + st_slot * row_elems, bk + slot_blks * kKvBlock,
                                      bk + full_swa_qb + slot_blks * sizeof(__half), sp_blks});
                    cur_off += swa_tensor_b;
                    uint8_t* bv = dst->data.data() + cur_off;
                    slices.push_back({static_cast<__half*>(kv.v) + st_slot * row_elems, bv + slot_blks * kKvBlock,
                                      bv + full_swa_qb + slot_blks * sizeof(__half), sp_blks});
                    cur_off += swa_tensor_b;
                    saved_b += 2 * sp_blks * (kKvBlock + sizeof(__half));
                }
            }
            for (const KvCache& kv : s.kv) {
                if (kv.ring_cap != 0) off_swa += 2 * swa_tensor_b;
            }
            if (&s == &shards_.back() && has_df) {
                const size_t df_row_elems = dflash_->kv_cell_bytes() / sizeof(__half);
                const size_t df_row_blks  = df_row_elems / kKvBlock;
                const size_t full_df_blks = df_cells * df_row_blks;
                const size_t full_df_qb   = full_df_blks * kKvBlock;
                const size_t full_df_db   = full_df_blks * sizeof(__half);
                const size_t df_tensor_b  = full_df_qb + full_df_db;
                const size_t df_base      = off_swa;
                for (int sp = 0; sp < 2; ++sp) {
                    if (df_c[sp] <= 0) continue;
                    const size_t st_slot   = static_cast<size_t>(df_pos[sp]);
                    const size_t sp_blks   = static_cast<size_t>(df_c[sp]) * df_row_blks;
                    const size_t slot_blks = st_slot * df_row_blks;
                    size_t       cur_off   = df_base;
                    for (const KvCache& dkv : dflash_->kv_caches()) {
                        uint8_t* bk = dst->data.data() + cur_off;
                        slices.push_back({static_cast<__half*>(dkv.k) + st_slot * df_row_elems,
                                          bk + slot_blks * kKvBlock, bk + full_df_qb + slot_blks * sizeof(__half),
                                          sp_blks});
                        cur_off += df_tensor_b;
                        uint8_t* bv = dst->data.data() + cur_off;
                        slices.push_back({static_cast<__half*>(dkv.v) + st_slot * df_row_elems,
                                          bv + slot_blks * kKvBlock, bv + full_df_qb + slot_blks * sizeof(__half),
                                          sp_blks});
                        cur_off += df_tensor_b;
                        saved_b += 2 * sp_blks * (kKvBlock + sizeof(__half));
                    }
                }
                off_swa += dflash_->kv_caches().size() * 2 * df_tensor_b;
            }
            for (const KvCache& kv : s.kv) {
                if (kv.ring_cap != 0) continue;
                const size_t blks = static_cast<size_t>(kv_len_) * row_blks;
                const size_t qb   = blks * kKvBlock;
                const size_t db   = blks * sizeof(__half);
                slices.push_back(
                    {static_cast<__half*>(kv.k), dst->data.data() + off_glb, dst->data.data() + off_glb + qb, blks});
                off_glb += qb + db;
                slices.push_back(
                    {static_cast<__half*>(kv.v), dst->data.data() + off_glb, dst->data.data() + off_glb + qb, blks});
                off_glb += qb + db;
                saved_b += 2 * (qb + db);
            }
            dma_d2h_fp8_slices(s, slices, dst->data.is_pinned());
        }
    } else {
        const size_t row_val_b  = kv_q8_ ? static_cast<size_t>(c_.kv_dim())
                                         : static_cast<size_t>(c_.kv_dim()) * sizeof(__half);
        const size_t row_scl_b  = kv_q8_ ? (static_cast<size_t>(c_.kv_dim()) / kKvBlock) * sizeof(__half) : 0;
        auto         push_arena = [](std::vector<DmaSlice>& out, size_t arena_start, uint32_t aid, void* dev,
                                     uint8_t* host, size_t len) {
            if (len == 0) return;
            if (out.size() > arena_start && out.back().arena_id == aid &&
                static_cast<uint8_t*>(out.back().dev) + out.back().len == static_cast<uint8_t*>(dev) &&
                out.back().host + out.back().len == host) {
                out.back().len += len;
            } else {
                out.push_back({dev, host, len, aid});
            }
        };
        for (Shard& s : shards_) {
            std::vector<DmaSlice> slices;
            slices.reserve(s.kv.size() * (kv_q8_ ? 8 : 4) + 20);
            size_t n_swa_l = 0;
            for (const KvCache& kv : s.kv) {
                if (kv.ring_cap != 0) ++n_swa_l;
            }
            const size_t swa_val_base = off_swa;
            const size_t full_vb      = n_swa * row_val_b;
            for (int sp = 0; sp < 2; ++sp) {
                if (swa_c[sp] <= 0) continue;
                const size_t st_b      = static_cast<size_t>(swa_pos[sp]) * row_val_b;
                const size_t sp_b      = static_cast<size_t>(swa_c[sp]) * row_val_b;
                const size_t arena_beg = slices.size();
                size_t       cur_off   = swa_val_base;
                for (const KvCache& kv : s.kv) {
                    if (kv.ring_cap == 0) continue;
                    push_arena(slices, arena_beg, 1u, static_cast<uint8_t*>(kv.k) + st_b,
                               dst->data.data() + cur_off + st_b, sp_b);
                    cur_off += full_vb;
                    push_arena(slices, arena_beg, 1u, static_cast<uint8_t*>(kv.v) + st_b,
                               dst->data.data() + cur_off + st_b, sp_b);
                    cur_off += full_vb;
                    saved_b += 2 * sp_b;
                }
            }
            off_swa += 2 * n_swa_l * full_vb;
            if (kv_q8_) {
                const size_t swa_scl_base = off_swa;
                const size_t full_sb      = n_swa * row_scl_b;
                for (int sp = 0; sp < 2; ++sp) {
                    if (swa_c[sp] <= 0) continue;
                    const size_t st_b      = static_cast<size_t>(swa_pos[sp]) * row_scl_b;
                    const size_t sp_b      = static_cast<size_t>(swa_c[sp]) * row_scl_b;
                    const size_t arena_beg = slices.size();
                    size_t       cur_off   = swa_scl_base;
                    for (const KvCache& kv : s.kv) {
                        if (kv.ring_cap == 0) continue;
                        push_arena(slices, arena_beg, 2u, reinterpret_cast<uint8_t*>(kv.ks) + st_b,
                                   dst->data.data() + cur_off + st_b, sp_b);
                        cur_off += full_sb;
                        push_arena(slices, arena_beg, 2u, reinterpret_cast<uint8_t*>(kv.vs) + st_b,
                                   dst->data.data() + cur_off + st_b, sp_b);
                        cur_off += full_sb;
                        saved_b += 2 * sp_b;
                    }
                }
                off_swa += 2 * n_swa_l * full_sb;
            }
            if (&s == &shards_.back() && has_df) {
                const size_t df_row_b  = dflash_->kv_cell_bytes();
                const size_t full_dfb  = df_cells * df_row_b;
                const size_t df_base   = off_swa;
                for (int sp = 0; sp < 2; ++sp) {
                    if (df_c[sp] <= 0) continue;
                    const size_t st_b      = static_cast<size_t>(df_pos[sp]) * df_row_b;
                    const size_t sp_b      = static_cast<size_t>(df_c[sp]) * df_row_b;
                    const size_t arena_beg = slices.size();
                    size_t       cur_off   = df_base;
                    for (const KvCache& dkv : dflash_->kv_caches()) {
                        push_arena(slices, arena_beg, 3u, static_cast<uint8_t*>(dkv.k) + st_b,
                                   dst->data.data() + cur_off + st_b, sp_b);
                        cur_off += full_dfb;
                        push_arena(slices, arena_beg, 3u, static_cast<uint8_t*>(dkv.v) + st_b,
                                   dst->data.data() + cur_off + st_b, sp_b);
                        cur_off += full_dfb;
                        saved_b += 2 * sp_b;
                    }
                }
                off_swa += dflash_->kv_caches().size() * 2 * full_dfb;
            }
            for (const KvCache& kv : s.kv) {
                if (kv.ring_cap != 0) continue;
                const size_t vb = static_cast<size_t>(kv_len_) * row_val_b;
                if (vb > 0) slices.push_back({kv.k, dst->data.data() + off_glb, vb});
                off_glb += vb;
                if (vb > 0) slices.push_back({kv.v, dst->data.data() + off_glb, vb});
                off_glb += vb;
                saved_b += 2 * vb;
                if (kv_q8_) {
                    const size_t sb = static_cast<size_t>(kv_len_) * row_scl_b;
                    if (sb > 0) slices.push_back({kv.ks, dst->data.data() + off_glb, sb});
                    off_glb += sb;
                    if (sb > 0) slices.push_back({kv.vs, dst->data.data() + off_glb, sb});
                    off_glb += sb;
                    saved_b += 2 * sb;
                }
            }
            dma_d2h_slices(s, slices, dst->data.is_pinned());
        }
    }
    CUDA_CHECK(cudaSetDevice(shards_.back().device));
    ++ram_cache_saves_;
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(
        stderr,
        "[kv-ram%s] saved snap#%llu (%d tok, %.1f MiB in %.1f ms = %.1f GB/s | pool: %zu sessions, %.2f/%.2f GiB)\n",
        use_fp8 ? "-fp8" : "", static_cast<unsigned long long>(dst->id), kv_len_, saved_b / (1024.0 * 1024.0), ms,
        ms > 0.0 ? (saved_b / 1e9) / (ms / 1e3) : 0.0, ram_cache_.size(), ram_cache_used_bytes_ / kGiB,
        ram_cache_cap_bytes_ / kGiB);
}

void Engine::restore_ram_snapshot(const KvSnapshot& snap, int restore_len) {
    const auto t0            = std::chrono::steady_clock::now();
    size_t     swa_hdr_bytes = 0;
    (void)snapshot_bytes(snap.kv_len, snap.df_kv_len, snap.fp8, snap.swa_floor, snap.df_swa_floor, &swa_hdr_bytes);

    const bool   full_swa      = (snap.kv_len >= swa_ring_) || (snap.swa_floor > 0);
    const size_t n_swa         = full_swa ? static_cast<size_t>(swa_ring_) : static_cast<size_t>(snap.kv_len);
    const bool   partial_swa   = full_swa && (restore_len >= swa_ring_ || snap.swa_floor > 0);
    const int    swa_win       = partial_swa ? std::min(restore_len, static_cast<int>(c_.n_swa)) : restore_len;
    const int    swa_start_pos = partial_swa ? (restore_len - swa_win) : 0;
    const int    swa_s0        = (!partial_swa || swa_win >= swa_ring_) ? 0 : (swa_start_pos & (swa_ring_ - 1));
    const int    swa_c[2]      = {(!partial_swa || swa_win >= swa_ring_) ? swa_win : std::min(swa_win, swa_ring_ - swa_s0),
                                  (!partial_swa || swa_win >= swa_ring_) ? 0 : std::max(0, swa_win - (swa_ring_ - swa_s0))};
    const int    swa_pos[2]    = {swa_s0, 0};

    const bool   has_df_snap   = (dflash_ != nullptr && snap.df_kv_len > 0);
    const int    df_ring       = dflash_ ? dflash_->ring_cap() : 0;
    const int    df_swa        = dflash_ ? static_cast<int>(dflash_->config().n_swa) : 0;
    const bool   full_df       = has_df_snap && ((snap.df_kv_len >= df_ring) || (snap.df_swa_floor > 0));
    const size_t df_cells      = has_df_snap ? (full_df ? static_cast<size_t>(df_ring) : static_cast<size_t>(snap.df_kv_len)) : 0;
    const bool   partial_df    = full_df && (restore_len >= df_ring || snap.df_swa_floor > 0);
    const int    df_win        = partial_df ? std::min(restore_len, df_swa) : restore_len;
    const int    df_start_pos  = partial_df ? (restore_len - df_win) : 0;
    const bool   df_valid      = has_df_snap && (snap.df_kv_len >= restore_len) &&
                               ((snap.df_kv_len - restore_len) <= (df_ring - df_swa)) &&
                               (df_start_pos >= snap.df_swa_floor);
    const int    df_s0         = (!partial_df || df_win >= df_ring) ? 0 : (df_start_pos & (df_ring - 1));
    const int    df_c[2]       = {df_valid ? ((!partial_df || df_win >= df_ring) ? df_win : std::min(df_win, df_ring - df_s0)) : 0,
                                  df_valid ? ((!partial_df || df_win >= df_ring) ? 0 : std::max(0, df_win - (df_ring - df_s0))) : 0};
    const int    df_pos[2]     = {df_s0, 0};

    size_t off_swa = 0;
    size_t off_glb = swa_hdr_bytes;
    size_t copied  = 0;

    if (snap.fp8) {
        const size_t row_elems = static_cast<size_t>(c_.kv_dim());
        const size_t row_blks  = row_elems / kKvBlock;
        for (Shard& s : shards_) {
            std::vector<Fp8DmaSlice> slices;
            slices.reserve(s.kv.size() * 4 + 20);
            const size_t shard_swa_base = off_swa;
            const size_t full_swa_blks  = n_swa * row_blks;
            const size_t full_swa_qb    = full_swa_blks * kKvBlock;
            const size_t full_swa_db    = full_swa_blks * sizeof(__half);
            const size_t swa_tensor_b   = full_swa_qb + full_swa_db;
            for (int sp = 0; sp < 2; ++sp) {
                if (swa_c[sp] <= 0) continue;
                const size_t st_slot   = static_cast<size_t>(swa_pos[sp]);
                const size_t sp_blks   = static_cast<size_t>(swa_c[sp]) * row_blks;
                const size_t slot_blks = st_slot * row_blks;
                size_t       cur_off   = shard_swa_base;
                for (const KvCache& kv : s.kv) {
                    if (kv.ring_cap == 0) continue;
                    uint8_t* bk = const_cast<uint8_t*>(snap.data.data() + cur_off);
                    slices.push_back({static_cast<__half*>(kv.k) + st_slot * row_elems, bk + slot_blks * kKvBlock,
                                      bk + full_swa_qb + slot_blks * sizeof(__half), sp_blks});
                    cur_off += swa_tensor_b;
                    uint8_t* bv = const_cast<uint8_t*>(snap.data.data() + cur_off);
                    slices.push_back({static_cast<__half*>(kv.v) + st_slot * row_elems, bv + slot_blks * kKvBlock,
                                      bv + full_swa_qb + slot_blks * sizeof(__half), sp_blks});
                    cur_off += swa_tensor_b;
                    copied += 2 * sp_blks * (kKvBlock + sizeof(__half));
                }
            }
            for (const KvCache& kv : s.kv) {
                if (kv.ring_cap != 0) off_swa += 2 * swa_tensor_b;
            }
            if (&s == &shards_.back() && has_df_snap) {
                const size_t df_row_elems = dflash_->kv_cell_bytes() / sizeof(__half);
                const size_t df_row_blks  = df_row_elems / kKvBlock;
                const size_t full_df_blks = df_cells * df_row_blks;
                const size_t full_df_qb   = full_df_blks * kKvBlock;
                const size_t full_df_db   = full_df_blks * sizeof(__half);
                const size_t df_tensor_b  = full_df_qb + full_df_db;
                const size_t df_base      = off_swa;
                for (int sp = 0; sp < 2; ++sp) {
                    if (df_c[sp] <= 0) continue;
                    const size_t st_slot   = static_cast<size_t>(df_pos[sp]);
                    const size_t sp_blks   = static_cast<size_t>(df_c[sp]) * df_row_blks;
                    const size_t slot_blks = st_slot * df_row_blks;
                    size_t       cur_off   = df_base;
                    for (const KvCache& dkv : dflash_->kv_caches()) {
                        uint8_t* bk = const_cast<uint8_t*>(snap.data.data() + cur_off);
                        slices.push_back({static_cast<__half*>(dkv.k) + st_slot * df_row_elems,
                                          bk + slot_blks * kKvBlock, bk + full_df_qb + slot_blks * sizeof(__half),
                                          sp_blks});
                        cur_off += df_tensor_b;
                        uint8_t* bv = const_cast<uint8_t*>(snap.data.data() + cur_off);
                        slices.push_back({static_cast<__half*>(dkv.v) + st_slot * df_row_elems,
                                          bv + slot_blks * kKvBlock, bv + full_df_qb + slot_blks * sizeof(__half),
                                          sp_blks});
                        cur_off += df_tensor_b;
                        copied += 2 * sp_blks * (kKvBlock + sizeof(__half));
                    }
                }
                off_swa += dflash_->kv_caches().size() * 2 * df_tensor_b;
            }
            for (const KvCache& kv : s.kv) {
                if (kv.ring_cap != 0) continue;
                const size_t full_blks = static_cast<size_t>(snap.kv_len) * row_blks;
                const size_t use_blks  = static_cast<size_t>(restore_len) * row_blks;
                const size_t full_qb   = full_blks * kKvBlock;
                const size_t full_db   = full_blks * sizeof(__half);
                uint8_t*     base_k    = const_cast<uint8_t*>(snap.data.data() + off_glb);
                slices.push_back({static_cast<__half*>(kv.k), base_k, base_k + full_qb, use_blks});
                off_glb += full_qb + full_db;
                uint8_t* base_v = const_cast<uint8_t*>(snap.data.data() + off_glb);
                slices.push_back({static_cast<__half*>(kv.v), base_v, base_v + full_qb, use_blks});
                off_glb += full_qb + full_db;
                copied += 2 * use_blks * (kKvBlock + sizeof(__half));
            }
            dma_h2d_fp8_slices(s, slices, snap.data.is_pinned());
        }
    } else {
        const size_t row_val_b  = kv_q8_ ? static_cast<size_t>(c_.kv_dim())
                                         : static_cast<size_t>(c_.kv_dim()) * sizeof(__half);
        const size_t row_scl_b  = kv_q8_ ? (static_cast<size_t>(c_.kv_dim()) / kKvBlock) * sizeof(__half) : 0;
        auto         push_arena = [](std::vector<DmaSlice>& out, size_t arena_start, uint32_t aid, void* dev,
                                     uint8_t* host, size_t len) {
            if (len == 0) return;
            if (out.size() > arena_start && out.back().arena_id == aid &&
                static_cast<uint8_t*>(out.back().dev) + out.back().len == static_cast<uint8_t*>(dev) &&
                out.back().host + out.back().len == host) {
                out.back().len += len;
            } else {
                out.push_back({dev, host, len, aid});
            }
        };
        for (Shard& s : shards_) {
            std::vector<DmaSlice> slices;
            slices.reserve(s.kv.size() * (kv_q8_ ? 8 : 4) + 20);
            size_t n_swa_l = 0;
            for (const KvCache& kv : s.kv) {
                if (kv.ring_cap != 0) ++n_swa_l;
            }
            const size_t swa_val_base = off_swa;
            const size_t full_vb      = n_swa * row_val_b;
            for (int sp = 0; sp < 2; ++sp) {
                if (swa_c[sp] <= 0) continue;
                const size_t st_b      = static_cast<size_t>(swa_pos[sp]) * row_val_b;
                const size_t sp_b      = static_cast<size_t>(swa_c[sp]) * row_val_b;
                const size_t arena_beg = slices.size();
                size_t       cur_off   = swa_val_base;
                for (const KvCache& kv : s.kv) {
                    if (kv.ring_cap == 0) continue;
                    push_arena(slices, arena_beg, 1u, static_cast<uint8_t*>(kv.k) + st_b,
                               const_cast<uint8_t*>(snap.data.data() + cur_off + st_b), sp_b);
                    cur_off += full_vb;
                    push_arena(slices, arena_beg, 1u, static_cast<uint8_t*>(kv.v) + st_b,
                               const_cast<uint8_t*>(snap.data.data() + cur_off + st_b), sp_b);
                    cur_off += full_vb;
                    copied += 2 * sp_b;
                }
            }
            off_swa += 2 * n_swa_l * full_vb;
            if (kv_q8_) {
                const size_t swa_scl_base = off_swa;
                const size_t full_sb      = n_swa * row_scl_b;
                for (int sp = 0; sp < 2; ++sp) {
                    if (swa_c[sp] <= 0) continue;
                    const size_t st_b      = static_cast<size_t>(swa_pos[sp]) * row_scl_b;
                    const size_t sp_b      = static_cast<size_t>(swa_c[sp]) * row_scl_b;
                    const size_t arena_beg = slices.size();
                    size_t       cur_off   = swa_scl_base;
                    for (const KvCache& kv : s.kv) {
                        if (kv.ring_cap == 0) continue;
                        push_arena(slices, arena_beg, 2u, reinterpret_cast<uint8_t*>(kv.ks) + st_b,
                                   const_cast<uint8_t*>(snap.data.data() + cur_off + st_b), sp_b);
                        cur_off += full_sb;
                        push_arena(slices, arena_beg, 2u, reinterpret_cast<uint8_t*>(kv.vs) + st_b,
                                   const_cast<uint8_t*>(snap.data.data() + cur_off + st_b), sp_b);
                        cur_off += full_sb;
                        copied += 2 * sp_b;
                    }
                }
                off_swa += 2 * n_swa_l * full_sb;
            }
            if (&s == &shards_.back() && has_df_snap) {
                const size_t df_row_b = dflash_->kv_cell_bytes();
                const size_t full_dfb = df_cells * df_row_b;
                const size_t df_base  = off_swa;
                for (int sp = 0; sp < 2; ++sp) {
                    if (df_c[sp] <= 0) continue;
                    const size_t st_b      = static_cast<size_t>(df_pos[sp]) * df_row_b;
                    const size_t sp_b      = static_cast<size_t>(df_c[sp]) * df_row_b;
                    const size_t arena_beg = slices.size();
                    size_t       cur_off   = df_base;
                    for (const KvCache& dkv : dflash_->kv_caches()) {
                        push_arena(slices, arena_beg, 3u, static_cast<uint8_t*>(dkv.k) + st_b,
                                   const_cast<uint8_t*>(snap.data.data() + cur_off + st_b), sp_b);
                        cur_off += full_dfb;
                        push_arena(slices, arena_beg, 3u, static_cast<uint8_t*>(dkv.v) + st_b,
                                   const_cast<uint8_t*>(snap.data.data() + cur_off + st_b), sp_b);
                        cur_off += full_dfb;
                        copied += 2 * sp_b;
                    }
                }
                off_swa += dflash_->kv_caches().size() * 2 * full_dfb;
            }
            for (const KvCache& kv : s.kv) {
                if (kv.ring_cap != 0) continue;
                const size_t full_vb = static_cast<size_t>(snap.kv_len) * row_val_b;
                const size_t use_vb  = static_cast<size_t>(restore_len) * row_val_b;
                if (use_vb > 0) slices.push_back({kv.k, const_cast<uint8_t*>(snap.data.data() + off_glb), use_vb});
                off_glb += full_vb;
                if (use_vb > 0) slices.push_back({kv.v, const_cast<uint8_t*>(snap.data.data() + off_glb), use_vb});
                off_glb += full_vb;
                copied += 2 * use_vb;
                if (kv_q8_) {
                    const size_t full_sb = static_cast<size_t>(snap.kv_len) * row_scl_b;
                    const size_t use_sb  = static_cast<size_t>(restore_len) * row_scl_b;
                    if (use_sb > 0) slices.push_back({kv.ks, const_cast<uint8_t*>(snap.data.data() + off_glb), use_sb});
                    off_glb += full_sb;
                    if (use_sb > 0) slices.push_back({kv.vs, const_cast<uint8_t*>(snap.data.data() + off_glb), use_sb});
                    off_glb += full_sb;
                    copied += 2 * use_sb;
                }
            }
            dma_h2d_slices(s, slices, snap.data.is_pinned());
        }
    }
    CUDA_CHECK(cudaSetDevice(shards_.back().device));

    cached_tokens_.assign(snap.tokens.begin(), snap.tokens.begin() + restore_len);
    cached_spans_.clear();
    for (const ImageSpan& sp : snap.spans) {
        if (sp.start + sp.count <= restore_len) cached_spans_.push_back(sp);
    }
    kv_len_        = restore_len;
    gpu_swa_floor_ = swa_start_pos;
    if (dflash_) {
        if (df_valid) {
            dflash_->set_kv_len(restore_len);
            gpu_df_swa_floor_ = df_start_pos;
        } else {
            dflash_->reset();
            gpu_df_swa_floor_ = 0;
        }
    }
    ++ram_cache_hits_;
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[kv-ram%s] restored snap#%llu (%d/%d tok, %.1f MiB in %.1f ms = %.1f GB/s)\n",
                 snap.fp8 ? "-fp8" : "", static_cast<unsigned long long>(snap.id), restore_len, snap.kv_len,
                 copied / (1024.0 * 1024.0), ms, ms > 0.0 ? (copied / 1e9) / (ms / 1e3) : 0.0);
}

void Engine::run_layer(Shard& s, uint32_t il, Buffers& b, int T, Dumper* dump, int host_pos, float* tap_feats,
                       bool pre_norm_ready, const DeviceTensor* next_pre_norm, bool next_need_f32, int next_tap_slot) {
    const LayerWeights& L      = weights_->layers[il];
    const KvCache&      kv     = s.kv[il - s.first];
    const bool          use_r  = c_.use_rope[il] != 0;
    const float         kq_sc  = 1.0f / std::sqrt(static_cast<float>(c_.head_dim));
    const int           E      = static_cast<int>(c_.n_embd);
    const int           QD     = static_cast<int>(c_.q_dim());
    const int           NH     = static_cast<int>(c_.n_head);
    const int           NHK    = static_cast<int>(c_.n_head_kv);
    const int           HD     = static_cast<int>(c_.head_dim);
    const int           FF     = static_cast<int>(c_.n_ff);
    const std::string   sfx    = dump ? strfmt("-%u", il) : std::string();

    if (!pre_norm_ready) {
        // DFlash-2 target feature tap: capture layer input residual b.h BEFORE attn_norm (muse-glimmer.cpp:82)
        if (tap_feats != nullptr && il < 64 && tap_slot_[il] >= 0) {
            copy_tap_kernel<<<dim3((E + 255) / 256, T), 256, 0, s.stream>>>(b.h, tap_feats, T, E, n_tap_layers_,
                                                                            static_cast<int>(tap_slot_[il]));
            CUDA_CHECK(cudaGetLastError());
        }

        // 1. Pre-attention RMSNorm + q8 quantize (skip unused FP32 b.xn write when Q/K/V/Gate are quantized and !dump)
        const bool need_xn_f32 = dump != nullptr || !q8_dot_type(L.attn_q.type) || !q8_dot_type(L.attn_k.type) ||
                                 !q8_dot_type(L.attn_v.type) || !q8_dot_type(L.attn_gate.type);
        rms_norm(b.h, reinterpret_cast<const float*>(L.attn_norm.data), need_xn_f32 ? b.xn : nullptr, T, E,
                 c_.rms_norm_eps, s.stream, b.xn_q8.q, b.xn_q8.ds);
        if (dump && dump->wants("attn_norm" + sfx)) dump->add("attn_norm" + sfx, b.xn, {E}, s.stream, T);
    }

    // 2. Q, K, V, and Attention Output Gate projections from pre-attn normed state
    const Act x_act{b.xn, b.xn_q8, nullptr};
    if (!dump && L.attn_q.type == GGML_TYPE_Q4_K && L.attn_k.type == GGML_TYPE_Q4_K &&
        L.attn_v.type == GGML_TYPE_Q4_K && L.attn_gate.type == GGML_TYPE_Q4_K &&
        (L.attn_q.rows() % 128 == 0) && (L.attn_k.rows() % 128 == 0) && (L.attn_v.rows() % 128 == 0) &&
        (L.attn_gate.rows() % 128 == 0)) {
        if (T == 1 && (E % 64 == 0)) {
            matvec_qkvg_q4k_t1(L.attn_q, L.attn_k, L.attn_v, L.attn_gate, b.xn_q8, b.q, b.k, b.v, b.gate, s.stream);
        } else if (T > kMaxMatvecT && (E % 256 == 0)) {
            matmul_qkvg_q4k(L.attn_q, L.attn_k, L.attn_v, L.attn_gate, b.xn_q8, T, b.q, b.k, b.v, b.gate, s.stream);
        } else {
            s.gemm->run(L.attn_q, x_act, T, b.q);
            s.gemm->run(L.attn_k, x_act, T, b.k);
            s.gemm->run(L.attn_v, x_act, T, b.v);
            s.gemm->run(L.attn_gate, x_act, T, b.gate);
        }
    } else {
        s.gemm->run(L.attn_q, x_act, T, b.q);
        s.gemm->run(L.attn_k, x_act, T, b.k);
        s.gemm->run(L.attn_v, x_act, T, b.v);
        s.gemm->run(L.attn_gate, x_act, T, b.gate);
    }

    // 3. Fused single-launch QK-Norm + optional NORM RoPE + KV Cache Store
    if (!dump) {
        qkv_norm_rope_store(b.q, b.k, b.v, reinterpret_cast<const float*>(L.attn_q_norm.data),
                            reinterpret_cast<const float*>(L.attn_k_norm.data), kv, T, NH, NHK, HD, s.d_pos, use_r,
                            c_.rope_theta, c_.rms_norm_eps, s.stream);
    } else {
        q_norm_rope(b.q, reinterpret_cast<const float*>(L.attn_q_norm.data), T, NH, HD, s.d_pos, use_r, c_.rope_theta,
                    c_.rms_norm_eps, s.stream);
        const bool want_k = dump->wants("Kcur_rope" + sfx);
        kv_norm_rope_store(b.k, b.v, reinterpret_cast<const float*>(L.attn_k_norm.data), kv, T, NHK, HD, s.d_pos, use_r,
                           c_.rope_theta, c_.rms_norm_eps, s.stream, want_k ? b.k : nullptr);
        if (dump->wants("Qcur_rope" + sfx)) dump->add("Qcur_rope" + sfx, b.q, {NH, HD}, s.stream, T);
        if (want_k) dump->add("Kcur_rope" + sfx, b.k, {NHK, HD}, s.stream, T);
    }

    // 4. SDPA + Attention Output Gate + q8 quantize
    if (T == 1 && !dump) {
        const bool need_ao_f32 = L.attn_output.type == GGML_TYPE_F32 || L.attn_output.type == GGML_TYPE_BF16;
        run_attn_decode_auto(b.q, b.gate, kv, NH, NHK, HD, s.d_pos, static_cast<int>(c_.n_swa), kq_sc, s.attn_scratch,
                             need_ao_f32, b.attn_out, b.attn_q8.q, b.attn_q8.ds, s.stream);
    } else if (T > 1 && !dump && host_pos == -2) {
        const bool need_ao_f32 = L.attn_output.type == GGML_TYPE_F32 || L.attn_output.type == GGML_TYPE_BF16;
        attention_prefill_gated_graph(b.q, b.gate, kv, T, NH, NHK, HD, s.d_pos, static_cast<int>(c_.n_swa), kq_sc,
                                      s.attn_scratch, need_ao_f32 ? b.attn_out : nullptr, b.attn_q8.q, b.attn_q8.ds,
                                      s.stream);
    } else if (T > 1 && !dump) {
        const bool need_ao_f32 = L.attn_output.type == GGML_TYPE_F32 || L.attn_output.type == GGML_TYPE_BF16;
        run_attn_prefill_auto(b.q, kv, T, NH, NHK, HD, s.d_pos, static_cast<int>(c_.n_swa), kq_sc, need_ao_f32,
                              b.attn_out, b.gate, b.attn_q8.q, b.attn_q8.ds, s.stream, host_pos, s.attn_scratch);
    } else {
        if (T == 1) {
            attention_decode(b.q, nullptr, kv, NH, NHK, HD, s.d_pos, static_cast<int>(c_.n_swa), kq_sc, s.attn_scratch,
                             b.attn_out, nullptr, nullptr, s.stream);
        } else {
            attention_prefill(b.q, kv, T, NH, NHK, HD, s.d_pos, static_cast<int>(c_.n_swa), kq_sc, b.attn_out, s.stream,
                              host_pos, s.attn_scratch);
        }
        if (dump && dump->wants("attn_out" + sfx)) dump->add("attn_out" + sfx, b.attn_out, {QD}, s.stream, T);
        attn_gate_mul(b.attn_out, b.gate, T * QD, b.attn_q8.q, b.attn_q8.ds, s.stream);
        if (dump && dump->wants("attn_gated" + sfx)) dump->add("attn_gated" + sfx, b.attn_out, {QD}, s.stream, T);
    }

    // 5 & 6. Output projection + fused Split-K reduce + Post-Attention RMSNorm (1e-8) + Residual Add + Pre-FFN RMSNorm (1e-5) + q8
    if (!dump) {
        const float* ao_src      = nullptr;
        size_t       ao_stride   = 0;
        const int    ao_sk       = s.gemm->run_splitk(L.attn_output, Act{b.attn_out, b.attn_q8, nullptr}, T, b.proj_out,
                                                      &ao_src, &ao_stride);
        const bool   need_fxn_f32 = !q8_dot_type(L.ffn_gate.type) || !q8_dot_type(L.ffn_up.type);
        post_norm_add_pre_norm_q8(ao_src, reinterpret_cast<const float*>(L.attn_post_norm.data), b.h,
                                  reinterpret_cast<const float*>(L.ffn_norm.data), need_fxn_f32 ? b.xn : nullptr, T, E,
                                  c_.post_norm_eps, c_.rms_norm_eps, b.xn_q8.q, b.xn_q8.ds, s.stream, ao_sk, ao_stride);
    } else {
        s.gemm->run(L.attn_output, Act{b.attn_out, b.attn_q8, nullptr}, T, b.proj_out);
        if (dump->wants("attn_o_proj" + sfx)) dump->add("attn_o_proj" + sfx, b.proj_out, {E}, s.stream, T);
        post_norm_add(b.proj_out, reinterpret_cast<const float*>(L.attn_post_norm.data), b.h, T, E, c_.post_norm_eps,
                      s.stream);
        if (dump->wants("ffn_inp" + sfx)) dump->add("ffn_inp" + sfx, b.h, {E}, s.stream, T);
        rms_norm(b.h, reinterpret_cast<const float*>(L.ffn_norm.data), b.xn, T, E, c_.rms_norm_eps, s.stream, b.xn_q8.q,
                 b.xn_q8.ds);
        if (dump->wants("ffn_norm" + sfx)) dump->add("ffn_norm" + sfx, b.xn, {E}, s.stream, T);
    }

    // 7. Dense SwiGLU FFN
    if (T == 1 && !dump && L.ffn_gate.type == L.ffn_up.type &&
        (L.ffn_gate.type == GGML_TYPE_Q6_K || L.ffn_gate.type == GGML_TYPE_Q8_0 || L.ffn_gate.type == GGML_TYPE_Q4_K)) {
        matvec_gate_up_swiglu_q8(L.ffn_gate, L.ffn_up, b.xn_q8, b.ffn_q8, s.stream, b.ffn_mid);
    } else if (T > kMaxMatvecT && !dump && (E % 256 == 0) && L.ffn_gate.type == GGML_TYPE_Q4_K &&
               L.ffn_up.type == GGML_TYPE_Q4_K && (L.ffn_gate.rows() % (T > 32 ? 64 : 32) == 0) &&
               q8_dot_type(L.ffn_down.type)) {
        matmul_gate_up_swiglu_q4k(L.ffn_gate, L.ffn_up, b.xn_q8, T, b.ffn_q8, s.stream);
    } else {
        s.gemm->run(L.ffn_gate, x_act, T, b.ffn_gate);
        s.gemm->run(L.ffn_up, x_act, T, b.ffn_up);
        const bool need_mid_f32 = L.ffn_down.type == GGML_TYPE_F32 || L.ffn_down.type == GGML_TYPE_BF16;
        swiglu_mul(b.ffn_gate, b.ffn_up, need_mid_f32 ? b.ffn_mid : nullptr, T * FF, b.ffn_q8.q, b.ffn_q8.ds,
                   s.stream);
    }

    // 8. FFN Down + fused Split-K reduce + Post-FFN RMSNorm (1e-8) + Residual Add (+ cross-layer Tap + Next Pre-Norm!)
    if (!dump) {
        const float* fd_src    = nullptr;
        size_t       fd_stride = 0;
        const int    fd_sk     = s.gemm->run_splitk(L.ffn_down, Act{b.ffn_mid, b.ffn_q8, nullptr}, T, b.proj_out,
                                                    &fd_src, &fd_stride);
        if (next_pre_norm != nullptr) {
            post_norm_add_pre_norm_q8(fd_src, reinterpret_cast<const float*>(L.ffn_post_norm.data), b.h,
                                      reinterpret_cast<const float*>(next_pre_norm->data),
                                      next_need_f32 ? b.xn : nullptr, T, E, c_.post_norm_eps, c_.rms_norm_eps,
                                      b.xn_q8.q, b.xn_q8.ds, s.stream, fd_sk, fd_stride, tap_feats, n_tap_layers_,
                                      next_tap_slot);
        } else {
            post_norm_add(fd_src, reinterpret_cast<const float*>(L.ffn_post_norm.data), b.h, T, E, c_.post_norm_eps,
                          s.stream, nullptr, fd_sk, fd_stride);
        }
    } else {
        s.gemm->run(L.ffn_down, Act{b.ffn_mid, b.ffn_q8, nullptr}, T, b.proj_out);
        if (dump->wants("ffn_out" + sfx)) dump->add("ffn_out" + sfx, b.proj_out, {E}, s.stream, T);
        post_norm_add(b.proj_out, reinterpret_cast<const float*>(L.ffn_post_norm.data), b.h, T, E, c_.post_norm_eps,
                      s.stream);
        if (dump->wants("l_out" + sfx)) dump->add("l_out" + sfx, b.h, {E}, s.stream, T);
    }
}

void Engine::run_shard_layers(Shard& s, Buffers& b, int T, Dumper* dump, int host_pos, float* tap_feats,
                              const DeviceTensor* final_pre_norm, bool final_need_f32) {
    if (dump != nullptr) {
        for (uint32_t il = s.first; il < s.last; ++il) {
            run_layer(s, il, b, T, dump, host_pos, tap_feats);
        }
        return;
    }
    if (s.first >= s.last) {
        if (final_pre_norm != nullptr) {
            rms_norm(b.h, reinterpret_cast<const float*>(final_pre_norm->data), final_need_f32 ? b.xn : nullptr, T,
                     static_cast<int>(c_.n_embd), c_.rms_norm_eps, s.stream, b.xn_q8.q, b.xn_q8.ds);
        }
        return;
    }
    for (uint32_t il = s.first; il < s.last; ++il) {
        const bool          has_next = (il + 1 < s.last);
        const DeviceTensor* np       = nullptr;
        bool                nf32     = false;
        int                 ntap     = -1;
        if (has_next) {
            const LayerWeights& Lnext = weights_->layers[il + 1];
            np                        = &Lnext.attn_norm;
            nf32                      = !q8_dot_type(Lnext.attn_q.type) || !q8_dot_type(Lnext.attn_k.type) ||
                   !q8_dot_type(Lnext.attn_v.type) || !q8_dot_type(Lnext.attn_gate.type);
            ntap = (tap_feats != nullptr && (il + 1) < 64) ? static_cast<int>(tap_slot_[il + 1]) : -1;
        } else if (final_pre_norm != nullptr) {
            np   = final_pre_norm;
            nf32 = final_need_f32;
        }
        run_layer(s, il, b, T, nullptr, host_pos, tap_feats, /*pre_norm_ready=*/(il > s.first), np, nf32, ntap);
    }
}

void Engine::run_head(Shard& main, Buffers& b, int T, bool all_tokens, Dumper* dump, bool pre_norm_ready) {
    const int E = static_cast<int>(c_.n_embd);
    const int V = static_cast<int>(c_.n_vocab);
    if (!all_tokens) {
        if (!pre_norm_ready) {
            // Only compute final norm & logits for the last token of the chunk
            const float* last_h   = b.h + static_cast<size_t>(T - 1) * E;
            const bool   need_f32 = dump != nullptr || weights_->output.type == GGML_TYPE_F32 ||
                                  weights_->output.type == GGML_TYPE_BF16;
            rms_norm(last_h, reinterpret_cast<const float*>(weights_->output_norm.data), need_f32 ? b.xn : nullptr, 1,
                     E, c_.rms_norm_eps, main.stream, b.xn_q8.q, b.xn_q8.ds);
            if (dump && dump->wants("result_norm")) dump->add("result_norm", b.xn, {E}, main.stream, 1);
        }
        if (!dump && (weights_->output.type == GGML_TYPE_Q4_K || weights_->output.type == GGML_TYPE_Q6_K ||
                      weights_->output.type == GGML_TYPE_Q8_0)) {
            matvec_head_t1(weights_->output, b.xn_q8, logits_, c_.logit_scale, c_.final_logit_softcapping, main.stream);
        } else {
            main.gemm->run(weights_->output, Act{b.xn, b.xn_q8, nullptr}, 1, logits_);
            logit_scale_softcap(logits_, V, c_.logit_scale, c_.final_logit_softcapping, main.stream);
        }
        if (dump && dump->wants("result_output")) dump->add("result_output", logits_, {V}, main.stream, 1);
    } else {
        // Compute logits for every token in chunk one-by-one into logits_ (used only for parity verification)
        for (int t = 0; t < T; ++t) {
            const float* ht = b.h + static_cast<size_t>(t) * E;
            rms_norm(ht, reinterpret_cast<const float*>(weights_->output_norm.data), b.xn, 1, E, c_.rms_norm_eps,
                     main.stream, b.xn_q8.q, b.xn_q8.ds);
            if (dump && dump->wants("result_norm")) dump->add("result_norm", b.xn, {E}, main.stream, 1);
            main.gemm->run(weights_->output, Act{b.xn, b.xn_q8, nullptr}, 1, logits_);
            logit_scale_softcap(logits_, V, c_.logit_scale, c_.final_logit_softcapping, main.stream);
            if (dump && dump->wants("result_output")) dump->add("result_output", logits_, {V}, main.stream, 1);
        }
    }
}

void Engine::ensure_graphs() {
    if (!use_graphs_) return;
    if (shards_.size() == 1) {
        if (g_main_greedy_) return;
        Shard& main = shards_[0];
        CUDA_CHECK(cudaSetDevice(main.device));
        const bool out_f32 =
            weights_->output.type == GGML_TYPE_F32 || weights_->output.type == GGML_TYPE_BF16;
        auto body = [&]() {
            embed_tokens_norm_gpu(tok_embd_, d_seq_, main.d_pos, 1, c_.rms_norm_eps, main.step.h, main.stream);
            run_shard_layers(main, main.step, 1, nullptr, -1, nullptr, &weights_->output_norm, out_f32);
            run_head(main, main.step, 1, false, nullptr, /*pre_norm_ready=*/true);
        };
        g_main_greedy_ = capture_graph(main.stream, [&]() {
            body();
            argmax_next(logits_, static_cast<int>(c_.n_vocab), argmax_v_, argmax_i_, main.d_pos, d_n_prompt_, d_seq_,
                        max_ctx_, d_last_, main.stream);
            advance_pos(main.d_pos, 1, main.stream);
            CUDA_CHECK(cudaMemcpyAsync(h_last_, d_last_, sizeof(int32_t), cudaMemcpyDeviceToHost, main.stream));
        });
        g_main_sample_ = capture_graph(main.stream, [&]() {
            body();
            sample_next(logits_, static_cast<int>(c_.n_vocab), d_sample_, main.d_pos, d_n_prompt_, d_seq_, max_ctx_,
                        d_last_, sample_scratch_, main.stream);
            advance_pos(main.d_pos, 1, main.stream);
            CUDA_CHECK(cudaMemcpyAsync(h_last_, d_last_, sizeof(int32_t), cudaMemcpyDeviceToHost, main.stream));
        });
        return;
    }

    if (g_early_) return;
    Shard& early = shards_[0];
    Shard& main  = shards_[1];

    CUDA_CHECK(cudaSetDevice(early.device));
    g_early_ = capture_graph(early.stream, [&]() {
        embed_tokens_norm_gpu(tok_embd_, d_seq_, early.d_pos, 1, c_.rms_norm_eps, early.step.h, early.stream);
        run_shard_layers(early, early.step, 1, nullptr);
        handoff_copy(d_xfer_, early.step.h, c_.n_embd, nullptr, nullptr, 0, early.stream);
        advance_pos(early.d_pos, 1, early.stream);
    });

    CUDA_CHECK(cudaSetDevice(main.device));
    const bool out_f32 =
        weights_->output.type == GGML_TYPE_F32 || weights_->output.type == GGML_TYPE_BF16;
    auto main_body = [&]() {
        handoff_copy(main.step.h, d_xfer_, c_.n_embd, nullptr, nullptr, 0, main.stream);
        run_shard_layers(main, main.step, 1, nullptr, -1, nullptr, &weights_->output_norm, out_f32);
        run_head(main, main.step, 1, false, nullptr, /*pre_norm_ready=*/true);
    };
    g_main_greedy_ = capture_graph(main.stream, [&]() {
        main_body();
        argmax_next(logits_, static_cast<int>(c_.n_vocab), argmax_v_, argmax_i_, main.d_pos, d_n_prompt_, d_seq_,
                    max_ctx_, d_last_, main.stream);
        advance_pos(main.d_pos, 1, main.stream);
        CUDA_CHECK(cudaMemcpyAsync(h_last_, d_last_, sizeof(int32_t), cudaMemcpyDeviceToHost, main.stream));
    });
    g_main_sample_ = capture_graph(main.stream, [&]() {
        main_body();
        sample_next(logits_, static_cast<int>(c_.n_vocab), d_sample_, main.d_pos, d_n_prompt_, d_seq_, max_ctx_,
                    d_last_, sample_scratch_, main.stream);
        advance_pos(main.d_pos, 1, main.stream);
        CUDA_CHECK(cudaMemcpyAsync(h_last_, d_last_, sizeof(int32_t), cudaMemcpyDeviceToHost, main.stream));
    });
}

int Engine::prefill(std::span<const int32_t> tokens, Dumper* dump, bool all_logits,
                    std::vector<float>* out_all_logits, const MultimodalInput* mm) {
    const int n = static_cast<int>(tokens.size());
    if (n <= 0 || n > max_ctx_) {
        throw std::runtime_error(strfmt("prefill: %d tokens outside [1, %d]", n, max_ctx_));
    }

    static const std::vector<ImageSpan> kEmptySpans;
    const std::vector<ImageSpan>&       new_spans  = (mm != nullptr) ? mm->spans : kEmptySpans;
    const int                           max_rewind = swa_ring_ - static_cast<int>(c_.n_swa);
    auto compute_valid_lcp = [&](const std::vector<int32_t>& old_toks, const std::vector<ImageSpan>& old_spans,
                                 int old_len, int swa_floor) -> int {
        const int limit = std::min(n - 1, old_len);
        int       m     = 0;
        while (m < limit && old_toks[m] == tokens[m]) ++m;
        auto has_exact = [](const std::vector<ImageSpan>& spans, const ImageSpan& target) {
            for (const auto& s : spans) {
                if (s == target) return true;
            }
            return false;
        };
        for (const auto& s : old_spans) {
            if (s.start < m && (!has_exact(new_spans, s) || s.start + s.count > m)) m = std::min(m, s.start);
        }
        for (const auto& s : new_spans) {
            if (s.start < m && (!has_exact(old_spans, s) || s.start + s.count > m)) m = std::min(m, s.start);
        }
        const int eff_floor = std::max(swa_floor, std::max(0, old_len - swa_ring_));
        if (old_len - m > max_rewind) m = 0;
        if (m > 0 && std::max(0, m - static_cast<int>(c_.n_swa)) < eff_floor) m = 0;
        return m;
    };

    // Compute exact reusable KV prefix on GPU (never reuse when dumping or requesting all_logits)
    int lcp = 0;
    if (!dump && !all_logits && !cached_tokens_.empty()) {
        lcp = compute_valid_lcp(cached_tokens_, cached_spans_, kv_len_, gpu_swa_floor_);
    }

    // Check host-RAM multi-session KV pool for a better prefix match (or preserve outgoing GPU session on context switch!)
    if (!dump && !all_logits && ram_cache_cap_bytes_ > 0) {
        size_t best_idx = SIZE_MAX;
        int    best_lcp = lcp;
        for (size_t i = 0; i < ram_cache_.size(); ++i) {
            const KvSnapshot& snap  = ram_cache_[i];
            const int         limit = std::min(n - 1, snap.kv_len);
            if (limit <= best_lcp) continue;
            const int m = compute_valid_lcp(snap.tokens, snap.spans, snap.kv_len, snap.swa_floor);
            if (m > best_lcp) {
                best_lcp = m;
                best_idx = i;
            }
        }
        if (best_idx != SIZE_MAX && best_lcp >= 64) {
            const uint64_t target_id = ram_cache_[best_idx].id;
            if (kv_len_ >= 64) save_gpu_to_ram_cache(/*protect_id=*/target_id);
            // Re-locate target_id after potential vector reallocation/eviction
            for (KvSnapshot& s : ram_cache_) {
                if (s.id == target_id) {
                    s.last_used = ++ram_lru_clock_;
                    const bool is_continuation =
                        (s.kv_len - best_lcp <= 128 && best_lcp >= 128) ||
                        (static_cast<int64_t>(best_lcp) * 5 >= static_cast<int64_t>(s.kv_len) * 4);
                    active_snap_id_ = is_continuation ? s.id : 0;
                    restore_ram_snapshot(s, best_lcp);
                    lcp = best_lcp;
                    break;
                }
            }
        } else if (kv_len_ >= 64 && (kv_len_ - lcp) > 256) {
            // New unrelated conversation arriving while GPU holds a live session: snapshot outgoing GPU session to RAM!
            save_gpu_to_ram_cache();
            active_snap_id_ = 0;
        }
    }

    // Stage visual embeddings onto shards_[0] only if any visual token falls inside the uncached suffix [lcp, n)
    const float*   use_mm_embd = nullptr;
    const int32_t* use_mm_idx  = nullptr;
    if (mm != nullptr && !mm->img_embd.empty() && static_cast<int>(mm->img_idx.size()) == n) {
        bool need_mm = false;
        for (const ImageSpan& sp : mm->spans) {
            if (sp.start + sp.count > lcp) {
                need_mm = true;
                break;
            }
        }
        if (need_mm) {
            Shard& s0 = shards_[0];
            CUDA_CHECK(cudaSetDevice(s0.device));
            if (mm->img_embd.size() > d_mm_embd_cap_) {
                if (d_mm_embd_) CUDA_CHECK(cudaFree(d_mm_embd_));
                CUDA_CHECK(cudaMalloc(&d_mm_embd_, mm->img_embd.size() * sizeof(float)));
                d_mm_embd_cap_ = mm->img_embd.size();
            }
            if (mm->img_idx.size() > d_mm_idx_cap_) {
                if (d_mm_idx_) CUDA_CHECK(cudaFree(d_mm_idx_));
                CUDA_CHECK(cudaMalloc(&d_mm_idx_, mm->img_idx.size() * sizeof(int32_t)));
                d_mm_idx_cap_ = mm->img_idx.size();
            }
            CUDA_CHECK(cudaMemcpyAsync(d_mm_embd_, mm->img_embd.data(), mm->img_embd.size() * sizeof(float),
                                       cudaMemcpyHostToDevice, s0.stream));
            CUDA_CHECK(cudaMemcpyAsync(d_mm_idx_, mm->img_idx.data(), mm->img_idx.size() * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, s0.stream));
            use_mm_embd = d_mm_embd_;
            use_mm_idx  = d_mm_idx_;
        }
    }

    std::memcpy(h_seq_, tokens.data(), static_cast<size_t>(n) * sizeof(int32_t));
    if (out_all_logits) out_all_logits->clear();

    // Set positions to lcp on all shards
    for (Shard& s : shards_) {
        CUDA_CHECK(cudaSetDevice(s.device));
        CUDA_CHECK(cudaMemcpyAsync(s.d_pos, &lcp, sizeof(int32_t), cudaMemcpyHostToDevice, s.stream));
    }
    Shard& main = shards_.back();
    CUDA_CHECK(cudaSetDevice(main.device));
    CUDA_CHECK(cudaMemcpyAsync(d_n_prompt_, &n, sizeof(int32_t), cudaMemcpyHostToDevice, main.stream));

    const int n_eval     = n - lcp;
    const int E          = static_cast<int>(c_.n_embd);
    const int dflash_swa = dflash_ ? static_cast<int>(dflash_->config().n_swa) : 0;
    if (lcp == 0) {
        gpu_swa_floor_    = 0;
        gpu_df_swa_floor_ = 0;
    }
    bool df_was_reset = false;
    if (dflash_) {
        if (lcp == 0 || dflash_->kv_len() < lcp ||
            (dflash_->kv_len() - lcp) > (dflash_->ring_cap() - dflash_swa) ||
            std::max(0, lcp - dflash_swa) < std::max(gpu_df_swa_floor_, std::max(0, dflash_->kv_len() - dflash_->ring_cap()))) {
            dflash_->reset();
            gpu_df_swa_floor_ = 0;
            df_was_reset      = (lcp > 0);
        } else {
            dflash_->set_kv_len(lcp);
        }
    }

    if (shards_.size() == 1 || dump != nullptr || all_logits || dflash_ != nullptr) {
        // Sequential chunk path (single-GPU, parity dump, all_logits, or DFlash-2 feature tap/inject)
        for (int off = 0; off < n_eval; off += chunk_) {
            const int  T          = std::min(chunk_, n_eval - off);
            const bool last       = (off + T == n_eval);
            const bool want_df    = (dflash_ != nullptr && !dump && (lcp + off + T > n - dflash_swa));
            if (want_df && df_was_reset) {
                gpu_df_swa_floor_ = lcp + off;
                df_was_reset      = false;
            }
            if (shards_.size() == 1) {
                Shard&   s = shards_[0];
                Buffers& b = (T == 1) ? s.step : s.batch;
                CUDA_CHECK(cudaSetDevice(s.device));
                embed_tokens_norm_gpu(tok_embd_, d_seq_, s.d_pos, T, c_.rms_norm_eps, b.h, s.stream, true, use_mm_embd,
                                      use_mm_idx);
                if (dump && dump->wants("embd_norm")) dump->add("embd_norm", b.h, {E}, s.stream, T);
                run_shard_layers(s, b, T, dump, lcp + off, want_df ? d_target_feats_ : nullptr);
                if (want_df) dflash_->inject(d_target_feats_, lcp + off, T, s.stream);
                if (all_logits) {
                    const int V = static_cast<int>(c_.n_vocab);
                    for (int t = 0; t < T; ++t) {
                        const float* ht = b.h + static_cast<size_t>(t) * E;
                        rms_norm(ht, reinterpret_cast<const float*>(weights_->output_norm.data), b.xn, 1, E,
                                 c_.rms_norm_eps, s.stream, b.xn_q8.q, b.xn_q8.ds);
                        if (dump && dump->wants("result_norm")) dump->add("result_norm", b.xn, {E}, s.stream, 1);
                        s.gemm->run(weights_->output, Act{b.xn, b.xn_q8, nullptr}, 1, logits_);
                        logit_scale_softcap(logits_, V, c_.logit_scale, c_.final_logit_softcapping, s.stream);
                        if (dump && dump->wants("result_output")) dump->add("result_output", logits_, {V}, s.stream, 1);
                        if (out_all_logits) {
                            const size_t cur_sz = out_all_logits->size();
                            out_all_logits->resize(cur_sz + V);
                            CUDA_CHECK(cudaMemcpyAsync(out_all_logits->data() + cur_sz, logits_,
                                                       static_cast<size_t>(V) * sizeof(float), cudaMemcpyDeviceToHost,
                                                       s.stream));
                            CUDA_CHECK(cudaStreamSynchronize(s.stream));
                        }
                    }
                } else if (last) {
                    run_head(s, b, T, false, dump);
                }
                advance_pos(s.d_pos, T, s.stream);
            } else {
                Shard&   early = shards_[0];
                Shard&   m     = shards_[1];
                Buffers& be    = (T == 1) ? early.step : early.batch;
                Buffers& bm    = (T == 1) ? m.step : m.batch;
                CUDA_CHECK(cudaSetDevice(early.device));
                embed_tokens_norm_gpu(tok_embd_, d_seq_, early.d_pos, T, c_.rms_norm_eps, be.h, early.stream, true,
                                  use_mm_embd, use_mm_idx);
                if (dump && dump->wants("embd_norm")) dump->add("embd_norm", be.h, {E}, early.stream, T);
                run_shard_layers(early, be, T, dump, lcp + off, want_df ? d_tap_xfer_ : nullptr);
                handoff_copy(fwd_[0], be.h, static_cast<size_t>(T) * E, nullptr, nullptr, 0, early.stream);
                advance_pos(early.d_pos, T, early.stream);
                CUDA_CHECK(cudaEventRecord(ev_fwd_w_[0], early.stream));

                CUDA_CHECK(cudaSetDevice(m.device));
                CUDA_CHECK(cudaStreamWaitEvent(m.stream, ev_fwd_w_[0], 0));
                if (want_df) {
                    CUDA_CHECK(cudaMemcpyAsync(d_target_feats_, d_tap_xfer_,
                                               static_cast<size_t>(T) * n_tap_layers_ * E * sizeof(float),
                                               cudaMemcpyHostToDevice, m.stream));
                }
                handoff_copy(bm.h, fwd_[0], static_cast<size_t>(T) * E, nullptr, nullptr, 0, m.stream);
                run_shard_layers(m, bm, T, dump, lcp + off, want_df ? d_target_feats_ : nullptr);
                if (want_df) dflash_->inject(d_target_feats_, lcp + off, T, m.stream);
                if (all_logits) {
                    const int V = static_cast<int>(c_.n_vocab);
                    for (int t = 0; t < T; ++t) {
                        const float* ht = bm.h + static_cast<size_t>(t) * E;
                        rms_norm(ht, reinterpret_cast<const float*>(weights_->output_norm.data), bm.xn, 1, E,
                                 c_.rms_norm_eps, m.stream, bm.xn_q8.q, bm.xn_q8.ds);
                        if (dump && dump->wants("result_norm")) dump->add("result_norm", bm.xn, {E}, m.stream, 1);
                        m.gemm->run(weights_->output, Act{bm.xn, bm.xn_q8, nullptr}, 1, logits_);
                        logit_scale_softcap(logits_, V, c_.logit_scale, c_.final_logit_softcapping, m.stream);
                        if (dump && dump->wants("result_output")) dump->add("result_output", logits_, {V}, m.stream, 1);
                        if (out_all_logits) {
                            const size_t cur_sz = out_all_logits->size();
                            out_all_logits->resize(cur_sz + V);
                            CUDA_CHECK(cudaMemcpyAsync(out_all_logits->data() + cur_sz, logits_,
                                                       static_cast<size_t>(V) * sizeof(float), cudaMemcpyDeviceToHost,
                                                       m.stream));
                            CUDA_CHECK(cudaStreamSynchronize(m.stream));
                        }
                    }
                } else if (last) {
                    run_head(m, bm, T, false, dump);
                }
                advance_pos(m.d_pos, T, m.stream);
                CUDA_CHECK(cudaStreamSynchronize(m.stream));
            }
        }
    } else {
        // Dual-GPU 2-stage pipelined prefill: overlaps GPU 1 (3060) chunk c+1 with GPU 0 (4090) chunk c!
        // For short-context single-chunk prompts (lcp < 16K), micro-chunk 2x256 overlaps both GPUs;
        // at long context (lcp >= 16K), full 512 chunks avoid 2x KV reads and saturate all 128 SMs via Split-KV FA2.
        Shard&    early     = shards_[0];
        Shard&    m         = shards_[1];
        const int eff_chunk = (lcp < 16384 && n_eval >= 256 && n_eval <= chunk_) ? ((n_eval / 2 + 63) & ~63) : chunk_;
        const int n_chk     = (n_eval + eff_chunk - 1) / eff_chunk;
        for (int ci = 0; ci < n_chk; ++ci) {
            const int  slot = ci & 1;
            const int  off  = ci * eff_chunk;
            const int  T    = std::min(eff_chunk, n_eval - off);
            const bool last = (ci == n_chk - 1);
            Buffers&   be   = (T == 1) ? early.step : early.batch;
            Buffers&   bm   = (T == 1) ? m.step : m.batch;

            CUDA_CHECK(cudaSetDevice(early.device));
            if (ci >= 2) CUDA_CHECK(cudaStreamWaitEvent(early.stream, ev_fwd_r_[slot], 0));
            embed_tokens_norm_gpu(tok_embd_, d_seq_, early.d_pos, T, c_.rms_norm_eps, be.h, early.stream, true,
                                  use_mm_embd, use_mm_idx);
            run_shard_layers(early, be, T, nullptr, lcp + off);
            handoff_copy(fwd_[slot], be.h, static_cast<size_t>(T) * E, nullptr, nullptr, 0, early.stream);
            advance_pos(early.d_pos, T, early.stream);
            CUDA_CHECK(cudaEventRecord(ev_fwd_w_[slot], early.stream));

            CUDA_CHECK(cudaSetDevice(m.device));
            CUDA_CHECK(cudaStreamWaitEvent(m.stream, ev_fwd_w_[slot], 0));
            handoff_copy(bm.h, fwd_[slot], static_cast<size_t>(T) * E, nullptr, nullptr, 0, m.stream);
            CUDA_CHECK(cudaEventRecord(ev_fwd_r_[slot], m.stream));
            run_shard_layers(m, bm, T, nullptr, lcp + off);
            if (last) run_head(m, bm, T, false, nullptr);
            advance_pos(m.d_pos, T, m.stream);
        }
    }

    CUDA_CHECK(cudaSetDevice(main.device));
    CUDA_CHECK(cudaStreamSynchronize(main.stream));
    if (shards_.size() > 1) {
        CUDA_CHECK(cudaSetDevice(shards_[0].device));
        CUDA_CHECK(cudaStreamSynchronize(shards_[0].stream));
        CUDA_CHECK(cudaSetDevice(main.device));
    }

    // Release oversized transient visual embedding staging buffer so GPU 0 keeps max headroom
    if (d_mm_embd_ != nullptr && d_mm_embd_cap_ * sizeof(float) > (32ull << 20)) {
        CUDA_CHECK(cudaSetDevice(shards_[0].device));
        CUDA_CHECK(cudaFree(d_mm_embd_));
        d_mm_embd_     = nullptr;
        d_mm_embd_cap_ = 0;
        CUDA_CHECK(cudaSetDevice(main.device));
    }

    cached_tokens_.assign(tokens.begin(), tokens.end());
    cached_spans_ = new_spans;
    kv_len_       = n;
    return lcp;
}

int32_t Engine::sample_current(const SampleParams& params, bool greedy) {
    Shard& main = shards_.back();
    CUDA_CHECK(cudaSetDevice(main.device));
    // Sample at position (kv_len_ - 1) so penalties see tokens [0 .. kv_len_ - 1]
    const int32_t p_last = kv_len_ - 1;
    CUDA_CHECK(cudaMemcpyAsync(main.d_pos, &p_last, sizeof(int32_t), cudaMemcpyHostToDevice, main.stream));
    if (greedy || params.temperature <= 0.0f) {
        argmax_next(logits_, static_cast<int>(c_.n_vocab), argmax_v_, argmax_i_, main.d_pos, d_n_prompt_, d_seq_,
                    max_ctx_, d_last_, main.stream);
    } else {
        CUDA_CHECK(cudaMemcpyAsync(d_sample_, &params, sizeof(SampleParams), cudaMemcpyHostToDevice, main.stream));
        sample_next(logits_, static_cast<int>(c_.n_vocab), d_sample_, main.d_pos, d_n_prompt_, d_seq_, max_ctx_,
                    d_last_, sample_scratch_, main.stream);
    }
    advance_pos(main.d_pos, 1, main.stream); // restore d_pos = kv_len_
    CUDA_CHECK(cudaMemcpyAsync(h_last_, d_last_, sizeof(int32_t), cudaMemcpyDeviceToHost, main.stream));
    CUDA_CHECK(cudaStreamSynchronize(main.stream));
    return *h_last_;
}

int32_t Engine::step_and_sample(int32_t token, const SampleParams& params, bool greedy, Dumper* dump) {
    if (kv_len_ >= max_ctx_) {
        throw std::runtime_error(strfmt("context limit %d reached", max_ctx_));
    }
    h_seq_[kv_len_] = token;
    cached_tokens_.push_back(token);

    Shard&     main    = shards_.back();
    const bool is_grdy = greedy || params.temperature <= 0.0f;

    if (!is_grdy) {
        CUDA_CHECK(cudaSetDevice(main.device));
        CUDA_CHECK(cudaMemcpyAsync(d_sample_, &params, sizeof(SampleParams), cudaMemcpyHostToDevice, main.stream));
    }

    if (use_graphs_ && !dump) {
        ensure_graphs();
        if (shards_.size() == 1) {
            CUDA_CHECK(cudaSetDevice(main.device));
            CUDA_CHECK(cudaGraphLaunch(is_grdy ? g_main_greedy_ : g_main_sample_, main.stream));
            CUDA_CHECK(cudaStreamSynchronize(main.stream));
        } else {
            Shard& early = shards_[0];
            CUDA_CHECK(cudaSetDevice(early.device));
            CUDA_CHECK(cudaGraphLaunch(g_early_, early.stream));
            CUDA_CHECK(cudaEventRecord(ev_step_, early.stream));

            CUDA_CHECK(cudaSetDevice(main.device));
            CUDA_CHECK(cudaStreamWaitEvent(main.stream, ev_step_, 0));
            CUDA_CHECK(cudaGraphLaunch(is_grdy ? g_main_greedy_ : g_main_sample_, main.stream));
            CUDA_CHECK(cudaStreamSynchronize(main.stream));
        }
    } else {
        const int E = static_cast<int>(c_.n_embd);
        if (shards_.size() == 1) {
            CUDA_CHECK(cudaSetDevice(main.device));
            embed_tokens_norm_gpu(tok_embd_, d_seq_, main.d_pos, 1, c_.rms_norm_eps, main.step.h, main.stream);
            if (dump && dump->wants("embd_norm")) dump->add("embd_norm", main.step.h, {E}, main.stream, 1);
            run_shard_layers(main, main.step, 1, dump);
            run_head(main, main.step, 1, false, dump);
        } else {
            Shard& early = shards_[0];
            CUDA_CHECK(cudaSetDevice(early.device));
            embed_tokens_norm_gpu(tok_embd_, d_seq_, early.d_pos, 1, c_.rms_norm_eps, early.step.h, early.stream);
            if (dump && dump->wants("embd_norm")) dump->add("embd_norm", early.step.h, {E}, early.stream, 1);
            run_shard_layers(early, early.step, 1, dump);
            handoff_copy(d_xfer_, early.step.h, c_.n_embd, nullptr, nullptr, 0, early.stream);
            advance_pos(early.d_pos, 1, early.stream);
            CUDA_CHECK(cudaEventRecord(ev_step_, early.stream));

            CUDA_CHECK(cudaSetDevice(main.device));
            CUDA_CHECK(cudaStreamWaitEvent(main.stream, ev_step_, 0));
            handoff_copy(main.step.h, d_xfer_, c_.n_embd, nullptr, nullptr, 0, main.stream);
            run_shard_layers(main, main.step, 1, dump);
            run_head(main, main.step, 1, false, dump);
        }
        if (is_grdy) {
            argmax_next(logits_, static_cast<int>(c_.n_vocab), argmax_v_, argmax_i_, main.d_pos, d_n_prompt_, d_seq_,
                        max_ctx_, d_last_, main.stream);
        } else {
            sample_next(logits_, static_cast<int>(c_.n_vocab), d_sample_, main.d_pos, d_n_prompt_, d_seq_, max_ctx_,
                        d_last_, sample_scratch_, main.stream);
        }
        advance_pos(main.d_pos, 1, main.stream);
        CUDA_CHECK(cudaMemcpyAsync(h_last_, d_last_, sizeof(int32_t), cudaMemcpyDeviceToHost, main.stream));
        CUDA_CHECK(cudaStreamSynchronize(main.stream));
    }

    ++kv_len_;
    return *h_last_;
}

void Engine::ensure_dflash_graph(bool greedy) {
    if (!use_graphs_ || !dflash_ || shards_.size() != 1) return;
    cudaGraphExec_t& slot = greedy ? g_dflash_greedy_ : g_dflash_sample_;
    if (slot != nullptr) return;
    Shard&    main    = shards_[0];
    const int n_draft = dflash_n_draft_;
    const int B       = n_draft + 1;
    const int V       = static_cast<int>(c_.n_vocab);
    CUDA_CHECK(cudaSetDevice(main.device));
    const bool out_f32 =
        weights_->output.type == GGML_TYPE_F32 || weights_->output.type == GGML_TYPE_BF16;
    slot = capture_graph(main.stream, [&]() {
        dflash_->draft_block_dev(d_df_params_, main.d_pos, n_draft, tok_embd_, weights_->output, !greedy, d_draft_ids_,
                                 d_q_ids_, d_q_probs_, main.stream);
        copy_draft_to_seq_dev_kernel<<<1, 32, 0, main.stream>>>(d_seq_, d_draft_ids_, main.d_pos, B);
        CUDA_CHECK(cudaGetLastError());
        Buffers& b = main.batch;
        embed_tokens_norm_gpu(tok_embd_, d_seq_, main.d_pos, B, c_.rms_norm_eps, b.h, main.stream);
        run_shard_layers(main, b, B, nullptr, /*host_pos=*/-2, d_target_feats_, &weights_->output_norm, out_f32);
        main.gemm->run_head(weights_->output, Act{b.xn, b.xn_q8, nullptr}, B, logits_blk_, c_.logit_scale,
                            c_.final_logit_softcapping);
        sample_verify_dflash(logits_blk_, V, B, d_sample_, greedy, main.d_pos, d_seq_, d_draft_ids_, d_q_ids_,
                             d_q_probs_, dflash_->config().selector_top_k, d_verify_out_, d_accepted_,
                             sample_scratch_blk_, main.stream);
        dflash_->inject_dev(d_target_feats_, main.d_pos, B, main.stream, d_accepted_);
        CUDA_CHECK(cudaMemcpyAsync(h_draft_ids_, d_draft_ids_, B * sizeof(int32_t), cudaMemcpyDeviceToHost,
                                   main.stream));
        CUDA_CHECK(cudaMemcpyAsync(h_verify_out_, d_verify_out_, B * sizeof(int32_t), cudaMemcpyDeviceToHost,
                                   main.stream));
        CUDA_CHECK(cudaMemcpyAsync(h_accepted_, d_accepted_, n_draft * sizeof(uint8_t), cudaMemcpyDeviceToHost,
                                   main.stream));
    });
}

void Engine::step_dflash(int32_t anchor_token, const SampleParams& params, bool greedy,
                         std::vector<int32_t>& out_tokens) {
    out_tokens.clear();
    if (!dflash_) {
        out_tokens.push_back(step_and_sample(anchor_token, params, greedy));
        return;
    }
    const int avail   = max_ctx_ - kv_len_ - 1;
    const int n_draft = std::min(dflash_n_draft_, avail);
    if (n_draft <= 0) {
        out_tokens.push_back(step_and_sample(anchor_token, params, greedy));
        return;
    }

    const int  B       = n_draft + 1;
    const int  E       = static_cast<int>(c_.n_embd);
    const int  V       = static_cast<int>(c_.n_vocab);
    const int  old_pos = kv_len_;
    const bool is_grdy = greedy || params.temperature <= 0.0f;
    Shard&     main    = shards_.back();
    CUDA_CHECK(cudaSetDevice(main.device));

    const uint64_t         df_seed = params.seed ^ (static_cast<uint64_t>(old_pos) * 0x9E3779B97F4A7C15ull);
    const DFlashStepParams df_sp{anchor_token, params.temperature, df_seed, params.top_k, params.top_p, params.min_p};
    CUDA_CHECK(cudaMemcpyAsync(d_df_params_, &df_sp, sizeof(DFlashStepParams), cudaMemcpyHostToDevice, main.stream));
    if (!is_grdy) {
        CUDA_CHECK(cudaMemcpyAsync(d_sample_, &params, sizeof(SampleParams), cudaMemcpyHostToDevice, main.stream));
    }

    static const bool prof      = (std::getenv("GLIMMER_PROFILE") != nullptr);
    const bool        use_graph = use_graphs_ && shards_.size() == 1 && n_draft == dflash_n_draft_ && dflash_warmed_;
    cudaEvent_t       ev0 = nullptr, ev1 = nullptr, ev2 = nullptr, ev3 = nullptr, ev4 = nullptr, ev5 = nullptr;
    if (prof) {
        cudaEventCreate(&ev0); cudaEventCreate(&ev4); cudaEventCreate(&ev5);
        if (!use_graph) { cudaEventCreate(&ev1); cudaEventCreate(&ev2); cudaEventCreate(&ev3); }
        cudaEventRecord(ev0, main.stream);
    }

    if (use_graph) {
        ensure_dflash_graph(is_grdy);
        CUDA_CHECK(cudaGraphLaunch(is_grdy ? g_dflash_greedy_ : g_dflash_sample_, main.stream));
    } else {
        // 1. Draft B - 1 tokens in one 5-layer DFlash-2 pass + GPU selector walk
        dflash_->draft_block_dev(d_df_params_, main.d_pos, n_draft, tok_embd_, weights_->output, !is_grdy, d_draft_ids_,
                                 d_q_ids_, d_q_probs_, main.stream);
        if (prof) cudaEventRecord(ev1, main.stream);

        // 2. Stage [anchor_token, d_1..d_{B-1}] directly into d_seq_[old_pos .. old_pos + B - 1]
        copy_draft_to_seq_dev_kernel<<<1, 32, 0, main.stream>>>(d_seq_, d_draft_ids_, main.d_pos, B);
        CUDA_CHECK(cudaGetLastError());

        // 3. Target batched verification pass for T = B tokens + feature tapping for [2, 14, 26, 38, 50]
        const bool out_f32 =
            weights_->output.type == GGML_TYPE_F32 || weights_->output.type == GGML_TYPE_BF16;
        if (shards_.size() == 1) {
            Buffers& b = main.batch;
            embed_tokens_norm_gpu(tok_embd_, d_seq_, main.d_pos, B, c_.rms_norm_eps, b.h, main.stream);
            run_shard_layers(main, b, B, nullptr, /*host_pos=*/-2, d_target_feats_, &weights_->output_norm, out_f32);
        } else {
            Shard&   early = shards_[0];
            Buffers& be    = early.batch;
            Buffers& bm    = main.batch;
            CUDA_CHECK(cudaEventRecord(main.ev_done, main.stream));

            CUDA_CHECK(cudaSetDevice(early.device));
            CUDA_CHECK(cudaStreamWaitEvent(early.stream, main.ev_done, 0));
            embed_tokens_norm_gpu(tok_embd_, d_seq_, early.d_pos, B, c_.rms_norm_eps, be.h, early.stream);
            run_shard_layers(early, be, B, nullptr, /*host_pos=*/-2, d_tap_xfer_);
            handoff_copy(fwd_[0], be.h, static_cast<size_t>(B) * E, nullptr, nullptr, 0, early.stream);
            CUDA_CHECK(cudaEventRecord(ev_fwd_w_[0], early.stream));

            CUDA_CHECK(cudaSetDevice(main.device));
            CUDA_CHECK(cudaStreamWaitEvent(main.stream, ev_fwd_w_[0], 0));
            CUDA_CHECK(cudaMemcpyAsync(d_target_feats_, d_tap_xfer_,
                                       static_cast<size_t>(B) * n_tap_layers_ * E * sizeof(float),
                                       cudaMemcpyHostToDevice, main.stream));
            handoff_copy(bm.h, fwd_[0], static_cast<size_t>(B) * E, nullptr, nullptr, 0, main.stream);
            run_shard_layers(main, bm, B, nullptr, /*host_pos=*/-2, d_target_feats_, &weights_->output_norm, out_f32);
        }
        if (prof) cudaEventRecord(ev2, main.stream);

        // 4. Batched LM head over all B tokens in ONE MMQ call (output_norm already fused into layer 51!)
        Buffers& bm = main.batch;
        main.gemm->run_head(weights_->output, Act{bm.xn, bm.xn_q8, nullptr}, B, logits_blk_, c_.logit_scale,
                            c_.final_logit_softcapping);
        if (prof) cudaEventRecord(ev3, main.stream);

        // 5. Verify all B positions in parallel on GPU (exact greedy or exact rejection sampling)
        sample_verify_dflash(logits_blk_, V, B, d_sample_, is_grdy, main.d_pos, d_seq_, d_draft_ids_, d_q_ids_,
                             d_q_probs_, dflash_->config().selector_top_k, d_verify_out_, d_accepted_,
                             sample_scratch_blk_, main.stream);

        CUDA_CHECK(cudaMemcpyAsync(h_draft_ids_, d_draft_ids_, B * sizeof(int32_t), cudaMemcpyDeviceToHost,
                                   main.stream));
        CUDA_CHECK(cudaMemcpyAsync(h_verify_out_, d_verify_out_, B * sizeof(int32_t), cudaMemcpyDeviceToHost,
                                   main.stream));
        CUDA_CHECK(cudaMemcpyAsync(h_accepted_, d_accepted_, n_draft * sizeof(uint8_t), cudaMemcpyDeviceToHost,
                                   main.stream));
        dflash_warmed_ = true;
    }

    if (prof) cudaEventRecord(ev4, main.stream);
    CUDA_CHECK(cudaStreamSynchronize(main.stream));

    // 6. Accept longest matching prefix + 1 bonus/correction token
    int k = 0;
    for (; k < n_draft; ++k) {
        if (h_accepted_[k]) {
            out_tokens.push_back(h_draft_ids_[k + 1]);
        } else {
            out_tokens.push_back(h_verify_out_[k]);
            break;
        }
    }
    if (k == n_draft) {
        out_tokens.push_back(h_verify_out_[n_draft]);
    }
    const int n_commit = static_cast<int>(out_tokens.size()); // k + 1 in [1..B]

    // 7. Commit target KV positions [old_pos .. old_pos + n_commit - 1] & inject accepted features into DFlash-2!
    cached_tokens_.push_back(anchor_token);
    for (int i = 0; i < n_commit - 1; ++i) cached_tokens_.push_back(out_tokens[i]);
    kv_len_        = old_pos + n_commit;
    gpu_swa_floor_ = std::max(gpu_swa_floor_, std::max(0, old_pos + B - swa_ring_));

    for (Shard& s : shards_) {
        CUDA_CHECK(cudaSetDevice(s.device));
        CUDA_CHECK(cudaMemcpyAsync(s.d_pos, &kv_len_, sizeof(int32_t), cudaMemcpyHostToDevice, s.stream));
    }
    CUDA_CHECK(cudaSetDevice(main.device));
    if (use_graph) {
        dflash_->set_kv_len(kv_len_);
    } else {
        dflash_->inject(d_target_feats_, old_pos, n_commit, main.stream);
    }
    if (prof) {
        cudaEventRecord(ev5, main.stream);
        cudaEventSynchronize(ev5);
        float t_all = 0, t_inject = 0, t_dr = 0, t_tgt = 0, t_lm = 0, t_ver = 0;
        cudaEventElapsedTime(&t_all, ev0, ev4);
        cudaEventElapsedTime(&t_inject, ev4, ev5);
        if (!use_graph) {
            cudaEventElapsedTime(&t_dr, ev0, ev1);
            cudaEventElapsedTime(&t_tgt, ev1, ev2);
            cudaEventElapsedTime(&t_lm, ev2, ev3);
            cudaEventElapsedTime(&t_ver, ev3, ev4);
        }
        static double s_all = 0, s_in = 0, s_dr = 0, s_tgt = 0, s_lm = 0, s_ver = 0;
        static int    cnt = 0;
        if (cnt >= 2) { // skip step 0 warmup + step 1 graph capture
            s_all += t_all;
            s_in += t_inject;
            s_dr += t_dr;
            s_tgt += t_tgt;
            s_lm += t_lm;
            s_ver += t_ver;
        }
        ++cnt;
        if (cnt == 16) {
            const int n_avg = cnt - 2;
            if (!use_graph) {
                std::fprintf(stderr,
                             "\n[dflash-prof avg %d steps (graph=0)] draft=%.2f | target52=%.2f | lm=%.2f | ver=%.2f "
                             "(sub=%.2f) | inject=%.2f | sum=%.2f ms\n",
                             n_avg, s_dr / n_avg, s_tgt / n_avg, s_lm / n_avg, s_ver / n_avg, s_all / n_avg,
                             s_in / n_avg, (s_all + s_in) / n_avg);
            } else {
                std::fprintf(stderr,
                             "\n[dflash-prof avg %d steps (graph=%d)] draft+verify+lm+sample=%.2f ms | inject=%.2f ms | "
                             "sum=%.2f ms\n",
                             n_avg, use_graph ? 1 : 0, s_all / n_avg, s_in / n_avg, (s_all + s_in) / n_avg);
            }
        }
        cudaEventDestroy(ev0); cudaEventDestroy(ev4); cudaEventDestroy(ev5);
        if (ev1) cudaEventDestroy(ev1);
        if (ev2) cudaEventDestroy(ev2);
        if (ev3) cudaEventDestroy(ev3);
    }

    ++dflash_steps_;
    dflash_drafted_ += static_cast<uint64_t>(n_draft);
    dflash_accepted_ += static_cast<uint64_t>(n_commit - 1);
}

void Engine::copy_logits(std::vector<float>& out) {
    Shard& main = shards_.back();
    CUDA_CHECK(cudaSetDevice(main.device));
    out.resize(c_.n_vocab);
    CUDA_CHECK(cudaMemcpyAsync(out.data(), logits_, static_cast<size_t>(c_.n_vocab) * sizeof(float),
                               cudaMemcpyDeviceToHost, main.stream));
    CUDA_CHECK(cudaStreamSynchronize(main.stream));
}

} // namespace glimmer
