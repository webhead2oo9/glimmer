#include "engine.h"

#include "common.h"
#include "cuda_util.h"
#include "dumper.h"
#include "gguf.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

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
        used_main += 2400ull << 20; // 1.75 GiB DFlash2 weights + 80 MiB SWA KV + ~550 MiB verify/tap/logits_blk scratch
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
      use_graphs_(o.use_graphs),
      tok_embd_(f, f.tensor("token_embd.weight"), o.io_threads) {
    if (max_ctx_ <= 0) throw std::runtime_error("max_ctx must be > 0");
    if ((swa_ring_ & (swa_ring_ - 1)) != 0 || swa_ring_ < static_cast<int>(c_.n_swa) + chunk_) {
        // Auto-bump swa_ring to next power of 2 >= n_swa + chunk
        int r = 1;
        while (r < static_cast<int>(c_.n_swa) + chunk_) r <<= 1;
        swa_ring_ = r;
    }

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
        CUDA_CHECK(cudaEventCreateWithFlags(&s.ev_done, cudaEventDisableTiming));
        for (int b = 0; b < 2; ++b) CUDA_CHECK(cudaEventCreateWithFlags(&s.dma_ev[b], cudaEventDisableTiming));
        s.gemm = std::make_unique<Gemm>(s.stream);

        const uint32_t nl = s.last - s.first;
        s.kv.resize(nl);
        for (uint32_t i = 0; i < nl; ++i) {
            const uint32_t il     = s.first + i;
            const bool     is_swa = c_.is_swa[il] != 0;
            const size_t   cells  = static_cast<size_t>(is_swa ? swa_ring_ : max_ctx_);
            const size_t   elems  = cells * c_.kv_dim();
            KvCache&       kv     = s.kv[i];
            kv.q8                 = kv_q8_;
            kv.ring_cap           = is_swa ? swa_ring_ : 0;
            if (kv_q8_) {
                kv.k  = alloc_as<int8_t>(elems);
                kv.v  = alloc_as<int8_t>(elems);
                kv.ks = alloc_as<__half>(elems / kKvBlock);
                kv.vs = alloc_as<__half>(elems / kKvBlock);
                s.kv_bytes += 2 * (elems + (elems / kKvBlock) * sizeof(__half));
            } else {
                kv.k = alloc_as<__half>(elems);
                kv.v = alloc_as<__half>(elems);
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
        dma_chunk_bytes_     = 16ull << 20; // 2 x 16 MiB = 32 MiB pinned double-buffered DMA staging (L3-friendly)
        for (int b = 0; b < 2; ++b) {
            CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&dma_pin_[b]), dma_chunk_bytes_, cudaHostAllocPortable));
        }
    }

    CUDA_CHECK(cudaSetDevice(shards_.back().device));
    reset();
}

Engine::~Engine() {
    destroy_graphs();
    dflash_.reset();
    for (int i = 0; i < 2; ++i) {
        if (ev_fwd_w_[i]) cudaEventDestroy(ev_fwd_w_[i]);
        if (ev_fwd_r_[i]) cudaEventDestroy(ev_fwd_r_[i]);
        if (dma_pin_[i]) cudaFreeHost(dma_pin_[i]);
    }
    if (ev_step_) cudaEventDestroy(ev_step_);
    for (Shard& s : shards_) {
        cudaSetDevice(s.device);
        s.gemm.reset();
        for (int b = 0; b < 2; ++b) {
            if (s.dma_ev[b]) cudaEventDestroy(s.dma_ev[b]);
        }
        if (s.ev_done) cudaEventDestroy(s.ev_done);
        if (s.stream) cudaStreamDestroy(s.stream);
    }
    if (!shards_.empty()) {
        cudaSetDevice(shards_[0].device);
        if (d_mm_embd_) cudaFree(d_mm_embd_);
        if (d_mm_idx_) cudaFree(d_mm_idx_);
    }
    for (const auto& [dev, p] : allocs_) {
        cudaSetDevice(dev);
        cudaFree(p);
    }
    if (h_tap_xfer_) cudaFreeHost(h_tap_xfer_);
    if (h_draft_ids_) cudaFreeHost(h_draft_ids_);
    if (h_verify_out_) cudaFreeHost(h_verify_out_);
    if (h_accepted_) cudaFreeHost(h_accepted_);
    if (h_last_) cudaFreeHost(h_last_);
    if (h_xfer_) cudaFreeHost(h_xfer_);
    if (h_seq_) cudaFreeHost(h_seq_);
    cudaSetDevice(0);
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
    kv_len_         = 0;
    active_snap_id_ = 0;
    if (dflash_) dflash_->reset();
    for (Shard& s : shards_) {
        CUDA_CHECK(cudaSetDevice(s.device));
        CUDA_CHECK(cudaMemsetAsync(s.d_pos, 0, sizeof(int32_t), s.stream));
    }
    CUDA_CHECK(cudaSetDevice(shards_.back().device));
}

size_t Engine::snapshot_bytes(int kv_len, int df_kv_len) const {
    const size_t row_val_b = kv_q8_ ? static_cast<size_t>(c_.kv_dim())
                                    : static_cast<size_t>(c_.kv_dim()) * sizeof(__half);
    const size_t row_scl_b = kv_q8_ ? (static_cast<size_t>(c_.kv_dim()) / kKvBlock) * sizeof(__half) : 0;
    const size_t n_swa     = static_cast<size_t>(std::min(kv_len, swa_ring_));
    size_t       total     = 0;
    for (const Shard& s : shards_) {
        for (const KvCache& kv : s.kv) {
            const size_t cells = (kv.ring_cap == 0) ? static_cast<size_t>(kv_len) : n_swa;
            total += 2 * cells * (row_val_b + row_scl_b);
        }
    }
    if (dflash_ && df_kv_len > 0) {
        const size_t df_cells = static_cast<size_t>(std::min(df_kv_len, dflash_->ring_cap()));
        total += dflash_->kv_caches().size() * 2 * df_cells * dflash_->kv_cell_bytes();
    }
    return total;
}

void Engine::dma_d2h_slices(Shard& s, const std::vector<DmaSlice>& slices) {
    CUDA_CHECK(cudaSetDevice(s.device));
    struct Pending {
        uint8_t* dst;
        size_t   pin_off;
        size_t   len;
    };
    std::vector<Pending> pend[2];
    pend[0].reserve(32);
    pend[1].reserve(32);
    bool   ev_armed[2] = {false, false};
    int    slot        = 0;
    size_t pin_pos     = 0;

    auto drain = [&](int b) {
        if (!ev_armed[b]) return;
        CUDA_CHECK(cudaEventSynchronize(s.dma_ev[b]));
        for (const Pending& p : pend[b]) {
            std::memcpy(p.dst, dma_pin_[b] + p.pin_off, p.len);
        }
        pend[b].clear();
        ev_armed[b] = false;
    };
    auto flush_slot = [&]() {
        if (pin_pos == 0) return;
        CUDA_CHECK(cudaEventRecord(s.dma_ev[slot], s.stream));
        ev_armed[slot] = true;
        slot ^= 1;
        pin_pos = 0;
        drain(slot);
    };

    for (const DmaSlice& sl : slices) {
        size_t off = 0;
        while (off < sl.len) {
            const size_t take = std::min(dma_chunk_bytes_ - pin_pos, sl.len - off);
            CUDA_CHECK(cudaMemcpyAsync(dma_pin_[slot] + pin_pos, static_cast<const uint8_t*>(sl.dev) + off, take,
                                       cudaMemcpyDeviceToHost, s.stream));
            pend[slot].push_back({sl.host + off, pin_pos, take});
            pin_pos += take;
            off += take;
            if (pin_pos == dma_chunk_bytes_) flush_slot();
        }
    }
    flush_slot();
    drain(0);
    drain(1);
}

void Engine::dma_h2d_slices(Shard& s, const std::vector<DmaSlice>& slices) {
    CUDA_CHECK(cudaSetDevice(s.device));
    bool   busy[2] = {false, false};
    int    slot    = 0;
    size_t pin_pos = 0;
    for (const DmaSlice& sl : slices) {
        size_t off = 0;
        while (off < sl.len) {
            if (pin_pos == 0 && busy[slot]) {
                CUDA_CHECK(cudaEventSynchronize(s.dma_ev[slot]));
                busy[slot] = false;
            }
            const size_t take = std::min(dma_chunk_bytes_ - pin_pos, sl.len - off);
            std::memcpy(dma_pin_[slot] + pin_pos, sl.host + off, take);
            CUDA_CHECK(cudaMemcpyAsync(static_cast<uint8_t*>(sl.dev) + off, dma_pin_[slot] + pin_pos, take,
                                       cudaMemcpyHostToDevice, s.stream));
            pin_pos += take;
            off += take;
            if (pin_pos == dma_chunk_bytes_) {
                CUDA_CHECK(cudaEventRecord(s.dma_ev[slot], s.stream));
                busy[slot] = true;
                slot ^= 1;
                pin_pos = 0;
            }
        }
    }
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
    const int    df_len = dflash_ ? dflash_->kv_len() : 0;
    const size_t need   = snapshot_bytes(kv_len_, df_len);
    if (need > ram_cache_cap_bytes_) return;

    const auto t0 = std::chrono::steady_clock::now();

    // Fast path: reuse active_snap_id_ in-place WITHOUT releasing already-faulted physical RAM pages!
    KvSnapshot* dst      = nullptr;
    uint64_t    reuse_id = 0;
    if (active_snap_id_ != 0 && active_snap_id_ != protect_id) {
        for (KvSnapshot& s : ram_cache_) {
            if (s.id == active_snap_id_) {
                reuse_id = s.id;
                if (s.data.capacity() >= need) {
                    dst          = &s;
                    dst->data.sz = need;
                } else {
                    ram_cache_used_bytes_ -= s.data.capacity();
                    s.data.release();
                }
                break;
            }
        }
    }

    if (dst == nullptr) {
        // Reserve +32 MiB growth headroom when it fits so subsequent turns reuse faulted pages with 0 OS overhead
        const size_t headroom  = (need + (32ull << 20) <= ram_cache_cap_bytes_) ? (32ull << 20) : 0;
        const size_t alloc_cap = need + headroom;
        evict_ram_cache_to(ram_cache_cap_bytes_ - alloc_cap, protect_id, reuse_id);
        if (ram_cache_used_bytes_ + alloc_cap > ram_cache_cap_bytes_) {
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
        const size_t final_cap = (ram_cache_used_bytes_ + alloc_cap <= ram_cache_cap_bytes_) ? alloc_cap : need;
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

    dst->last_used = ++ram_lru_clock_;
    dst->kv_len    = kv_len_;
    dst->df_kv_len = df_len;
    dst->tokens.assign(cached_tokens_.begin(), cached_tokens_.begin() + kv_len_);
    dst->spans.clear();
    for (const ImageSpan& sp : cached_spans_) {
        if (sp.start + sp.count <= kv_len_) dst->spans.push_back(sp);
    }

    const size_t row_val_b = kv_q8_ ? static_cast<size_t>(c_.kv_dim())
                                    : static_cast<size_t>(c_.kv_dim()) * sizeof(__half);
    const size_t row_scl_b = kv_q8_ ? (static_cast<size_t>(c_.kv_dim()) / kKvBlock) * sizeof(__half) : 0;
    const size_t n_swa     = static_cast<size_t>(std::min(kv_len_, swa_ring_));
    size_t       off       = 0;

    for (Shard& s : shards_) {
        std::vector<DmaSlice> slices;
        slices.reserve(s.kv.size() * (kv_q8_ ? 4 : 2) + 16);
        for (const KvCache& kv : s.kv) {
            const size_t cells = (kv.ring_cap == 0) ? static_cast<size_t>(kv_len_) : n_swa;
            const size_t vb    = cells * row_val_b;
            slices.push_back({kv.k, dst->data.data() + off, vb});
            off += vb;
            slices.push_back({kv.v, dst->data.data() + off, vb});
            off += vb;
            if (kv_q8_) {
                const size_t sb = cells * row_scl_b;
                slices.push_back({kv.ks, dst->data.data() + off, sb});
                off += sb;
                slices.push_back({kv.vs, dst->data.data() + off, sb});
                off += sb;
            }
        }
        if (&s == &shards_.back() && dflash_ && df_len > 0) {
            const size_t df_cells = static_cast<size_t>(std::min(df_len, dflash_->ring_cap()));
            const size_t df_b     = df_cells * dflash_->kv_cell_bytes();
            for (const KvCache& dkv : dflash_->kv_caches()) {
                slices.push_back({dkv.k, dst->data.data() + off, df_b});
                off += df_b;
                slices.push_back({dkv.v, dst->data.data() + off, df_b});
                off += df_b;
            }
        }
        dma_d2h_slices(s, slices);
    }
    CUDA_CHECK(cudaSetDevice(shards_.back().device));
    ++ram_cache_saves_;
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr,
                 "[kv-ram] saved snap#%llu (%d tok, %.1f MiB in %.1f ms = %.1f GB/s | pool: %zu sessions, %.2f/%.2f GiB)\n",
                 static_cast<unsigned long long>(dst->id), kv_len_, need / (1024.0 * 1024.0), ms,
                 ms > 0.0 ? (need / 1e9) / (ms / 1e3) : 0.0, ram_cache_.size(), ram_cache_used_bytes_ / kGiB,
                 ram_cache_cap_bytes_ / kGiB);
}

void Engine::restore_ram_snapshot(const KvSnapshot& snap, int restore_len) {
    const auto   t0        = std::chrono::steady_clock::now();
    const size_t row_val_b = kv_q8_ ? static_cast<size_t>(c_.kv_dim())
                                    : static_cast<size_t>(c_.kv_dim()) * sizeof(__half);
    const size_t row_scl_b = kv_q8_ ? (static_cast<size_t>(c_.kv_dim()) / kKvBlock) * sizeof(__half) : 0;
    const size_t n_swa     = static_cast<size_t>(std::min(snap.kv_len, swa_ring_));
    size_t       off       = 0;
    size_t       copied    = 0;

    for (Shard& s : shards_) {
        std::vector<DmaSlice> slices;
        slices.reserve(s.kv.size() * (kv_q8_ ? 4 : 2) + 16);
        for (const KvCache& kv : s.kv) {
            if (kv.ring_cap == 0) {
                const size_t full_vb = static_cast<size_t>(snap.kv_len) * row_val_b;
                const size_t use_vb  = static_cast<size_t>(restore_len) * row_val_b;
                slices.push_back({kv.k, const_cast<uint8_t*>(snap.data.data() + off), use_vb});
                off += full_vb;
                slices.push_back({kv.v, const_cast<uint8_t*>(snap.data.data() + off), use_vb});
                off += full_vb;
                copied += 2 * use_vb;
                if (kv_q8_) {
                    const size_t full_sb = static_cast<size_t>(snap.kv_len) * row_scl_b;
                    const size_t use_sb  = static_cast<size_t>(restore_len) * row_scl_b;
                    slices.push_back({kv.ks, const_cast<uint8_t*>(snap.data.data() + off), use_sb});
                    off += full_sb;
                    slices.push_back({kv.vs, const_cast<uint8_t*>(snap.data.data() + off), use_sb});
                    off += full_sb;
                    copied += 2 * use_sb;
                }
            } else {
                const size_t vb = n_swa * row_val_b;
                slices.push_back({kv.k, const_cast<uint8_t*>(snap.data.data() + off), vb});
                off += vb;
                slices.push_back({kv.v, const_cast<uint8_t*>(snap.data.data() + off), vb});
                off += vb;
                copied += 2 * vb;
                if (kv_q8_) {
                    const size_t sb = n_swa * row_scl_b;
                    slices.push_back({kv.ks, const_cast<uint8_t*>(snap.data.data() + off), sb});
                    off += sb;
                    slices.push_back({kv.vs, const_cast<uint8_t*>(snap.data.data() + off), sb});
                    off += sb;
                    copied += 2 * sb;
                }
            }
        }
        if (&s == &shards_.back() && dflash_ && snap.df_kv_len > 0) {
            const size_t df_cells = static_cast<size_t>(std::min(snap.df_kv_len, dflash_->ring_cap()));
            const size_t df_b     = df_cells * dflash_->kv_cell_bytes();
            for (const KvCache& dkv : dflash_->kv_caches()) {
                slices.push_back({dkv.k, const_cast<uint8_t*>(snap.data.data() + off), df_b});
                off += df_b;
                slices.push_back({dkv.v, const_cast<uint8_t*>(snap.data.data() + off), df_b});
                off += df_b;
                copied += 2 * df_b;
            }
        }
        dma_h2d_slices(s, slices);
    }
    CUDA_CHECK(cudaSetDevice(shards_.back().device));

    cached_tokens_.assign(snap.tokens.begin(), snap.tokens.begin() + restore_len);
    cached_spans_.clear();
    for (const ImageSpan& sp : snap.spans) {
        if (sp.start + sp.count <= restore_len) cached_spans_.push_back(sp);
    }
    kv_len_ = restore_len;
    if (dflash_) {
        const int dflash_swa = static_cast<int>(dflash_->config().n_swa);
        if (snap.df_kv_len >= restore_len && (snap.df_kv_len - restore_len) <= (dflash_->ring_cap() - dflash_swa)) {
            dflash_->set_kv_len(restore_len);
        } else {
            dflash_->reset();
        }
    }
    ++ram_cache_hits_;
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr,
                 "[kv-ram] restored snap#%llu (%d/%d tok, %.1f MiB in %.1f ms = %.1f GB/s)\n",
                 static_cast<unsigned long long>(snap.id), restore_len, snap.kv_len, copied / (1024.0 * 1024.0), ms,
                 ms > 0.0 ? (copied / 1e9) / (ms / 1e3) : 0.0);
}

void Engine::run_layer(Shard& s, uint32_t il, Buffers& b, int T, Dumper* dump, int host_pos, float* tap_feats) {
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
    const std::string   sfx    = strfmt("-%u", il);

    // DFlash-2 target feature tap: capture layer input residual b.h BEFORE attn_norm (muse-glimmer.cpp:82)
    if (tap_feats != nullptr && il < 64 && tap_slot_[il] >= 0) {
        copy_tap_kernel<<<dim3((E + 255) / 256, T), 256, 0, s.stream>>>(b.h, tap_feats, T, E, n_tap_layers_,
                                                                        static_cast<int>(tap_slot_[il]));
        CUDA_CHECK(cudaGetLastError());
    }

    // 1. Pre-attention RMSNorm + q8 quantize (skip unused FP32 b.xn write when Q/K/V/Gate are quantized and !dump)
    const bool need_xn_f32 = dump != nullptr || L.attn_q.type == GGML_TYPE_F32 || L.attn_q.type == GGML_TYPE_BF16;
    rms_norm(b.h, reinterpret_cast<const float*>(L.attn_norm.data), need_xn_f32 ? b.xn : nullptr, T, E, c_.rms_norm_eps,
             s.stream, b.xn_q8.q, b.xn_q8.ds);
    if (dump && dump->wants("attn_norm" + sfx)) dump->add("attn_norm" + sfx, b.xn, {E}, s.stream, T);

    // 2. Q, K, V, and Attention Output Gate projections from pre-attn normed state
    const Act x_act{b.xn, b.xn_q8, nullptr};
    if (!dump && L.attn_q.type == GGML_TYPE_Q4_K && L.attn_k.type == GGML_TYPE_Q4_K &&
        L.attn_v.type == GGML_TYPE_Q4_K && L.attn_gate.type == GGML_TYPE_Q4_K &&
        (L.attn_q.rows() % 128 == 0) && (L.attn_k.rows() % 128 == 0) && (L.attn_v.rows() % 128 == 0) &&
        (L.attn_gate.rows() % 128 == 0)) {
        if (T == 1) {
            matvec_qkvg_q4k_t1(L.attn_q, L.attn_k, L.attn_v, L.attn_gate, b.xn_q8, b.q, b.k, b.v, b.gate, s.stream);
        } else if (T > kMaxMatvecT) {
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

    // 3. Per-head QK-Norm + optional NORM RoPE + KV Cache Store
    q_norm_rope(b.q, reinterpret_cast<const float*>(L.attn_q_norm.data), T, NH, HD, s.d_pos, use_r, c_.rope_theta,
                c_.rms_norm_eps, s.stream);
    const bool want_k = dump && dump->wants("Kcur_rope" + sfx);
    kv_norm_rope_store(b.k, b.v, reinterpret_cast<const float*>(L.attn_k_norm.data), kv, T, NHK, HD, s.d_pos, use_r,
                       c_.rope_theta, c_.rms_norm_eps, s.stream, want_k ? b.k : nullptr);
    if (dump && dump->wants("Qcur_rope" + sfx)) dump->add("Qcur_rope" + sfx, b.q, {NH, HD}, s.stream, T);
    if (want_k) dump->add("Kcur_rope" + sfx, b.k, {NHK, HD}, s.stream, T);

    // 4. SDPA + Attention Output Gate + q8 quantize
    if (T == 1 && !dump) {
        attention_decode(b.q, b.gate, kv, NH, NHK, HD, s.d_pos, static_cast<int>(c_.n_swa), kq_sc, s.attn_scratch,
                         b.attn_out, b.attn_q8.q, b.attn_q8.ds, s.stream);
    } else if (T > 1 && !dump && host_pos == -2) {
        // Graph-capturable dynamic Split-KV FA2 + fused sigmoid(gate) + q8 quantize (DFlash-2 verify!)
        const bool need_ao_f32 = L.attn_output.type == GGML_TYPE_F32 || L.attn_output.type == GGML_TYPE_BF16;
        attention_prefill_gated_graph(b.q, b.gate, kv, T, NH, NHK, HD, s.d_pos, static_cast<int>(c_.n_swa), kq_sc,
                                      s.attn_scratch, need_ao_f32 ? b.attn_out : nullptr, b.attn_q8.q, b.attn_q8.ds,
                                      s.stream);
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

    // 5 & 6. Output projection + Post-Attention RMSNorm (1e-8) + Residual Add + Pre-FFN RMSNorm (1e-5) + q8
    s.gemm->run(L.attn_output, Act{b.attn_out, b.attn_q8, nullptr}, T, b.proj_out);
    if (dump && dump->wants("attn_o_proj" + sfx)) dump->add("attn_o_proj" + sfx, b.proj_out, {E}, s.stream, T);

    if (!dump) {
        const bool need_fxn_f32 = L.ffn_gate.type == GGML_TYPE_F32 || L.ffn_gate.type == GGML_TYPE_BF16;
        post_norm_add_pre_norm_q8(b.proj_out, reinterpret_cast<const float*>(L.attn_post_norm.data), b.h,
                                  reinterpret_cast<const float*>(L.ffn_norm.data), need_fxn_f32 ? b.xn : nullptr, T, E,
                                  c_.post_norm_eps, c_.rms_norm_eps, b.xn_q8.q, b.xn_q8.ds, s.stream);
    } else {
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
        matvec_gate_up_swiglu_q8(L.ffn_gate, L.ffn_up, b.xn_q8, b.ffn_q8, s.stream);
    } else if (T > kMaxMatvecT && T <= 16 && !dump && L.ffn_gate.type == GGML_TYPE_Q4_K &&
               L.ffn_up.type == GGML_TYPE_Q4_K && (L.ffn_gate.rows() % 64 == 0) &&
               L.ffn_down.type != GGML_TYPE_F32 && L.ffn_down.type != GGML_TYPE_BF16) {
        matmul_gate_up_swiglu_q4k_t16(L.ffn_gate, L.ffn_up, b.xn_q8, T, b.ffn_q8, s.stream);
    } else {
        s.gemm->run(L.ffn_gate, x_act, T, b.ffn_gate);
        s.gemm->run(L.ffn_up, x_act, T, b.ffn_up);
        const bool need_mid_f32 = L.ffn_down.type == GGML_TYPE_F32 || L.ffn_down.type == GGML_TYPE_BF16;
        swiglu_mul(b.ffn_gate, b.ffn_up, need_mid_f32 ? b.ffn_mid : nullptr, T * FF, b.ffn_q8.q, b.ffn_q8.ds,
                   s.stream);
    }
    s.gemm->run(L.ffn_down, Act{b.ffn_mid, b.ffn_q8, nullptr}, T, b.proj_out);
    if (dump && dump->wants("ffn_out" + sfx)) dump->add("ffn_out" + sfx, b.proj_out, {E}, s.stream, T);

    // 8. Post-FFN RMSNorm (eps = 1e-8!) + Residual Add
    post_norm_add(b.proj_out, reinterpret_cast<const float*>(L.ffn_post_norm.data), b.h, T, E, c_.post_norm_eps,
                  s.stream);
    if (dump && dump->wants("l_out" + sfx)) dump->add("l_out" + sfx, b.h, {E}, s.stream, T);
}

void Engine::run_shard_layers(Shard& s, Buffers& b, int T, Dumper* dump, int host_pos, float* tap_feats) {
    for (uint32_t il = s.first; il < s.last; ++il) {
        run_layer(s, il, b, T, dump, host_pos, tap_feats);
    }
}

void Engine::run_head(Shard& main, Buffers& b, int T, bool all_tokens, Dumper* dump) {
    const int E = static_cast<int>(c_.n_embd);
    const int V = static_cast<int>(c_.n_vocab);
    if (!all_tokens) {
        // Only compute final norm & logits for the last token of the chunk
        const float* last_h = b.h + static_cast<size_t>(T - 1) * E;
        rms_norm(last_h, reinterpret_cast<const float*>(weights_->output_norm.data), b.xn, 1, E, c_.rms_norm_eps,
                 main.stream, b.xn_q8.q, b.xn_q8.ds);
        if (dump && dump->wants("result_norm")) dump->add("result_norm", b.xn, {E}, main.stream, 1);
        main.gemm->run(weights_->output, Act{b.xn, b.xn_q8, nullptr}, 1, logits_);
        logit_scale_softcap(logits_, V, c_.logit_scale, c_.final_logit_softcapping, main.stream);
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
        auto body = [&]() {
            embed_tokens_norm_gpu(tok_embd_, d_seq_, main.d_pos, 1, c_.rms_norm_eps, main.step.h, main.stream);
            run_shard_layers(main, main.step, 1, nullptr);
            run_head(main, main.step, 1, false, nullptr);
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
    auto main_body = [&]() {
        handoff_copy(main.step.h, d_xfer_, c_.n_embd, nullptr, nullptr, 0, main.stream);
        run_shard_layers(main, main.step, 1, nullptr);
        run_head(main, main.step, 1, false, nullptr);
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
                                 int old_len) -> int {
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
        if (old_len - m > max_rewind) m = 0;
        return m;
    };

    // Compute exact reusable KV prefix on GPU (never reuse when dumping or requesting all_logits)
    int lcp = 0;
    if (!dump && !all_logits && !cached_tokens_.empty()) {
        lcp = compute_valid_lcp(cached_tokens_, cached_spans_, kv_len_);
    }

    // Check host-RAM multi-session KV pool for a better prefix match (or preserve outgoing GPU session on context switch!)
    if (!dump && !all_logits && ram_cache_cap_bytes_ > 0) {
        size_t best_idx = SIZE_MAX;
        int    best_lcp = lcp;
        for (size_t i = 0; i < ram_cache_.size(); ++i) {
            const KvSnapshot& snap  = ram_cache_[i];
            const int         limit = std::min(n - 1, snap.kv_len);
            if (limit <= best_lcp) continue;
            const int m = compute_valid_lcp(snap.tokens, snap.spans, snap.kv_len);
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
    if (dflash_) {
        if (lcp == 0 || dflash_->kv_len() < lcp ||
            (dflash_->kv_len() - lcp) > (dflash_->ring_cap() - dflash_swa)) {
            dflash_->reset();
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
    const int E       = static_cast<int>(c_.n_embd);
    const int V       = static_cast<int>(c_.n_vocab);
    CUDA_CHECK(cudaSetDevice(main.device));
    slot = capture_graph(main.stream, [&]() {
        dflash_->draft_block_dev(d_df_params_, main.d_pos, n_draft, tok_embd_, weights_->output, !greedy, d_draft_ids_,
                                 d_q_ids_, d_q_probs_, main.stream);
        copy_draft_to_seq_dev_kernel<<<1, 32, 0, main.stream>>>(d_seq_, d_draft_ids_, main.d_pos, B);
        CUDA_CHECK(cudaGetLastError());
        Buffers& b = main.batch;
        embed_tokens_norm_gpu(tok_embd_, d_seq_, main.d_pos, B, c_.rms_norm_eps, b.h, main.stream);
        run_shard_layers(main, b, B, nullptr, /*host_pos=*/-2, d_target_feats_);
        rms_norm(b.h, reinterpret_cast<const float*>(weights_->output_norm.data), b.xn, B, E, c_.rms_norm_eps,
                 main.stream, b.xn_q8.q, b.xn_q8.ds);
        main.gemm->run(weights_->output, Act{b.xn, b.xn_q8, nullptr}, B, logits_blk_);
        logit_scale_softcap(logits_blk_, B * V, c_.logit_scale, c_.final_logit_softcapping, main.stream);
        sample_verify_dflash(logits_blk_, V, B, d_sample_, greedy, main.d_pos, d_seq_, d_draft_ids_, d_q_ids_,
                             d_q_probs_, dflash_->config().selector_top_k, d_verify_out_, d_accepted_,
                             sample_scratch_blk_, main.stream);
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
    const DFlashStepParams df_sp{anchor_token, params.temperature, df_seed};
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
        if (shards_.size() == 1) {
            Buffers& b = main.batch;
            embed_tokens_norm_gpu(tok_embd_, d_seq_, main.d_pos, B, c_.rms_norm_eps, b.h, main.stream);
            run_shard_layers(main, b, B, nullptr, /*host_pos=*/-2, d_target_feats_);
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
            run_shard_layers(main, bm, B, nullptr, /*host_pos=*/-2, d_target_feats_);
        }
        if (prof) cudaEventRecord(ev2, main.stream);

        // 4. Batched LM head over all B tokens in ONE MMQ call
        Buffers& bm = main.batch;
        rms_norm(bm.h, reinterpret_cast<const float*>(weights_->output_norm.data), bm.xn, B, E, c_.rms_norm_eps,
                 main.stream, bm.xn_q8.q, bm.xn_q8.ds);
        main.gemm->run(weights_->output, Act{bm.xn, bm.xn_q8, nullptr}, B, logits_blk_);
        logit_scale_softcap(logits_blk_, B * V, c_.logit_scale, c_.final_logit_softcapping, main.stream);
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
    kv_len_ = old_pos + n_commit;

    for (Shard& s : shards_) {
        CUDA_CHECK(cudaSetDevice(s.device));
        CUDA_CHECK(cudaMemcpyAsync(s.d_pos, &kv_len_, sizeof(int32_t), cudaMemcpyHostToDevice, s.stream));
    }
    CUDA_CHECK(cudaSetDevice(main.device));
    dflash_->inject(d_target_feats_, old_pos, n_commit, main.stream);
    if (prof) {
        cudaEventRecord(ev5, main.stream);
        cudaEventSynchronize(ev5);
        float t_all = 0, t_inject = 0;
        cudaEventElapsedTime(&t_all, ev0, ev4);
        cudaEventElapsedTime(&t_inject, ev4, ev5);
        static double s_all = 0, s_in = 0;
        static int    cnt = 0;
        if (cnt >= 2) { // skip step 0 warmup + step 1 graph capture
            s_all += t_all;
            s_in += t_inject;
        }
        ++cnt;
        if (cnt == 16) {
            const int n_avg = cnt - 2;
            std::fprintf(stderr,
                         "\n[dflash-prof avg %d steps (graph=%d)] draft+verify+lm+sample=%.2f ms | inject=%.2f ms | "
                         "sum=%.2f ms\n",
                         n_avg, use_graph ? 1 : 0, s_all / n_avg, s_in / n_avg, (s_all + s_in) / n_avg);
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
