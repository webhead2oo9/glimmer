#pragma once

#include "config.h"
#include "dflash.h"
#include "embed_gpu.h"
#include "layers.h"
#include "matvec.h"
#include "sample.h"
#include "weights.h"

#include <cuda_runtime.h>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#if defined(_MSC_VER)
#include <malloc.h>
#endif
#include <memory>
#include <mutex>
#include <span>
#include <thread>
#include <vector>

namespace glimmer {

class Dumper;
class GgufFile;

class Engine {
public:
    struct Options {
        int      max_ctx          = 262144; // 256K default
        int      chunk            = 512;    // prefill chunk size
        int      swa_ring         = 4096;   // power-of-2 ring >= n_swa + chunk (2048 + 512 <= 4096)
        int      split            = -1;     // -1 = auto, 0 = single-GPU (GPU 0 only), >0 = early layers on GPU 1
        int      dev_main         = 0;      // RTX 4090 (late layers + output head)
        int      dev_early        = 1;      // RTX 3060 (early layers when dual-GPU)
        int      io_threads       = 8;
        int      vram_reserve_mb  = 1400;   // headroom left on display GPU (dev_main) to avoid WDDM paging
        bool        kv_q8            = false;  // false = lossless FP16 KV (3.4 GiB @ 256K), true = Q8_0 KV (1.8 GiB)
        bool        use_graphs       = true;   // CUDA Graph capture for decode
        std::string dflash_path;               // optional DFlash-2 GGUF path (e.g. dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf)
        int         dflash_n_draft   = 15;     // max draft tokens per block (<= block_size - 1 = 15)
        double      ram_cache_gb     = 16.0;   // host-RAM multi-session KV pool capacity in GiB (0 = disabled; 16 GiB fits 4x 256K FP16 or 8x 256K --cache-ram-fp8)
        bool        ram_cache_fp8    = false;  // 8-bit block-scaled host-RAM KV snapshots (keeps 100% FP16 KV in VRAM; ~1.9x faster DMA & 2x capacity)
    };

    Engine(const GgufFile& f, const GlimmerConfig& c, const Options& o);
    ~Engine();
    Engine(const Engine&)            = delete;
    Engine& operator=(const Engine&) = delete;

    // An image embedded inside a multimodal prompt (used to validate GPU & DDR5 RAM KV prefix cache reuse).
    struct ImageSpan {
        int      start = 0;
        int      count = 0;
        uint64_t hash  = 0;
        bool     operator==(const ImageSpan&) const = default;
    };

    struct MultimodalInput {
        std::span<const float>     img_embd; // [n_img_tokens * n_embd]
        std::span<const int32_t>   img_idx;  // [tokens.size()], -1 for text, >= 0 row in img_embd
        std::vector<ImageSpan>     spans;
    };

    // Reset sequence state (clears prefix cache).
    void reset();

    // Prefill tokens (reusing matching KV prefix automatically) and produce logits for the last token.
    // Returns number of prefix tokens reused from KV cache.
    int prefill(std::span<const int32_t> tokens, Dumper* dump = nullptr, bool all_logits = false,
                std::vector<float>* out_all_logits = nullptr, const MultimodalInput* mm = nullptr);

    // Sample next token from current logits (after prefill or previous step), advance pos, and run next token
    // if requested. For clean streaming:
    //   1. prefill(prompt) -> logits ready for last prompt token
    //   2. sample_from_logits(params) -> picks tok_0
    //   3. step_and_sample(tok_i, params) -> runs tok_i through model and samples tok_{i+1}
    int32_t sample_current(const SampleParams& params, bool greedy);
    int32_t step_and_sample(int32_t token, const SampleParams& params, bool greedy, Dumper* dump = nullptr);

    // DFlash-2 block-diffusion speculative step: drafts n_draft tokens from anchor_token, verifies in one batched
    // target pass (100% exact greedy or exact stochastic rejection sampling), injects accepted target features,
    // and appends 1..(n_draft+1) newly generated tokens to out_tokens.
    void step_dflash(int32_t anchor_token, const SampleParams& params, bool greedy, std::vector<int32_t>& out_tokens);

    // Copy current logits [n_vocab] to host.
    void copy_logits(std::vector<float>& out);

    // Info & stats
    const GlimmerConfig& config() const { return c_; }
    int                  max_ctx() const { return max_ctx_; }
    int                  swa_ring() const { return swa_ring_; }
    uint32_t             split_layer() const { return split_; }
    bool                 is_dual_gpu() const { return shards_.size() > 1; }
    bool                 kv_q8() const { return kv_q8_; }
    bool                 has_dflash() const { return dflash_ != nullptr; }
    int                  dflash_n_draft() const { return dflash_n_draft_; }
    uint64_t             dflash_weight_bytes() const { return dflash_ ? dflash_->weight_bytes() : 0; }
    uint64_t             dflash_kv_bytes() const { return dflash_ ? dflash_->kv_bytes() : 0; }
    uint64_t             dflash_steps() const { return dflash_steps_; }
    uint64_t             dflash_drafted() const { return dflash_drafted_; }
    uint64_t             dflash_accepted() const { return dflash_accepted_; }
    void                 reset_dflash_stats() { dflash_steps_ = dflash_drafted_ = dflash_accepted_ = 0; }
    int                  kv_len() const { return kv_len_; }
    bool                 ram_cache_fp8() const { return ram_cache_fp8_; }
    uint64_t             ram_cache_cap_bytes() const { return ram_cache_cap_bytes_; }
    uint64_t             ram_cache_used_bytes() const { return ram_cache_used_bytes_; }
    size_t               ram_cache_sessions() const { return ram_cache_.size(); }
    uint64_t             ram_cache_hits() const { return ram_cache_hits_; }
    uint64_t             ram_cache_saves() const { return ram_cache_saves_; }
    uint64_t             weight_bytes(int dev) const { return weights_->arena_bytes(dev); }
    uint64_t             kv_bytes(int dev) const;
    uint64_t             host_embd_bytes() const { return tok_embd_.bytes(); }
    double               load_seconds() const { return weights_->load_seconds() + tok_embd_.load_seconds(); }

private:
    struct Buffers {
        float*    h          = nullptr; // [T, n_embd] residual stream
        float*    xn         = nullptr; // [T, n_embd] pre-norm output
        ActQ8     xn_q8;                // [T, n_embd]
        float*    q          = nullptr; // [T, q_dim]
        float*    k          = nullptr; // [T, kv_dim]
        float*    v          = nullptr; // [T, kv_dim]
        float*    gate       = nullptr; // [T, q_dim] attention output gate
        float*    attn_out   = nullptr; // [T, q_dim]
        ActQ8     attn_q8;              // [T, q_dim]
        float*    proj_out   = nullptr; // [T, n_embd] attn_o / ffn_down output
        float*    ffn_gate   = nullptr; // [T, n_ff]
        float*    ffn_up     = nullptr; // [T, n_ff]
        float*    ffn_mid    = nullptr; // [T, n_ff]
        ActQ8     ffn_q8;               // [T, n_ff]
        float*    dump_tmp   = nullptr; // [T, n_embd] optional scratch for parity dumps
    };

    static constexpr int kDmaSlots = 8;

    struct Shard {
        int                   device              = 0;
        uint32_t              first               = 0;
        uint32_t              last                = 0;
        cudaStream_t          stream              = nullptr;
        cudaStream_t          dma_stream          = nullptr;
        cudaEvent_t           ev_done             = nullptr;
        cudaEvent_t           dma_ev[kDmaSlots]   = {};
        cudaEvent_t           stage_ev[kDmaSlots] = {};
        uint8_t*              dma_dev_stage       = nullptr;
        std::unique_ptr<Gemm> gemm;

        std::vector<KvCache>  kv;          // indexed by [il - first]
        uint64_t              kv_bytes = 0;
        float*                attn_scratch = nullptr;
        int32_t*              d_pos        = nullptr; // scalar position on this shard

        Buffers               step;  // T = 1
        Buffers               batch; // T = chunk
    };

    uint32_t choose_split(const GgufFile& f, const Options& o) const;
    float*   alloc_f32(size_t n);
    template <typename T>
    T*       alloc_as(size_t n);
    ActQ8    alloc_q8(size_t n);
    Buffers  alloc_bufs(int T);

    void run_layer(Shard& s, uint32_t il, Buffers& b, int T, Dumper* dump, int host_pos = -1,
                   float* tap_feats = nullptr, bool pre_norm_ready = false, const DeviceTensor* next_pre_norm = nullptr,
                   bool next_need_f32 = false, int next_tap_slot = -1);
    void run_shard_layers(Shard& s, Buffers& b, int T, Dumper* dump, int host_pos = -1, float* tap_feats = nullptr,
                          const DeviceTensor* final_pre_norm = nullptr, bool final_need_f32 = false);
    void run_head(Shard& main, Buffers& b, int T, bool all_tokens, Dumper* dump, bool pre_norm_ready = false);
    void ensure_graphs();
    void ensure_dflash_graph(bool greedy);
    void destroy_graphs();
    void cleanup() noexcept;

    // Host-RAM multi-session KV snapshot pool (double-buffered pinned DMA)
    struct RawBytes {
        uint8_t* ptr    = nullptr;
        size_t   sz     = 0;
        size_t   cap    = 0;
        bool     pinned = false;
        RawBytes() = default;
        ~RawBytes() { release(); }
        RawBytes(const RawBytes&)            = delete;
        RawBytes& operator=(const RawBytes&) = delete;
        RawBytes(RawBytes&& o) noexcept : ptr(o.ptr), sz(o.sz), cap(o.cap), pinned(o.pinned) {
            o.ptr    = nullptr;
            o.sz     = 0;
            o.cap    = 0;
            o.pinned = false;
        }
        RawBytes& operator=(RawBytes&& o) noexcept {
            if (this != &o) {
                release();
                ptr      = o.ptr;
                sz       = o.sz;
                cap      = o.cap;
                pinned   = o.pinned;
                o.ptr    = nullptr;
                o.sz     = 0;
                o.cap    = 0;
                o.pinned = false;
            }
            return *this;
        }
        void ensure(size_t need, size_t alloc_cap = 0, size_t preserve_prefix = 0) {
            if (need > cap) {
                const size_t new_cap   = (alloc_cap >= need) ? alloc_cap : (need + (32ull << 20));
                const size_t reg_bytes = ((new_cap > 0 ? new_cap : 4096) + 4095) & ~size_t(4095);
#if defined(_MSC_VER)
                auto* new_ptr = static_cast<uint8_t*>(_aligned_malloc(reg_bytes, 4096));
#else
                auto* new_ptr = static_cast<uint8_t*>(std::aligned_alloc(4096, reg_bytes));
#endif
                if (!new_ptr) throw std::bad_alloc();
                bool new_pinned = false;
                if (cudaHostRegister(new_ptr, reg_bytes, cudaHostRegisterPortable) == cudaSuccess) {
                    new_pinned = true;
                } else {
                    (void)cudaGetLastError();
                }
                if (ptr != nullptr && preserve_prefix > 0) {
                    const size_t keep   = (preserve_prefix < sz ? preserve_prefix : sz);
                    const size_t copy_n = (keep < new_cap ? keep : new_cap);
                    if (copy_n > 0) std::memcpy(new_ptr, ptr, copy_n);
                }
                release();
                ptr    = new_ptr;
                cap    = new_cap;
                pinned = new_pinned;
            }
            sz = need;
        }
        void release() noexcept {
            if (ptr != nullptr) {
                if (pinned) (void)cudaHostUnregister(ptr);
#if defined(_MSC_VER)
                _aligned_free(ptr);
#else
                std::free(ptr);
#endif
            }
            ptr    = nullptr;
            sz     = 0;
            cap    = 0;
            pinned = false;
        }
        uint8_t*       data() { return ptr; }
        const uint8_t* data() const { return ptr; }
        size_t         size() const { return sz; }
        size_t         capacity() const { return cap; }
        bool           is_pinned() const { return pinned; }
    };
    struct KvSnapshot {
        uint64_t               id           = 0;
        uint64_t               last_used    = 0;
        int                    kv_len       = 0;
        int                    df_kv_len    = 0;
        int                    swa_floor    = 0;
        int                    df_swa_floor = 0;
        bool                   fp8          = false;
        std::vector<int32_t>   tokens;
        std::vector<ImageSpan> spans;
        RawBytes               data;
    };
    struct CopyOp {
        uint8_t*       dst = nullptr;
        const uint8_t* src = nullptr;
        size_t         len = 0;
    };
    struct DmaSlice {
        void*    dev      = nullptr;
        uint8_t* host     = nullptr;
        size_t   len      = 0;
        uint32_t arena_id = 0; // non-zero only for slices inside the same single cudaMalloc arena
    };
    struct Fp8DmaSlice {
        __half*  dev      = nullptr;
        uint8_t* host_q   = nullptr;
        uint8_t* host_d   = nullptr;
        size_t   n_blocks = 0;
    };
    uint8_t* shard_stage_slot(Shard& s, int slot) const;
    size_t   snapshot_bytes(int kv_len, int df_kv_len, bool fp8, int swa_floor = 0, int df_swa_floor = 0,
                            size_t* out_swa_header_bytes = nullptr) const;
    void     parallel_memcpy(std::span<const CopyOp> ops, size_t total_bytes);
    void     dma_d2h_slices(Shard& s, const std::vector<DmaSlice>& slices, bool host_pinned = false);
    void     dma_h2d_slices(Shard& s, const std::vector<DmaSlice>& slices, bool host_pinned = false);
    void     dma_d2h_fp8_slices(Shard& s, const std::vector<Fp8DmaSlice>& slices, bool host_pinned = false);
    void     dma_h2d_fp8_slices(Shard& s, const std::vector<Fp8DmaSlice>& slices, bool host_pinned = false);
    void     evict_ram_cache_to(uint64_t target_bytes, uint64_t protect_id1, uint64_t protect_id2 = 0);
    void     save_gpu_to_ram_cache(uint64_t protect_id = 0);
    void     restore_ram_snapshot(const KvSnapshot& snap, int restore_len);

    GlimmerConfig                  c_;
    uint32_t                       split_         = 0;
    int                            max_ctx_       = 0;
    int                            chunk_         = 512;
    int                            swa_ring_      = 4096;
    bool                           kv_q8_         = false;
    bool                           ram_cache_fp8_ = false;
    bool                           use_graphs_    = true;

    PinnedTable                    tok_embd_;
    std::unique_ptr<ModelWeights>  weights_;
    std::vector<Shard>             shards_;

    // Shared sequence buffer in mapped pinned host RAM (accessible by both GPUs & host, ~1 MiB)
    int32_t*                       h_seq_     = nullptr;
    int32_t*                       d_seq_     = nullptr; // device-mapped pointer to h_seq_

    // Main shard (shards_.back()) head & sampling buffers
    int32_t*                       d_n_prompt_     = nullptr;
    int32_t*                       d_last_         = nullptr;
    int32_t*                       h_last_         = nullptr; // pinned host scalar
    float*                         logits_         = nullptr; // [n_vocab]
    float*                         argmax_v_       = nullptr;
    int32_t*                       argmax_i_       = nullptr;
    SampleParams*                  d_sample_       = nullptr;
    uint8_t*                       sample_scratch_ = nullptr;

    // Cross-GPU mapped pinned staging (dual-GPU only): 1 decode slot + 2 prefill pipeline slots
    float*                         h_xfer_      = nullptr;
    float*                         d_xfer_      = nullptr;
    float*                         fwd_[2]      = {};
    cudaEvent_t                    ev_fwd_w_[2] = {};
    cudaEvent_t                    ev_fwd_r_[2] = {};
    cudaEvent_t                    ev_step_     = nullptr;

    // Captured CUDA graphs for T=1 decode and full-step DFlash-2 block draft+verify!
    cudaGraphExec_t                g_early_         = nullptr;
    cudaGraphExec_t                g_main_greedy_   = nullptr;
    cudaGraphExec_t                g_main_sample_   = nullptr;
    cudaGraphExec_t                g_dflash_greedy_ = nullptr;
    cudaGraphExec_t                g_dflash_sample_ = nullptr;
    bool                           dflash_warmed_   = false;
    DFlashStepParams*              d_df_params_     = nullptr;

    // Optional DFlash-2 block-diffusion speculative drafter
    std::unique_ptr<DFlash>        dflash_;
    int                            dflash_n_draft_      = 0;
    int                            n_tap_layers_        = 0;
    int8_t                         tap_slot_[64]        = {};
    float*                         d_target_feats_      = nullptr; // [max(chunk, 16), n_tap * E] on main GPU
    float*                         h_tap_xfer_          = nullptr; // pinned host staging when split_ > 0
    float*                         d_tap_xfer_          = nullptr;
    float*                         logits_blk_          = nullptr; // [16, V] on main GPU
    uint8_t*                       sample_scratch_blk_  = nullptr; // 16-row sampler scratch
    int32_t*                       d_draft_ids_         = nullptr; // [16]
    int32_t*                       d_verify_out_        = nullptr; // [16]
    uint8_t*                       d_accepted_          = nullptr; // [16]
    int32_t*                       d_q_ids_             = nullptr; // [16 * 16]
    float*                         d_q_probs_           = nullptr; // [16 * 16]
    int32_t*                       h_draft_ids_         = nullptr; // pinned [16]
    int32_t*                       h_verify_out_        = nullptr; // pinned [16]
    uint8_t*                       h_accepted_          = nullptr; // pinned [16]
    uint64_t                       dflash_steps_        = 0;
    uint64_t                       dflash_drafted_      = 0;
    uint64_t                       dflash_accepted_     = 0;

    // Prefix cache state (active GPU slot + host-RAM multi-session LRU pool)
    std::vector<int32_t>           cached_tokens_;
    std::vector<ImageSpan>         cached_spans_;
    int                            kv_len_               = 0;
    int                            gpu_swa_floor_        = 0;
    int                            gpu_df_swa_floor_     = 0;
    float*                         d_mm_embd_            = nullptr; // transient visual embeddings on shards_[0]
    size_t                         d_mm_embd_cap_        = 0;
    int32_t*                       d_mm_idx_             = nullptr; // [n_prompt] visual row indices on shards_[0]
    size_t                         d_mm_idx_cap_         = 0;
    uint64_t                       ram_cache_cap_bytes_  = 0;
    uint64_t                       ram_cache_used_bytes_ = 0;
    uint64_t                       ram_lru_clock_        = 0;
    uint64_t                       next_snap_id_         = 0;
    uint64_t                       active_snap_id_       = 0;
    uint64_t                       ram_cache_hits_       = 0;
    uint64_t                       ram_cache_saves_      = 0;
    std::vector<KvSnapshot>        ram_cache_;
    uint8_t*                       dma_pin_[kDmaSlots]   = {};
    size_t                         dma_chunk_bytes_      = 0;
    std::vector<std::thread>       dma_workers_;
    std::mutex                     dma_mu_;
    std::condition_variable        dma_cv_;
    std::condition_variable        dma_done_cv_;
    const CopyOp*                  dma_ops_              = nullptr;
    size_t                         dma_ops_count_        = 0;
    size_t                         dma_total_bytes_      = 0;
    std::atomic<uint64_t>          dma_work_gen_{0};
    std::atomic<int>               dma_work_done_{0};
    std::atomic<bool>              dma_burst_{false};
    std::atomic<bool>              dma_stop_{false};

    // Track all cudaMalloc allocations for clean teardown
    std::vector<std::pair<int, void*>> allocs_;
};

} // namespace glimmer
