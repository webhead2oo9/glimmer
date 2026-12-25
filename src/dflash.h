#pragma once

#include "embed_gpu.h"
#include "layers.h"
#include "matvec.h"
#include "weights.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace glimmer {

struct DFlashConfig {
    std::string           name;
    uint32_t              n_layer          = 5;
    uint32_t              n_embd           = 6656;
    uint32_t              n_ff             = 19968;
    uint32_t              n_head           = 32;
    uint32_t              n_head_kv        = 8;
    uint32_t              head_dim         = 128;
    uint32_t              n_vocab          = 202048;
    uint32_t              n_swa            = 2048;
    float                 rope_theta       = 500000.0f;
    float                 rms_norm_eps     = 1e-5f;
    float                 logit_scale      = 0.0f;
    float                 logit_softcap    = 0.0f;
    int                   block_size       = 16;
    int                   conv_kernel_size = 2;
    int                   conv_group_size  = 16;
    int                   selector_rank    = 256;
    int                   selector_top_k   = 16;
    int32_t               mask_token_id    = 201818;
    bool                  causal           = false;
    std::vector<uint32_t> target_layers; // e.g. {2, 14, 26, 38, 50}

    uint32_t q_dim() const { return n_head * head_dim; }
    uint32_t kv_dim() const { return n_head_kv * head_dim; }
    uint32_t n_groups() const { return n_embd / conv_group_size; }
    uint32_t conv_proj_dim() const { return 2u * conv_kernel_size * n_groups(); }
    uint32_t enc_in_dim() const { return static_cast<uint32_t>(target_layers.size()) * n_embd; }
};

// Device-resident per-step parameters for CUDA-Graph-capturable DFlash-2 drafting.
struct DFlashStepParams {
    int32_t  anchor_token = 0;
    float    temp         = 0.0f;
    uint64_t df_seed      = 0;
    int32_t  top_k        = 0;
    float    top_p        = 1.0f;
    float    min_p        = 0.0f;
};

struct DFlashLayerWeights {
    DeviceTensor attn_norm;
    DeviceTensor attn_conv_base;
    DeviceTensor attn_conv_proj;
    DeviceTensor attn_q;
    DeviceTensor attn_k;
    DeviceTensor attn_v;
    DeviceTensor attn_q_norm;
    DeviceTensor attn_k_norm;
    DeviceTensor attn_output;
    DeviceTensor ffn_norm;
    DeviceTensor ffn_conv_base;
    DeviceTensor ffn_conv_proj;
    DeviceTensor ffn_gate;
    DeviceTensor ffn_up;
    DeviceTensor ffn_down;
};

class DFlash {
public:
    DFlash(const std::string& gguf_path, int device, int max_inject, int io_threads = 8);
    ~DFlash();
    DFlash(const DFlash&)            = delete;
    DFlash& operator=(const DFlash&) = delete;

    const DFlashConfig& config() const { return c_; }
    uint64_t            weight_bytes() const { return arena_ ? arena_->bytes() : 0; }
    uint64_t            kv_bytes() const { return kv_bytes_; }
    double              load_seconds() const { return arena_ ? arena_->load_seconds() : 0.0; }
    int                 ring_cap() const { return ring_cap_; }
    int                 kv_len() const { return kv_len_; }
    void                reset() { kv_len_ = 0; }
    void                set_kv_len(int n) { kv_len_ = n; }
    const std::vector<KvCache>& kv_caches() const { return kv_; }
    size_t              kv_cell_bytes() const { return static_cast<size_t>(c_.kv_dim()) * sizeof(__half); }

    // Inject target layer features d_target_feats [n_tokens, target_layers.size() * n_embd] (GPU device ptr on device_)
    // into DFlash's 5-layer SWA-2048 KV ring at positions [pos0 .. pos0 + n_tokens - 1].
    void inject(const float* d_target_feats, int pos0, int n_tokens, cudaStream_t stream);

    // CUDA-Graph-capturable feature injection reading pos0 strictly from device memory (n_tokens <= max_inject_).
    // When d_accepted != nullptr (speculative verify block), only accepted prefix positions are written to the KV ring.
    void inject_dev(const float* d_target_feats, const int32_t* d_pos, int n_tokens, cudaStream_t stream,
                    const uint8_t* d_accepted = nullptr);

    // Run 1 DFlash-2 block-diffusion draft step of size B = n_draft + 1 at [pos0 .. pos0 + B - 1]:
    // Writes d_draft_ids[0..n_draft] (with [0] = anchor_token and [1..n_draft] = predicted draft tokens).
    // When sample == true, also writes per-step top-K candidate IDs [n_draft, top_k] and probabilities [n_draft, top_k]
    // into d_q_ids and d_q_probs for exact speculative rejection sampling.
    void draft_block(int32_t anchor_token, int pos0, int n_draft, const PinnedTable& tok_embd,
                     const DeviceTensor& lm_head, float temp, bool sample, uint64_t seed, int32_t* d_draft_ids,
                     int32_t* d_q_ids, float* d_q_probs, cudaStream_t stream);

    // CUDA-Graph-capturable variant reading anchor_token, temp, df_seed, and pos0 strictly from device memory.
    void draft_block_dev(const DFlashStepParams* d_params, const int32_t* d_pos, int n_draft,
                         const PinnedTable& tok_embd, const DeviceTensor& lm_head, bool sample, int32_t* d_draft_ids,
                         int32_t* d_q_ids, float* d_q_probs, cudaStream_t stream);

private:
    template <typename T>
    T*    alloc_as(size_t n);
    ActQ8 alloc_q8(size_t n);
    void  cleanup() noexcept;

    DFlashConfig                    c_;
    int                             device_     = 0;
    int                             ring_cap_   = 4096;
    int                             max_inject_ = 512;
    int                             kv_len_     = 0;
    uint64_t                        kv_bytes_   = 0;

    std::unique_ptr<TensorArena>    arena_;
    std::unique_ptr<Gemm>           gemm_;
    DeviceTensor                    fc_;
    DeviceTensor                    enc_output_norm_;
    DeviceTensor                    output_norm_;
    DeviceTensor                    selector_hidden_;
    DeviceTensor                    selector_prev_;
    DeviceTensor                    selector_next_;
    std::vector<DFlashLayerWeights> layers_;
    std::vector<KvCache>            kv_;
    std::vector<void*>              allocs_;

    // Inject scratch (up to max_inject_ tokens)
    ActQ8                           fc_in_q8_;
    float*                          inp_g_       = nullptr; // [max_inject, E]
    uint16_t*                       inp_g_bf16_  = nullptr; // lazy [max_inject, E] when K/V weights are BF16
    ActQ8                           inp_g_q8_;
    float*                          inj_k_       = nullptr; // [max_inject, kv_dim]
    float*                          inj_v_       = nullptr; // [max_inject, kv_dim]
    float*                          inj_kv5_     = nullptr; // [10 * block_size * kv_dim] fused 5-layer K+V scratch
    int32_t*                        d_inj_pos_   = nullptr;

    // Draft scratch (up to block_size = 16 tokens)
    float*                          attn_scratch_ = nullptr; // Split-KV Tensor-Core SWA attention scratch
    int32_t*                        d_blk_ids_   = nullptr; // [B]
    int32_t*                        d_blk_pos_   = nullptr; // [1]
    DFlashStepParams*               d_step_params_ = nullptr; // [1]
    float*                          h_           = nullptr; // [B, E]
    float*                          xn_          = nullptr; // [B, E]
    float*                          xn2_         = nullptr; // [B, E]
    uint16_t*                       xn_bf16_     = nullptr; // [B, E]
    ActQ8                           xn_q8_;                 // [B, E]
    float*                          conv_dyn_    = nullptr; // [B, conv_proj_dim]
    float*                          q_           = nullptr; // [B, q_dim]
    float*                          k_blk_       = nullptr; // [B, kv_dim]
    float*                          v_blk_       = nullptr; // [B, kv_dim]
    float*                          attn_out_    = nullptr; // [B, q_dim]
    ActQ8                           attn_q8_;               // [B, q_dim]
    float*                          proj_out_    = nullptr; // [B, E]
    float*                          ffn_gate_    = nullptr; // [B, FF]
    float*                          ffn_up_      = nullptr; // [B, FF]
    float*                          ffn_mid_     = nullptr; // [B, FF]
    ActQ8                           ffn_q8_;                // [B, FF]
    float*                          draft_logits_ = nullptr; // [B, V]
    float*                          sel_gate_    = nullptr; // [B, rank]
    float*                          topk_pv_     = nullptr; // [B * 64 * 16]
    int32_t*                        topk_pi_     = nullptr; // [B * 64 * 16]
    float*                          top_vals_    = nullptr; // [B * 16]
    int32_t*                        top_ids_     = nullptr; // [B * 16]
};

} // namespace glimmer
