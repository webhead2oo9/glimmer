#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace glimmer {

constexpr int kKvBlock               = 32;
constexpr int kMaxAttnSplits         = 512;
constexpr int kMaxPrefillSplitTokens = 2048; // Covers single-wave prefill Split-KV + 64x16 DFlash verify splits (33.3 MiB)
constexpr int kArgmaxParts           = 128;

// Per-layer KV cache view (either global linear [max_ctx][kv_dim] or SWA ring [swa_ring][kv_dim]).
struct KvCache {
    void*   k        = nullptr; // __half* when !q8, int8_t* when q8
    void*   v        = nullptr;
    __half* ks       = nullptr; // [cells * kv_dim / kKvBlock] when q8
    __half* vs       = nullptr;
    bool    q8       = false;
    int     ring_cap = 0;       // 0 = linear (global), power-of-two (e.g. 4096) = SWA ring
};

size_t attention_scratch_floats(int n_head, int head_dim);

// RMSNorm: y[g][e] = x[g][e] * rsqrt(mean(x^2) + eps) * (w ? w[e] : 1); optionally quantizes y to q8 and/or bf16.
void rms_norm(const float* x, const float* w, float* y, int groups, int E, float eps, cudaStream_t stream,
              int8_t* q = nullptr, float2* ds = nullptr, uint16_t* y_bf16 = nullptr);

// Post-norm + residual add (with optional fused deterministic Split-K sum over x[0..sk-1] at sk_stride).
void post_norm_add(const float* x, const float* post_w, float* res, int T, int E, float post_eps, cudaStream_t stream,
                   float* dump_post = nullptr, int sk = 1, size_t sk_stride = 0);

// Fused Split-K sum + post-norm + residual add + optional DFlash-2 tap + next pre-norm + q8 quantize!
void post_norm_add_pre_norm_q8(const float* x, const float* post_w, float* res, const float* pre_w, float* y_pre,
                               int T, int E, float post_eps, float pre_eps, int8_t* q, float2* ds,
                               cudaStream_t stream, int sk = 1, size_t sk_stride = 0, float* tap_dst = nullptr,
                               int tap_n_slots = 0, int tap_slot = -1);

// Per-head Q RMSNorm (+ optional NORM RoPE on SWA layers). In-place on q [T][n_head][head_dim].
void q_norm_rope(float* q, const float* q_norm_w, int T, int n_head, int head_dim, const int32_t* pos, bool use_rope,
                 float rope_theta, float eps, cudaStream_t stream);

// Per-head K RMSNorm (+ optional NORM RoPE) and store (K, V) into KV cache at positions *pos .. *pos + T - 1.
// If k_out != nullptr, also writes normed/roped K to k_out [T][n_head_kv][head_dim] (for parity dumps).
void kv_norm_rope_store(const float* k, const float* v, const float* k_norm_w, KvCache kv, int T, int n_head_kv,
                        int head_dim, const int32_t* pos, bool use_rope, float rope_theta, float eps,
                        cudaStream_t stream, float* k_out = nullptr);

// Fused single-launch Q RMSNorm/RoPE + K RMSNorm/RoPE + KV store (eliminates 52 launches per forward pass!).
void qkv_norm_rope_store(float* q, const float* k, const float* v, const float* q_norm_w, const float* k_norm_w,
                         KvCache kv, int T, int n_head, int n_head_kv, int head_dim, const int32_t* pos, bool use_rope,
                         float rope_theta, float eps, cudaStream_t stream);

// Decode attention (T = 1) at position *pos: split-KV FlashDecoding + fused output gate + optional q8 quantize.
void attention_decode(const float* q, const float* gate, KvCache kv, int n_head, int n_head_kv, int head_dim,
                      const int32_t* pos, int n_swa, float scale, float* scratch, float* out, int8_t* out_q,
                      float2* out_ds, cudaStream_t stream);

// Prefill / batched attention (T >= 1) at positions *pos .. *pos + T - 1: FP16 Tensor-Core FlashAttention-2
// with optional Split-KV when host_pos >= 2048 and scratch != nullptr, and optional fused sigmoid(gate) + q8 quantize.
void attention_prefill(const float* q, KvCache kv, int T, int n_head, int n_head_kv, int head_dim, const int32_t* pos,
                       int n_swa, float scale, float* out, cudaStream_t stream, int host_pos = -1,
                       float* scratch = nullptr, const float* gate = nullptr, int8_t* out_q = nullptr,
                       float2* out_ds = nullptr);

// Graph-capturable dynamic Split-KV batched attention + fused sigmoid(gate) + q8 quantize (for DFlash-2 T = B!).
// Uses fixed grid dimensions (no host_pos dependency) and early-exits inactive KV splits inside the kernel.
void attention_prefill_gated_graph(const float* q, const float* gate, KvCache kv, int T, int n_head, int n_head_kv,
                                   int head_dim, const int32_t* pos, int n_swa, float scale, float* scratch,
                                   float* out, int8_t* out_q, float2* out_ds, cudaStream_t stream);

// Fused attn_out * sigmoid(gate) + optional q8 quantize (for prefill / T > 1).
void attn_gate_mul(float* attn, const float* gate, int n, int8_t* q, float2* ds, cudaStream_t stream);

// Fused SwiGLU: out[i] = silu(gate[i]) * up[i] + optional q8 quantize.
void swiglu_mul(const float* gate, const float* up, float* out, int n, int8_t* q, float2* ds, cudaStream_t stream);

// Logit scale + optional tanh softcapping: x = softcap * tanh((x * scale) / softcap).
void logit_scale_softcap(float* logits, int n, float scale, float softcap, cudaStream_t stream);

// Argmax over logits[0..n), writing *last and seq[*pos + 1] (when >= *n_prompt and < max_seq).
void argmax_next(const float* logits, int n, float* part_v, int32_t* part_i, const int32_t* pos,
                 const int32_t* n_prompt, int32_t* seq, int max_seq, int32_t* last, cudaStream_t stream);

void advance_pos(int32_t* pos, int n, cudaStream_t stream);

// Copy n floats + ni int32s between device memory and mapped pinned host memory inside CUDA graphs.
void handoff_copy(float* dst, const float* src, size_t n, int32_t* idst, const int32_t* isrc, int ni,
                  cudaStream_t stream);

} // namespace glimmer
