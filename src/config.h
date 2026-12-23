#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace glimmer {

class GgufFile;

struct GlimmerConfig {
    static constexpr uint32_t kMaxLayers = 128;

    std::string arch;
    std::string name;

    uint32_t n_vocab      = 0;
    uint32_t n_ctx_train  = 0;
    uint32_t n_embd       = 0;
    uint32_t n_ff         = 0;
    uint32_t n_layer      = 0;
    uint32_t n_head       = 0;
    uint32_t n_head_kv    = 0;
    uint32_t head_dim     = 0;

    float    rms_norm_eps            = 1e-5f;
    float    post_norm_eps           = 1e-8f; // muse-glimmer.cpp:67
    float    rope_theta              = 500000.0f;
    float    logit_scale             = 1.0f;
    float    final_logit_softcapping = 0.0f;

    uint32_t n_swa = 2048;
    std::vector<uint8_t> is_swa;   // [n_layer]: 1 = sliding window + RoPE, 0 = global + NoPE
    std::vector<uint8_t> use_rope; // [n_layer]: matches is_swa in muse-glimmer

    int32_t bos_token_id = 200000;
    int32_t eos_token_id = 200001;
    int32_t eom_token_id = -1;
    int32_t eot_token_id = -1;
    int32_t pad_token_id = -1;

    uint32_t q_dim() const { return n_head * head_dim; }
    uint32_t kv_dim() const { return n_head_kv * head_dim; }
    uint32_t n_swa_layers() const;
    uint32_t n_global_layers() const;
};

GlimmerConfig load_config(const GgufFile& f);

} // namespace glimmer
