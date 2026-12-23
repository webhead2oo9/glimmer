#include "config.h"

#include "common.h"
#include "gguf.h"

#include <algorithm>
#include <stdexcept>

namespace glimmer {

uint32_t GlimmerConfig::n_swa_layers() const {
    uint32_t n = 0;
    for (uint8_t v : is_swa) n += v ? 1u : 0u;
    return n;
}

uint32_t GlimmerConfig::n_global_layers() const {
    return n_layer - n_swa_layers();
}

GlimmerConfig load_config(const GgufFile& f) {
    GlimmerConfig c;
    c.arch = f.get_str("general.architecture");
    if (c.arch != "muse-glimmer") {
        throw std::runtime_error(strfmt("unsupported GGUF architecture '%s' (expected 'muse-glimmer')", c.arch.c_str()));
    }
    if (f.has("general.name")) c.name = f.get_str("general.name");

    const std::string p = c.arch + ".";
    c.n_layer      = f.get_u32(p + "block_count");
    c.n_embd       = f.get_u32(p + "embedding_length");
    c.n_ff         = f.get_u32(p + "feed_forward_length");
    c.n_head       = f.get_u32(p + "attention.head_count");
    c.n_head_kv    = f.get_u32(p + "attention.head_count_kv");
    c.n_ctx_train  = f.has(p + "context_length") ? f.get_u32(p + "context_length") : 1048576u;

    uint32_t dk = 0;
    if (f.find_u32(p + "attention.key_length", dk)) {
        c.head_dim = dk;
    } else {
        c.head_dim = c.n_embd / c.n_head;
    }
    uint32_t dv = 0;
    if (f.find_u32(p + "attention.value_length", dv) && dv != c.head_dim) {
        throw std::runtime_error(strfmt("head_dim mismatch: key=%u value=%u", c.head_dim, dv));
    }

    if (f.has(p + "attention.layer_norm_rms_epsilon")) {
        c.rms_norm_eps = f.get_f32(p + "attention.layer_norm_rms_epsilon");
    }
    c.post_norm_eps = 1e-8f; // llama.cpp/src/models/muse-glimmer.cpp:67

    if (f.has(p + "attention.sliding_window")) {
        c.n_swa = f.get_u32(p + "attention.sliding_window");
    }
    if (f.has(p + "rope.freq_base")) {
        c.rope_theta = f.get_f32(p + "rope.freq_base");
    }
    if (f.has(p + "rope.freq_base_swa")) {
        c.rope_theta = f.get_f32(p + "rope.freq_base_swa");
    }
    if (f.has(p + "logit_scale")) {
        c.logit_scale = f.get_f32(p + "logit_scale");
    }
    if (f.has(p + "final_logit_softcapping")) {
        c.final_logit_softcapping = f.get_f32(p + "final_logit_softcapping");
    }

    // SWA / RoPE pattern (llama-model.cpp load_swa_pattern(ml, 4))
    c.is_swa.assign(c.n_layer, 0);
    const std::string swa_key = p + "attention.sliding_window_pattern";
    if (f.has(swa_key)) {
        try {
            const auto arr = f.get_uint_arr(swa_key);
            if (arr.size() != c.n_layer) {
                throw std::runtime_error(strfmt("sliding_window_pattern length %zu != n_layer %u", arr.size(), c.n_layer));
            }
            for (uint32_t il = 0; il < c.n_layer; ++il) {
                c.is_swa[il] = arr[il] != 0 ? 1 : 0;
            }
        } catch (...) {
            const uint32_t pat = f.get_u32(swa_key);
            for (uint32_t il = 0; il < c.n_layer; ++il) {
                c.is_swa[il] = (pat == 0 || (il % pat < pat - 1)) ? 1 : 0;
            }
        }
    } else {
        for (uint32_t il = 0; il < c.n_layer; ++il) {
            c.is_swa[il] = (il % 4 < 3) ? 1 : 0;
        }
    }
    c.use_rope = c.is_swa; // muse-glimmer.cpp:15

    // Vocab size and special tokens
    const auto& tokens = f.get_str_arr("tokenizer.ggml.tokens");
    c.n_vocab          = static_cast<uint32_t>(tokens.size());
    uint32_t u = 0;
    if (f.find_u32("tokenizer.ggml.bos_token_id", u)) c.bos_token_id = static_cast<int32_t>(u);
    if (f.find_u32("tokenizer.ggml.eos_token_id", u)) c.eos_token_id = static_cast<int32_t>(u);
    if (f.find_u32("tokenizer.ggml.padding_token_id", u)) c.pad_token_id = static_cast<int32_t>(u);
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (tokens[i] == "<|eom|>") c.eom_token_id = static_cast<int32_t>(i);
        else if (tokens[i] == "<|eot|>") c.eot_token_id = static_cast<int32_t>(i);
    }

    if (c.n_layer == 0 || c.n_layer > GlimmerConfig::kMaxLayers) {
        throw std::runtime_error(strfmt("unsupported n_layer %u", c.n_layer));
    }
    if (c.n_head % c.n_head_kv != 0) {
        throw std::runtime_error(strfmt("n_head %u not divisible by n_head_kv %u", c.n_head, c.n_head_kv));
    }
    return c;
}

} // namespace glimmer
