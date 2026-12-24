#pragma once

#include "config.h"
#include "engine.h"
#include "vision.h"

#include <cstdint>
#include <string>

namespace glimmer {

class GgufFile;
class Tokenizer;

struct ServerConfig {
    std::string host                     = "0.0.0.0";
    uint16_t    port                     = 4860;
    std::string alias                    = "Muse-Glimmer-1.5-30B";
    std::string default_reasoning_effort = "medium";
    float       default_temperature      = 1.0f;
    float       default_top_p            = 0.95f;
    int32_t     default_top_k            = 64;
    float       default_min_p            = 0.0f;
    float       default_repeat_penalty   = 1.0f;
    int32_t     default_penalty_last_n   = 64;
    bool        lazy                     = false; // start at 0 MiB VRAM; hot-load on first inference request
    int         idle_unload_sec          = 0;     // >0: unload GPU weights + reset CUDA after N idle seconds
    bool        auto_switch_ctx          = false; // switch 256K FP16 <-> 512K Q8_0 based on requested model ID
};

int run_server(const GgufFile& gguf, const GlimmerConfig& model_cfg, const Tokenizer& tok,
               const Engine::Options& engine_opts, const std::string& mmproj_path,
               const VisionEncoder::Options& vision_opts, const ServerConfig& cfg);

} // namespace glimmer
