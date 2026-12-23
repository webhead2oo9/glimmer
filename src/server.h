#pragma once

#include <cstdint>
#include <string>

namespace glimmer {

class Engine;
class Tokenizer;
class VisionEncoder;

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
};

int run_server(Engine& engine, const Tokenizer& tok, const ServerConfig& cfg, VisionEncoder* vision = nullptr);

} // namespace glimmer
