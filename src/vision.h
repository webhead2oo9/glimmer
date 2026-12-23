#pragma once

#include <cstdint>
#include <filesystem>
#include <list>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace glimmer {

// Encoded Muse-Glimmer-1.5 image ready to inject into the LLM prompt stream:
// nx * ny visual tokens, each a float32 embedding of length proj_dim (6656).
// Prompt expansion replaces each <|patch|> placeholder with:
//   [<|image_start|>, <|patch|> * (nx * ny), <|image_end|>]
// where each <|patch|> slot receives its visual embedding BEFORE Muse-Glimmer's scaleless embd RMSNorm.
struct EncodedImage {
    int                nx        = 0; // output visual token columns (resized_w / 28)
    int                ny        = 0; // output visual token rows    (resized_h / 28)
    int                proj_dim  = 0; // LLM hidden dim (6656)
    uint64_t           hash      = 0; // 64-bit content hash (raw bytes + max_tokens)
    double             encode_ms = 0.0;
    std::vector<float> embd;          // [nx * ny * proj_dim]

    int n_tokens() const { return nx * ny; }
};

struct RgbImage {
    int                  width  = 0;
    int                  height = 0;
    std::vector<uint8_t> rgb; // [height * width * 3]
};

// Standalone Muse-Glimmer-1.5 50-layer ViT-G/14 + 2x2 Pixel-Shuffle + 3-Linear Adapter MLP (mmproj GGUF).
//
// Resident on GPU 1 (RTX 3060, 12 GB) by default when available (`device = -1` auto-selects GPU 1 if
// >= 2 GPUs & >= 4.5 GiB free, otherwise GPU 0) so ZERO VRAM is taken from RTX 4090's 256K FP16 KV + DFlash-2.
// Supports BF16, F16, F32, Q8_0, Q4_1, Q4_0, Q4_K, Q6_K mmproj GGUFs unpacked to BF16 Tensor Cores on GPU.
class VisionEncoder {
public:
    struct Options {
        int device     = -1;   // -1 = auto (prefer GPU 1 if >= 2 GPUs & >= 4.5 GiB free, else GPU 0)
        int max_tokens = 4096; // max output visual tokens per image (Meta recommended: 4096 -> up to 1792x1792)
    };

    VisionEncoder(const std::filesystem::path& mmproj_path, const Options& opts);
    ~VisionEncoder();
    VisionEncoder(const VisionEncoder&)            = delete;
    VisionEncoder& operator=(const VisionEncoder&) = delete;

    EncodedImage encode_bytes(std::span<const uint8_t> bytes);
    EncodedImage encode_url(std::string_view url, bool allow_file = false);
    EncodedImage encode_rgb(const RgbImage& img, uint64_t hash = 0);

    int      device() const { return device_; }
    int      proj_dim() const { return proj_dim_; }
    int      n_layers() const { return n_layers_; }
    int      max_tokens() const { return max_tokens_; }
    uint64_t vram_bytes() const { return vram_bytes_; }
    double   load_seconds() const { return load_seconds_; }

private:
    struct LayerDev {
        void*  qkv_w  = nullptr; // [3*E, E] BF16 (fused Q, K, V)
        float* qkv_b  = nullptr; // [3*E] FP32
        void*  out_w  = nullptr; // [E, E] BF16
        float* out_b  = nullptr; // [E] FP32
        void*  up_w   = nullptr; // [FF, E] BF16
        float* up_b   = nullptr; // [FF] FP32
        void*  down_w = nullptr; // [E, FF] BF16
        float* down_b = nullptr; // [E] FP32
        float* ln1_w  = nullptr; // [E] FP32
        float* ln1_b  = nullptr; // [E] FP32
        float* ln2_w  = nullptr; // [E] FP32
        float* ln2_b  = nullptr; // [E] FP32
    };

    RgbImage     resize_for_glimmer(const RgbImage& src, int& out_grid_w, int& out_grid_h) const;
    EncodedImage run_vit(const RgbImage& resized, int grid_w, int grid_h, uint64_t hash);

    int      device_        = 0;
    int      patch_size_    = 14;
    int      merge_size_    = 2;
    int      sparse_factor_ = 4;
    int      n_embd_        = 1536;
    int      n_ff_          = 8960;
    int      n_layers_      = 50;
    int      n_heads_       = 16;
    int      d_head_        = 96;
    int      proj_dim_      = 6656;
    int      mm_hidden_     = 4096;
    int      pos_grid_      = 32;
    int      max_tokens_    = 4096;
    bool     swap_pos_wh_   = false; // false for muse-glimmer-1.5, true for legacy 1.0
    float    eps_           = 1e-5f;
    float    rope_theta_    = 10000.0f;
    float    mean_[3]       = {0.5f, 0.5f, 0.5f};
    float    std_[3]        = {0.5f, 0.5f, 0.5f};
    uint64_t vram_bytes_    = 0;
    double   load_seconds_  = 0.0;

    uint8_t* weight_arena_  = nullptr;
    void*    stream_        = nullptr; // cudaStream_t
    void*    cublas_        = nullptr; // cublasHandle_t
    void*    cublas_ws_     = nullptr;

    float*   d_patch_w_     = nullptr; // [E, 3*P*P] FP32 (w0 + w1 summed)
    float*   d_pos_embd_    = nullptr; // [pos_grid*pos_grid, E] FP32
    float*   d_pre_ln_w_    = nullptr; // [E] FP32
    float*   d_pre_ln_b_    = nullptr; // [E] FP32
    float*   d_post_ln_w_   = nullptr; // [E] FP32
    float*   d_post_ln_b_   = nullptr; // [E] FP32
    void*    d_mm0_w_       = nullptr; // [mm_hidden, 4*E] BF16
    void*    d_mm1_w_       = nullptr; // [mm_hidden, mm_hidden] BF16
    void*    d_mm2_w_       = nullptr; // [proj_dim, mm_hidden] BF16
    std::vector<LayerDev> layers_;

    std::mutex            encode_mtx_;
    struct CacheEntry {
        uint64_t     hash = 0;
        EncodedImage img;
    };
    std::mutex            cache_mtx_;
    std::list<CacheEntry> cache_;
};

RgbImage             decode_image_bytes(std::span<const uint8_t> bytes);
std::vector<uint8_t> base64_decode(std::string_view b64);
std::vector<uint8_t> fetch_image_url(std::string_view url, bool allow_file = false);
uint64_t             hash_bytes64(std::span<const uint8_t> bytes);

} // namespace glimmer
