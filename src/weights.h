#pragma once

#include "ggml_types.h"

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace glimmer {

class GgufFile;
struct GgufTensor;
struct GlimmerConfig;

// Engine-only weight format (kept for matvec.cu compatibility)
constexpr uint32_t kTypeQ8S = 1000;

struct DeviceTensor {
    const uint8_t*  data   = nullptr;
    const uint16_t* scales = nullptr; // split fp16 block scales for repacked Q6_K / Q8_0
    uint32_t        type   = 0;
    uint64_t        nbytes = 0;
    int64_t         ne[4]  = {1, 1, 1, 1};

    int64_t rows() const { return ne[1] * ne[2] * ne[3]; }

    uint64_t row_bytes() const {
        return nbytes / static_cast<uint64_t>(rows());
    }

    uint64_t payload_row_bytes() const {
        if (type == GGML_TYPE_Q4_K) return static_cast<uint64_t>(ne[0] / QK_K) * 128;
        if (type == GGML_TYPE_Q6_K) return static_cast<uint64_t>(ne[0] / QK_K) * 208;
        if (type == GGML_TYPE_Q8_0) return static_cast<uint64_t>(ne[0]);
        if (type == kTypeQ8S) return static_cast<uint64_t>(ne[0]);
        return row_bytes();
    }

    uint64_t scale_row_elems() const {
        if (type == GGML_TYPE_Q4_K) return static_cast<uint64_t>(ne[0] / QK_K) * 8; // 16 B uint4 hdr per superblock
        if (type == GGML_TYPE_Q6_K) return static_cast<uint64_t>(ne[0] / QK_K);
        if (type == GGML_TYPE_Q8_0 || type == kTypeQ8S) return static_cast<uint64_t>(ne[0] / 32);
        return 0;
    }

    const uint16_t* q8s_scales() const { return scales; }
};

// One contiguous GPU allocation holding all weights placed on a device, loaded with unbuffered
// multi-threaded I/O and repacking Q6_K/Q8_0 scales on the GPU for 16-byte aligned reads.
class TensorArena {
public:
    TensorArena(const GgufFile& f, std::vector<const GgufTensor*> list, int io_threads);
    ~TensorArena();
    TensorArena(const TensorArena&)            = delete;
    TensorArena& operator=(const TensorArena&) = delete;

    const DeviceTensor& get(const std::string& name) const;
    uint64_t            bytes() const { return bytes_; }
    double              load_seconds() const { return load_seconds_; }
    int                 device() const { return device_; }

private:
    int                                          device_       = 0;
    uint8_t*                                     arena_        = nullptr;
    uint64_t                                     bytes_        = 0;
    double                                       load_seconds_ = 0.0;
    std::unordered_map<std::string, DeviceTensor> by_name_;
};

struct LayerWeights {
    DeviceTensor attn_norm;
    DeviceTensor attn_q;
    DeviceTensor attn_k;
    DeviceTensor attn_v;
    DeviceTensor attn_q_norm;
    DeviceTensor attn_k_norm;
    DeviceTensor attn_gate;
    DeviceTensor attn_output;
    DeviceTensor attn_post_norm;

    DeviceTensor ffn_norm;
    DeviceTensor ffn_gate;
    DeviceTensor ffn_up;
    DeviceTensor ffn_down;
    DeviceTensor ffn_post_norm;
};

// Loads layers [0, split) onto dev_early (when split > 0, typically RTX 3060 = GPU 1) and
// layers [split, n_layer) + output_norm + output onto dev_main (typically RTX 4090 = GPU 0).
// token_embd.weight stays in host RAM (PinnedTable) and is not placed in VRAM.
class ModelWeights {
public:
    ModelWeights(const GgufFile& f, const GlimmerConfig& c, int io_threads, uint32_t split, int dev_early,
                 int dev_main);

    DeviceTensor              output_norm;
    DeviceTensor              output;
    std::vector<LayerWeights> layers;

    uint64_t arena_bytes(int device) const;
    double   load_seconds() const;

private:
    std::vector<std::unique_ptr<TensorArena>> arenas_;
    std::vector<int>                          devices_;
};

// Total GPU weight bytes of layers [first, last) (plus head if include_head).
uint64_t estimate_weight_bytes(const GgufFile& f, const GlimmerConfig& c, uint32_t first, uint32_t last,
                               bool include_head);

} // namespace glimmer
