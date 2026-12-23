#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

namespace glimmer {

class GgufFile;
struct GgufTensor;

struct TableView {
    static constexpr int kMaxPieces = 8;
    const uint8_t*       piece[kMaxPieces] = {};
    uint32_t             rows_per_piece    = 0;
    uint32_t             row_bytes         = 0;
};

// A GGUF tensor read with unbuffered I/O into mapped pinned host memory (0 VRAM).
class PinnedTable {
public:
    PinnedTable(const GgufFile& f, const GgufTensor& t, int io_threads);
    ~PinnedTable();
    PinnedTable(const PinnedTable&)            = delete;
    PinnedTable& operator=(const PinnedTable&) = delete;

    const TableView& view() const { return view_; }
    uint32_t         type() const { return type_; }
    uint32_t         row_elems() const { return row_elems_; }
    uint64_t         row_bytes() const { return row_bytes_; }
    uint64_t         n_rows() const { return n_rows_; }
    uint64_t         bytes() const { return n_rows_ * row_bytes_; }
    size_t           n_pieces() const { return bases_.size(); }
    double           load_seconds() const { return seconds_; }

private:
    std::vector<uint8_t*> bases_;
    TableView             view_;
    uint32_t              type_      = 0;
    uint32_t              row_elems_ = 0;
    uint64_t              row_bytes_ = 0;
    uint64_t              n_rows_    = 0;
    double                seconds_   = 0.0;
};

// Gathers rows seq[*pos .. *pos + n - 1] from pinned host RAM directly over PCIe, dequantizes,
// and optionally applies Muse-Glimmer's scaleless RMSNorm (eps) in a single fused kernel.
// When img_embd and img_idx are non-null, any position p with img_idx[p] >= 0 reads row img_idx[p]
// from img_embd [n_img_rows, row_elems] instead of tok_embd, then applies the same RMSNorm.
void embed_tokens_norm_gpu(const PinnedTable& table, const int32_t* seq, const int32_t* pos, int n, float eps,
                           float* out, cudaStream_t stream, bool apply_norm = true,
                           const float* img_embd = nullptr, const int32_t* img_idx = nullptr);

} // namespace glimmer
