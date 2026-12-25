#pragma once

#include "weights.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace glimmer {

struct ActQ8 {
    int8_t* q  = nullptr; // [n]
    float2* ds = nullptr; // [n / 32]: (d, s)
};

struct Act {
    const float*    f    = nullptr;
    ActQ8           q8;
    const uint16_t* bf16 = nullptr;
};

void quantize_act(const float* x, int n, ActQ8 out, cudaStream_t stream);
void to_bf16(const float* x, int n, uint16_t* out, cudaStream_t stream);

constexpr int kMaxMatvecT = 8;
void matvec(const DeviceTensor& W, const Act& x, float* y, cudaStream_t stream, int T = 1, int64_t x_stride = 0);
void matmul_q8(const DeviceTensor& W, const ActQ8& x, int T, float* y, cudaStream_t stream);

// Fused Q + K + V (+ optional Gate) projection for Q4_K weights (1 kernel launch instead of 2-4).
void matvec_qkvg_q4k_t1(const DeviceTensor& Wq, const DeviceTensor& Wk, const DeviceTensor& Wv, const DeviceTensor& Wg,
                        const ActQ8& x, float* yq, float* yk, float* yv, float* yg, cudaStream_t stream);
void matmul_qkvg_q4k(const DeviceTensor& Wq, const DeviceTensor& Wk, const DeviceTensor& Wv, const DeviceTensor& Wg,
                     const ActQ8& x, int T, float* yq, float* yk, float* yv, float* yg, cudaStream_t stream);
void matmul_qkv_q4k(const DeviceTensor& Wq, const DeviceTensor& Wk, const DeviceTensor& Wv, const ActQ8& x, int T,
                    float* yq, float* yk, float* yv, cudaStream_t stream);
void matmul_kv_q4k(const DeviceTensor& Wk, const DeviceTensor& Wv, const ActQ8& x, int T, float* yk, float* yv,
                   cudaStream_t stream);

// Fused 5-layer K + V Q4_K projection for DFlash-2 feature injection (10 matrices = 10,240 rows in 1 launch!).
struct KvProj5Q4K {
    const uint8_t*  w[10]  = {};
    const uint16_t* wd[10] = {};
};
void matmul_kv5_q4k(const KvProj5Q4K& p, int64_t rows_per_mat, uint64_t row_bytes, uint64_t d_stride, int K,
                    const ActQ8& x, int T, float* y_all, cudaStream_t stream);

// Fused T=1 head GEMV + scale + optional tanh softcapping in one pass.
void matvec_head_t1(const DeviceTensor& W, const ActQ8& x, float* y, float scale, float softcap, cudaStream_t stream);

// Fused SwiGLU FFN: out_q8 = q8(silu(W_gate @ x) * (W_up @ x)) in a single kernel launch (T = 1 or Q4_K T > 8).
void matvec_gate_up_swiglu_q8(const DeviceTensor& W_gate, const DeviceTensor& W_up, const ActQ8& x, ActQ8 out_q8,
                              cudaStream_t stream, float* y_mid = nullptr);
void matmul_gate_up_swiglu_q4k(const DeviceTensor& W_gate, const DeviceTensor& W_up, const ActQ8& x, int T,
                               ActQ8 out_q8, cudaStream_t stream);
inline void matmul_gate_up_swiglu_q4k_t16(const DeviceTensor& W_gate, const DeviceTensor& W_up, const ActQ8& x, int T,
                                          ActQ8 out_q8, cudaStream_t stream) {
    matmul_gate_up_swiglu_q4k(W_gate, W_up, x, T, out_q8, stream);
}

class Gemm {
public:
    explicit Gemm(cudaStream_t stream);
    ~Gemm();
    Gemm(const Gemm&)            = delete;
    Gemm& operator=(const Gemm&) = delete;

    void run(const DeviceTensor& W, const Act& x, int T, float* y);
    void run_head(const DeviceTensor& W, const Act& x, int T, float* y, float scale, float softcap);

    // Runs quantized matmul without launching splitk_reduce_kernel when Split-K is chosen:
    // returns sk >= 1, sets *out_src to either y (when sk == 1) or internal split_ buffer (when sk > 1),
    // and sets *out_stride = T * W.rows() so the downstream norm/residual kernel fuses the deterministic reduction!
    int run_splitk(const DeviceTensor& W, const Act& x, int T, float* y, const float** out_src, size_t* out_stride);

private:
    void*        handle_    = nullptr;
    void*        cublas_ws_ = nullptr;
    cudaStream_t stream_    = nullptr;
    float*       split_     = nullptr;
    size_t       split_cap_ = 0;
};

} // namespace glimmer
