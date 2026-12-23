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

// Fused Q + K + V (+ optional Gate) projection for Q4_K weights (1 kernel launch instead of 3-4).
void matvec_qkvg_q4k_t1(const DeviceTensor& Wq, const DeviceTensor& Wk, const DeviceTensor& Wv, const DeviceTensor& Wg,
                        const ActQ8& x, float* yq, float* yk, float* yv, float* yg, cudaStream_t stream);
void matmul_qkvg_q4k(const DeviceTensor& Wq, const DeviceTensor& Wk, const DeviceTensor& Wv, const DeviceTensor& Wg,
                     const ActQ8& x, int T, float* yq, float* yk, float* yv, float* yg, cudaStream_t stream);
void matmul_qkv_q4k(const DeviceTensor& Wq, const DeviceTensor& Wk, const DeviceTensor& Wv, const ActQ8& x, int T,
                    float* yq, float* yk, float* yv, cudaStream_t stream);

// Fused SwiGLU FFN: out_q8 = q8(silu(W_gate @ x) * (W_up @ x)) in a single kernel launch (T = 1 or Q4_K T <= 16).
void matvec_gate_up_swiglu_q8(const DeviceTensor& W_gate, const DeviceTensor& W_up, const ActQ8& x, ActQ8 out_q8,
                              cudaStream_t stream);
void matmul_gate_up_swiglu_q4k_t16(const DeviceTensor& W_gate, const DeviceTensor& W_up, const ActQ8& x, int T,
                                   ActQ8 out_q8, cudaStream_t stream);

class Gemm {
public:
    explicit Gemm(cudaStream_t stream);
    ~Gemm();
    Gemm(const Gemm&)            = delete;
    Gemm& operator=(const Gemm&) = delete;

    void run(const DeviceTensor& W, const Act& x, int T, float* y);

private:
    void*        handle_    = nullptr;
    void*        cublas_ws_ = nullptr;
    cudaStream_t stream_    = nullptr;
    float*       split_     = nullptr;
    size_t       split_cap_ = 0;
};

} // namespace glimmer
