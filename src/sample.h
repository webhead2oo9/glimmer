#pragma once

// Token sampling on the device, as llama.cpp's default sampler chain orders it: repetition penalties, top-k, top-p
// and min-p (on the untempered distribution), temperature, then a draw. The parameters live in device memory, so
// a captured decode graph serves every request.

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace glimmer {

struct SampleParams {
    float    temperature       = 1.0f;
    int32_t  top_k             = 20;   // 0: off
    float    top_p             = 0.95f; // 1: off
    float    min_p             = 0.0f; // 0: off
    float    repeat_penalty    = 1.0f;  // 1: off
    float    presence_penalty  = 0.0f;
    float    frequency_penalty = 0.0f;
    int32_t  penalty_last_n    = 64; // the window of the penalties (tokens up to and including the last one)
    uint64_t seed              = 0;  // the draw at position p uses a uniform hashed from (seed, p)
};

// scratch the sampler needs for up to rows rows of a vocabulary of n (device memory, any alignment of 256 bytes)
size_t sample_scratch_bytes(int n, int rows);

// The token after *pos from logits [n] (left as they are: the penalties apply to a copy in the scratch): it becomes
// *last and seq[*pos + 1] unless that slot is still a prompt token or past max_seq (as argmax_next). Tokens more
// than 30 * max(1, T) below the largest penalized logit are never drawn.
void sample_next(const float* logits, int n, const SampleParams* params, const int32_t* pos, const int32_t* n_prompt,
                 int32_t* seq, int max_seq, int32_t* last, void* scratch, cudaStream_t stream);

// Row r of logits [rows][n] drawn as sample_next would draw the token after position *pos + r (its penalties over
// seq up to that position, the same uniform): into ids[r]; seq is only read
void sample_rows(const float* logits, int n, int rows, const SampleParams* params, const int32_t* pos,
                 const int32_t* seq, int32_t* ids, void* scratch, cudaStream_t stream);

// Batched DFlash-2 speculative verification over `rows` (= n_draft + 1) target logit rows [rows, n] (modified in-place when penalties apply).
// Greedy mode checks argmax(logits[r]) == draft_ids[r + 1]; stochastic mode performs exact rejection sampling
// against (q_ids, q_probs) with full penalty + top_k/top_p/min_p + temperature filtering.
void sample_verify_dflash(float* logits, int n, int rows, const SampleParams* params, bool greedy,
                          const int32_t* pos, const int32_t* seq, const int32_t* draft_ids, const int32_t* q_ids,
                          const float* q_probs, int q_k, int32_t* out_ids, uint8_t* accepted, void* scratch,
                          cudaStream_t stream);

} // namespace glimmer
