#include "sample.h"

#include "cuda_util.h"

#include <cfloat>

namespace glimmer {

namespace {

constexpr int kParts   = 128;   // blocks of the max and candidate passes
constexpr int kThreads = 256;
constexpr int kCand    = 65536; // candidate values the thresholds search
constexpr int kDraw    = 1024;  // threads of the single-block passes

struct Scratch {
    float    max_v;
    int32_t  max_i;
    float    tau; // the draw keeps the tokens with logit >= tau
    uint32_t count;
    float    part_v[kParts];
    int32_t  part_i[kParts];
    float    cand[kCand];
};

// order-preserving keys of floats: a < b <=> key(a) < key(b)
__device__ __forceinline__ uint32_t fkey(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__device__ __forceinline__ float fval(uint32_t k) {
    return __uint_as_float((k & 0x80000000u) ? (k & 0x7fffffffu) : ~k);
}

__device__ __forceinline__ float block_sum1024(float v, float* sh) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    __syncthreads();
    if (threadIdx.x % 32 == 0) sh[threadIdx.x / 32] = v;
    __syncthreads();
    float t = 0.0f;
    for (int w = 0; w < static_cast<int>(blockDim.x / 32); ++w) t += sh[w];
    return t;
}

// grid rows: repetition, frequency and presence penalties on row r over seq[*pos + r - last_n + 1 .. *pos + r], once
// per distinct token (llama.cpp's penalties sampler)
__global__ void penalty_kernel(float* __restrict__ work, int n, const SampleParams* __restrict__ params,
                               const int32_t* __restrict__ seq, const int32_t* __restrict__ pos) {
    const SampleParams p = *params;
    if (p.penalty_last_n <= 0 ||
        (p.repeat_penalty == 1.0f && p.presence_penalty == 0.0f && p.frequency_penalty == 0.0f)) {
        return;
    }
    float* const logits = work + static_cast<size_t>(blockIdx.x) * n;
    const int    end    = *pos + static_cast<int>(blockIdx.x);
    const int    start  = max(0, end - p.penalty_last_n + 1);
    const int    m      = end - start + 1;
    for (int i = threadIdx.x; i < m; i += blockDim.x) {
        const int32_t tok   = seq[start + i];
        bool          first = true;
        int           count = 0;
        for (int j = 0; j < m; ++j) {
            if (seq[start + j] == tok) {
                first = first && j >= i;
                ++count;
            }
        }
        if (first && tok >= 0 && tok < n) {
            float l = logits[tok];
            l       = l <= 0.0f ? l * p.repeat_penalty : l / p.repeat_penalty;
            logits[tok] = l - static_cast<float>(count) * p.frequency_penalty - p.presence_penalty;
        }
    }
}

// grid (kParts, rows): each block's largest logit of its row (lowest index on ties); block 0 also clears the count
__global__ void max_partial_kernel(const float* __restrict__ work, int n, Scratch* __restrict__ scratch) {
    __shared__ float   bv_s[kThreads / 32];
    __shared__ int     bi_s[kThreads / 32];
    const float* const logits = work + static_cast<size_t>(blockIdx.y) * n;
    Scratch* const     sc     = scratch + blockIdx.y;
    float              bv     = -FLT_MAX;
    int                bi     = n;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        if (logits[i] > bv) {
            bv = logits[i];
            bi = i;
        }
    }
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int   oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    if (threadIdx.x % 32 == 0) {
        bv_s[threadIdx.x / 32] = bv;
        bi_s[threadIdx.x / 32] = bi;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < kThreads / 32; ++w) {
            if (bv_s[w] > bv_s[0] || (bv_s[w] == bv_s[0] && bi_s[w] < bi_s[0])) {
                bv_s[0] = bv_s[w];
                bi_s[0] = bi_s[w];
            }
        }
        sc->part_v[blockIdx.x] = bv_s[0];
        sc->part_i[blockIdx.x] = bi_s[0];
        if (blockIdx.x == 0) sc->count = 0;
    }
}

// grid (kParts, rows): the values within 30 max(1, T) of the row's largest logit; block 0 records the largest
__global__ void collect_kernel(const float* __restrict__ work, int n, const SampleParams* __restrict__ params,
                               Scratch* __restrict__ scratch) {
    const float* const logits = work + static_cast<size_t>(blockIdx.y) * n;
    Scratch* const     sc     = scratch + blockIdx.y;
    float              mv     = sc->part_v[0];
    int                mi     = sc->part_i[0];
    for (int b = 1; b < kParts; ++b) {
        const float v = sc->part_v[b];
        const int   i = sc->part_i[b];
        if (v > mv || (v == mv && i < mi)) {
            mv = v;
            mi = i;
        }
    }
    const float floor_v = mv - 30.0f * fmaxf(1.0f, params->temperature);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const float l = logits[i];
        if (l >= floor_v) {
            const uint32_t slot = atomicAdd(&sc->count, 1u);
            if (slot < kCand) sc->cand[slot] = l;
        }
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        sc->max_v = mv;
        sc->max_i = mi;
    }
}

// grid rows, one block each: tau = the strictest of the floor, the k-th largest value, the top-p cut (over the
// top-k set, at T = 1) and the min-p cut; exact, by bisection over the values' keys
__global__ void threshold_kernel(const SampleParams* __restrict__ params, Scratch* __restrict__ scratch) {
    __shared__ float    sh[kDraw / 32];
    Scratch* const      sc      = scratch + blockIdx.x;
    const SampleParams  p       = *params;
    const float         max_v   = sc->max_v;
    const float         floor_v = max_v - 30.0f * fmaxf(1.0f, p.temperature);
    const uint32_t      count   = sc->count;
    const int           c       = static_cast<int>(min(count, static_cast<uint32_t>(kCand)));
    float               tau     = floor_v;
    if (count <= static_cast<uint32_t>(kCand)) {
        // the largest key K with at least top_k values at or above it
        if (p.top_k > 0 && p.top_k < c) {
            uint32_t lo = fkey(floor_v), hi = fkey(max_v) + 1;
            while (hi - lo > 1) {
                const uint32_t mid = lo + (hi - lo) / 2;
                float          cnt = 0.0f;
                for (int i = threadIdx.x; i < c; i += blockDim.x) cnt += fkey(sc->cand[i]) >= mid ? 1.0f : 0.0f;
                if (block_sum1024(cnt, sh) >= static_cast<float>(p.top_k)) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            tau = fmaxf(tau, fval(lo));
        }
        // the largest key K whose values above carry top_p of the mass kept so far
        if (p.top_p < 1.0f) {
            float w = 0.0f;
            for (int i = threadIdx.x; i < c; i += blockDim.x) {
                const float v = sc->cand[i];
                if (v >= tau) w += __expf(v - max_v);
            }
            const float target = p.top_p * block_sum1024(w, sh);
            uint32_t    lo = fkey(tau), hi = fkey(max_v) + 1;
            while (hi - lo > 1) {
                const uint32_t mid = lo + (hi - lo) / 2;
                float          s   = 0.0f;
                for (int i = threadIdx.x; i < c; i += blockDim.x) {
                    const float v = sc->cand[i];
                    if (fkey(v) >= mid) s += __expf(v - max_v);
                }
                if (block_sum1024(s, sh) >= target) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            tau = fmaxf(tau, fval(lo));
        }
    }
    if (p.min_p > 0.0f) tau = fmaxf(tau, max_v + __logf(p.min_p));
    if (threadIdx.x == 0) sc->tau = tau;
}

__device__ __forceinline__ uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

// grid rows, one block each: inverse-CDF draw over the row's kept tokens in vocabulary order, each thread a
// contiguous range. Row r is the pick after position *pos + r: it becomes out[r] (and with seq_out, seq_out[that
// position + 1] unless the slot is still a prompt token or past max_seq)
__global__ void draw_kernel(const float* __restrict__ work, int n, const SampleParams* __restrict__ params,
                            const Scratch* __restrict__ scratch, const int32_t* __restrict__ pos,
                            const int32_t* __restrict__ n_prompt, int32_t* __restrict__ seq_out, int max_seq,
                            int32_t* __restrict__ out) {
    __shared__ float   prefix[kDraw + 1];
    __shared__ int     choice;
    const float* const logits = work + static_cast<size_t>(blockIdx.x) * n;
    const Scratch*     sc     = scratch + blockIdx.x;
    const float        tau    = sc->tau;
    const float        max_v  = sc->max_v;
    const float        inv_t  = 1.0f / params->temperature;
    const int          chunk  = (n + kDraw - 1) / kDraw;
    const int          b      = threadIdx.x * chunk;
    const int          e      = min(n, b + chunk);
    float              local  = 0.0f;
    for (int i = b; i < e; ++i) {
        const float l = logits[i];
        if (l >= tau) local += __expf((l - max_v) * inv_t);
    }
    // inclusive scan of the ranges' masses; thread t owns [prefix[t], prefix[t + 1])
    prefix[threadIdx.x + 1] = local;
    if (threadIdx.x == 0) {
        prefix[0] = 0.0f;
        choice    = -1;
    }
    __syncthreads();
    for (int o = 1; o <= kDraw; o <<= 1) {
        const float add = threadIdx.x + 1 >= static_cast<unsigned>(o) ? prefix[threadIdx.x + 1 - o] : 0.0f;
        __syncthreads();
        prefix[threadIdx.x + 1] += add;
        __syncthreads();
    }
    const int      p     = *pos + static_cast<int>(blockIdx.x);
    const uint64_t r     = splitmix64(params->seed ^ (static_cast<uint64_t>(p) * 0xD1B54A32D192ED03ull));
    const float    total = prefix[kDraw];
    const float    u     = static_cast<float>(static_cast<double>(r >> 11) * 0x1.0p-53) * total;
    const bool     mine  = u >= prefix[threadIdx.x] && (threadIdx.x + 1 == kDraw || u < prefix[threadIdx.x + 1]);
    if (mine) {
        float acc  = prefix[threadIdx.x];
        int   pick = -1;
        for (int i = b; i < e; ++i) {
            const float l = logits[i];
            if (l >= tau) {
                pick = i;
                acc += __expf((l - max_v) * inv_t);
                if (acc > u) break;
            }
        }
        choice = pick;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const int tok = choice >= 0 ? choice : sc->max_i; // rounding left the draw past every kept token
        out[blockIdx.x] = tok;
        const int nx    = p + 1;
        if (seq_out != nullptr && nx >= *n_prompt && nx < max_seq) seq_out[nx] = tok;
    }
}

// rows of logits [rows][n]: copies them into the scratch (where the penalties apply) and draws row r as the pick
// after position *pos + r
void launch_rows(const float* logits, int n, int rows, const SampleParams* params, const int32_t* pos,
                 const int32_t* seq, const int32_t* n_prompt, int32_t* seq_out, int max_seq, int32_t* out,
                 void* scratch, cudaStream_t stream) {
    auto*  sc   = static_cast<Scratch*>(scratch);
    float* work = reinterpret_cast<float*>(sc + rows);
    CUDA_CHECK(cudaMemcpyAsync(work, logits, static_cast<size_t>(rows) * n * sizeof(float), cudaMemcpyDeviceToDevice,
                               stream));
    penalty_kernel<<<rows, kThreads, 0, stream>>>(work, n, params, seq, pos);
    CUDA_CHECK(cudaGetLastError());
    max_partial_kernel<<<dim3(kParts, rows), kThreads, 0, stream>>>(work, n, sc);
    CUDA_CHECK(cudaGetLastError());
    collect_kernel<<<dim3(kParts, rows), kThreads, 0, stream>>>(work, n, params, sc);
    CUDA_CHECK(cudaGetLastError());
    threshold_kernel<<<rows, kDraw, 0, stream>>>(params, sc);
    CUDA_CHECK(cudaGetLastError());
    draw_kernel<<<rows, kDraw, 0, stream>>>(work, n, params, sc, pos, n_prompt, seq_out, max_seq, out);
    CUDA_CHECK(cudaGetLastError());
}

// Batched greedy argmax over `rows` logit rows [rows, n] -> out_ids[rows], plus accept flags against draft_ids[1..rows-1].
__global__ void greedy_verify_kernel(const Scratch* __restrict__ sc, int rows, const int32_t* __restrict__ draft_ids,
                                     int32_t* __restrict__ out_ids, uint8_t* __restrict__ accepted) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    float mv = sc[r].part_v[0];
    int   mi = sc[r].part_i[0];
    for (int b = 1; b < kParts; ++b) {
        const float v = sc[r].part_v[b];
        const int   i = sc[r].part_i[b];
        if (v > mv || (v == mv && i < mi)) {
            mv = v;
            mi = i;
        }
    }
    if (threadIdx.x == 0) {
        out_ids[r] = mi;
        if (r + 1 < rows) accepted[r] = (mi == draft_ids[r + 1]) ? 1u : 0u;
    }
}

// Exact speculative rejection sampling kernel for DFlash-2 (rows = n_draft + 1, block = kDraw = 1024 threads):
// Row r < rows - 1: accepts draft_ids[r + 1] with probability min(1, p_target / q_draft), otherwise draws
// a replacement token from exact residual norm(max(0, p_target - q_draft)).
// Row r == rows - 1 (bonus token): draws directly from p_target.
__global__ void verify_reject_kernel(const float* __restrict__ work, int n, int rows,
                                     const SampleParams* __restrict__ params, const Scratch* __restrict__ scratch,
                                     const int32_t* __restrict__ pos, const int32_t* __restrict__ draft_ids,
                                     const int32_t* __restrict__ q_ids, const float* __restrict__ q_probs, int q_k,
                                     int32_t* __restrict__ out_ids, uint8_t* __restrict__ accepted) {
    __shared__ float   prefix[kDraw + 1];
    __shared__ int32_t sq_id[16];
    __shared__ float   sq_p[16];
    __shared__ int     choice;
    __shared__ uint8_t acc_flag;

    const int          r      = blockIdx.x;
    const float* const logits = work + static_cast<size_t>(r) * n;
    const Scratch*     sc     = scratch + r;
    const float        tau    = sc->tau;
    const float        max_v  = sc->max_v;
    const float        inv_t  = 1.0f / params->temperature;
    const int          chunk  = (n + kDraw - 1) / kDraw;
    const int          b      = threadIdx.x * chunk;
    const int          e      = min(n, b + chunk);

    const bool has_draft = (r + 1 < rows);
    if (has_draft && threadIdx.x < q_k) {
        sq_id[threadIdx.x] = q_ids[static_cast<size_t>(r) * q_k + threadIdx.x];
        sq_p[threadIdx.x]  = q_probs[static_cast<size_t>(r) * q_k + threadIdx.x];
    }

    // Pass 1: total probability mass Z of filtered target distribution p_target
    float local_z = 0.0f;
    for (int i = b; i < e; ++i) {
        const float l = logits[i];
        if (l >= tau) local_z += __expf((l - max_v) * inv_t);
    }
    prefix[threadIdx.x + 1] = local_z;
    if (threadIdx.x == 0) {
        prefix[0] = 0.0f;
        choice    = -1;
        acc_flag  = 0;
    }
    __syncthreads();
    for (int o = 1; o <= kDraw; o <<= 1) {
        const float add = threadIdx.x + 1 >= static_cast<unsigned>(o) ? prefix[threadIdx.x + 1 - o] : 0.0f;
        __syncthreads();
        prefix[threadIdx.x + 1] += add;
        __syncthreads();
    }
    const float    Z = prefix[kDraw];
    const int      p = *pos + r;
    const uint64_t r1 = splitmix64(params->seed ^ (static_cast<uint64_t>(p) * 0xD1B54A32D192ED03ull) ^ 0x517CC1B727220A95ull);
    const uint64_t r2 = splitmix64(params->seed ^ (static_cast<uint64_t>(p) * 0x9E3779B97F4A7C15ull));

    if (has_draft && threadIdx.x == 0) {
        const int32_t dtok = draft_ids[r + 1];
        float         qd   = 0.0f;
        for (int k = 0; k < q_k; ++k) {
            if (sq_id[k] == dtok) {
                qd = sq_p[k];
                break;
            }
        }
        const float ld  = (dtok >= 0 && dtok < n) ? logits[dtok] : -FLT_MAX;
        const float pd  = (ld >= tau && Z > 0.0f) ? (__expf((ld - max_v) * inv_t) / Z) : 0.0f;
        const float u1  = static_cast<float>(static_cast<double>(r1 >> 11) * 0x1.0p-53);
        const bool  acc = (qd > 0.0f) && (u1 * qd <= pd);
        acc_flag        = acc ? 1u : 0u;
        accepted[r]     = acc_flag;
        if (acc) out_ids[r] = dtok;
    }
    __syncthreads();
    if (has_draft && acc_flag) return;

    // Pass 2: sample from norm(max(0, p - q)) if rejected, or norm(p) for bonus row
    const float inv_z = Z > 0.0f ? (1.0f / Z) : 0.0f;
    auto        weight_of = [&](int i) -> float {
        const float l = logits[i];
        if (l < tau) return 0.0f;
        float w = __expf((l - max_v) * inv_t) * inv_z;
        if (has_draft) {
            for (int k = 0; k < q_k; ++k) {
                if (sq_id[k] == i) {
                    w = fmaxf(0.0f, w - sq_p[k]);
                    break;
                }
            }
        }
        return w;
    };

    float local_w = 0.0f;
    for (int i = b; i < e; ++i) local_w += weight_of(i);
    prefix[threadIdx.x + 1] = local_w;
    if (threadIdx.x == 0) prefix[0] = 0.0f;
    __syncthreads();
    for (int o = 1; o <= kDraw; o <<= 1) {
        const float add = threadIdx.x + 1 >= static_cast<unsigned>(o) ? prefix[threadIdx.x + 1 - o] : 0.0f;
        __syncthreads();
        prefix[threadIdx.x + 1] += add;
        __syncthreads();
    }
    const float total = prefix[kDraw];
    const float u2    = static_cast<float>(static_cast<double>(r2 >> 11) * 0x1.0p-53) * total;
    const bool  mine  = total > 0.0f && u2 >= prefix[threadIdx.x] &&
                       (threadIdx.x + 1 == kDraw || u2 < prefix[threadIdx.x + 1]);
    if (mine) {
        float acc  = prefix[threadIdx.x];
        int   pick = -1;
        for (int i = b; i < e; ++i) {
            const float w = weight_of(i);
            if (w > 0.0f) {
                pick = i;
                acc += w;
                if (acc > u2) break;
            }
        }
        choice = pick;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        out_ids[r] = choice >= 0 ? choice : sc->max_i;
    }
}

} // namespace

size_t sample_scratch_bytes(int n, int rows) {
    return static_cast<size_t>(rows) * (sizeof(Scratch) + static_cast<size_t>(n) * sizeof(float));
}

void sample_next(const float* logits, int n, const SampleParams* params, const int32_t* pos, const int32_t* n_prompt,
                 int32_t* seq, int max_seq, int32_t* last, void* scratch, cudaStream_t stream) {
    launch_rows(logits, n, 1, params, pos, seq, n_prompt, seq, max_seq, last, scratch, stream);
}

void sample_rows(const float* logits, int n, int rows, const SampleParams* params, const int32_t* pos,
                 const int32_t* seq, int32_t* ids, void* scratch, cudaStream_t stream) {
    launch_rows(logits, n, rows, params, pos, seq, nullptr, nullptr, 0, ids, scratch, stream);
}

void sample_verify_dflash(const float* logits, int n, int rows, const SampleParams* params, bool greedy,
                          const int32_t* pos, const int32_t* seq, const int32_t* draft_ids, const int32_t* q_ids,
                          const float* q_probs, int q_k, int32_t* out_ids, uint8_t* accepted, void* scratch,
                          cudaStream_t stream) {
    auto*  sc   = static_cast<Scratch*>(scratch);
    float* work = reinterpret_cast<float*>(sc + rows);
    if (greedy) {
        max_partial_kernel<<<dim3(kParts, rows), kThreads, 0, stream>>>(logits, n, sc);
        CUDA_CHECK(cudaGetLastError());
        greedy_verify_kernel<<<rows, 1, 0, stream>>>(sc, rows, draft_ids, out_ids, accepted);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    CUDA_CHECK(cudaMemcpyAsync(work, logits, static_cast<size_t>(rows) * n * sizeof(float), cudaMemcpyDeviceToDevice,
                               stream));
    penalty_kernel<<<rows, kThreads, 0, stream>>>(work, n, params, seq, pos);
    CUDA_CHECK(cudaGetLastError());
    max_partial_kernel<<<dim3(kParts, rows), kThreads, 0, stream>>>(work, n, sc);
    CUDA_CHECK(cudaGetLastError());
    collect_kernel<<<dim3(kParts, rows), kThreads, 0, stream>>>(work, n, params, sc);
    CUDA_CHECK(cudaGetLastError());
    threshold_kernel<<<rows, kDraw, 0, stream>>>(params, sc);
    CUDA_CHECK(cudaGetLastError());
    verify_reject_kernel<<<rows, kDraw, 0, stream>>>(work, n, rows, params, sc, pos, draft_ids, q_ids, q_probs, q_k,
                                                     out_ids, accepted);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace glimmer
