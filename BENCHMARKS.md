# glimmer Benchmarks & Verification

Hardware:
- **GPU 0**: NVIDIA GeForce RTX 4090 (24 GB, `sm_89`, WDDM display GPU)
- **GPU 1**: NVIDIA GeForce RTX 3060 (12 GB, `sm_86` — idle for text-only, or runs the 50-layer ViT-G/14 vision encoder in `3.58 GiB` VRAM with `0` VRAM impact on GPU 0!)
- **CPU / RAM**: AMD Ryzen 9 7950X3D, 96 GB DDR5, Windows 11, CUDA 13.3

Models:
- **Target**: `meta-models/Muse-Glimmer-1.5-30B-GGUF` — `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (`14.60 GiB`, Quantization-Aware Distilled INT4 stored losslessly as `Q4_K`, 52 layers: 39 SWA-2048 + 13 Global NoPE, `H=6656`, `FF=19968`, 32 Q / 2 KV heads, `V=202048`)
- **Drafter**: `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (`1.75 GiB`, 5-layer DFlash-2 block-diffusion drafter, `block_size=16`, `n_draft=15`, SWA-2048 non-causal, NeoX RoPE, dynamic 2-tap group-16 depthwise conv, rank-256 top-16 selector lattice, sharing target `tok_embd` and `output.weight` with zero VRAM duplication)
- **Vision Projector**: `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` (`1.66 GB`, `muse-glimmer-1.5`, 50-layer ViT-G/14 `H=1536, FF=8960, 16 heads, d_head=96`, 2D NORM RoPE, 3:1 sparse window / global attention, 2×2 channel-outer pixel-shuffle, 3-linear `6144->4096->4096->6656` projector unpacked to BF16 Tensor Cores on GPU 1 in `1.78 s`, `3.58 GiB` VRAM)

---

## 1. VRAM Placement & Cold Load (100% Single RTX 4090, `split=0`)

| Configuration | Target Weights | DFlash-2 Weights | Target KV | DFlash-2 KV | Host Pinned `tok_embd` | Cold Load |
|---|---:|---:|---:|---:|---:|---:|
| **256K FP16 KV + DFlash-2** *(default)* | `13.89 GiB` | `1.74 GiB` | `3.40 GiB` | `0.08 GiB` | `0.70 GiB` | **`6.43 s`** |
| **512K Q8_0 KV + DFlash-2** | `13.89 GiB` | `1.74 GiB` | `3.53 GiB` | `0.08 GiB` | `0.70 GiB` | **`6.59 s`** |
| **256K FP16 KV (No Draft)** | `13.89 GiB` | — | `3.40 GiB` | — | `0.70 GiB` | **`5.86 s`** |

---

## 2. DFlash-2 Speed vs `llama.cpp` (256K Lossless FP16 KV, RTX 4090 Alone)

| Workload | `llama.cpp` (`15dd768`, DFlash-2) | **`glimmer.exe` (CUDA-Graphed DFlash-2)** | Speedup vs `llama.cpp` / Raw (`56.7 tok/s`) |
|---|---:|---:|---|
| **C++20 Thread Pool** (`1,024 tok`, greedy, `--effort low`) | `108.8 tok/s` | **`298.38 – 312.64 tok/s`** (`23.83 – 24.25 ms/step`, `7.12 – 7.59 tok/step`) | **+187.4% faster than `llama.cpp`** (`5.51×` vs raw) |
| **Python Prime Function** (`191 tok`, greedy, `--effort low`) | — | **`367.39 tok/s`** (`23.63 ms/step`, `8.73 tok/step`, `51.5%` acc) | **`6.48×` vs raw** |
| **Python Prime @ 512K Q8_0 KV** (`191 tok`, greedy) | — | **`361.81 tok/s`** (`23.82 ms/step`, `8.73 tok/step`, `51.5%` acc) | **`6.38×` vs raw** |
| **OpenAI Tool Call** (`get_weather`, `101–256 tok`, greedy) | — | **`379.55 – 602.88 tok/s`** (`9.36 – 14.57 tok/step`, `55.8% – 90.5%` acc) | **`6.69× – 10.63×` vs raw** (`485.59 tok/s` 4-city) |
| **Stochastic Rejection Sampling** (`temp=0.8, top_p=0.95, min_p=0.05`, Python) | — | **`316.28 – 377.87 tok/s` median (`433.91` peak)** (`7.60 – 10.56 tok/step`) | **`5.58× – 7.65×` vs raw** (nucleus-aligned `build_q`) |
| **Stochastic Gothic Fiction** (`temp=0.7`, JSON, `388 tok` w/ reasoning) | — | **`165.95 – 171.73 tok/s`** (`24.35 ms/step`, `4.05 – 4.52 tok/step`) | **`2.93× – 3.03×` vs raw** |

### Meta Official Recommended Params (`temp=1.0, top_p=0.95, top_k=64, min_p=0.0`, Exact Rejection Sampling, 256K FP16 KV)

| Workload | Effort | Tokens | **`glimmer.exe` + DFlash-2 (Median / Peak)** | Avg `tok/step` (Accept) | Speedup vs Raw (`56.7 tok/s`) |
|---|---|---:|---:|---:|---:|
| **Python Prime Function** | `medium` | `512` | **`195.64 / 255.31 tok/s`** (`217–233` `primes_upto`) | `4.83 – 6.40` (`25.5% – 36.0%`) | **`3.45× – 4.50×`** |
| **Math Proof / Induction** | `xhigh` | `1,024` | **`287.50 / 325.98 tok/s`** | `7.19 – 7.91` (`41.2% – 46.1%`) | **`5.07× – 5.75×`** |
| **C++20 Thread Pool** | `high` | `1,024` | **`137.30 / 152.45 tok/s`** | `3.33 – 3.75` (`15.5% – 18.3%`) | **`2.42× – 2.69×`** |
| **Creative Sci-Fi Prose** | `medium` | `512` | **`99.73 / 107.40 tok/s`** | `2.40 – 2.62` (`9.4% – 10.8%`) | **`1.76× – 1.89×`** |

---

## 3. DFlash-2 Scaling Across Context Depth (`0K → 196K`, 256K Lossless FP16 KV)

Measured end-to-end through the live OpenAI HTTP server (`127.0.0.1:4860`, `--effort low --temp 0`) with progressive prefix caching:

| Context Depth | Raw Decode (`tg64`) | **DFlash-2 C++20 Thread Pool** (512 tok) | **DFlash-2 Python Prime** (161–260 tok) | DFlash-2 Step Time | Speedup vs Raw |
|---:|---:|---:|---:|---:|---:|
| **`0K`** | `56.73 tok/s` | **`222.33 tok/s`** (`5.29 tok/step`) | **`351.15 – 367.39 tok/s`** (`8.35 – 8.73 tok/step`) | **`23.63 – 23.74 ms/step`** *(CLI `23.40`)* | **3.9× – 6.5×** |
| **`32K`** | `54.56 tok/s` | **`237.63 tok/s`** (`6.09 tok/step`) | **`413.27 – 457.62 tok/s`** (`10.43 – 11.64 tok/step`) | **`25.05 – 25.06 ms/step`** | **4.4× – 8.4×** |
| **`128K`** | `50.63 tok/s` | **`200.94 – 203.17 tok/s`** (`5.35 – 5.46 tok/step`) | **`390.34 tok/s`** (`10.43 tok/step`) | **`26.54 ms/step`** | **4.0× – 7.7×** |
| **`196K`** | `48.40 tok/s` | **`198.01 – 216.67 tok/s`** (`5.48 – 6.04 tok/step`) | **`359.95 – 376.41 tok/s`** (`10.19 – 10.43 tok/step`) | **`27.51 ms/step`** | **4.1× – 7.8×** |

Step latency grows by only **`+3.88 ms/step`** (`23.63 → 27.51 ms/step`) across `196,000` tokens of lossless FP16 KV cache thanks to 3-stage `cp.async` `Q4_K` MMQ (`893 GB/s` on `lm_head`, `796 GB/s` `sk=3` on `ffn_down`/`fc`), BF16 Tensor-Core `T=16` drafter projections + Tensor-Core Split-KV non-causal SWA-2048 attention, 4-launch `KvProj5Q4K` `inject_dev` fusion, 2-CTA/SM `K3` Split-KV FlashAttention-2 (`64`-key graph chunking + zero-barrier/single-barrier combine), and `104/104` cross-layer fused sandwich norms + Split-K reduction (`0` CUDA register spills across all hot kernels).

---

## 4. Raw Non-Speculative Benchmarks (`256K` Lossless FP16 KV & `512K` `Q8_0` KV, RTX 4090 Alone)

### 256K Lossless FP16 KV (`--split 0 --ctx 262144 --bench`)

| Context Depth | `glimmer.exe` `pp512` | `glimmer.exe` `tg64` |
|---:|---:|---:|
| **`0K`** | **`3,417.36 – 3,443.41 tok/s`** *(cold-first `3,395–3,443`)* | **`56.76 tok/s`** *(~93.5% of 4090 GDDR6X roofline)* |
| **`32K`** | **`3,063.91 tok/s`** | **`54.54 tok/s`** |
| **`128K`** | **`2,503.68 tok/s`** | **`50.67 tok/s`** |
| **`192K` (`196,608`)** | **`2,252.96 tok/s`** | **`48.41 tok/s`** |
| **`200K` (`204,800`)** | **`2,238.63 tok/s`** | **`48.12 tok/s`** |

Full `0 → 204,800` context fill: **`75.99 s` (`2,695.1 tok/s` sustained)** (`+13.5%` faster than `86.24 s` and `+37.3%` faster than `104.36 s`), powered by Ada `sm_89` 16-warp (`BQ=16, BKV=64`, 64 KB smem) Intra-Tile Ping-Pong SageAttention-2 Global prefill (INT8 `QK` with independent per-key scales + FP8 E4M3 `PV` with dynamic overflow-free `P`-shift and exact `cvt.rn.f16x2.e4m3x2` denominator), `K3` SWA Split-2 FA2 with fused `sigmoid(gate) + q8` dead-FP32 elision, and `T=512` fused 2-matrix `Gate | Up + SwiGLU + q8` MMQ (`201 TFLOPs`, eliminating `6.38 GB` HBM traffic + `104` launches per `pp512` chunk).

### 512K `Q8_0` KV (`--split 0 --ctx 524288 --kv q8 --bench`)

| Context Depth | `glimmer.exe` `pp512` (`512K Q8_0`) | `glimmer.exe` `tg64` (`512K Q8_0`) |
|---:|---:|---:|
| **`0K`** | **`3,402.57 – 3,433.53 tok/s`** | **`56.64 tok/s`** |
| **`32K`** | **`3,054.48 tok/s`** | **`55.07 tok/s`** |
| **`128K`** | **`2,513.54 tok/s`** | **`52.78 tok/s`** *(exceeds FP16 `50.67` via async `cp.async` `Q8_0` FlashDecoding!)* |

---

## 5. Exact Parity & Live OpenAI Server + 200K NIAH Verification

- **Tokenizer parity (`inkling2` / `ignore_merges`)**: `7/7` bit-exact match vs `llama.cpp`.
- **Target logit parity (3,200-token SWA+Global + 64-step greedy decode vs `ref_long`)**:
  - **FP16 KV**: cosine similarity **`0.9999818`**, `rms_rel` **`6.474e-3`**, `max_abs` **`1.631e-1`**, mean KL **`4.69e-4`**, **`100.0%` top-1 agreement**, bit-identical 64-token greedy sequence across both raw `!dump` and `-md` DFlash-2; Uniform-V `262,144`-token error **`1.19e-7`**.
  - **`Q8_0` KV**: cosine similarity **`0.9999692`**, `rms_rel` **`9.001e-3`**, `max_abs` **`2.181e-1`**, mean KL **`6.96e-4`**, **`100.0%` top-1 agreement**, bit-identical 64-token greedy sequence across both raw `!dump` and `-md` DFlash-2; Uniform-V `524,288`-token error **`5.96e-8`**.
- **Live OpenAI Server Suite (`tools/test_server.py --niah-tokens 200000`, DFlash-2 active)**:
  - `GET /health` (`ctx=262144, kv=fp16, split=0, dflash=True, ram_cache_fp8=False|True`) — **PASS**
  - `GET /v1/models` (`Muse-Glimmer-1.5-30B`, `max_model_len=262144`) — **PASS**
  - `POST /tokenize`, `/detokenize`, `/apply-template` — **PASS**
  - `POST /v1/chat/completions` JSON (`temp=0.7` stochastic DFlash-2, **`165.95 tok/s`**, Muse reasoning separation) — **PASS**
  - `POST /v1/chat/completions` SSE streaming + KV prefix cache hit (`cached_tokens > 0`) — **PASS**
  - `POST /v1/completions` raw completion — **PASS**
  - `POST /v1/chat/completions` OpenAI `tool_calls` (`get_weather`, **`379.55 tok/s`**) — **PASS**
  - **195,998-token Needle-In-A-Haystack** (`VELVET-COMPASS-7419` at 50% depth): **`71.5 s` total** (**`2,754.7 tok/s`** sustained prefill + **`197.36 tok/s`** DFlash-2 decode at 196K context) -> exact recall — **PASS**

---

## 6. Multi-Session DDR5 RAM KV Cache Pool (`--ram-cache-gb 16` & `--cache-ram-fp8`, 256K FP16 VRAM KV + DFlash-2)

Measured on live `glimmer.exe serve` (4KB-aligned `cudaHostRegister` pinned DDR5 snapshots with `+32 MiB` in-place growth slack, batched `cudaMemcpy2DAsync` strided SWA DMA saturating PCIe Gen4 x16 at **`25.6 – 26.9 GB/s`**, live `2,048`-cell partial SWA/DFlash ring restore, 8-slot fallback DMA ring + 4-thread DDR5 `memcpy` pool, and optional `--cache-ram-fp8` overlapped Copy + Compute compression keeping **100% FP16 KV in VRAM** with `0` extra persistent VRAM):

| Mode & Workload | Snapshot Size | Cold Prefill | Warm Save (D2H) | Restore (H2D) | End-to-End HTTP Resume | Result |
|---|---:|---:|---:|---:|---:|---|
| **Lossless FP16 — `24K` × 4 Subagents** (`tools/test_ram_cache.py`, 3 rounds) | `533–538 MiB` (`2.22 GiB` pool; `415–424 MiB` live H2D) | `7.5–8.0 s` | **`16.9–17.8 ms`** (`26.1 GB/s`) | **`16.3–16.6 ms`** (`26.8 GB/s`) | **`100 ms`** (`24,044/24,067` cached) | **PASS** — exact Global + SWA needle recall, locked at `4` sessions (`0` reallocs across multi-turn appends) |
| **Lossless FP16 — `98K` Swap & Resume** (`96,056` tok) | `1,455.4 MiB` (`1,337.5 MiB` live H2D) | `33.1 s` | **`53.8 ms`** (`26.1 GB/s`) | **`52.2 ms`** (`26.8 GB/s`) | **`240.8 ms`** (`96,056/96,080` cached) | **PASS** — exact `ECHO-NEBULA-9973` recall |
| **Lossless FP16 — `248K` Full-Window Swap & Resume** (`246,635` tok) | `3,367.0 MiB` (`3,249.1 MiB` live H2D) | `97.1 s` | **`129.5 ms`** (`26.3 GB/s`) | **`126.8 ms`** (`26.9 GB/s`) | **`428.7 ms`** (`246,635/246,660` cached) | **PASS** — exact `AURORA-ZENITH-8821` recall (4 full 256K sessions fit in 16 GiB) |
| **`--cache-ram-fp8` — `24K` × 4 Subagents** (`tools/test_ram_cache.py`, 100% FP16 VRAM KV) | `283–286 MiB` (**`1.24 GiB` pool**; `221–225 MiB` live H2D) | `7.7–8.1 s` | **`9.3–9.8 ms`** (`25.1 GB/s`) | **`8.9–9.1 ms`** (`25.9 GB/s`) | **`90–100 ms`** (`24,087/24,110` cached) | **PASS** — exact Global + SWA needle recall across all 4 subagents & 3 rounds |
| **`--cache-ram-fp8` — `98K` Swap & Resume** (`96,352` tok, 100% FP16 VRAM KV) | `775.2 MiB` (`712.5 MiB` live H2D) | `32.2 s` | **`29.3 ms`** (`25.6 GB/s`) | **`28.5 ms`** (`26.2 GB/s`) | **`224.4 ms`** (`96,352/96,376` cached) | **PASS** — exact `ECHO-NEBULA-9973` recall (`1.83×` faster restore than FP16) |
| **`--cache-ram-fp8` — `248K` Full-Window Swap & Resume** (`244,696` tok, 100% FP16 VRAM KV) | `1,775.7 MiB` (`1,713.0 MiB` live H2D) | `92.8 s` | **`70.2 ms`** (`25.6 GB/s`) | **`68.2 ms`** (`26.3 GB/s`) | **`347.5 ms`** (`244,696/244,721` cached) | **PASS** — exact `AURORA-ZENITH-8821` recall (**8 full 256K sessions** fit inside `--ram-cache-gb 16`!) |
| **Tight-Cap LRU Eviction** (`--ram-cache-gb 0.15`) | `66–71 MiB` each | — | — | **`3.1 ms`** (`25.5 GB/s`) | `555/568` cached on protected restore | **PASS** — strict `used <= cap` (`139.5 <= 153.6 MiB`) & oldest victim evicted |

---

## 7. Multimodal Vision Encoder (`--mmproj`, GPU 1 RTX 3060 BF16 Tensor Cores + GPU 0 LLM + DFlash-2)

Measured on live `glimmer.exe serve` (`tools/test_vision.py`, `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` auto-placed on GPU 1 in `3.58 GiB` VRAM with `8.28 GiB` free on RTX 3060 and `0` extra VRAM on RTX 4090):

| Test / Workload | Resolution (`vis tok`) | GPU 1 ViT Encode | GPU 0 Prefill + DFlash-2 Decode | End-to-End | Result |
|---|---:|---:|---:|---:|---|
| **Image A (OCR + Colors + Layout)** | `560×420` (`300 tok`) | **`237–327 ms`** | `486 ms` prefill + `225.1 tok/s` (`126 tok`) | **`1.40 s`** | **PASS** — exact `PORT 4860 OK`, red circle, blue square, `ALPHA-73` |
| **Image A Multi-Turn Follow-Up** | `560×420` (cached) | **`0 ms`** (LRU hit) | `33.5 ms` (`632/650` GPU KV cached) | **`98.6 ms`** | **PASS** — exact recall, zero re-encode / re-prefill |
| **Image B (Exact Same Resolution `560×420`)** | `560×420` (`300 tok`) | **`237.0 ms`** | `142 ms` (`150` sys cached; visual KV bypassed) + `182.4 tok/s` | **`1.38 s`** | **PASS** — `ImageSpan` hash prevents false cache hit; exact green triangle + `BETA-99` |
| **Image A Resumed from DDR5 RAM** | `560×420` (`655 tok`) | **`0 ms`** | `5.5 ms` RAM restore + `49 ms` new + `34 ms` gen | **`103.3 ms`** | **PASS** — `ram_cache_hits=1`, exact recall after swap |
| **Multi-Image Comparison (A + B)** | `2 × 560×420` (`600 tok`) | **`0 ms`** (LRU hit) | `248 ms` (`2,558 tok/s`) + `191.6 tok/s` (`194 tok`) | **`1.29 s`** | **PASS** — accurate side-by-side comparison of both codes & shapes |
| **High-Res Dashboard Screenshot** | `1400×840` (`1,500 tok`) | **`1,502.6 ms`** *(4.6× speedup via `mma.sync` BF16 FA2)* | `533 ms` (`2,850 tok/s`) + **`285.9 tok/s`** (`91 tok`) | **`2.40 s`** | **PASS** — exact `GPU0: 4090`, `GPU1: 3060`, `SERIAL: NOVA-8842` |
