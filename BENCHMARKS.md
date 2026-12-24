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
| **256K FP16 KV + DFlash-2** *(default)* | `13.89 GiB` | `1.74 GiB` | `3.40 GiB` | `0.08 GiB` | `0.70 GiB` | **`6.46 s`** |
| **512K Q8_0 KV + DFlash-2** | `13.89 GiB` | `1.74 GiB` | `3.53 GiB` | `0.08 GiB` | `0.70 GiB` | **`6.60 s`** |
| **256K FP16 KV (No Draft)** | `13.89 GiB` | — | `3.40 GiB` | — | `0.70 GiB` | **`5.89 s`** |

---

## 2. DFlash-2 Speed vs `llama.cpp` (256K Lossless FP16 KV, RTX 4090 Alone)

| Workload | `llama.cpp` (`15dd768`, DFlash-2) | **`glimmer.exe` (CUDA-Graphed DFlash-2)** | Speedup vs `llama.cpp` / Raw (`56.7 tok/s`) |
|---|---:|---:|---|
| **C++20 Thread Pool** (`1,024 tok`, greedy, `--effort low`) | `108.8 tok/s` | **`301.27 tok/s`** (`25.39 ms/step`, `7.66 tok/step`) | **+176.9% faster than `llama.cpp`** (`5.31×` vs raw) |
| **Python Prime Function** (`191 tok`, greedy, `--effort low`) | — | **`347.53 tok/s`** (`24.98 ms/step`, `8.73 tok/step`, `51.5%` acc) | **`6.13×` vs raw** (`~424.7 tok/s` @ `10.61 tok/step`) |
| **Python Prime @ 512K Q8_0 KV** (`191 tok`, greedy) | — | **`330.35 tok/s`** (`25.14 ms/step`, `8.35 tok/step`, `49.0%` acc) | **`5.82×` vs raw** (`~422.1 tok/s` @ `10.61 tok/step`) |
| **OpenAI Tool Call** (`get_weather`, `102–256 tok`, greedy) | — | **`362.84 – 454.36 tok/s`** (`9.36 – 12.09 tok/step`, `55.8% – 73.9%` acc) | **`6.40× – 8.01×` vs raw** |
| **Stochastic Rejection Sampling** (`temp=0.8, top_p=0.95, min_p=0.05`, Python) | — | **`276.27 tok/s` median (`412.06` peak)** (`7.03 tok/step`) | **`4.87× – 7.26×` vs raw** (nucleus-aligned `build_q`) |
| **Stochastic Gothic Fiction** (`temp=0.7`, JSON, `303 tok` w/ reasoning) | — | **`171.73 tok/s`** (`26.33 ms/step`, `4.52 tok/step`, `23.5%` acc) | **`3.03×` vs raw** |

### Meta Official Recommended Params (`temp=1.0, top_p=0.95, top_k=64, min_p=0.0`, Exact Rejection Sampling, 256K FP16 KV)

| Workload | Effort | Tokens | **`glimmer.exe` + DFlash-2 (Median / Peak)** | Avg `tok/step` (Accept) | Speedup vs Raw (`56.7 tok/s`) |
|---|---|---:|---:|---:|---:|
| **Python Prime Function** | `medium` | `512` | **`217.28 / 232.70 tok/s`** (`271.4` @ `6.78 t/step`) | `5.60 – 5.94` (`30.7% – 32.9%`) | **`3.83× – 4.10×`** |
| **Math Proof / Induction** | `xhigh` | `1,024` | **`293.04 / 293.26 tok/s`** (`170.5 – 188.0` pure number-theory prose) | `7.58` (`43.9%`) | **`5.17×`** |
| **C++20 Thread Pool** | `high` | `1,024` | **`131.29 / 149.31 tok/s`** | `3.39 – 3.85` (`15.9% – 19.0%`) | **`2.31× – 2.63×`** |
| **Creative Sci-Fi Prose** | `medium` | `512` | **`92.23 / 105.22 tok/s`** | `2.36 – 2.69` (`9.1% – 11.3%`) | **`1.63× – 1.86×`** |

---

## 3. DFlash-2 Scaling Across Context Depth (`0K → 196K`, 256K Lossless FP16 KV)

Measured end-to-end through the live OpenAI HTTP server (`127.0.0.1:4860`, `--effort low --temp 0`) with progressive prefix caching:

| Context Depth | Raw Decode (`tg64`) | **DFlash-2 C++20 Thread Pool** (512 tok) | **DFlash-2 Python Prime** (191–330 tok) | DFlash-2 Step Time | Speedup vs Raw |
|---:|---:|---:|---:|---:|---:|
| **`0K`** | `56.72 tok/s` | **`209.75 tok/s`** (`5.28 tok/step`) | **`347.53 tok/s`** (`8.73 tok/step`) | **`24.94 – 25.16 ms/step`** | **3.7× – 6.1×** |
| **`32K`** | `54.58 tok/s` | **`171.94 tok/s`** (`4.69 tok/step`) | **`431.80 tok/s`** (`12.00 tok/step`) | **`27.32 – 27.79 ms/step`** | **3.2× – 7.9×** |
| **`128K`** | `50.67 tok/s` | **`183.24 tok/s`** (`5.33 tok/step`) | **`255.16 tok/s`** (`7.34 tok/step`) | **`28.77 – 29.11 ms/step`** | **3.6× – 5.0×** |
| **`196K`** | `48.41 tok/s` | **`215.49 tok/s`** (`6.49 tok/step`) | **`330.49 tok/s`** (`9.88 tok/step`) | **`29.70 – 29.72 ms/step`** | **4.5× – 6.8×** |

Step latency grows by only **`+4.76 ms/step`** (`24.94 → 29.70 ms/step`) across `196,000` tokens of lossless FP16 KV cache thanks to 2-CTA/SM Tensor-Core `ldmatrix` Split-KV FlashAttention-2 (full-rate `.f16` `QK` + exact `.f32` `PV` accumulation + `__hmax2` interior tile fast-paths), `104/104` cross-layer fused sandwich norms + Split-K reduction, and `cp.async` `Q4_K` MMQ rings (`0` CUDA register spills across all hot kernels).

---

## 4. Raw Non-Speculative Benchmarks (`256K` Lossless FP16 KV, RTX 4090 Alone)

| Context Depth | `glimmer.exe` `pp512` (`.f32` `PV` / `.f16` `PV` peak) | `glimmer.exe` `tg64` |
|---:|---:|---:|
| **`0K`** | **`3,396.43 tok/s`** *(peak `3,419.61`)* | **`56.72 tok/s`** *(~93.5% of 4090 GDDR6X roofline)* |
| **`32K`** | **`2,878.03 tok/s`** *(peak `2,985.50`)* | **`54.58 tok/s`** |
| **`128K`** | **`2,171.75 tok/s`** *(peak `2,337.83`)* | **`50.67 tok/s`** |
| **`192K` (`196,608`)** | **`1,861.15 tok/s`** *(peak `2,048.67`)* | **`48.41 tok/s`** |
| **`200K` (`204,800`)** | **`1,828.67 tok/s`** *(peak `2,019.59`)* | **`48.13 tok/s`** |

Full `0 → 204,800` context fill: **`86.24 s` (`2,374.8 tok/s` sustained, exact `.f32` `PV`)** (`+21.0%` faster than prior `104.36 s`).

---

## 5. Exact Parity & Live OpenAI Server + 200K NIAH Verification

- **Tokenizer parity (`inkling2` / `ignore_merges`)**: `7/7` bit-exact match vs `llama.cpp`.
- **Target logit parity (36-token Muse prompt & 3,200-token SWA+Global + 64-step greedy decode vs reference)**: cosine similarity **`0.999986`**, mean KL **`3.08e-4`**, **`100.0%` top-1 agreement**, bit-identical 64-token greedy sequence.
- **Live OpenAI Server Suite (`tools/test_server.py`, DFlash-2 active)**:
  - `GET /health` (`ctx=262144, kv=fp16, split=0, dflash=True, ram_cache_fp8=False|True`) — **PASS**
  - `GET /v1/models` (`Muse-Glimmer-1.5-30B`, `max_model_len=262144`) — **PASS**
  - `POST /tokenize`, `/detokenize`, `/apply-template` — **PASS**
  - `POST /v1/chat/completions` JSON (`temp=0.7` stochastic DFlash-2, **`171.73 tok/s`**, Muse reasoning separation) — **PASS**
  - `POST /v1/chat/completions` SSE streaming + KV prefix cache hit (`cached_tokens > 0`) — **PASS**
  - `POST /v1/completions` raw completion — **PASS**
  - `POST /v1/chat/completions` OpenAI `tool_calls` (`get_weather`, **`362.84 tok/s`**) — **PASS**
  - **192,488-token Needle-In-A-Haystack** (`VELVET-COMPASS-7419` at 50% depth): **`76.3 s` total** (**`2,533.6 tok/s`** sustained prefill + **`203.12 tok/s`** DFlash-2 decode at 193K context) -> exact recall — **PASS**

---

## 6. Multi-Session DDR5 RAM KV Cache Pool (`--ram-cache-gb 16` & `--cache-ram-fp8`, 256K FP16 VRAM KV + DFlash-2)

Measured on live `glimmer.exe serve` (`4 × 16 MiB = 64 MiB` 4-slot pinned PCIe Gen4 x16 DMA ring, persistent 4-thread parallel DDR5 `memcpy` pool, contiguous SWA/DFlash-2 VRAM arenas, and optional `--cache-ram-fp8` 8-bit block-scaled host snapshot compression keeping **100% FP16 KV in VRAM** with `0` extra persistent VRAM):

| Mode & Workload | Snapshot Size | Cold Prefill | Warm Save (D2H) | Restore (H2D) | End-to-End HTTP Resume | Result |
|---|---:|---:|---:|---:|---:|---|
| **Lossless FP16 — `24K` × 4 Subagents** (`tools/test_ram_cache.py`, 3 rounds) | `533–542 MiB` each (`2.22 GiB` pool) | `7.48–7.59 s` (`3,149 t/s`) | **`28.6–29.2 ms`** (`19.4–19.7 GB/s`) | **`27.1–27.8 ms`** (`20.5–20.8 GB/s`) | **`130 ms`** (`24,076/24,099` cached) | **PASS** — exact Global + SWA needle recall, locked at `4` sessions, `292–330 tok/s` DFlash-2 right after restore |
| **Lossless FP16 — `98K` Swap & Resume** (`96,050` tok) | `1,455.4 MiB` (`1.42 GiB`) | `33.91 s` | **`76.0–77.6 ms`** (`20.1 GB/s`) | **`72.8–74.7 ms`** (`20.9 GB/s`) | **`217–280 ms`** (`96,050/96,076` cached — **`156×` faster**) | **PASS** — exact `ECHO-NEBULA-9973` recall |
| **Lossless FP16 — `248K` Full-Window Swap & Resume** (`246,549` tok) | `3,395.2 MiB` (`3.32 GiB`) | `103.8 s` | **`173.4 ms`** (`20.4 GB/s`) | **`165.1 ms`** (`21.5 GB/s`) | **`479.8 ms`** (`246,549/246,576` cached — **`216×` faster**) | **PASS** — exact `AURORA-ZENITH-8821` recall (4 full 256K sessions fit in 16 GiB) |
| **`--cache-ram-fp8` — `24K` × 4 Subagents** (`tools/test_ram_cache.py`, 100% FP16 VRAM KV) | `284–288 MiB` each (**`1.24 GiB` pool**, `1.88×` smaller) | `7.50–7.60 s` | **`18.4 ms`** | **`18.0–18.9 ms`** | **`110 ms`** (`24,087/24,110` cached) | **PASS** — exact Global + SWA needle recall across all 4 subagents & 3 rounds |
| **`--cache-ram-fp8` — `98K` Swap & Resume** (`98,000` tok, 100% FP16 VRAM KV) | `773.2 MiB` (`0.76 GiB`) | `34.1 s` | **`43.8 ms`** | **`45.4 ms`** | **`236.1 ms`** | **PASS** — exact `ECHO-NEBULA-9973` recall (`1.74×` faster save, `1.60×` faster restore) |
| **`--cache-ram-fp8` — `248K` Full-Window Swap & Resume** (`247,500` tok, 100% FP16 VRAM KV) | `1,803.7 MiB` (`1.76 GiB`) | `104.2 s` | **`98.6 ms`** | **`95.8 ms`** | **`417.1 ms`** | **PASS** — exact `AURORA-ZENITH-8821` recall (**8 full 256K sessions** fit inside `--ram-cache-gb 16`!) |
| **Tight-Cap LRU Eviction** (`--ram-cache-gb 0.15`) | `66–71 MiB` each | — | — | — | `555/568` cached on protected restore | **PASS** — strict `used <= cap` (`139.5 <= 153.6 MiB`) & oldest victim evicted |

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
