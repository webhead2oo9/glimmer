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
| **256K FP16 KV + DFlash-2** *(default)* | `13.89 GiB` | `1.74 GiB` | `3.40 GiB` | `0.08 GiB` | `0.70 GiB` | **`8.48 s`** |
| **512K Q8_0 KV + DFlash-2** | `13.89 GiB` | `1.74 GiB` | `3.53 GiB` | `0.08 GiB` | `0.70 GiB` | **`8.47 s`** |
| **256K FP16 KV (No Draft)** | `13.89 GiB` | — | `3.40 GiB` | — | `0.70 GiB` | **`6.24 s`** |

---

## 2. DFlash-2 Speed vs `llama.cpp` (256K Lossless FP16 KV, RTX 4090 Alone)

| Workload | `llama.cpp` (`15dd768`, DFlash-2) | **`glimmer.exe` (CUDA-Graphed DFlash-2)** | Speedup vs `llama.cpp` / Raw |
|---|---:|---:|---|
| **C++20 Thread Pool** (`1,024 tok`, greedy, `--effort low`) | `108.8 tok/s` | **`136.55 tok/s`** (`31.4 ms/step`, `4.39 tok/step`) | **+25.5% faster than `llama.cpp`** (`2.69×` vs raw) |
| **Python Prime Function** (`190 tok`, greedy, `--effort low`) | — | **`284.94 tok/s`** (`10.61 tok/step`, `64.1%` acc) | **`5.61×` vs raw** |
| **Python Prime @ 512K Q8_0 KV** (`190 tok`, greedy) | — | **`302.06 tok/s`** (`10.61 tok/step`, `64.1%` acc) | **`5.95×` vs raw** |
| **OpenAI Tool Call** (`get_weather`, `102 tok`, greedy) | — | **`285.87 tok/s`** (`9.36 tok/step`, `55.8%` acc) | **`5.63×` vs raw** |
| **Stochastic Rejection Sampling** (`temp=0.8, top_p=0.95, min_p=0.05`, Python, `234 tok`) | — | **`211.17 tok/s`** (`7.09 tok/step`, `40.6%` acc) | **`4.16×` vs raw** |
| **Stochastic Gothic Fiction** (`temp=0.7`, JSON, `347 tok` w/ reasoning) | — | **`141.96 tok/s`** (`4.69 tok/step`, `24.6%` acc) | **`2.80×` vs raw** |

### Meta Official Recommended Params (`temp=1.0, top_p=0.95, top_k=64, min_p=0.0`, Exact Rejection Sampling, 256K FP16 KV)

| Workload | Effort | Tokens | **`glimmer.exe` + DFlash-2** | Avg `tok/step` (Accept) | Speedup vs Raw (`50.8 tok/s`) |
|---|---|---:|---:|---:|---:|
| **Python Prime Function** | `medium` | `512` | **`181.82 tok/s`** | `6.24` (`34.9%`) | **`3.58×`** |
| **Math Proof / Reasoning** | `xhigh` | `1,024` | **`127.11 tok/s`** | `4.45` (`23.0%`) | **`2.50×`** |
| **C++20 Thread Pool** | `high` | `1,024` | **`89.03 tok/s`** | `2.96` (`13.1%`) | **`1.75×`** |
| **Creative Sci-Fi Prose** | `medium` | `512` | **`62.12 tok/s`** | `2.04` (`6.9%`) | **`1.22×`** |

---

## 3. DFlash-2 Scaling Across Context Depth (`0K → 196K`, 256K Lossless FP16 KV)

Measured end-to-end through the live OpenAI HTTP server (`127.0.0.1:4860`, `--effort low --temp 0`) with progressive prefix caching:

| Context Depth | Raw Decode (`tg64`) | **DFlash-2 C++20 Thread Pool** (512 tok) | **DFlash-2 Python Prime** (166–190 tok) | DFlash-2 Step Time | Speedup vs Raw |
|---:|---:|---:|---:|---:|---:|
| **`0K`** | `50.78 tok/s` | **`135.75 tok/s`** (`4.34 tok/step`) | **`284.56 tok/s`** (`9.05 tok/step`) | `31.8–32.0 ms/step` | **2.7× – 5.6×** |
| **`32K`** | `47.54 tok/s` | **`104.52 tok/s`** (`3.67 tok/step`) | **`253.04 tok/s`** (`8.79 tok/step`) | `34.5–34.7 ms/step` | **2.2× – 5.3×** |
| **`128K`** | `43.98 tok/s` | **`109.67 tok/s`** (`4.09 tok/step`) | **`246.83 tok/s`** (`9.28 tok/step`) | `37.3–37.4 ms/step` | **2.5× – 5.6×** |
| **`196K`** | `41.99 tok/s` | **`110.22 tok/s`** (`4.38 tok/step`) | **`234.21 tok/s`** (`9.28 tok/step`) | `39.4 ms/step` | **2.6× – 5.6×** |

Step latency grows by only **`+7.5 ms/step`** across `196,000` tokens of lossless FP16 KV cache thanks to graph-capturable dynamic 64-way Split-KV FlashAttention-2 with fused output gating.

---

## 4. Raw Non-Speculative Benchmarks (`256K` Lossless FP16 KV, RTX 4090 Alone)

| Context Depth | `glimmer.exe` `pp512` | `glimmer.exe` `tg64` |
|---:|---:|---:|
| **`0K`** | `3,182.90 tok/s` | `50.78 tok/s` |
| **`32K`** | `2,572.73 tok/s` | `47.54 tok/s` |
| **`128K`** | `1,757.23 tok/s` | `43.98 tok/s` |
| **`200K`** | `1,427.97 tok/s` | `41.99 tok/s` |

Full `0 → 204,800` context fill: **`104.36 s` (`1,962.4 tok/s` sustained)**.

---

## 5. Exact Parity & Live OpenAI Server + 200K NIAH Verification

- **Tokenizer parity (`inkling2` / `ignore_merges`)**: `7/7` bit-exact match vs `llama.cpp`.
- **Target logit parity (36-token Muse prompt vs `llama.cpp`)**: cosine similarity **`0.999813`**, median KL **`4.56e-4`**, **`36/36` top-1 agreement**.
- **Live OpenAI Server Suite (`tools/test_server.py --niah-tokens 200000`, DFlash-2 active)**:
  - `GET /health` (`ctx=262144, kv=fp16, split=0, dflash=True`) — **PASS**
  - `GET /v1/models` (`Muse-Glimmer-1.5-30B`, `max_model_len=262144`) — **PASS**
  - `POST /tokenize`, `/detokenize`, `/apply-template` — **PASS**
  - `POST /v1/chat/completions` JSON (`temp=0.7` stochastic DFlash-2, `141.96 tok/s`, Muse reasoning separation) — **PASS**
  - `POST /v1/chat/completions` SSE streaming + KV prefix cache hit (`cached_tokens > 0`) — **PASS**
  - `POST /v1/completions` raw completion — **PASS**
  - `POST /v1/chat/completions` OpenAI `tool_calls` (`get_weather`, `285.87 tok/s`) — **PASS**
  - **195,998-token Needle-In-A-Haystack** (`VELVET-COMPASS-7419` at 50% depth): **`99.4 s` total** (`1,982.6 tok/s` sustained prefill + **`139.80 tok/s` DFlash-2 decode at 196K context**) -> exact recall — **PASS**

---

## 6. Multi-Session DDR5 RAM KV Cache Pool (`--ram-cache-gb 16`, 256K FP16 KV + DFlash-2)

Measured on live `glimmer.exe serve` (`127.0.0.1:4860`, double-buffered 32 MiB pinned PCIe Gen4 x16 DMA, `RawBytes` page-reusing snapshot buffers):

| Test / Workload | Snapshot Size | Cold Prefill | Warm Save (D2H) | Restore (H2D) | End-to-End Resume | Result |
|---|---:|---:|---:|---:|---:|---|
| **4-Subagent Interleaved (`~24K` tok × 4, 3 rounds)** (`tools/test_ram_cache.py`) | `537–542 MiB` each (`2.22 GiB` total) | `9.09–9.78 s` | **`30.5–32.2 ms`** (`17.6–18.5 GB/s`) | **`28.9–29.3 ms`** (`19.2–19.5 GB/s`) | **`160–210 ms`** (Round 3, `99.3%–101.1%` cached) | **PASS** — exact Global + SWA needle recall, zero bleed, locked at `4` sessions (incl. stripped `reasoning_content`), `192–260 tok/s` DFlash-2 immediately after restore |
| **98K-Token Subagent Swap-Out & Resume** (`97,969` tok) | `1,480 MiB` (`1.45 GiB`) | `42.30 s` | **`81.4 ms`** (`19.1 GB/s`) | **`76.8 ms`** (`20.2 GB/s`) | **`331.8 ms`** (`97,969/97,989` cached — **`127×` faster**) | **PASS** — exact `ECHO-NEBULA-9973` recall at 50% depth |
| **Full 256K FP16 Session** *(projected at `19.1 / 20.2 GB/s`)* | `3.48 GiB` (`13.9 GiB` for 4) | `~130 s` | `~190 ms` | `~180 ms` | `~0.37 s` bidirectional swap | 4 full 256K FP16 sessions fit inside `--ram-cache-gb 16` |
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
