# glimmer

Standalone, zero-dependency Windows C++20 / CUDA inference engine and OpenAI-compatible HTTP/1.1 + SSE server purpose-built for Meta's official **`Muse-Glimmer-1.5-30B-INT4-Q4_K`** + **`dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K`** (DFlash-2 block-diffusion speculative decoding) + **`mmproj-Muse-Glimmer-1.5-30B-INT4`** (50-layer ViT-G/14 vision encoder).

Runs **256K lossless FP16 KV** (or **512K Q8_0 KV**) + **DFlash-2** **100% on RTX 4090 (GPU 0)** at **`131–454 tok/s`** at `0K` and **`215–330 tok/s`** at **`196K` context** (**`24.94 ms/step` at `0K` → `29.70 ms/step` at `196K`**; **`56.72 → 48.13 tok/s`** raw `T=1` decode), while running the **1.8B ViT-G/14 Vision Encoder** natively on your idle **RTX 3060 (GPU 1)** (`0` VRAM taken from GPU 0!).

---

## Highlights

- **Native CUDA DFlash-2 Block-Diffusion Drafter (`-md`)**:
  - 5-layer non-causal SWA-2048 drafter sharing target `tok_embd` and `output.weight` (**0 duplicated VRAM**, only `1.74 GiB` weights + `80 MiB` KV ring).
  - NeoX RoPE, fused 2-tap dynamic group-16 depthwise conv, 2-stage exact GPU top-16 (`STACK:0`), and 8-warp `uint4` BF16 GPU-resident sequential selector lattice walk with nucleus/`min_p`-aligned proposal `build_q` (`top_k → top_p → min_p → temp`).
  - **Full-Step CUDA Graph Capture**: the entire fixed-shape `B=16` loop (`draft_block` + `52 target layers` + `batched lm_head` + in-place `verify` + prefix-gated CUDA-Graph-captured `inject_dev` + D2H copy) executes in **one single `cudaGraphLaunch` (`24.94 ms/step` @ `0K`, `29.70 ms/step` @ `196K`)** for both greedy and stochastic rejection sampling.
  - **100% Exact Stochastic Rejection Sampling**: full penalties + top-k/top-p/min-p + temperature with parallel GPU acceptance (`min(1, p/q)`) and exact residual sampling (`norm(max(0, p - q))`).
  - Zero prefill overhead on long contexts: only the trailing `<= 2,048` prompt tokens are injected into DFlash-2's SWA ring.
- **RTX 4090 `Q4_K` & Tensor-Core Kernel Suite (`0` CUDA Register Spills)**:
  - Load-time 128-byte-aligned tensor-split `Q4_K` repacking (`0` extra VRAM; **`56.72 tok/s`** raw `T=1` decode = **`~93.5%` of RTX 4090 GDDR6X roofline**, **`3,363–3,396 tok/s`** `pp512` prefill at `0K`, **`1,829–1,861 tok/s`** at `192K–200K` with exact FP32 `PV` accumulation).
  - 2-stage `cp.async` weight+activation `Q4_K` MMQ rings with 0-bank-conflict XOR shared-memory swizzling, INT32 superblock scale accumulation, split-warp 2-matrix `Gate | Up + SwiGLU + q8`, hybrid `Chunk<Q4_K>` + 100%-active `Tile512` `T=1` tails, and `104/104` cross-layer fused sandwich norms + deterministic Split-K reduction.
  - 2-CTA/SM (`16` warps/SM) Tensor-Core `ldmatrix` FlashAttention-2 & FlashDecoding (full-rate `.f16` `QK` + exact `.f32` `PV` accumulation, `__hmax2` interior tile fast-paths, single-wave co-resident lockstep Split-KV, and fused sigmoid output gating; `+4.76 ms/step` from `0K` to `196K`).
- **Native GPU 1 Vision Encoder (`--mmproj`, 50-Layer ViT-G/14 + Pixel-Shuffle + 3-Linear Projector)**:
  - Auto-places on **GPU 1 (RTX 3060, `3.58 GiB` VRAM)** when free (`--vision-dev auto`) so **zero VRAM is taken from RTX 4090's 256K FP16 KV + DFlash-2** — and encodes images in parallel while GPU 0 runs text generation.
  - Supports Meta's official `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` (`Q4_1`/`Q8_0`/`BF16`) as well as `BF16`/`Q8_0` `mmproj` files, unpacked into native **Ampere BF16 Tensor Cores** (`cublasGemmEx` + custom `mma.sync` BF16 FlashAttention-2 with zero-memory block-diagonal sparse windowing).
  - Exact Pillow-compatible Lanczos-3 aspect-ratio-preserving resize, `stb_image` + Windows WIC decoding (PNG/JPEG/BMP/GIF/WebP/TIFF/HEIF), `data:` base64 URIs & `http(s)://` URLs, up to `4,096` visual tokens (`--image-max-tokens`), multi-image prompts, and **content-hashed `ImageSpan` validation** across both GPU and DDR5 RAM KV caches.
- **Multi-Session DDR5 RAM KV Cache Pool (`--ram-cache-gb 16` & optional `--cache-ram-fp8`)**:
  - Eliminates KV-cache thrashing when running interleaved subagents or switching between chats.
  - 4-slot (`4 × 16 MiB = 64 MiB`) pinned PCIe Gen4 DMA ring + persistent 4-thread parallel DDR5 `memcpy` pool + contiguous SWA/DFlash-2 VRAM arenas restore Lossless FP16 sessions in **`27.1 ms` @ `24K`**, **`72.8 ms` @ `98K`**, and **`165.1 ms` @ `248K`** (`130 ms` end-to-end HTTP @ `24K`).
  - Optional **`--cache-ram-fp8`** (`--ram-cache-fp8`) keeps **100% lossless FP16 KV in VRAM** (`0` extra persistent VRAM) while GPU-compressing DDR5 snapshots `1.88×` smaller (`34 B` per `32` FP16 elements, overlapped across separate Copy + Compute streams), restoring in **`18.0 ms` @ `24K`**, **`45.4 ms` @ `98K`**, and **`95.8 ms` @ `248K`** (`110 ms` end-to-end HTTP @ `24K`) and doubling `--ram-cache-gb 16` capacity from **4** to **8 full 256K sessions**.
- **OpenAI-Compatible Server**:
  - `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`, `/tokenize`, `/detokenize`, `/apply-template`, `/unload`.
  - Zero-VRAM lazy startup (`--lazy`), automatic idle VRAM unload (`--idle-unload SEC`), and on-demand `256K FP16 <-> 512K Q8_0` profile switching (`--auto-ctx`).
  - Exact `inkling2` (`ignore_merges`) tokenizer, Muse chat template (`reasoning_effort` `off`/`low`/`medium`/`high`/`xhigh`, `reasoning_content` separation), ATEM `tool_calls`, and automatic KV prefix caching across both target and DFlash-2 caches.
  - Optional dual-GPU auto-spill (`--split auto`) if display GPU VRAM is tight.

---

## Quick Start

### 1. Download Official GGUF Models

Place the official GGUF files from [`meta-models/Muse-Glimmer-1.5-30B-GGUF`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) into `models/` (or set `GLIMMER_MODELS_DIR`):

- `models/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` *(15.7 GB, required)*
- `models/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` *(1.88 GB, optional DFlash-2 speculative drafter)*
- `models/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` *(1.66 GB, optional vision projector; `BF16` / `Q8_0` mmproj also supported)*

### 2. Build from Source

Requires Visual Studio 2022 (C++20), CUDA Toolkit 12+/13+, CMake 3.25+, and Ninja:

```bat
build-glimmer.bat
```

### 3. Launch the OpenAI Server (Port `4860`)

- **Default (256K Lossless FP16 KV + DFlash-2 on RTX 4090 alone)**:
  ```bat
  serve-glimmer-256k-dflash.bat
  ```
- **Half-Million Context (512K Q8_0 KV + DFlash-2 on RTX 4090 alone)**:
  ```bat
  serve-glimmer-512k-dflash.bat
  ```
- **256K Lossless FP16 KV without DFlash-2**:
  ```bat
  serve-glimmer-256k-nodraft.bat
  ```

### CLI Generation & Benchmarking

```powershell
# Fast DFlash-2 CLI generation (greedy or stochastic)
.\build\glimmer.exe -m .\models\Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf `
  -md .\models\dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf `
  --effort low --temp 0 -n 512 --prompt "Write a C++20 lock-free ring buffer."

# Multimodal CLI generation with an image
.\build\glimmer.exe -m .\models\Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf `
  -md .\models\dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf `
  --mmproj .\models\mmproj-Muse-Glimmer-1.5-30B-INT4.gguf `
  --image .\screenshot.png --effort low --prompt "Describe this image."

# Raw 0K-200K prefill/decode benchmark
.\build\glimmer.exe -m .\models\Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf `
  --ctx 262144 --kv fp16 --bench --depths 0,32768,131072,204800

# Live OpenAI server + 200K NIAH test suite
python .\tools\test_server.py --base http://127.0.0.1:4860 --niah-tokens 200000

# 4-subagent interleaved RAM KV cache resumption test
python .\tools\test_ram_cache.py --base http://127.0.0.1:4860 --tokens 24000

# Multimodal vision + OCR + multi-image + RAM-cache test suite
python .\tools\test_vision.py --base http://127.0.0.1:4860
```

---

## Documentation

- [BENCHMARKS.md](BENCHMARKS.md) — Full `0K–200K` DFlash-2 & raw benchmarks, `llama.cpp` comparison, 512K Q8_0 KV, DDR5 RAM KV pool, GPU 1 Vision, parity, and 196K NIAH results.
- [SERVER_API.md](SERVER_API.md) — OpenAI-compatible HTTP/SSE endpoints, Muse reasoning/tool-calling, vision input, RAM KV pool telemetry, sampling, and client examples.

---

## License

MIT License — see [LICENSE](LICENSE). Official Muse-Glimmer-1.5 model weights are released by Meta under their respective license and usage policy.
