# glimmer

Standalone, zero-dependency Windows C++20 / CUDA inference engine and OpenAI-compatible HTTP/1.1 + SSE server purpose-built for Meta's official **`Muse-Glimmer-1.5-30B-INT4-Q4_K`** + **`dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K`** (DFlash-2 block-diffusion speculative decoding) + **`mmproj-Muse-Glimmer-1.5-30B-INT4`** (50-layer ViT-G/14 vision encoder).

Runs **256K lossless FP16 KV** (or **512K Q8_0 KV**) + **DFlash-2** **100% on RTX 4090 (GPU 0)** at **`135–302 tok/s`** at `0K` and **`110–234 tok/s`** at **`196K` context** (**+25.5% faster than `llama.cpp` DFlash-2**), while running the **1.8B ViT-G/14 Vision Encoder** natively on your idle **RTX 3060 (GPU 1)** (`0` VRAM taken from GPU 0!).

---

## Highlights

- **Native CUDA DFlash-2 Block-Diffusion Drafter (`-md`)**:
  - 5-layer non-causal SWA-2048 drafter sharing target `tok_embd` and `output.weight` (**0 duplicated VRAM**, only `1.74 GiB` weights + `80 MiB` KV ring).
  - NeoX RoPE, fused 2-tap dynamic group-16 depthwise conv, 2-stage exact GPU top-16, and GPU-resident sequential selector lattice walk (16× less compute than full-lattice evaluation).
  - **Full-Step CUDA Graph Capture**: the entire fixed-shape `B=16` loop (`draft_block` + `52 target layers` + `batched lm_head` + `verify` + D2H copy) executes in **one single `cudaGraphLaunch` (~31.0 ms/step)** for both greedy and stochastic rejection sampling.
  - **100% Exact Stochastic Rejection Sampling**: full penalties + top-k/top-p/min-p + temperature with parallel GPU acceptance (`min(1, p/q)`) and exact residual sampling (`norm(max(0, p - q))`).
  - Zero prefill overhead on long contexts: only the trailing `<= 2,048` prompt tokens are injected into DFlash-2's SWA ring.
- **RTX 4090 `Q4_K` Kernel Suite**:
  - Load-time 128-byte-aligned tensor-split `Q4_K` repacking (`0` extra VRAM; **`944 GB/s`** cold HBM at `T=1`, **`801 GB/s`** cold HBM at `T=16`).
  - Fused `T<=16` `gate + up + SwiGLU + q8` MMQ kernel (**`727–748 GB/s`** cold HBM across all 52 target + 5 DFlash-2 layers).
  - Fused `Q + K + V + Gate` (target) and `Q + K + V` (DFlash-2) `Q4_K` MMQ, plus deterministic Split-K (`SK=4/8`) for narrow projections (`ffn_down`, `attn_output`).
  - Graph-capturable dynamic 64-way Split-KV FP16 Tensor-Core FlashAttention-2 with early-exit before Q-staging and fused sigmoid output gating (`+7.5 ms/step` from `0K` to `196K`).
- **Native GPU 1 Vision Encoder (`--mmproj`, 50-Layer ViT-G/14 + Pixel-Shuffle + 3-Linear Projector)**:
  - Auto-places on **GPU 1 (RTX 3060, `3.58 GiB` VRAM)** when free (`--vision-dev auto`) so **zero VRAM is taken from RTX 4090's 256K FP16 KV + DFlash-2** — and encodes images in parallel while GPU 0 runs text generation.
  - Supports Meta's official `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` (`Q4_1`/`Q8_0`/`BF16`) as well as `BF16`/`Q8_0` `mmproj` files, unpacked into native **Ampere BF16 Tensor Cores** (`cublasGemmEx` + custom `mma.sync` BF16 FlashAttention-2 with zero-memory block-diagonal sparse windowing).
  - Exact Pillow-compatible Lanczos-3 aspect-ratio-preserving resize, `stb_image` + Windows WIC decoding (PNG/JPEG/BMP/GIF/WebP/TIFF/HEIF), `data:` base64 URIs & `http(s)://` URLs, up to `4,096` visual tokens (`--image-max-tokens`), multi-image prompts, and **content-hashed `ImageSpan` validation** across both GPU and DDR5 RAM KV caches.
- **Multi-Session DDR5 RAM KV Cache Pool (`--ram-cache-gb 16`)**:
  - Eliminates KV-cache thrashing when running interleaved subagents or switching between chats.
  - Double-buffered 32 MiB pinned PCIe DMA snapshots all 13 Global NoPE layers (trimmed to exact `kv_len`), all 39 Target SWA-4096 rings, and all 5 DFlash-2 SWA-4096 rings at **`19.1 GB/s` warm save / `20.2 GB/s` restore** (**`77 ms`** to restore a 98K session vs `42 s` re-prefill — **`127×` faster** end-to-end).
  - Byte-budgeted LRU pool with `0` RAM allocated at startup and in-place updates (even when OpenAI clients omit `reasoning_content`): `--ram-cache-gb 16` holds **4 full 256K FP16 sessions (`13.9 GiB`)** or **25–60+ shorter subagent chats** automatically.
- **OpenAI-Compatible Server**:
  - `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`, `/tokenize`, `/detokenize`, `/apply-template`.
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
