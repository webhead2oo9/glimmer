# glimmer

Standalone, zero-dependency Windows C++20 / CUDA inference engine and OpenAI-compatible HTTP/1.1 + SSE server purpose-built for Meta's official **`Muse-Glimmer-1.5-30B-INT4-Q4_K`** + **`dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K`** (DFlash-2 block-diffusion speculative decoding) + **`mmproj-Muse-Glimmer-1.5-30B-INT4`** (50-layer ViT-G/14 vision encoder).

Runs **256K lossless FP16 KV** (or **512K Q8_0 KV**) + **DFlash-2** **100% on RTX 4090 (GPU 0)** at **`137–603 tok/s`** at `0K` and **`198–376 tok/s`** at **`196K` context** (**`23.40–23.63 ms/step` at `0K` → `27.51 ms/step` at `196K`**; **`56.76 → 48.12 tok/s`** raw `T=1` decode; **`3,443 → 2,239 tok/s`** `pp512` cold prefill from `0K` to `200K`), while running the **1.8B ViT-G/14 Vision Encoder** natively on your idle **RTX 3060 (GPU 1)** (`0` VRAM taken from GPU 0!).

---

## Highlights

- **Native CUDA DFlash-2 Block-Diffusion Drafter (`-md`)**:
  - 5-layer non-causal SWA-2048 drafter sharing target `tok_embd` and `output.weight` (**0 duplicated VRAM**, only `1.74 GiB` weights + `80 MiB` KV ring).
  - NeoX RoPE, fused 2-tap dynamic group-16 depthwise conv, BF16 Tensor-Core `T=16` projections (`mmq_bf16_tc_t16_kernel`), Tensor-Core Split-KV non-causal SWA-2048 attention, 4-launch `KvProj5Q4K` 5-layer feature injection, 2-stage exact GPU top-16 (`STACK:0`), and 8-warp `uint4` BF16 GPU-resident sequential selector lattice walk with nucleus/`min_p`-aligned proposal `build_q` (`top_k → top_p → min_p → temp`).
  - **Full-Step CUDA Graph Capture**: the entire fixed-shape `B=16` loop (`draft_block` + `52 target layers` + `batched lm_head` + in-place `verify` + prefix-gated CUDA-Graph-captured `inject_dev` + D2H copy) executes in **one single `cudaGraphLaunch` (`23.40–23.63 ms/step` @ `0K`, `25.05 ms/step` @ `32K`, `26.54 ms/step` @ `128K`, `27.51 ms/step` @ `196K`)** for both greedy and stochastic rejection sampling.
  - **100% Exact Stochastic Rejection Sampling**: full penalties + top-k/top-p/min-p + temperature with parallel GPU acceptance (`min(1, p/q)`) and exact residual sampling (`norm(max(0, p - q))`).
  - Zero prefill overhead on long contexts: only the trailing `<= 2,048` prompt tokens are injected into DFlash-2's SWA ring.
- **RTX 4090 `Q4_K` & Ada Tensor-Core Kernel Suite (`0` CUDA Register Spills)**:
  - Load-time 128-byte-aligned tensor-split `Q4_K` repacking (`0` extra VRAM; **`56.76 tok/s`** raw `T=1` decode = **`~93.5%` of RTX 4090 GDDR6X roofline**; **`3,417–3,443 tok/s`** `pp512` prefill at `0K`, **`3,064 tok/s`** at `32K`, **`2,504 tok/s`** at `128K`, **`2,239–2,253 tok/s`** at `192K–200K`; **`3,054 / 2,514 tok/s`** `512K Q8_0` `pp512` at `32K / 128K` with **`52.78 tok/s`** `tg64`).
  - 2-stage and 3-stage (`STAGES=3`, `893 GB/s` on `lm_head`, `796 GB/s` `sk=3` on `ffn_down`/`fc`) `cp.async` weight+activation `Q4_K` MMQ rings with 0-bank-conflict XOR shared-memory swizzling, INT32 superblock scale accumulation, split-warp 2-matrix `Gate | Up + SwiGLU + q8` across both `T=1..32` and **`T=512` prefill (`201 TFLOPs`, saving `6.38 GB` HBM traffic + `104` launches per `pp512` chunk)**, hybrid `Chunk<Q4_K>` + 100%-active `Tile512` `T=1` tails, and `104/104` cross-layer fused sandwich norms + deterministic Split-K reduction.
  - **Ada `sm_89` 16-Warp Intra-Tile Ping-Pong SageAttention-2 + `K3` FA2/FlashDecoding**: 16-warp (`BQ=16, BKV=64`, 64 KB smem, 2-group `bar.sync`/`bar.arrive` warp ping-pong) INT8 `QK` (independent per-key scales) + FP8 E4M3 `PV` (dynamic overflow-free `P`-shift + split-32 FP32 accumulation + exact `cvt.rn.f16x2.e4m3x2` denominator; `1.19e-7` Uniform-V error at `262K` FP16, `5.96e-8` at `524K` `Q8_0`), 2-CTA/SM `K3` FA2 + SWA Split-2 + zero-barrier combine with fused `sigmoid(gate) + q8` dead-FP32 elision, async `cp.async` `Q8_0 -> half2` unpack, and zero-smem shuffle RoPE (`+3.88 ms/step` from `0K` to `196K`).
- **Native GPU 1 Vision Encoder (`--mmproj`, 50-Layer ViT-G/14 + Pixel-Shuffle + 3-Linear Projector)**:
  - Auto-places on **GPU 1 (RTX 3060, `3.58 GiB` VRAM)** when free (`--vision-dev auto`) so **zero VRAM is taken from RTX 4090's 256K FP16 KV + DFlash-2** — and encodes images in parallel while GPU 0 runs text generation.
  - Supports Meta's official `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` (`Q4_1`/`Q8_0`/`BF16`) as well as `BF16`/`Q8_0` `mmproj` files, unpacked into native **Ampere BF16 Tensor Cores** (`cublasGemmEx` + custom `mma.sync` BF16 FlashAttention-2 with zero-memory block-diagonal sparse windowing).
  - Exact Pillow-compatible Lanczos-3 aspect-ratio-preserving resize, `stb_image` + Windows WIC decoding (PNG/JPEG/BMP/GIF/WebP/TIFF/HEIF), `data:` base64 URIs & `http(s)://` URLs, up to `4,096` visual tokens (`--image-max-tokens`), multi-image prompts, and **content-hashed `ImageSpan` validation** across both GPU and DDR5 RAM KV caches.
- **Multi-Session DDR5 RAM KV Cache Pool (`--ram-cache-gb 16` & optional `--cache-ram-fp8`)**:
  - Eliminates KV-cache thrashing when running interleaved subagents or switching between chats.
  - 4KB-aligned `cudaHostRegister` pinned DDR5 snapshots (`+32 MiB` growth slack for 0-realloc multi-turn appends) + batched `cudaMemcpy2DAsync` strided SWA DMA (`25.6–26.9 GB/s` PCIe Gen4 x16) + live `2,048`-cell partial SWA/DFlash ring restore resume Lossless FP16 sessions in **`16.3 ms` @ `24K`**, **`52.2 ms` @ `98K`**, and **`126.8 ms` @ `248K`** (`100 ms` end-to-end HTTP @ `24K`).
  - Optional **`--cache-ram-fp8`** (`--ram-cache-fp8`) keeps **100% lossless FP16 KV in VRAM** (`0` extra persistent VRAM) while GPU-compressing DDR5 snapshots `1.88×` smaller (`34 B` per `32` FP16 elements, overlapped across separate Copy + Compute streams), restoring in **`8.9 ms` @ `24K`**, **`28.5 ms` @ `98K`**, and **`68.2 ms` @ `248K`** (`90 ms` end-to-end HTTP @ `24K`) and doubling `--ram-cache-gb 16` capacity from **4** to **8 full 256K sessions**.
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
