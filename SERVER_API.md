# glimmer Server API Reference

`glimmer serve` exposes an OpenAI-compatible HTTP/1.1 + Server-Sent Events (SSE) API over Winsock2 with zero external runtime dependencies, with optional native CUDA **DFlash-2 block-diffusion speculative decoding** (`-md`).

Default bind: `http://0.0.0.0:4860` (localhost: `http://127.0.0.1:4860`).

---

## Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Readiness, `loaded`/`loading`/`lazy`/`idle_unload_sec`/`auto_switch_ctx`, active model alias, `ctx`, `kv` (`fp16` / `q8_0`), `dual_gpu`, `split_layer`, `dflash`, vision status (`vision`, `vision_device`, `vision_max_tokens`), and RAM KV pool telemetry (`ram_cache_gb`, `ram_cache_fp8`, `ram_cache_used_mb`, `ram_cache_sessions`, `ram_cache_hits`, `ram_cache_saves`) |
| `GET` | `/v1/models` | Active model ID and `max_model_len` (`262144` or `524288`) |
| `POST` | `/v1/chat/completions` | Chat completions (JSON or SSE `stream: true`), Muse chat template, reasoning separation, ATEM tool calling, automatic KV prefix caching, DFlash-2 acceleration |
| `POST` | `/v1/completions` | Raw text completion (JSON or SSE `stream: true`) |
| `POST` | `/tokenize` | Tokenize text (`content`, `parse_special`, `with_pieces`) using exact `inkling2` (`ignore_merges`) BPE |
| `POST` | `/detokenize` | Decode `tokens` integer array to UTF-8 text |
| `POST` | `/apply-template` | Render exact Muse chat prompt string without running inference |
| `POST` | `/unload` | Unload active engine and vision encoder, releasing all GPU VRAM |

---

## `POST /v1/chat/completions`

### Supported Request Parameters

- `model` *(string, optional)*: Echoed in responses.
- `messages` *(array, required)*: OpenAI chat messages (`system`, `developer`, `user`, `assistant`, `tool`). Assistant history may include `reasoning_content` (or `reasoning`) and `tool_calls`. Content may be a string or an array of multimodal parts (`{"type": "text", "text": "..."}` and `{"type": "image_url", "image_url": {"url": "data:image/png;base64,..." | "https://..."}}` or `{"type": "input_image", "image_url": "..."}`). Multiple images per message and multi-turn image conversations are supported when started with `--mmproj`.
- `stream` *(bool, default `false`)*: Stream SSE chunks (`data: {...}\n\n` ending with `data: [DONE]\n\n`).
- `stream_options` *(object, optional)*: `{"include_usage": true}` emits a final usage chunk including `prompt_tokens_details.cached_tokens`.
- `max_tokens` / `max_completion_tokens` *(int, optional)*: Defaults to remaining context window.
- `reasoning_effort` *(string, default `"medium"`)*:
  - `"off"` / `"none"` — Disables reasoning by prefilling `to=user<|message|>` directly into prose.
  - `"low"` — `Reasoning strength: 8.`
  - `"medium"` — `Reasoning strength: 32.`
  - `"high"` — `Reasoning strength: 256.`
  - `"xhigh"` — `Reasoning strength: 512.`
- `enable_thinking` *(bool, default `true`)*: Set `false` to skip `to=self` reasoning.
- `reasoning_format` *(string, default `"auto"`)*: Set `"none"` to keep `to=self` output inside `content` instead of splitting into `reasoning_content`.
- **Sampling parameters (100% exact under DFlash-2 — greedy argmax or exact parallel rejection sampling `min(1, p/q)` + residual `norm(max(0, p-q))`):**
  - `temperature` *(float, default `1.0`; `0.0` = greedy)*
  - `top_p` *(float, default `0.95`)*
  - `top_k` *(int, default `64`; `0` = disabled)*
  - `min_p` *(float, default `0.0`)*
  - `repeat_penalty` / `repetition_penalty` *(float, default `1.0`)*
  - `presence_penalty` *(float, default `0.0`)*
  - `frequency_penalty` *(float, default `0.0`)*
  - `penalty_last_n` *(int, default `64`)*
  - `seed` *(int, optional)*
  - `stop` *(string or array of strings, optional)*
- `tools` *(array, optional)*: OpenAI function tool definitions rendered into Muse's `<atem:function_calls>` format and parsed back into standard OpenAI `tool_calls`.
- `response_format` *(object, optional)*: `{"type": "json_schema", "json_schema": {"schema": {...}}}` injects schema adherence instruction per the Muse template.

### Muse Recipient Channel Separation

Muse-Glimmer emits multi-recipient assistant turns:
- `to=self` -> returned in `message.reasoning_content` (or `delta.reasoning_content` when streaming)
- `to=commentary` and `to=user` -> returned in `message.content` (or `delta.content` when streaming)
- `to=<func_name>` (`<atem:function_calls>`) -> returned in `message.tool_calls` (with `finish_reason: "tool_calls"`)

### Prefix Caching, Multi-Session DDR5 RAM KV Pool & DFlash-2

- **Active GPU Prefix Cache**: Consecutive turns in the same conversation reuse matching KV prefixes across all 13 Global layers, all 39 Target SWA layers, and all 5 DFlash-2 SWA-2048 layers (exact appends and shallow rollbacks up to `2,048` tokens). During long prefills (`> 2,048` tokens), DFlash-2 only injects the trailing `<= 2,048` tokens, adding zero overhead to 200K prefill.
- **Multi-Session DDR5 RAM KV Pool (`--ram-cache-gb`, default `16.0` in `serve` mode, `0` to disable; optional `--cache-ram-fp8`)**:
  - Whenever an unrelated chat or another subagent arrives while the GPU holds a live session, `glimmer` automatically snapshots the outgoing GPU KV cache (13 Global layers sized strictly to `kv_len` + 39 Target SWA-4096 rings + 5 DFlash-2 SWA-4096 rings) into 4KB-aligned `cudaHostRegister`-pinned host DDR5 RAM (`+32 MiB` growth slack) via batched `cudaMemcpy2DAsync` strided PCIe Gen4 x16 DMA at `25.6–26.9 GB/s` + live `2,048`-cell partial SWA/DFlash ring restore (`16.3 ms` restore @ 24K, `52.2 ms` @ 98K, `126.8 ms` @ 248K Lossless FP16).
  - Pass **`--cache-ram-fp8`** (or `--ram-cache-fp8`) to compress DDR5 snapshots `1.88×` smaller using per-32-element symmetric 8-bit + FP16 scale while keeping **100% lossless FP16 KV in VRAM** (`0` extra persistent VRAM), cutting restore latency to **`8.9 ms` @ 24K**, **`28.5 ms` @ 98K**, and **`68.2 ms` @ 248K** and doubling `--ram-cache-gb 16` capacity to **8 full 256K sessions**.
  - When a previously seen subagent/chat resumes, `glimmer` locates the longest valid prefix across GPU + all RAM snapshots, saves the outgoing session, restores the incoming session in milliseconds, and evaluates only the newly appended tokens (`usage.prompt_tokens_details.cached_tokens`).
  - **Dynamic Capacity & In-Place Reuse**: Zero host RAM is allocated at startup. Under lossless FP16 KV, each snapshot uses `13 KiB/tok` (Global) + `236 MiB` (Target + DFlash-2 SWA rings when `kv_len >= 4096`) = **`~0.53 GiB` at 24K** (`~0.28 GiB` with `--cache-ram-fp8`), **`~1.42 GiB` at 98K** (`~0.76 GiB` FP8), and **`~3.32 GiB` at 248K** (`~1.76 GiB` FP8).
  - Inspect live pool utilization via `GET /health`: `ram_cache_gb`, `ram_cache_fp8`, `ram_cache_used_mb`, `ram_cache_sessions`, `ram_cache_hits`, `ram_cache_saves`.

### Vision Input (`--mmproj`)

When launched with `--mmproj models\mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` (enabled by default in all `serve-glimmer-*.bat` launchers):
- **Auto GPU 1 Placement (`--vision-dev auto`)**: Loads the 50-layer ViT-G/14 + projector onto GPU 1 (RTX 3060, `3.58 GiB`) whenever `>= 4.5 GiB` is free, leaving GPU 0's 256K FP16 KV + DFlash-2 completely untouched.
- **Image Resolution (`--image-max-tokens`, default `4096`)**: Preserves aspect ratio using Pillow-compatible Lanczos-3 resizing to multiples of `28 px` (`14×2` pixel-shuffle), producing up to `4,096` visual tokens (`1792×1792` max; smaller images stay near native resolution).
- **Caching**: Encoded images are LRU-cached by content hash (skipping re-encoding on follow-up turns), and both GPU and DDR5 RAM KV caches validate per-image `(start, count, hash)` spans so multi-turn image chats resume in milliseconds while distinct images of identical resolution never collide.

### Python Vision Example (OpenAI SDK)
```python
import base64
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:4860/v1", api_key="local")
b64 = base64.b64encode(open("screenshot.png", "rb").read()).decode()

resp = client.chat.completions.create(
    model="Muse-Glimmer-1.5-30B",
    messages=[{
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            {"type": "text", "text": "Summarize the error shown in this screenshot."},
        ],
    }],
)
print(resp.choices[0].message.content)
```

---

## Examples

### Python (OpenAI SDK)
```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:4860/v1", api_key="local")

resp = client.chat.completions.create(
    model="Muse-Glimmer-1.5-30B",
    messages=[
        {"role": "system", "content": "You are a concise, expert systems programmer."},
        {"role": "user", "content": "Write a lock-free SPSC ring buffer in C++20."},
    ],
    temperature=0.7,
    top_p=0.95,
    extra_body={"min_p": 0.05, "reasoning_effort": "low"},
)
print(resp.choices[0].message.content)
```

### curl (Streaming)
```bash
curl http://127.0.0.1:4860/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Muse-Glimmer-1.5-30B",
    "messages": [{"role": "user", "content": "Explain CUDA Graphs in 3 bullet points."}],
    "reasoning_effort": "off",
    "temperature": 0.7,
    "min_p": 0.05,
    "stream": true
  }'
```
