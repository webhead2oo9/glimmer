#!/usr/bin/env python3
"""End-to-end OpenAI-compatible server test suite for glimmer.exe.

Tests:
  1. GET /health and GET /v1/models (verifies >= 200K max_model_len)
  2. POST /tokenize, /detokenize, /apply-template
  3. POST /v1/chat/completions (non-streaming JSON: Muse reasoning_content + content separation, default medium effort)
  4. POST /v1/chat/completions (SSE streaming with include_usage + reasoning_effort="off" direct prose)
  5. Multi-turn creative writing with KV prefix cache reuse (verifies cached_tokens > 0!)
  6. POST /v1/completions (raw text completion)
  7. Tool calling (<atem:function_calls> parsing into OpenAI tool_calls)
  8. Long-context Needle-In-A-Haystack (NIAH) at --niah-ctx tokens (e.g. 200000!)
"""

import argparse
import json
import sys
import time
import urllib.request


def http_json(base: str, method: str, path: str, payload=None, timeout: int = 600):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        base + path,
        data=data,
        method=method,
        headers={"Content-Type": "application/json"} if data is not None else {},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def http_sse(base: str, path: str, payload, timeout: int = 600):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        base + path,
        data=data,
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    chunks = []
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        assert resp.status == 200
        for raw in resp:
            line = raw.decode("utf-8").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            chunks.append(json.loads(body))
    return chunks


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:4860")
    ap.add_argument("--niah-tokens", type=int, default=0, help="If >0, run NIAH test at ~N tokens (e.g. 200000)")
    args = ap.parse_args()
    base = args.base.rstrip("/")

    # 1. Health & models
    st, h = http_json(base, "GET", "/health")
    assert st == 200 and h["status"] == "ok" and h["loaded"] is True
    assert h["ctx"] >= 200000, f"expected ctx >= 200K, got {h['ctx']}"
    print(f"[PASS] /health: ctx={h['ctx']} kv={h['kv']} dual_gpu={h['dual_gpu']} split={h['split_layer']} dflash={h.get('dflash')}")

    st, m = http_json(base, "GET", "/v1/models")
    assert st == 200 and len(m["data"]) == 1 and m["data"][0]["max_model_len"] >= 200000
    model_id = m["data"][0]["id"]
    print(f"[PASS] /v1/models: id={model_id} max_model_len={m['data'][0]['max_model_len']}")

    # 2. Tokenize / detokenize / apply-template
    sample_txt = "The lantern's amber glow flickered against the midnight tide."
    _, tr = http_json(base, "POST", "/tokenize", {"content": sample_txt})
    _, dr = http_json(base, "POST", "/detokenize", {"tokens": tr["tokens"]})
    assert dr["content"] == sample_txt, f"roundtrip mismatch: {dr['content']!r}"
    _, ar = http_json(base, "POST", "/apply-template", {
        "messages": [{"role": "user", "content": "Hello"}],
        "reasoning_effort": "medium",
    })
    assert "Reasoning strength: 32." in ar["prompt"] and ar["prompt"].endswith("<|start|>assistant")
    print(f"[PASS] /tokenize + /detokenize ({len(tr['tokens'])} tok) + /apply-template")

    # 3. Non-streaming chat completion (default medium reasoning_effort)
    t0 = time.perf_counter()
    _, r = http_json(base, "POST", "/v1/chat/completions", {
        "model": model_id,
        "messages": [
            {"role": "system", "content": "You are a concise gothic fiction writer."},
            {"role": "user", "content": "Write exactly two atmospheric sentences about an abandoned observatory."},
        ],
        "temperature": 0.7,
        "top_p": 0.95,
        "top_k": 64,
        "max_tokens": 512,
        "seed": 42,
    })
    dt = time.perf_counter() - t0
    msg = r["choices"][0]["message"]
    usage = r["usage"]
    assert msg["role"] == "assistant" and msg.get("content"), f"empty content: {msg}"
    print(f"[PASS] /v1/chat/completions (JSON, {dt:.2f}s, prompt={usage['prompt_tokens']}, "
          f"gen={usage['completion_tokens']}, reasoning={len(msg.get('reasoning_content', ''))} chars)")
    print(f"       content: {msg['content'].strip()[:180]}")

    # 4. Multi-turn follow-up verifying KV prefix cache hit + SSE streaming
    t0 = time.perf_counter()
    chunks = http_sse(base, "/v1/chat/completions", {
        "model": model_id,
        "messages": [
            {"role": "system", "content": "You are a concise gothic fiction writer."},
            {"role": "user", "content": "Write exactly two atmospheric sentences about an abandoned observatory."},
            {"role": "assistant", "reasoning_content": msg.get("reasoning_content", ""), "content": msg["content"]},
            {"role": "user", "content": "Now write one final sentence revealing what watches from the dome."},
        ],
        "reasoning_effort": "off",
        "temperature": 0.7,
        "max_tokens": 128,
        "stream": True,
        "stream_options": {"include_usage": True},
        "seed": 43,
    })
    dt = time.perf_counter() - t0
    streamed = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c.get("choices"))
    usage_chunks = [c["usage"] for c in chunks if c.get("usage")]
    assert streamed.strip(), "empty SSE stream"
    assert usage_chunks and usage_chunks[-1]["prompt_tokens_details"]["cached_tokens"] > 50, (
        f"expected prefix cache hit, got {usage_chunks}"
    )
    u2 = usage_chunks[-1]
    print(f"[PASS] /v1/chat/completions (SSE + prefix cache hit: {u2['prompt_tokens_details']['cached_tokens']}/"
          f"{u2['prompt_tokens']} cached, gen={u2['completion_tokens']} in {dt:.2f}s)")
    print(f"       streamed: {streamed.strip()[:180]}")

    # 5. Raw /v1/completions
    _, cr = http_json(base, "POST", "/v1/completions", {
        "model": model_id,
        "prompt": "The rain hammered the brass telescope as",
        "max_tokens": 32,
        "temperature": 0.0,
    })
    assert cr["choices"][0]["text"].strip()
    print(f"[PASS] /v1/completions: {cr['choices'][0]['text'].strip()[:100]!r}")

    # 6. OpenAI Tool Calling (<atem:function_calls> -> tool_calls)
    _, tcr = http_json(base, "POST", "/v1/chat/completions", {
        "model": model_id,
        "messages": [
            {"role": "user", "content": "Call get_weather for Reykjavik in celsius right now."},
        ],
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get current weather for a city.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                    },
                    "required": ["city"],
                },
            },
        }],
        "reasoning_effort": "low",
        "temperature": 0.0,
        "max_tokens": 256,
    })
    tc_msg = tcr["choices"][0]["message"]
    tc_fin = tcr["choices"][0]["finish_reason"]
    tcalls = tc_msg.get("tool_calls") or []
    assert tcalls and tcalls[0]["function"]["name"] == "get_weather", f"tool call failed: {tc_msg} (finish={tc_fin})"
    tc_args = json.loads(tcalls[0]["function"]["arguments"])
    assert "reykjavik" in tc_args.get("city", "").lower(), f"unexpected args: {tc_args}"
    print(f"[PASS] /v1/chat/completions (tool_calls: finish={tc_fin}, fn={tcalls[0]['function']['name']}, args={tc_args})")

    # 7. Optional 200K+ Needle-In-A-Haystack (NIAH)
    if args.niah_tokens > 0:
        needle = "The secret vault passphrase hidden in the ledger is: VELVET-COMPASS-7419."
        filler_unit = (
            "The archival clerk recorded the routine shipping manifests along the northern harbor, noting timber, "
            "lamp oil, salted cod, wool bales, iron nails, copper wire, canvas sails, and barrel staves arriving "
            "under steady gray skies without incident. "
        )
        # Measure tokens per unit
        _, u_tok = http_json(base, "POST", "/tokenize", {"content": filler_unit})
        tok_per_unit = len(u_tok["tokens"])
        n_units = max(2, args.niah_tokens // tok_per_unit)
        half = n_units // 2
        haystack = (filler_unit * half) + "\n" + needle + "\n" + (filler_unit * (n_units - half))
        print(f"[INFO] Running NIAH (~{n_units * tok_per_unit} tokens, needle at 50% depth)...")
        t0 = time.perf_counter()
        _, nr = http_json(base, "POST", "/v1/chat/completions", {
            "model": model_id,
            "messages": [
                {"role": "system", "content": "Answer concisely using only the provided text."},
                {"role": "user", "content": haystack + "\n\nWhat is the exact secret vault passphrase hidden in the ledger?"},
            ],
            "reasoning_effort": "low",
            "temperature": 0.0,
            "max_tokens": 256,
        }, timeout=900)
        dt = time.perf_counter() - t0
        ans = nr["choices"][0]["message"].get("content", "")
        nu = nr["usage"]
        print(f"[INFO] NIAH finished in {dt:.1f}s (prompt={nu['prompt_tokens']} tok, gen={nu['completion_tokens']} tok)")
        print(f"       answer: {ans.strip()[:200]}")
        assert "VELVET-COMPASS-7419" in ans, f"NIAH FAILED! Got: {ans!r}"
        print(f"[PASS] NIAH @ {nu['prompt_tokens']} tokens -> exact needle recall!")

    print("\nALL SERVER TESTS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
