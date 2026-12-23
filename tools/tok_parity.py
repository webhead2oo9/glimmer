#!/usr/bin/env python3
"""Verify bit-exact tokenizer parity between glimmer/build/tokcheck.exe and llama.cpp/llama-tokenize.exe."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CASES = [
    "Hello, world!",
    "Meta Muse-Glimmer-1.5-30B: coding, agentic reasoning, and multimodal vision.",
    "Don't stop! It's 1234567890, isn't it? They'RE, I'M, WE'VE, SHE'LL, HE'D.",
    "CamelCase, HTTPServer, ALLCAPSword, foo_bar_baz, 3.1415926535 / 42 + (x << 2) != 0\n\n  indented\t\ttabs   \r\n",
    "Unicode: café, naïve, résumé, 日本語テスト, 한국어, Ελληνικά, 🚀🔥✨, —em–en…quotes“”‘’",
    "<|begin_of_text|><|start|>system<|message|>Reasoning strength: 32.<|eot|><|start|>user<|message|><|image_start|><|patch|><|image_end|>Hi!<|eot|><|start|>assistant to=self<|message|>Thinking...<|eom|><|start|>assistant to=user<|message|>Hello!<|eot|>",
    "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">San Francisco</atem:parameter>\n</atem:invoke>\n</atem:function_calls>",
]


def run_llama(llama_tok: Path, model: Path, text: str, parse_special: bool) -> list[int]:
    env = os.environ.copy()
    env["PATH"] = str(llama_tok.parent) + os.pathsep + env.get("PATH", "")
    cmd = [str(llama_tok), "-m", str(model), "--no-bos", "--ids", "--log-disable"]
    if not parse_special:
        cmd.append("--no-parse-special")
    cmd += ["-p", text]
    res = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="utf-8", check=True)
    raw = res.stdout.strip()
    if raw.startswith("[") and raw.endswith("]"):
        raw = raw[1:-1]
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def run_glimmer(tokcheck: Path, model: Path, text: str, parse_special: bool) -> list[int]:
    cmd = [str(tokcheck), str(model)]
    if not parse_special:
        cmd.append("--no-special")
    res = subprocess.run(cmd, input=text.encode("utf-8"), capture_output=True, check=True)
    return [int(x) for x in res.stdout.decode("utf-8").split()]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=ROOT / "models" / "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf")
    ap.add_argument("--tokcheck", type=Path, default=ROOT / "build" / "tokcheck.exe")
    ap.add_argument("--llama-tokenize", type=Path, default=ROOT / "llama.cpp" / "build" / "bin" / "llama-tokenize.exe")
    args = ap.parse_args()

    ok_all = True
    for idx, text in enumerate(CASES):
        ref = run_llama(args.llama_tokenize, args.model, text, True)
        got = run_glimmer(args.tokcheck, args.model, text, True)
        if ref != got:
            print(f"FAIL case {idx}:")
            print(f"  ref ({len(ref)}): {ref[:20]}")
            print(f"  got ({len(got)}): {got[:20]}")
            ok_all = False
        else:
            print(f"PASS case {idx} ({len(ref)} tokens)")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
