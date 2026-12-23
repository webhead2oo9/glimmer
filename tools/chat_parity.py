#!/usr/bin/env python3
"""Verify Muse chat template parity between glimmer/build/chatcheck.exe and chat_template.jinja."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--template", type=Path, default=ROOT / "models" / "chat_template.jinja")
ap.add_argument("--chatcheck", type=Path, default=ROOT / "build" / "chatcheck.exe")
args = ap.parse_args()
TMPL_PATH = args.template
CHATCHECK = args.chatcheck

try:
    from jinja2 import Environment
except ImportError:
    print("jinja2 not installed; skipping jinja reference check")
    sys.exit(0)

env = Environment(extensions=["jinja2.ext.do"])
tmpl_src = TMPL_PATH.read_text(encoding="utf-8")
# Strip transformers-only {% generation %} / {% endgeneration %} tags for standard jinja2
tmpl_src = tmpl_src.replace("{%- generation %}", "").replace("{%- endgeneration %}", "")
tmpl = env.from_string(tmpl_src)

CASES = [
    {
        "messages": [{"role": "user", "content": "Write a dark gothic opening paragraph."}],
        "reasoning_effort": "medium",
        "current_date": "2026-12-22",
        "add_generation_prompt": True,
    },
    {
        "messages": [
            {"role": "system", "content": "You are a master novelist. Stay in character."},
            {"role": "user", "content": "Set the scene in a rain-slicked alley."},
            {"role": "assistant", "reasoning_content": "Let's establish atmosphere.", "content": "Rain hammered the cobblestones."},
            {"role": "user", "content": "Continue."},
        ],
        "reasoning_effort": "high",
        "current_date": "2026-12-22",
        "add_generation_prompt": True,
    },
    {
        "messages": [{"role": "user", "content": "What is the weather in Tokyo?"}],
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get current weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
            },
        }],
        "reasoning_effort": "low",
        "current_date": "2026-12-22",
        "add_generation_prompt": True,
    },
]

ok_all = True
for idx, case in enumerate(CASES):
    ref = tmpl.render(
        bos_token="<|begin_of_text|>",
        messages=case["messages"],
        tools=case.get("tools"),
        reasoning_effort=case["reasoning_effort"],
        current_date=case["current_date"],
        add_generation_prompt=case["add_generation_prompt"],
    )
    res = subprocess.run([str(CHATCHECK)], input=json.dumps(case).encode("utf-8"), capture_output=True, check=True)
    got = res.stdout.decode("utf-8").replace("\r\n", "\n")
    if ref != got:
        print(f"FAIL chat case {idx}:")
        for k, (a, b) in enumerate(zip(ref, got)):
            if a != b:
                print(f"  first diff at byte {k}:")
                print(f"    ref: {ref[max(0,k-40):k+60]!r}")
                print(f"    got: {got[max(0,k-40):k+60]!r}")
                break
        else:
            print(f"  len ref={len(ref)} got={len(got)}")
        ok_all = False
    else:
        print(f"PASS chat case {idx} ({len(ref)} chars exact match)")

sys.exit(0 if ok_all else 1)
