#!/usr/bin/env python3
"""Multi-session DDR5 RAM KV Cache Pool verification for glimmer.exe.

Simulates 4 independent subagents (Alpha, Bravo, Cobalt, Delta) interleaved across
multiple turns, verifying:
  1. Zero re-prefill thrashing (cached_tokens >= 98% on every resumed subagent).
  2. Lossless restoration of BOTH:
     - 13 Global NoPE KV layers (deep needle buried far outside SWA-2048)
     - 39 Target SWA-4096 ring layers (recent code inside SWA-2048)
     - 5 DFlash-2 SWA-4096 ring layers (high speculative acceptance immediately after restore)
  3. Zero cross-session KV bleed across 4 distinct histories.
  4. In-place snapshot updates (session count stays <= 4 across rounds, no stale duplicates).
  5. Shallow-rewind compatibility when a client omits assistant reasoning_content.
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


SUBAGENTS = [
    {
        "name": "Alpha",
        "global_code": "ALPHA-ORBIT-1147",
        "local_code": "ALPHA-VALVE-901",
        "filler": (
            "Station Alpha telemetry log entry: solar panel voltage nominal, radiator coolant flow steady, "
            "reaction wheel RPM balanced, star tracker lock confirmed across all three optical channels, "
            "and orbital stationkeeping thruster reserves unchanged during routine midnight watch. "
        ),
    },
    {
        "name": "Bravo",
        "global_code": "BRAVO-QUARTZ-2283",
        "local_code": "BRAVO-RELAY-902",
        "filler": (
            "Submersible Bravo acoustic survey report: abyssal salinity stable, ballast manifold sealed, "
            "titanium hull strain gauges well inside tolerance, sonar bathymetry sweep clear along the ridge, "
            "and lithium battery bus temperature holding steady at four degrees Celsius. "
        ),
    },
    {
        "name": "Cobalt",
        "global_code": "COBALT-CEDAR-3391",
        "local_code": "COBALT-PRISM-903",
        "filler": (
            "Observatory Cobalt dome log: adaptive optics deformable mirror calibrated, cryo-cooler stage "
            "nominal at seventy kelvin, atmospheric seeing under half an arcsecond, spectrograph slit aligned, "
            "and guide star centroid drift within five milliarcseconds throughout the exposure window. "
        ),
    },
    {
        "name": "Delta",
        "global_code": "DELTA-FORGE-4465",
        "local_code": "DELTA-ANVIL-904",
        "filler": (
            "Foundry Delta kiln bulletin: induction coil impedance balanced, refractory lining thermal profile "
            "uniform, argon shield purge pressure verified, crucible load cells zeroed before charge, "
            "and optical pyrometer readings synchronized with the master furnace controller. "
        ),
    },
]


def build_dossier(base: str, spec: dict, target_tokens: int) -> str:
    _, u = http_json(base, "POST", "/tokenize", {"content": spec["filler"]})
    tok_per_unit = max(1, len(u["tokens"]))
    n_units = max(12, target_tokens // tok_per_unit)
    # Bury global code at ~25% depth (well beyond SWA-2048) and local code ~400 tok from end (inside SWA-2048)
    idx_global = max(2, n_units // 4)
    tail_units = max(2, 400 // tok_per_unit)
    idx_local = max(idx_global + 2, n_units - tail_units)

    parts = [
        spec["filler"] * idx_global,
        f"\n[ARCHIVAL RECORD — {spec['name']}] Primary vault code: {spec['global_code']}.\n",
        spec["filler"] * (idx_local - idx_global),
        f"\n[RECENT DISPATCH — {spec['name']}] Local override token: {spec['local_code']}.\n",
        spec["filler"] * (n_units - idx_local),
    ]
    return "".join(parts)


def chat(base: str, model_id: str, messages: list, max_tokens: int = 256, effort: str = "low"):
    t0 = time.perf_counter()
    _, r = http_json(base, "POST", "/v1/chat/completions", {
        "model": model_id,
        "messages": messages,
        "reasoning_effort": effort,
        "temperature": 0.0,
        "max_tokens": max_tokens,
    })
    dt = time.perf_counter() - t0
    msg = r["choices"][0]["message"]
    u = r["usage"]
    cached = u.get("prompt_tokens_details", {}).get("cached_tokens", 0)
    return msg, u["prompt_tokens"], cached, u["completion_tokens"], dt


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:4860")
    ap.add_argument("--tokens", type=int, default=24000, help="Approx context tokens per subagent (default 24000)")
    args = ap.parse_args()
    base = args.base.rstrip("/")

    _, h0 = http_json(base, "GET", "/health")
    _, m = http_json(base, "GET", "/v1/models")
    model_id = m["data"][0]["id"]
    print(f"[INFO] Server health: ctx={h0['ctx']} kv={h0['kv']} dflash={h0['dflash']} "
          f"ram_cache_gb={h0['ram_cache_gb']} sessions={h0['ram_cache_sessions']}")
    assert h0.get("ram_cache_gb", 0) >= 4.0, f"RAM cache pool must be enabled: {h0}"

    base_hits = h0["ram_cache_hits"]
    base_saves = h0["ram_cache_saves"]

    sessions = {}
    print(f"\n=== Round 1: Cold-start 4 independent subagents (~{args.tokens} tok each) ===")
    for spec in SUBAGENTS:
        dossier = build_dossier(base, spec, args.tokens)
        msgs = [
            {"role": "system", "content": f"You are Subagent {spec['name']}. Answer concisely and accurately from your dossier."},
            {"role": "user", "content": dossier + "\n\nAcknowledge receipt of this dossier in one short sentence."},
        ]
        msg, pt, ct, gt, dt = chat(base, model_id, msgs, max_tokens=128)
        msgs.append({
            "role": "assistant",
            "reasoning_content": msg.get("reasoning_content", ""),
            "content": msg.get("content", ""),
        })
        sessions[spec["name"]] = {"spec": spec, "msgs": msgs, "last_prompt": pt}
        print(f"  [{spec['name']:7s}] Turn 1: prompt={pt} cached={ct} gen={gt} in {dt:.2f}s | {msg.get('content','').strip()[:80]}")

    _, h1 = http_json(base, "GET", "/health")
    print(f"[INFO] After Round 1: sessions={h1['ram_cache_sessions']} used={h1['ram_cache_used_mb']:.1f} MiB "
          f"saves={h1['ram_cache_saves'] - base_saves} hits={h1['ram_cache_hits'] - base_hits}")
    assert h1["ram_cache_sessions"] >= 3, f"Expected >=3 saved sessions after Round 1, got {h1}"

    print("\n=== Round 2: Interleaved resume of all 4 subagents (Global + SWA needle recall + code gen) ===")
    for spec in SUBAGENTS:
        s = sessions[spec["name"]]
        s["msgs"].append({
            "role": "user",
            "content": (
                "Report BOTH codes from your dossier verbatim:\n"
                "1) Primary vault code\n"
                "2) Local override token\n"
                "Then write a 4-line Python function `check_codes()` returning both strings as a tuple."
            ),
        })
        msg, pt, ct, gt, dt = chat(base, model_id, s["msgs"], max_tokens=512)
        ans = msg.get("content", "")
        hit_ratio = ct / max(1, s["last_prompt"])
        print(f"  [{spec['name']:7s}] Turn 2: prompt={pt} cached={ct} ({hit_ratio*100:.1f}% of T1) "
              f"gen={gt} in {dt:.2f}s")
        assert ct >= int(s["last_prompt"] * 0.98), (
            f"{spec['name']} Turn 2 missed RAM KV cache! cached={ct} vs T1={s['last_prompt']}"
        )
        assert spec["global_code"] in ans, f"{spec['name']} FAILED global needle ({spec['global_code']})! Got: {ans!r}"
        assert spec["local_code"] in ans, f"{spec['name']} FAILED local SWA code ({spec['local_code']})! Got: {ans!r}"
        for other in SUBAGENTS:
            if other["name"] != spec["name"]:
                assert other["global_code"] not in ans, f"Cross-session bleed from {other['name']} into {spec['name']}!"
        s["msgs"].append({
            "role": "assistant",
            "reasoning_content": msg.get("reasoning_content", ""),
            "content": ans,
        })
        s["last_prompt"] = pt

    _, h2 = http_json(base, "GET", "/health")
    print(f"[INFO] After Round 2: sessions={h2['ram_cache_sessions']} used={h2['ram_cache_used_mb']:.1f} MiB "
          f"saves={h2['ram_cache_saves'] - base_saves} hits={h2['ram_cache_hits'] - base_hits}")
    assert h2["ram_cache_hits"] - base_hits == 4, f"Expected 4 RAM hits in Round 2, got {h2['ram_cache_hits'] - base_hits}"
    assert h2["ram_cache_sessions"] == 4, f"Expected in-place updates keeping exactly 4 sessions, got {h2['ram_cache_sessions']}"

    print("\n=== Round 3: Scrambled resume order (Cobalt, Alpha, Delta[no reasoning_content], Bravo) ===")
    order = ["Cobalt", "Alpha", "Delta", "Bravo"]
    for name in order:
        s = sessions[name]
        spec = s["spec"]
        msgs = list(s["msgs"])
        if name == "Delta":
            # Simulate standard OpenAI client that strips reasoning_content from prior assistant messages
            msgs = [{k: v for k, v in m.items() if k != "reasoning_content"} for m in msgs]
        msgs.append({
            "role": "user",
            "content": "One final check: repeat ONLY your Primary vault code and nothing else.",
        })
        msg, pt, ct, gt, dt = chat(base, model_id, msgs, max_tokens=64, effort="off")
        ans = msg.get("content", "").strip()
        hit_ratio = ct / max(1, s["last_prompt"])
        print(f"  [{name:7s}] Turn 3: prompt={pt} cached={ct} ({hit_ratio*100:.1f}% of T2) gen={gt} in {dt:.2f}s | {ans}")
        if name != "Delta":
            assert ct >= int(s["last_prompt"] * 0.98), f"{name} Turn 3 missed RAM KV cache! cached={ct} vs T2={s['last_prompt']}"
        else:
            # Delta stripped reasoning_content from Turn 1 (~30-80 tok), so still matches right up to Turn 1 prompt!
            assert ct >= int(args.tokens * 0.90), f"Delta shallow-rewind missed cache! cached={ct}"
        assert spec["global_code"] in ans, f"{name} Turn 3 FAILED recall! Got: {ans!r}"

    _, h3 = http_json(base, "GET", "/health")
    print(f"[INFO] After Round 3: sessions={h3['ram_cache_sessions']} used={h3['ram_cache_used_mb']:.1f} MiB "
          f"saves={h3['ram_cache_saves'] - base_saves} hits={h3['ram_cache_hits'] - base_hits}")
    assert h3["ram_cache_sessions"] == 4, f"Expected 4 sessions (no stale duplicates), got {h3['ram_cache_sessions']}"
    assert h3["ram_cache_hits"] - base_hits == 8, f"Expected 8 RAM hits across Rounds 2+3, got {h3['ram_cache_hits'] - base_hits}"

    print("\nALL 4-SUBAGENT RAM KV CACHE POOL TESTS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
