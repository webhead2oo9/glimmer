#!/usr/bin/env python3
"""Compare glimmer tensor dumps against llama.cpp reference output."""

import argparse
import pathlib
import sys
import numpy as np


def log_softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(axis=-1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=-1, keepdims=True))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ref", type=pathlib.Path)
    ap.add_argument("out", type=pathlib.Path)
    ap.add_argument("names", nargs="*")
    ap.add_argument("--rms-tol", type=float, default=1e-2)
    args = ap.parse_args()

    def order(stem: str):
        base, _, tail = stem.partition("-")
        num = tail.split("#")[0]
        return (base, int(num) if num.isdigit() else -1, tail)

    names = args.names or sorted((p.stem for p in args.out.glob("*.npy") if (args.ref / p.name).exists()), key=order)

    failed = False
    for name in names:
        ref = np.load(args.ref / f"{name}.npy")
        out = np.load(args.out / f"{name}.npy")
        a = ref.reshape(-1).astype(np.float64)
        b = out.reshape(-1).astype(np.float64)
        row = a.size // ref.shape[0]
        if out.shape[0] > ref.shape[0] and b.size == out.shape[0] * row:
            b = b[: a.size]
        if a.size != b.size:
            print(f"{name:32s} SIZE MISMATCH ref {ref.shape} vs out {out.shape}")
            failed = True
            continue
        d = np.abs(a - b)
        exact = float(np.mean(a == b))
        max_ref = float(np.abs(a).max()) or 1.0
        rms_ref = float(np.sqrt(np.mean(a * a))) or 1.0
        rms_rel = float(np.sqrt(np.mean(d * d))) / rms_ref
        cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))
        ok = rms_rel <= args.rms_tol
        failed |= not ok
        print(f"{name:32s} {str(ref.shape):18s} cos {cos:.7f}  max_abs {d.max():.3e}  "
              f"rms_rel {rms_rel:.3e}  {'ok' if ok else 'FAIL'}")

    ref_logits = args.ref / "logits.npy"
    out_logits = args.out / "logits.npy"
    if not out_logits.exists():
        out_logits = args.out / "result_output.npy"
    if ref_logits.exists() and out_logits.exists():
        r = np.load(ref_logits).astype(np.float64)
        o = np.load(out_logits).astype(np.float64)
        n = min(r.shape[0], o.shape[0])
        r, o = r[:n], o[:n]
        lr, lo = log_softmax(r), log_softmax(o)
        kl = (np.exp(lr) * (lr - lo)).sum(axis=-1)
        top1 = r.argmax(axis=-1) == o.argmax(axis=-1)
        print(f"logits: {n} positions, KL(ref||out) mean {kl.mean():.3e} median {np.median(kl):.3e} "
              f"max {kl.max():.3e} (at {int(kl.argmax())}), top-1 agreement {top1.mean() * 100:.1f}% "
              f"({int(top1.sum())}/{n})")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
