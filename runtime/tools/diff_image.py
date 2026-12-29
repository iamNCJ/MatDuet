"""Amplified absolute-difference image between a reference and a render.

Usage:
    python /task/agentcode/tools/diff_image.py REFERENCE RENDER -o diff.png [--amplify 5.0] [--size 512]

Prints a JSON line with mean/max absolute error and the output path.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("reference")
    ap.add_argument("render")
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--amplify", type=float, default=5.0)
    ap.add_argument("--size", type=int, default=512)
    args = ap.parse_args()

    def load(p: str) -> np.ndarray:
        return np.asarray(
            Image.open(p).convert("RGB").resize((args.size, args.size), Image.BICUBIC),
            dtype=np.float32) / 255.0

    ref, render = load(args.reference), load(args.render)
    diff = np.abs(render - ref)
    amplified = np.clip(diff * args.amplify, 0.0, 1.0)

    out = Path(args.output).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((amplified * 255).astype(np.uint8)).save(out)

    print(json.dumps({
        "mean_abs_error": round(float(diff.mean()), 6),
        "max_abs_error": round(float(diff.max()), 6),
        "amplify": args.amplify,
        "output": str(out),
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
