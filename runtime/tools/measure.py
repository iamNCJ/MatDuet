"""Measure the mean light LPIPS, oblique views and head-on tone diagnostics."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

LUMA = (0.2126, 0.7152, 0.0722)  # Rec.709

TONE_HINT_THRESHOLD = 0.05
HIGHLIGHT_PEAK_THRESHOLD = 0.10
HIGHLIGHT_FRACTION_THRESHOLD = 0.05


def load_rgb(path: str, size: int) -> np.ndarray:
    img = Image.open(path).convert("RGB").resize((size, size), Image.BICUBIC)
    return np.asarray(img, dtype=np.float32) / 255.0


def lpips_distance(ref: np.ndarray, render: np.ndarray, net: str) -> float:
    import torch
    with contextlib.redirect_stdout(sys.stderr):
        import lpips as lpips_pkg
        model = lpips_pkg.LPIPS(net=net, verbose=False)
    def to_tensor(a: np.ndarray) -> "torch.Tensor":
        t = torch.from_numpy(a).permute(2, 0, 1).unsqueeze(0)
        return t * 2.0 - 1.0
    with torch.no_grad():
        d = model(to_tensor(ref), to_tensor(render))
    return float(d.item())


def luma_of(a: np.ndarray) -> np.ndarray:
    return a[..., 0] * LUMA[0] + a[..., 1] * LUMA[1] + a[..., 2] * LUMA[2]


def tone_diagnostics(ref: np.ndarray, render: np.ndarray) -> dict:
    r_mean = render.mean(axis=(0, 1))
    g_mean = ref.mean(axis=(0, 1))
    r_luma = float(luma_of(render).mean())
    g_luma = float(luma_of(ref).mean())
    delta = r_luma - g_luma
    if delta > TONE_HINT_THRESHOLD:
        hint = "too_bright"
    elif delta < -TONE_HINT_THRESHOLD:
        hint = "too_dark"
    else:
        hint = "roughly_aligned"
    return {
        "render_mean_rgb": [round(float(v), 4) for v in r_mean],
        "reference_mean_rgb": [round(float(v), 4) for v in g_mean],
        "channel_mean_delta": [round(float(v), 4) for v in (r_mean - g_mean)],
        "render_mean_luma": round(r_luma, 4),
        "reference_mean_luma": round(g_luma, 4),
        "brightness_delta": round(delta, 4),
        "bias_hint": hint,
    }


def highlight_diagnostics(ref: np.ndarray, render: np.ndarray) -> dict:
    r_l, g_l = luma_of(render), luma_of(ref)
    r_peak = float(np.percentile(r_l, 99.5))
    g_peak = float(np.percentile(g_l, 99.5))
    r_hi = float((r_l > 0.9).mean())
    g_hi = float((g_l > 0.9).mean())
    r_clip = float((r_l > 0.98).mean())
    g_clip = float((g_l > 0.98).mean())
    peak_delta = r_peak - g_peak
    frac_delta = r_hi - g_hi
    if peak_delta > HIGHLIGHT_PEAK_THRESHOLD or frac_delta > HIGHLIGHT_FRACTION_THRESHOLD:
        hint = "too_strong"
    elif peak_delta < -HIGHLIGHT_PEAK_THRESHOLD or frac_delta < -HIGHLIGHT_FRACTION_THRESHOLD:
        hint = "too_weak"
    else:
        hint = "roughly_aligned"
    return {
        "render_peak_luma": round(r_peak, 4),
        "reference_peak_luma": round(g_peak, 4),
        "peak_luma_delta": round(peak_delta, 4),
        "render_highlight_fraction": round(r_hi, 4),
        "reference_highlight_fraction": round(g_hi, 4),
        "highlight_fraction_delta": round(frac_delta, 4),
        "render_clipped_fraction": round(r_clip, 4),
        "reference_clipped_fraction": round(g_clip, 4),
        "clipped_fraction_delta": round(r_clip - g_clip, 4),
        "bias_hint": hint,
    }


def multilight_pairs(refset: Path, render_dir: Path) -> list[tuple[Path, Path]]:
    """(reference, render) for each light in a known-light reference set.

    Pairs by the metadata's own `file` names, so a render directory produced by
    tools/render_videoneu.py lines up light-for-light rather than by sort order.
    """
    meta = json.loads((refset / "metadata.json").read_text())
    pairs = []
    for entry in meta["lights"]:
        rendered = render_dir / entry["file"]
        if not rendered.exists():
            raise FileNotFoundError(
                f"no render for light {entry['index']}: {rendered} "
                "(render with tools/render_videoneu.py -o <dir>)")
        pairs.append((refset / entry["file"], rendered))
    return pairs


def multilight_lpips(refset: Path, render_dir: Path, compare_size: int = 256,
                     net: str = "alex") -> tuple[float, list[float]]:
    """(mean LPIPS over the set, per-light values). The mean is the grade; the
    per-light spread shows which lighting the material fails under."""
    values = [lpips_distance(load_rgb(str(r), compare_size),
                             load_rgb(str(c), compare_size), net)
              for r, c in multilight_pairs(refset, render_dir)]
    return sum(values) / len(values), values


def refset_views(refset: Path) -> list[dict]:
    """The reference set's phase-2 view entries, or [] when the set has none.

    Views are SECONDARY: they never enter the primary multilight mean or the gate.
    They exist because every scored light shares one frontal camera, under which real
    displaced geometry and a bump-shading imitation are indistinguishable — the view
    orbit is where parallax and self-occlusion actually appear in the metric.
    """
    meta = json.loads((refset / "metadata.json").read_text())
    return meta.get("views") or []


def multiview_pairs(refset: Path, render_dir: Path) -> list[tuple[Path, Path]]:
    """(reference, render) for each phase-2 view, paired by metadata file names."""
    pairs = []
    for entry in refset_views(refset):
        rendered = render_dir / entry["file"]
        if not rendered.exists():
            raise FileNotFoundError(
                f"no render for view {entry['index']}: {rendered} "
                "(render with tools/render_videoneu.py -o <dir> --views N)")
        pairs.append((refset / entry["file"], rendered))
    return pairs


def multiview_lpips(refset: Path, render_dir: Path, compare_size: int = 256,
                    net: str = "alex") -> tuple[float, list[float]]:
    """(mean LPIPS over the phase-2 views, per-view values). Secondary metric only."""
    values = [lpips_distance(load_rgb(str(r), compare_size),
                             load_rgb(str(c), compare_size), net)
              for r, c in multiview_pairs(refset, render_dir)]
    return sum(values) / len(values), values


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--multilight", type=Path, required=True,
                    help="known-light reference set dir (with metadata.json + light_*.png); "
                         "grades the MEAN LPIPS over every light")
    ap.add_argument("--render-dir", type=Path, required=True,
                    help="directory of light_*.png renders, as written by render_videoneu.py")
    ap.add_argument("-o", "--output", default=None)
    ap.add_argument("--compare-size", type=int, default=256)
    args = ap.parse_args()
    value, per_light = multilight_lpips(args.multilight, args.render_dir, args.compare_size, "alex")
    first_ref, first_render = multilight_pairs(args.multilight, args.render_dir)[0]
    ref = load_rgb(str(first_ref), args.compare_size)
    render = load_rgb(str(first_render), args.compare_size)
    result = {
        "primary": {"name": "lpips_multilight_mean", "net": "alex",
                    "compare_size": args.compare_size, "value": round(value, 6),
                    "per_light": [round(v, 6) for v in per_light], "lights": len(per_light)},
        "tone": tone_diagnostics(ref, render),
        "highlight": highlight_diagnostics(ref, render),
        "render_sha256": hashlib.sha256(first_render.read_bytes()).hexdigest(),
    }
    views = refset_views(args.multilight)
    if views and all((args.render_dir / e["file"]).exists() for e in views):
        mean, per_view = multiview_lpips(args.multilight, args.render_dir, args.compare_size, "alex")
        result["views_secondary"] = {"name": "lpips_multiview_mean", "value": round(mean, 6),
                                     "per_view": [round(v, 6) for v in per_view]}

    text = json.dumps(result, indent=2)
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
