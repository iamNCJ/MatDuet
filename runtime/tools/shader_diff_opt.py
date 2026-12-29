"""Fit the editable main_params controls to the known illumination sequence.

The objective combines multi-scale VGG19 Gram matrices with an L1 term for
coarse color. Cycles renders determine whether the fitted shader is retained.
"""

from __future__ import annotations

import argparse
from collections import Counter
import contextlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from contract_check import PARAM_NODE_TYPES, PARAM_LABEL_PREFIX, check_source

ANCHOR_WEIGHT = 0.05
ANCHOR_SIZE = 16
PATIENCE = 150
MAX_SECONDS = 900


def main_parameters(store, material):
    """Select labeled controls that each own a unique writable source literal."""
    items = list(store.params.items())
    literal_ok = {
        pid for pid, param in items
        if param.address.source is not None and param.address.source.literal_ok
    }
    span_counts = Counter(
        param.address.source for _pid, param in items
        if param.address.source is not None and param.address.source.literal_ok
    )
    writable = {
        pid for pid, param in items
        if param.address.source is not None
        and param.address.source.literal_ok
        and span_counts[param.address.source] == 1
    }

    main_node_names = {
        node.name for node in material.node_tree.nodes
        if node.bl_idname in PARAM_NODE_TYPES
        and str(node.label).startswith(PARAM_LABEL_PREFIX)
    }
    main = {
        pid for pid, param in items
        if param.address.node_name in main_node_names and pid in writable
    }
    main_excluded = {
        pid for pid, param in items
        if param.address.node_name in main_node_names and pid not in writable
    }
    return {
        "literal_ok": literal_ok,
        "writable": writable,
        "main": main,
        "main_excluded_unassigned": main_excluded,
    }


def json_param_value(param):
    """Return a scalar/list form suitable for exact replay diagnostics."""
    value = np.asarray(param.to_blender())
    return value.item() if value.ndim == 0 else value.tolist()


def load_target(path: str, res: int, device) -> torch.Tensor:
    img = Image.open(path).convert("RGB").resize((res, res), Image.BICUBIC)
    return torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).to(device)


def build_descriptor(resolution: int, device):
    """Share a frozen VGG19 feature extractor across all lights and scales."""
    import torch.nn as nn
    import torch.nn.functional as F
    from torchvision.models import VGG19_Weights, vgg19

    # Each scale must survive five pooling layers.
    td_level = min(2, int(math.log2(resolution / 32)))

    with contextlib.redirect_stdout(sys.stderr):
        model = vgg19(weights=VGG19_Weights.IMAGENET1K_V1).features.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    # Max-pool -> avg-pool: the Gatys texture-synthesis change DiffMat also makes.
    for i, module in enumerate(model):
        if isinstance(module, nn.MaxPool2d):
            model[i] = nn.AvgPool2d(kernel_size=2)

    captured: list[torch.Tensor] = []

    def _hook(_module, _inp, output):
        captured.append(output)

    for i in (4, 9, 18, 27):
        model[i].register_forward_hook(_hook)

    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    def _descriptor_once(img_bchw: torch.Tensor) -> torch.Tensor:
        x = (img_bchw - mean) / std
        captured.clear()
        final = model(x)                     # hooks fill `captured` during this call
        grams = []
        for feat in (*captured, final):      # 4 hooked layers + final feature tensor
            mat = feat.flatten(-2)
            gram = (mat @ mat.transpose(-2, -1)) / mat.shape[-1]
            grams.append(gram.flatten(1))
        return torch.cat(grams, dim=1)

    def descriptor(img_hw3: torch.Tensor) -> torch.Tensor:
        img = img_hw3.permute(2, 0, 1).unsqueeze(0).contiguous()   # (1, 3, H, W)
        tds = [_descriptor_once(img)]
        for level in range(1, td_level + 1):
            scaled = F.interpolate(img, scale_factor=2 ** (-level),
                                   mode="bilinear", align_corners=True)
            tds.append(_descriptor_once(scaled))
        return torch.cat(tds, dim=1)

    return descriptor


def build_lowres_anchor(target: torch.Tensor):
    """Anchor the coarse color layout that the Gram descriptor discards."""
    res = ANCHOR_SIZE
    import torch.nn.functional as F

    def down(img_hw3: torch.Tensor) -> torch.Tensor:
        small = F.interpolate(img_hw3.permute(2, 0, 1).unsqueeze(0),
                              size=(res, res), mode="bicubic", align_corners=False,
                              antialias=True)
        return small.clamp(0.0, 1.0)

    with torch.no_grad():
        target_small = down(target)

    def anchor(img_hw3: torch.Tensor) -> torch.Tensor:
        return F.l1_loss(down(img_hw3), target_small)

    return anchor


def main() -> int:
    wall_start = time.monotonic()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("shader", type=Path)
    ap.add_argument("--multilight", type=Path, required=True, help="Reference set with metadata.json")
    ap.add_argument("-o", "--output", type=Path, required=True)
    ap.add_argument("--preview-out", help="Optional strip of fitted previews in light order")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--res", type=int, default=128)
    args = ap.parse_args()
    if args.steps < 1 or args.res < 32:
        ap.error("--steps must be positive and --res must be at least 32")

    import torch.nn.functional as F
    from diff_bpy.engine import execute
    from diff_bpy.nodes._context import make_plane_context
    from diff_bpy.render import LightParams, linear_to_srgb, render_full_shading, to_uint8
    from diff_bpy.scene import CanonicalScene
    from diff_bpy.trace import write_back_to_code
    from diff_bpy.trace.from_code import trace_code

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    src = Path(args.shader).read_text()

    main_contract = check_source(src)
    if not main_contract["pass"]:
        detail = "; ".join(v["detail"] for v in main_contract["violations"])
        message = f"main parameter scope requires the main_params contract: {detail}"
        print(f"[param-scope] {message}", file=sys.stderr)
        print(json.dumps({"error": message, "param_scope": "main"}))
        return 1
    ir, store, src, material = trace_code(src)
    store.to(device)
    scope_ids = main_parameters(store, material)
    kept = [(pid, p) for pid, p in store.params.items() if pid in scope_ids["main"]]
    if not kept:
        print("No writable main parameters found", file=sys.stderr)
        return 1
    selected_param_ids = [pid for pid, _param in kept]
    selected_param_values_start = {
        pid: json_param_value(param) for pid, param in kept
    }
    leaves = [p.raw for _, p in kept]

    multi = json.loads((args.multilight / "metadata.json").read_text())
    rig = multi["rig"]
    footprint = 2.0 * float(rig["camera"][2]) * math.tan(
        math.radians(float(rig["fov_deg_horizontal"])) / 2.0)
    scene_cfg = CanonicalScene(plane_size=footprint)
    ctx = make_plane_context(res=args.res, scene=scene_cfg, device=device)
    targets = [load_target(str(args.multilight / entry["file"]), args.res, device)
               for entry in multi["lights"]]
    lights = [LightParams(power=float(entry["energy_watts"]),
                          location=entry["location"], device=device)
              for entry in multi["lights"]]

    def forward_all() -> list[torch.Tensor]:
        # diff-bpy starts at world -Y. Flip vertically to align with Cycles PNGs.
        out = execute(ir, store, ctx)
        return [linear_to_srgb(render_full_shading(out, ctx, light=light).clamp(min=0.0)).flip(0)
                for light in lights]

    descriptor = build_descriptor(args.res, device)
    with torch.no_grad():
        target_descs = [descriptor(t) for t in targets]
    anchors = [build_lowres_anchor(t) for t in targets]

    def objective() -> torch.Tensor:
        images = forward_all()
        return sum(F.l1_loss(descriptor(img), desc) + ANCHOR_WEIGHT * anchor(img)
                   for img, desc, anchor in zip(images, target_descs, anchors)) / len(images)

    opt = torch.optim.Adam(leaves, lr=2e-3)

    loss_start = None
    best = {"loss": float("inf"), "step": -1, "state": None}
    stale = 0                       # steps since the last meaningful improvement
    stopped_step = args.steps       # where the loop actually ended (< steps if early-stopped)
    early_stopped = False
    time_stopped = False            # True if the wall-clock budget (not plateau) ended it
    start_time = time.time()
    for step in range(args.steps):
        opt.zero_grad()
        loss = objective()
        value = float(loss.item())
        if loss_start is None:
            loss_start = value
        # `best` tracks the true minimum; the patience clock only resets on a
        # *meaningful* drop (> min_delta relative) so a long noisy plateau stops.
        meaningful = value < best["loss"] * (1.0 - 1e-3)
        if value < best["loss"]:
            best.update(loss=value, step=step,
                        state=[t.detach().clone() for t in leaves])
        stale = 0 if meaningful else stale + 1
        loss.backward()
        opt.step()
        store.clamp_()
        if stale >= PATIENCE:
            stopped_step = step + 1
            early_stopped = True
            break
        if time.time() - start_time > MAX_SECONDS:
            stopped_step = step + 1
            early_stopped = True
            time_stopped = True
            break
    final = float(objective().item())
    if final < best["loss"]:
        best.update(loss=final, step=stopped_step, state=[t.detach().clone() for t in leaves])

    with torch.no_grad():
        for t, s in zip(leaves, best["state"]):
            t.copy_(s)
        store.clamp_()

    selected_param_values = {
        pid: json_param_value(param) for pid, param in kept
    }
    new_src, warnings = write_back_to_code(store, src)
    # Source-less params are silently ignored by diff-bpy's writer, while
    # expression/shared-span params appear in `warnings`. The replay diagnostic
    # must cover both forms of non-emission, in selected-id order, without
    # truncation.
    skipped_ids = set(warnings) | (set(selected_param_ids) - scope_ids["writable"])
    writeback_skipped_selected = [
        pid for pid in selected_param_ids if pid in skipped_ids
    ]

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(new_src)

    preview_path = None
    if args.preview_out:
        with torch.no_grad():
            # --multilight: strip all N previews left-to-right, in light order, so the
            # preview is directly comparable to the reference set it was fit against.
            img = np.concatenate([to_uint8(im).cpu().numpy() for im in forward_all()], axis=1)
        preview_path = str(Path(args.preview_out).resolve())
        Image.fromarray(img).save(preview_path)

    print(json.dumps({
        "mode": "shaded",
        "loss": "gram",
        "param_scope": "main",
        "lowres_weight": ANCHOR_WEIGHT,
        "lowres_res": ANCHOR_SIZE,
        "lowres_metric": "l1",
        "multilight": str(args.multilight),
        "lights": len(targets),
        "loss_start": round(loss_start, 6),
        "loss_best": round(best["loss"], 6),
        "best_step": best["step"],
        "steps": args.steps,
        "ran_steps": stopped_step,
        "wall_seconds": round(time.monotonic() - wall_start, 3),
        "early_stopped": early_stopped,
        "time_stopped": time_stopped,
        "params_optimized": len(leaves),
        "params_total": len(store.params),
        "params_literal_ok": len(scope_ids["literal_ok"]),
        "params_safely_writable": len(scope_ids["writable"]),
        "params_main": len(scope_ids["main"]),
        "params_main_excluded_unassigned": sorted(
            scope_ids.get("main_excluded_unassigned", ())),
        "params_selected": len(kept),
        "selected_param_ids": selected_param_ids,
        "selected_param_values_start": selected_param_values_start,
        "selected_param_values": selected_param_values,
        "writeback_skipped_selected": writeback_skipped_selected,
        "writeback_warnings": warnings,
        "output": str(out_path.resolve()),
        "preview": preview_path,
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
