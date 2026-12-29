"""Render a Blender shader with the VideoNeuMat capture rig in Cycles.

    python render_videoneu.py shader.py -o outdir/ --lights 6 --views 6
    python render_videoneu.py shader.py -o one.png --light-index 3

The six frontal images vary the illumination. The oblique views reveal
parallax and self-occlusion as the camera moves under a fixed light.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import render_core  # noqa: E402
import videoneu_rig as rig_mod  # noqa: E402

DEFAULT_LIGHTS = 6


def render_shader_states(
    code: str,
    states: list[dict],
    *,
    rig: rig_mod.Rig | None = None,
    opts: rig_mod.SceneOpts | None = None,
) -> list[tuple[dict, bytes]]:
    """Render `code` at each rig state (phase-1 light or phase-2 view alike).

    One scene build + shader exec, then only the camera/light move between renders —
    set_state handles both phases because every state carries its own camera, fov,
    light location and energy scale.
    """
    import tempfile

    rig = rig or rig_mod.Rig()
    opts = opts or rig_mod.scene_opts()
    energy, _ = rig_mod.light_energy(rig, opts)
    scene, plane, cam, light = rig_mod.build_scene(rig, opts)
    render_core.apply_shader_code_to_plane(plane, code)
    rig_mod.apply_displacement_method(plane, opts)

    out: list[tuple[dict, bytes]] = []
    with tempfile.TemporaryDirectory() as tmp:
        for i, state in enumerate(states):
            path = Path(tmp) / f"state_{i}.png"
            rig_mod.set_state(rig, cam, light, state, energy)
            rig_mod.render_to_png(scene, path)
            if not path.exists():
                raise RuntimeError(f"Render failed for state index {state.get('index', i)}")
            out.append((state, path.read_bytes()))
    return out


def render_shader_multilight(
    code: str,
    num_lights: int = DEFAULT_LIGHTS,
    *,
    rig: rig_mod.Rig | None = None,
    opts: rig_mod.SceneOpts | None = None,
    only_index: int | None = None,
) -> list[tuple[dict, bytes]]:
    """Render `code` under each known phase-1 light. Returns [(light state, PNG bytes)]."""
    rig = rig or rig_mod.Rig()
    states = rig_mod.phase1_lights(rig, num_lights)
    if only_index is not None:
        if not 0 <= only_index < len(states):
            raise ValueError(f"--light-index {only_index} out of range for {len(states)} lights")
        states = [states[only_index]]
    return render_shader_states(code, states, rig=rig, opts=opts)


def render_shader_views(
    code: str,
    num_views: int,
    *,
    rig: rig_mod.Rig | None = None,
    opts: rig_mod.SceneOpts | None = None,
) -> list[tuple[dict, bytes]]:
    """Render `code` from each phase-2 camera position (light fixed overhead)."""
    rig = rig or rig_mod.Rig()
    states = rig_mod.phase2_views(rig, num_views)
    return render_shader_states(code, states, rig=rig, opts=opts)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("shader", help="shader .py defining shader_material(material)")
    ap.add_argument("-o", "--output", required=True,
                    help="output directory, or a .png path when --light-index is given")
    ap.add_argument("--lights", type=int, default=DEFAULT_LIGHTS,
                    help="how many phase-1 lights to spread over the orbit")
    ap.add_argument("--views", type=int, default=0,
                    help="additionally render this many phase-2 camera-orbit views "
                         "(view_*.png; 0 = lights only)")
    ap.add_argument("--light-index", type=int, default=None,
                    help="render only this light (0-based) to a single file")
    ap.add_argument("--res", type=int, default=rig_mod.SceneOpts.resolution)
    ap.add_argument("--device", choices=["GPU", "CPU"], default=rig_mod.SceneOpts.device)
    ap.add_argument("--samples", type=int, default=rig_mod.SceneOpts.samples)
    ap.add_argument("--seed", type=int, default=rig_mod.SceneOpts.seed)
    ap.add_argument("--json", action="store_true", help="print a JSON result line")
    args = ap.parse_args()

    code = Path(args.shader).read_text()
    if "LIGHT" in code:
        print("[warn] shader declares LIGHT; ignored — the capture protocol owns the light",
              file=sys.stderr)

    rig = rig_mod.Rig()
    opts = rig_mod.scene_opts(resolution=args.res, device=args.device,
                              samples=args.samples, seed=args.seed)
    # One scene build for everything: the first `lights` states are phase-1 lights,
    # the rest phase-2 views. Splitting the call would exec the shader twice.
    states = rig_mod.phase1_lights(rig, args.lights)
    if args.light_index is not None:
        if not 0 <= args.light_index < len(states):
            raise SystemExit(f"--light-index {args.light_index} out of range")
        states = [states[args.light_index]]
    n_lights = len(states)
    if args.views > 0 and args.light_index is None:
        states = states + rig_mod.phase2_views(rig, args.views)
    rendered = render_shader_states(code, states, rig=rig, opts=opts)

    out = Path(args.output)
    written = []
    if args.light_index is not None and out.suffix.lower() == ".png":
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(rendered[0][1])
        written.append(out.resolve())
    else:
        out.mkdir(parents=True, exist_ok=True)
        for i, (state, png) in enumerate(rendered):
            prefix = "light" if i < n_lights else "view"
            path = out / f"{prefix}_{state['index']}.png"
            path.write_bytes(png)
            written.append(path.resolve())

    if args.json:
        print(json.dumps({
            "images": [str(p) for p in written],
            "lights": [{k: v for k, v in s.items() if k != "camera"}
                       for s, _ in rendered[:n_lights]],
            "views": [dict(s) for s, _ in rendered[n_lights:]],
            "resolution": args.res,
            "engine": "CYCLES",
            "samples": args.samples,
            "seed": args.seed,
        }))
    else:
        for path in written:
            print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
