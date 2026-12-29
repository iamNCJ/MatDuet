"""Optimize the shader's main parameters and keep the eligible candidate with lower
mean LPIPS across the reference lights. Both candidates are rendered in Cycles.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import sys
from pathlib import Path

TOOLS = os.environ.get("MA_TOOLS", str(Path(__file__).resolve().parent / "tools"))
sys.path.insert(0, TOOLS)


def _last_json_object(stdout: str) -> dict | None:
    """Parse the CLI's final JSON line, translating malformed subprocess I/O."""
    lines = [line for line in stdout.splitlines() if line.strip()]
    if not lines:
        return None
    try:
        value = json.loads(lines[-1])
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def _harness() -> dict:
    return {"size": int(os.environ.get("MA_SIZE", "512")),
            "samples": int(os.environ.get("MA_SAMPLES", "64")),
            "seed": int(os.environ.get("MA_SEED", "7")),
            "device": os.environ.get("MA_DEVICE", "GPU")}


def _eligibility(reference: str, render_png: Path, lpips: float | None) -> dict:
    """Use the same contrast and finite LPIPS checks for both candidates."""
    import contract_check
    import math

    ev: dict = {"lpips": None, "lpips_valid": False, "eligible": False}
    if isinstance(lpips, (int, float)) and math.isfinite(lpips) and lpips >= 0:
        ev["lpips"] = round(float(lpips), 6)
        ev["lpips_valid"] = True
    else:
        ev["reason"] = "lpips invalid (missing, non-finite or negative)"
        return ev
    try:
        ref_std = contract_check.reference_stddev(reference)
    except Exception:  # noqa: BLE001 — falls back to the absolute floor, as score.py does
        ref_std = None
    try:
        render_std = contract_check.render_stddev(render_png)
    except Exception as e:  # noqa: BLE001
        ev["reason"] = f"render stddev unreadable: {type(e).__name__}"
        return ev
    verdict = contract_check.evaluate_degeneracy(ref_std, render_std)
    ev.update(verdict)
    if verdict["degenerate"]:
        ev["reason"] = (f"degenerate render (std {verdict['render_std']} < "
                        f"{verdict['degenerate_threshold']})")
    return ev


def render_lpips_multilight(shader: Path, refset: Path, compare_size: int, h: dict,
                            out_dir: Path, reference: str | None = None) -> dict:
    """Render the capture rig, score all lights and check contrast on light zero."""
    import contract_check
    import measure
    import render_videoneu
    import videoneu_rig

    code = shader.read_text()
    if not contract_check.check_source(code)["pass"]:
        return {"eligible": False, "lpips": None, "reason": "static contract failed"}
    n_lights = len(json.loads((refset / "metadata.json").read_text())["lights"])
    try:
        rendered = render_videoneu.render_shader_multilight(
            code, n_lights,
            opts=videoneu_rig.scene_opts(resolution=h["size"], samples=h["samples"],
                                        seed=h["seed"], device=h["device"]))
    except Exception as e:  # noqa: BLE001
        return {"eligible": False, "lpips": None,
                "reason": f"render failed: {type(e).__name__}"}
    out_dir.mkdir(parents=True, exist_ok=True)
    for state, png in rendered:
        (out_dir / f"light_{state['index']}.png").write_bytes(png)
    try:
        mean, _per_light = measure.multilight_lpips(refset, out_dir, compare_size, "alex")
    except Exception as e:  # noqa: BLE001
        return {"eligible": False, "lpips": None,
                "reason": f"measurement failed: {type(e).__name__}"}
    light0 = out_dir / "light_0.png"
    if not light0.is_file():
        return {"eligible": False, "lpips": None, "reason": "light_0 render missing"}
    ref = reference or os.environ.get("MA_REFERENCE", "/task/reference.png")
    return _eligibility(ref, light0, mean)


def main() -> int:
    reward_dir = Path(os.environ.get("MA_REWARD_DIR", "/logs/verifier"))
    reward_dir.mkdir(parents=True, exist_ok=True)
    report = {"ran": False, "kept": "writer", "lpips_writer": None,
              "lpips_refined": None, "delta": None, "reason": None,
              "param_scope": "main", "diff_opt": None}

    def finish(code: int) -> int:
        (reward_dir / "refine_report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report))
        return code

    shader = Path(os.environ.get("MA_SHADER", "/task/output/shader.py"))
    reference = os.environ.get("MA_REFERENCE", "/task/reference.png")
    multilight = Path(os.environ.get("MA_MULTILIGHT", "/task/refset"))
    report["multilight"] = str(multilight)
    if not shader.is_file():
        report["reason"] = "shader missing"
        return finish(0)
    if not (multilight / "metadata.json").is_file():
        report["reason"] = f"multilight refset missing: {multilight}"
        return finish(1)
    if not Path(reference).is_file():
        report["reason"] = "reference missing"
        return finish(1)

    h = _harness()
    compare_size = int(os.environ.get("MA_COMPARE_SIZE", "256"))
    steps = int(os.environ.get("MA_REFINE_STEPS", "1000"))
    refine_res = int(os.environ.get("MA_REFINE_RES", "128"))
    if steps < 1 or refine_res < 32:
        report["reason"] = "Refinement requires at least one step and resolution >= 32."
        return finish(1)
    report.update(loss="gram", lowres_weight=0.05)

    def grade(candidate: Path, tag: str) -> dict:
        with tempfile.TemporaryDirectory(prefix=f"ma_{tag}_lights_") as tmp:
            return render_lpips_multilight(candidate, multilight, compare_size, h,
                                           Path(tmp), reference)

    ev_writer = grade(shader, "writer")
    report["eligibility_writer"] = ev_writer
    lpips_writer = ev_writer.get("lpips") if ev_writer.get("eligible") else None
    report["lpips_writer"] = ev_writer.get("lpips")
    if lpips_writer is None:
        report["reason"] = ("writer shader ineligible ("
                            + str(ev_writer.get("reason", "unknown"))
                            + ") — nothing to polish")
        return finish(0)   # leave the writer's shader for score.py to fail honestly

    refined = reward_dir / "_refined.py"
    try:
        proc = subprocess.run(
            [sys.executable, str(Path(TOOLS) / "shader_diff_opt.py"), str(shader),
             "--multilight", str(multilight), "-o", str(refined),
             "--steps", str(steps), "--res", str(refine_res)],
            capture_output=True, text=True, timeout=2400)
    except subprocess.TimeoutExpired:
        report["ran"] = True; report["reason"] = "diff-opt timed out"
        return finish(0)
    diagnostics = _last_json_object(proc.stdout)
    if diagnostics is not None:
        report["diff_opt"] = diagnostics
        diagnostics_path = reward_dir / "diff_opt_diagnostics.json"
        diagnostics_path.write_text(json.dumps(diagnostics, indent=2) + "\n")
        report["diff_opt_diagnostics"] = str(diagnostics_path)
    if proc.returncode != 0 or not refined.is_file():
        report["ran"] = True
        detail = proc.stderr.strip() or proc.stdout.strip()
        report["reason"] = f"diff-opt failed (likely unsupported nodes): {detail[-200:]}"
        return finish(0)
    if diagnostics is None:
        report["ran"] = True
        report["reason"] = "diff-opt succeeded without a parseable JSON diagnostic"
        return finish(0)
    report["ran"] = True

    ev_refined = grade(refined, "refined")
    report["eligibility_refined"] = ev_refined
    report["lpips_refined"] = ev_refined.get("lpips")
    lpips_refined = ev_refined.get("lpips") if ev_refined.get("eligible") else None
    if lpips_refined is None:
        report["reason"] = ("refined ineligible ("
                            + str(ev_refined.get("reason", "unknown"))
                            + "); kept writer shader")
    elif lpips_refined < lpips_writer:      # strict: an exact tie retains the writer
        incumbent = shader.read_bytes()
        try:
            # Atomic adoption: stage beside shader.py, then os.replace. Never truncate
            # the incumbent in place — a crash mid-write would leave neither source.
            tmp_adopt = shader.with_suffix(shader.suffix + ".adopt")
            tmp_adopt.write_bytes(refined.read_bytes())
            os.replace(tmp_adopt, shader)
            report["kept"] = "refined"
            report["delta"] = round(lpips_refined - lpips_writer, 6)
            report["reason"] = "refined improved LPIPS; adopted"
        except OSError as e:
            try:
                tmp_adopt.unlink(missing_ok=True)
            except OSError:
                pass
            report["reason"] = f"adoption failed ({type(e).__name__}); kept writer shader"
            report["adoption_error"] = str(e)
            if shader.read_bytes() != incumbent:     # must never happen; prove it did not
                shader.write_bytes(incumbent)
                report["adoption_rollback"] = True
    else:
        report["reason"] = "refined not better; kept writer shader"
    return finish(0)


if __name__ == "__main__":
    raise SystemExit(main())
