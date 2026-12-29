"""Score the shader under the reference lights and record the round for the writer.

Mean light LPIPS and the shader contract determine acceptance. Oblique views
and visual feedback help the writer decide what to edit in the next round.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import sys
from pathlib import Path

TOOLS = os.environ.get("MA_TOOLS", str(Path(__file__).resolve().parent / "tools"))
sys.path.insert(0, TOOLS)


def _reward_dir() -> Path:
    d = Path(os.environ.get("MA_REWARD_DIR", "/logs/verifier"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def _render_with_oom_retry(render_fn, what: str, attempts: int = 3):
    """Retry transient CUDA context failures when multiple verifiers share a GPU."""
    import random
    import time
    last = None
    for attempt in range(attempts):
        try:
            return render_fn()
        except Exception as e:  # noqa: BLE001 — filtered to CUDA/OOM below
            msg = str(e)
            if "CUDA" not in msg and "Out of memory" not in msg:
                raise
            last = e
            if attempt < attempts - 1:
                delay = 30 * (attempt + 1) + random.uniform(0, 30)
                print(f"[score] {what} hit transient CUDA contention "
                      f"(attempt {attempt + 1}/{attempts}), retrying in {delay:.0f}s",
                      file=sys.stderr, flush=True)
                time.sleep(delay)
    raise last


# Harbor's VerifierResult requires reward.json to be a flat dict of NUMBERS only
# (dict[str, float|int]). Any list/str/None value fails validation, so we emit
# exactly these numeric keys to reward.json and route everything else (violation
# lists, error strings) to score_details.json for debugging.
NUMERIC_REWARD_KEYS = ("reward", "passed", "lpips", "similarity",
                       "contract_pass", "render_ok", "target_primary", "lpips_views")


def _write_outputs(reward_dir: Path, result: dict) -> None:
    reward = {}
    for k in NUMERIC_REWARD_KEYS:
        v = result.get(k)
        reward[k] = float(v) if isinstance(v, (int, float)) else -1.0
    (reward_dir / "reward.json").write_text(json.dumps(reward, indent=2) + "\n")
    (reward_dir / "score_details.json").write_text(json.dumps(result, indent=2) + "\n")


_FAMILY_RE = re.compile(r"Family match\**\s*:?\**\s*:?\s*(Yes|No)", re.I)
_FIX_RE = re.compile(r"Single most important fix\**\s*:?\**\s*:?\s*(.+)", re.I)


def _append_history(result: dict, code: str | None) -> list[dict]:
    """Save the graded shader and its metrics for subsequent writer rounds."""
    out = os.environ.get("MA_VERDICT_OUT")
    if not out:
        return []
    hist_dir = Path(out).parent / "history"
    index = hist_dir / "history.json"
    try:
        history = json.loads(index.read_text()) if index.is_file() else []
        if not isinstance(history, list):
            history = []
    except (OSError, ValueError):
        history = []

    crit = result.get("visual_critique") or ""
    fam = _FAMILY_RE.search(crit)
    fix = _FIX_RE.search(crit)
    family_match = fam.group(1).capitalize() if fam else None
    most_important_fix = fix.group(1).strip()[:200] if fix else None
    entry = {
        "round": len(history) + 1,
        "lpips": result.get("lpips"),
        "lpips_worst_light": result.get("lpips_worst_light"),
        "lpips_views": result.get("lpips_views"),
        "contract_pass": result.get("contract_pass"),
        "passed": result.get("passed"),
        "family_match": family_match,
        "most_important_fix": most_important_fix,
    }
    try:
        hist_dir.mkdir(parents=True, exist_ok=True)
        if code is not None:
            shader_path = hist_dir / f"round_{entry['round']}.py"
            shader_path.write_text(code)
            entry["shader"] = str(shader_path)
        history.append(entry)
        index.write_text(json.dumps(history, indent=2) + "\n")
    except OSError:  # noqa: BLE001 — never fail grading over the history artifact
        return history
    return history


def _history_section(history: list[dict]) -> list[str]:
    """Render the history as a compact table plus the one line that matters:
    whether the shader the next round inherits is worse than one already written."""
    scored = [h for h in history if isinstance(h.get("lpips"), (int, float)) and h["lpips"] > 0]
    if len(history) < 2:
        return []
    # The oblique-view column appears only when the reference set has phase-2 views;
    # it is the trend line for geometry (a bump fake tracks the light score but not
    # this one). Secondary — the gate and "best" stay on the light mean.
    has_views = any(isinstance(h.get("lpips_views"), (int, float)) and h["lpips_views"] > 0
                    for h in history)
    view_hdr = " views |" if has_views else ""
    view_sep = "---|" if has_views else ""
    lines = ["", "## Your previous rounds on this material", "",
             f"| round | LPIPS | vs prev |{view_hdr} family | most important fix then |",
             f"|---|---|---|{view_sep}---|---|"]
    prev = None
    for h in history:
        lp = h.get("lpips")
        shown = f"{lp:.4f}" if isinstance(lp, (int, float)) and lp > 0 else "render failed"
        delta = "—"
        if isinstance(lp, (int, float)) and lp > 0 and prev is not None:
            delta = f"{lp - prev:+.4f}"
        if isinstance(lp, (int, float)) and lp > 0:
            prev = lp
        vcol = ""
        if has_views:
            vl = h.get("lpips_views")
            vcol = f" {vl:.4f} |" if isinstance(vl, (int, float)) and vl > 0 else " — |"
        note = (h.get("most_important_fix") or "")[:70]
        lines.append(f"| {h['round']} | {shown} | {delta} |{vcol} "
                     f"{h.get('family_match') or '—'} | {note} |")
    if not scored:
        return lines
    best = min(scored, key=lambda h: h["lpips"])
    current = history[-1]
    hist_dir = Path(os.environ["MA_VERDICT_OUT"]).parent / "history"
    lines += ["", f"Every round's exact source is kept: `{hist_dir}/round_N.py`.",
              f"Best so far: **round {best['round']}** at LPIPS {best['lpips']:.4f} "
              f"(`{hist_dir}/round_{best['round']}.py`)."]
    cur_lp = current.get("lpips")
    if best["round"] != current["round"] and isinstance(cur_lp, (int, float)) and cur_lp > 0:
        lines.append(
            f"**You are starting from round {current['round']} (LPIPS {cur_lp:.4f}), which is "
            f"{cur_lp - best['lpips']:+.4f} WORSE than round {best['round']}.** Diff the two before "
            f"you edit: keep what round {best['round']} got right, and re-apply only the later "
            f"changes that actually helped. Restoring it wholesale is allowed and is the right "
            f"move if you cannot tell what regressed.")
    return lines


def _write_verdict(result: dict, history: list[dict] | None = None) -> None:
    """Write a human-readable verdict the next writer round reads (multi-step mode).

    Path from MA_VERDICT_OUT (e.g. /task/output/verdict.md). This is the
    validator's feedback: gate outcome + what to fix next, from the deterministic
    metrics (LPIPS, contract, tone/highlight diagnostics), plus the cross-round
    history — this is the ONLY channel by which a round learns what earlier rounds
    scored, since the writer's transcript does not survive between rounds."""
    out = os.environ.get("MA_VERDICT_OUT")
    if not out:
        return
    lines = ["# Validator verdict", ""]
    lpips = result.get("lpips")
    target = result.get("target_primary")
    if result.get("contract_pass") != 1:
        lines += ["**Verdict: INVALID** — shader failed the contract gate.",
                  f"Violations: {result.get('contract_violations') or result.get('error')}",
                  "Fix the contract violation before anything else."]
    elif result.get("passed") == 1:
        lines += [f"**Verdict: ACCEPT** — LPIPS {lpips} <= target {target}. Done."]
    else:
        lines += [f"**Verdict: REVISE** — LPIPS {lpips} (target {target}); "
                  f"reward {result.get('reward')}.", ""]
        tone = result.get("tone") or {}
        hi = result.get("highlight") or {}
        if tone.get("bias_hint") and tone["bias_hint"] != "roughly_aligned":
            lines.append(f"- Tone: render is **{tone['bias_hint']}** "
                         f"(brightness delta {tone.get('brightness_delta')}).")
        if hi.get("bias_hint") and hi["bias_hint"] != "roughly_aligned":
            lines.append(f"- Highlight: **{hi['bias_hint']}** "
                         f"(peak delta {hi.get('peak_delta')}).")
        if isinstance(result.get("lpips_views"), (int, float)):
            lines.append(
                f"- Oblique views (SECONDARY, not gated): mean LPIPS "
                f"{result['lpips_views']} over {result.get('views')} phase-2 cameras "
                f"(worst {result.get('lpips_worst_view')}). This is where real "
                f"displaced relief separates from a bump-shading fake — compare your "
                f"renders against {os.environ.get('MA_MULTILIGHT', '/task/refset')}/view_*.png when you work on geometry.")
        elif result.get("views_error"):
            lines.append(f"- Oblique views: not scored this round "
                         f"({result['views_error']}).")
        lines += [f"- Compare your render to {os.environ.get('MA_REFERENCE', '/task/reference.png')} and the characterization;",
                  "  work EVERY mismatch listed below, not just one; do the structural ones first.",
                  "- Keep what already matches; edit rather than rebuild."]
        crit = result.get("visual_critique")
        if crit:
            lines += ["", f"## Visual critique ({result['critic_agent']})", "", crit]
        elif result.get("critic_error"):
            lines += ["", f"Visual critique unavailable: {result['critic_error']}"]
    lines += _history_section(history or [])
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text("\n".join(lines) + "\n")


def _graded_reward(lpips: float, target: float, passed: bool) -> float:
    """1.0 on accept; else a continuous 0..1 score for partial progress.

    Below target -> 1.0. Above target -> linearly decays from 1.0 at the
    threshold to 0.0 at 2.5x the threshold (a permissive floor so bad-but-valid
    shaders still rank above contract failures, which score 0).
    """
    if passed:
        return 1.0
    span = max(target * 1.5, 1e-6)
    return round(max(0.0, 1.0 - (lpips - target) / span), 6)


def main() -> int:
    # Keep intermediate images outside the verifier directory collected by Harbor.
    with tempfile.TemporaryDirectory(prefix="matduet_score_") as tmp:
        return score_round(Path(tmp))


def score_round(render_dir: Path) -> int:
    reward_dir = _reward_dir()
    result: dict = {"reward": 0.0, "passed": 0, "lpips": -1.0, "similarity": 0.0,
                    "contract_pass": 0, "render_ok": 0}

    shader = os.environ.get("MA_SHADER")
    reference = os.environ.get("MA_REFERENCE")
    target = float(os.environ.get("MA_TARGET_PRIMARY", "0.05"))
    result["target_primary"] = target
    multilight = Path(os.environ.get("MA_MULTILIGHT", "/task/refset"))
    result["multilight"] = str(multilight)
    if not reference:
        reference = str(multilight / "reference.png")

    # Set once the submitted source has been read; `finish` closes over it, so a round
    # that dies before that point still records an entry (with no source) rather than
    # silently leaving a gap in the round numbering.
    graded_code: str | None = None

    def finish(code: int) -> int:
        _write_outputs(reward_dir, result)
        history = _append_history(result, graded_code)
        _write_verdict(result, history)
        print(json.dumps(result))
        return code

    if not shader or not Path(shader).is_file():
        result["error"] = f"submitted shader not found: {shader!r}"
        return finish(0)   # exit 0: reward.json is the signal, not exit code
    if not (multilight / "metadata.json").is_file():
        result["error"] = f"multilight refset not found: {multilight}"
        return finish(0)
    if not reference or not Path(reference).is_file():
        result["error"] = f"reference not found: {reference!r}"
        return finish(0)

    code = graded_code = Path(shader).read_text()

    # Preserve the exact source this reward belongs to. /task/output is NOT collected
    # as trial artifacts, and refine.py's _refined.py is only the graded shader when
    # take-best actually adopted it — so without this, any trial where the writer's
    # shader won leaves no way to re-render what was scored.
    try:
        (reward_dir / "graded_shader.py").write_text(code)
    except OSError:  # noqa: BLE001 — never fail grading over an artifact copy
        pass

    # Reference grayscale stddev makes the degeneracy check adaptive (a legitimately
    # smooth material has a low-stddev reference and should not be flagged).
    ref_std = None
    try:
        import contract_check
        ref_std = contract_check.reference_stddev(reference)
        result["reference_std"] = round(ref_std, 3)
    except Exception:  # noqa: BLE001 — degeneracy just falls back to the absolute floor
        pass

    # 1. Static contract gate (parse, whitelist, procedural-only imports). The
    #    degeneracy (non-uniform) check is deferred to the authoritative render
    #    below so it uses the material's real harness light, not a default one.
    import contract_check
    report = contract_check.check_source(code)
    result["contract_pass"] = int(report["pass"])
    result["contract_violations"] = [v["code"] for v in report.get("violations", [])]
    if not report["pass"]:
        return finish(0)   # static contract failure -> reward 0

    # 2. Authoritative render from source at the harness settings.
    size = int(os.environ.get("MA_SIZE", "512"))
    samples = int(os.environ.get("MA_SAMPLES", "64"))
    seed = int(os.environ.get("MA_SEED", "7"))
    render_png = reward_dir / "verifier_render.png"
    try:
        import render_videoneu
        import videoneu_rig
        n_lights = len(json.loads((multilight / "metadata.json").read_text())["lights"])
        rendered = _render_with_oom_retry(
            lambda: render_videoneu.render_shader_multilight(
                code, n_lights,
                opts=videoneu_rig.scene_opts(resolution=size, samples=samples, seed=seed,
                                            device=os.environ.get("MA_DEVICE", "GPU"))),
            "authoritative multilight render")
        for state, light_png in rendered:
            (render_dir / f"light_{state['index']}.png").write_bytes(light_png)
            (reward_dir / f"verifier_light_{state['index']}.png").write_bytes(light_png)
        png = rendered[0][1]
    except Exception as e:  # noqa: BLE001 — surface as reward, don't crash the trial
        result["error"] = f"authoritative render failed: {type(e).__name__}: {e}"
        return finish(0)
    render_png.write_bytes(png)
    result["render_ok"] = 1

    # 2b. Degeneracy check on the authoritative render (correct harness light),
    #     adaptive to the reference so smooth materials are not false-flagged.
    import contract_check
    render_std = contract_check.render_stddev(render_png)
    verdict = contract_check.evaluate_degeneracy(ref_std, render_std)
    result["render_std"] = verdict["render_std"]
    result["degenerate_threshold"] = verdict["degenerate_threshold"]
    if verdict["degenerate"]:
        degen_thresh = contract_check.degeneracy_threshold(ref_std)
        result["contract_pass"] = 0
        result["contract_violations"] = ["degenerate_render"]
        result["error"] = (f"degenerate render (std {render_std:.2f} < {degen_thresh:.2f}; "
                            f"ref_std {ref_std})")
        return finish(0)

    # 3. LPIPS vs reference (primary metric).
    import measure
    try:
        import torch
        result["cuda_available"] = int(torch.cuda.is_available())
    except Exception:  # noqa: BLE001
        pass
    compare_size = int(os.environ.get("MA_COMPARE_SIZE", "256"))
    ref = measure.load_rgb(reference, compare_size)
    rnd = measure.load_rgb(str(render_png), compare_size)
    lpips, per_light = measure.multilight_lpips(multilight, render_dir, compare_size, "alex")
    # reward.json is a flat numeric dict (NUMERIC_REWARD_KEYS), so the per-light
    # spread — which shows *which* lighting the material fails under — goes to
    # score_details.json rather than being averaged away silently.
    result["lpips_per_light"] = [round(v, 6) for v in per_light]
    result["lpips_worst_light"] = round(max(per_light), 6)
    result["lights"] = len(per_light)
    result["lpips"] = round(lpips, 6)
    result["similarity"] = round(max(0.0, min(1.0, 1.0 - lpips)), 6)
    # Diagnostics for the verdict (tone/highlight bias hints).
    result["tone"] = measure.tone_diagnostics(ref, rnd)
    result["highlight"] = measure.highlight_diagnostics(ref, rnd)

    # Oblique views provide feedback even though only the light score gates acceptance.
    try:
        view_entries = measure.refset_views(multilight)
    except Exception:  # noqa: BLE001 — malformed metadata reads as "no views"
        view_entries = []
    if view_entries:
        try:
            for state, view_png in _render_with_oom_retry(
                    lambda: render_videoneu.render_shader_views(
                        code, len(view_entries),
                        opts=videoneu_rig.scene_opts(
                            resolution=size, samples=samples, seed=seed,
                            device=os.environ.get("MA_DEVICE", "GPU"))),
                    "secondary view render", attempts=2):
                (render_dir / f"view_{state['index']}.png").write_bytes(view_png)
                (reward_dir / f"verifier_view_{state['index']}.png").write_bytes(view_png)
            vmean, per_view = measure.multiview_lpips(multilight, render_dir,
                                                      compare_size, "alex")
            result["lpips_views"] = round(vmean, 6)
            result["lpips_per_view"] = [round(v, 6) for v in per_view]
            result["lpips_worst_view"] = round(max(per_view), 6)
            result["views"] = len(per_view)
        except Exception as e:  # noqa: BLE001 — secondary metric, never gates
            result["views_error"] = f"{type(e).__name__}: {e}"

    # 4. Double gate -> reward.
    passed = result["contract_pass"] == 1 and lpips <= target
    result["passed"] = int(passed)
    result["reward"] = _graded_reward(lpips, target, passed)
    if not passed:
        from visual_critic import run_critic
        agent = os.environ.get("MA_CRITIC_AGENT", "claude")
        model = os.environ.get("MA_CRITIC_MODEL") or None
        result["critic_agent"] = agent
        result["critic_model"] = model
        try:
            critique = run_critic(multilight, reward_dir, agent, model)
            result["visual_critique"] = critique
            (reward_dir / "visual_critique.md").write_text(critique + "\n")
        except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
            result["critic_error"] = str(exc)
    return finish(0)


if __name__ == "__main__":
    raise SystemExit(main())
