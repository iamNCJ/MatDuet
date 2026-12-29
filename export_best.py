"""Export the eligible graded shader with the lowest six-light LPIPS in one trial."""

import argparse
import json
import math
import shutil
from pathlib import Path


def best_shader(trial: Path) -> tuple[float, Path]:
    candidates = []
    for report in sorted(trial.glob("steps/round_*/verifier/score_details.json")):
        score = json.loads(report.read_text())
        shader = report.parent / "graded_shader.py"
        lpips = score.get("lpips", -1)
        if (score.get("contract_pass") == 1 and score.get("render_ok") == 1
                and isinstance(lpips, (int, float)) and math.isfinite(lpips)
                and lpips >= 0 and shader.is_file()):
            candidates.append((lpips, shader))
    if not candidates:
        raise ValueError(f"No eligible graded shader in {trial}")
    return min(candidates)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path, help="Harbor trial directory containing steps/")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    score, source = best_shader(args.trial)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, args.output)
    print(f"{source.parents[1].name}, mean light LPIPS {score:.6f} -> {args.output}")
