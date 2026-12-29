"""Run MatDuet on one material using a locally authenticated Codex or Claude Code CLI."""

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from export_best import best_shader
from prepare_task import round_instruction, stage_inputs

ROOT = Path(__file__).resolve().parent


def writer_command(agent: str, model: str | None, effort: str | None) -> list[str]:
    if agent == "codex":
        cmd = ["codex", "exec", "--ephemeral", "--skip-git-repo-check", "--sandbox", "workspace-write"]
        if effort:
            cmd.extend(["-c", f"model_reasoning_effort={json.dumps(effort)}"])
    else:
        cmd = ["claude", "-p", "--no-session-persistence", "--permission-mode", "acceptEdits",
               "--allowedTools", "Read,Write,Edit,Bash"]
        if effort:
            cmd.extend(["--effort", effort])
    if model:
        cmd.extend(["--model", model])
    if agent == "codex":
        cmd.append("-")
    return cmd


def run(args: argparse.Namespace) -> None:
    if not shutil.which(args.agent):
        raise ValueError(f"Install and log in to the {args.agent} CLI first")
    if not args.clip.is_file():
        raise FileNotFoundError(args.clip)
    work = args.output.resolve()
    if work.exists():
        raise FileExistsError(f"Choose a new output directory: {work}")
    subprocess.run([sys.executable, "-c", "import bpy, lpips; from diff_bpy.engine import execute"],
                   check=True)
    work.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work.parent) as tmp:
        staged = Path(tmp) / "material"
        staged.mkdir()
        refs = staged / "refset"
        guidance = stage_inputs(args.clip, refs, args.image, args.prompt)
        if args.prompt is None:
            (refs / "inputs").mkdir()
            shutil.copyfile(args.clip, refs / "inputs/observation.mp4")
            guidance += " The full observation video is at /task/refset/inputs/observation.mp4."
        shutil.copyfile(refs / "reference.png", staged / "reference.png")
        shutil.copytree(ROOT / "runtime/tools", staged / "agentcode/tools",
                        ignore=shutil.ignore_patterns("__pycache__"))
        (staged / "output").mkdir()
        staged.rename(work)

    env = dict(os.environ, MATDUET_TASK_DIR=str(work), MATDUET_RUNTIME_DIR=str(ROOT / "runtime"),
               MATDUET_PYTHON=sys.executable,
               MA_CRITIC_AGENT=args.agent,
               MA_CRITIC_MODEL=args.model or "", MA_CRITIC_EFFORT=args.effort or "")
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env["PATH"]
    for number in range(1, args.rounds + 1):
        step = work / "steps" / f"round_{number:03d}"
        verifier = step / "verifier"
        verifier.mkdir(parents=True)
        prompt = round_instruction(number, guidance).replace("/task/", "./")
        prompt += f"\nWork from this directory. Run Python commands with {shlex.quote(sys.executable)}.\n"
        if args.rounds < 6:
            prompt += f"This run has a limit of {args.rounds} writer rounds.\n"
        (step / "instruction.md").write_text(prompt)
        print(f"Round {number}/{args.rounds} — writing shader", flush=True)
        log_path = step / "writer.log"
        with log_path.open("w") as log:
            try:
                subprocess.run(writer_command(args.agent, args.model, args.effort), input=prompt,
                               text=True, cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT,
                               check=True, timeout=2700)
            except subprocess.TimeoutExpired:
                print("Writer time limit reached. Scoring the saved shader.", flush=True)
            except subprocess.CalledProcessError as exc:
                raise RuntimeError(f"{args.agent} failed in round {number}. See {log_path}") from exc

        print(f"Round {number}/{args.rounds} — refining and scoring", flush=True)
        subprocess.run(["bash", str(ROOT / "templates/verify.sh")], cwd=work, check=True,
                       env={**env, "MA_REWARD_DIR": str(verifier)}, timeout=3000)
        score = json.loads((verifier / "score_details.json").read_text())
        if score.get("contract_pass") and score.get("render_ok") and score.get("lpips", -1) >= 0:
            lpips, source = best_shader(work)
            best = work / "best_shader.py"
            staging = best.with_suffix(".tmp")
            shutil.copyfile(source, staging)
            staging.replace(best)
            print(f"Best shader so far: {best} (LPIPS {lpips:.6f})", flush=True)
        if score.get("passed"):
            break
    if not (work / "best_shader.py").is_file():
        raise ValueError(f"No eligible shader. See the verdict and round logs in {work}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip", type=Path, help="81-frame material observation video")
    parser.add_argument("-o", "--output", type=Path, required=True, help="new result directory")
    parser.add_argument("--image", type=Path, help="original material image, supplied with --prompt")
    parser.add_argument("--prompt", help="material description")
    parser.add_argument("--agent", choices=("codex", "claude"), default="codex")
    parser.add_argument("--model", help="vision-capable model for both writer and critic")
    parser.add_argument("--effort", choices=("low", "medium", "high", "xhigh"))
    parser.add_argument("--rounds", type=int, choices=range(1, 7), default=6)
    run(parser.parse_args())
