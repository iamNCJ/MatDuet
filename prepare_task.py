"""Build one six-round MatDuet task from a VideoNeuMat orbit clip."""

import argparse
import json
import re
import shutil
import tempfile
from pathlib import Path

import imageio.v3 as iio
from PIL import Image, ImageOps

TEMPLATES = Path(__file__).resolve().parent / "templates"


def extract_references(clip: Path, output: Path) -> None:
    rig = json.loads((TEMPLATES / "rig.json").read_text())
    frames = {state["frame"]: state["file"] for state in rig["lights"] + rig["views"]}
    output.mkdir()
    count = 0
    for count, frame in enumerate(iio.imiter(clip, plugin="FFMPEG"), start=1):
        if frame.shape[0] != frame.shape[1] or count > 81:
            raise ValueError("Expected a square 81-frame VideoNeuMat orbit clip")
        if count - 1 in frames:
            image = Image.fromarray(frame).convert("RGB")
            image.resize((512, 512), Image.Resampling.LANCZOS).save(output / frames[count - 1])
    if count != 81:
        raise ValueError(f"Expected 81 frames, decoded {count}")
    shutil.copyfile(output / "light_0.png", output / "reference.png")
    (output / "metadata.json").write_text(json.dumps(rig, indent=2) + "\n")


def stage_inputs(clip: Path, refset: Path, image: Path | None, prompt: str | None) -> str:
    if prompt is not None and not prompt.strip():
        raise ValueError("The material description must contain text")
    if image is not None and prompt is None:
        raise ValueError("Image-conditioned tasks require a material description (--prompt)")
    extract_references(clip, refset)
    guidance = "Read the material from the reference frames."
    if prompt is not None:
        inputs = refset / "inputs"
        inputs.mkdir()
        (inputs / "description.txt").write_text(prompt, encoding="utf-8")
        shutil.copyfile(clip, inputs / "observation.mp4")
        guidance = (
            "Read the user's material description at /task/refset/inputs/description.txt. "
            "Inspect the six light and six view frames from /task/refset/inputs/observation.mp4. "
            "Use ffmpeg on that clip to inspect motion or intermediate frames when needed."
        )
        if image is not None:
            with Image.open(image) as original:
                ImageOps.exif_transpose(original).convert("RGB").save(inputs / "source.png")
            guidance = (
                "Open the original material image at /task/refset/inputs/source.png. "
                "If any video frame conflicts with the original image, match the original image. "
                "Use consistent changes across frames to infer lighting response and relief. "
                "Preserve features visible in the original even if changing them would improve "
                "the video-frame score. " + guidance
            )
    return guidance


def round_instruction(number: int, guidance: str) -> str:
    source = TEMPLATES / ("first.md" if number == 1 else "revise.md")
    return source.read_text().replace("{round}", str(number)).replace("{input_guidance}", guidance)


def prepare(clip: Path, destination: Path, *, image: Path | None = None,
            prompt: str | None = None, critic: str = "claude",
            critic_model: str | None = None) -> None:
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", destination.name):
        raise ValueError("Use lowercase letters, numbers, underscores and hyphens in the task name")
    if destination.exists():
        raise FileExistsError(f"Task already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        task = Path(tmp) / "task"
        environment = task / "environment"
        environment.mkdir(parents=True)
        guidance = stage_inputs(clip, environment / "refset", image, prompt)
        shutil.copyfile(TEMPLATES / "Dockerfile", environment / "Dockerfile")
        config = (TEMPLATES / "task.toml").read_text().replace("__NAME__", destination.name)
        key = {"claude": "ANTHROPIC_API_KEY", "codex": "CODEX_API_KEY"}[critic]
        config = config.replace("__CRITIC_AGENT__", critic).replace("__CRITIC_KEY__", key)
        config = config.replace('"__CRITIC_MODEL__"', json.dumps(critic_model or ""))
        (task / "task.toml").write_text(config)
        for number in range(1, 7):
            step = task / "steps" / f"round_{number:03d}"
            (step / "tests").mkdir(parents=True)
            (step / "instruction.md").write_text(round_instruction(number, guidance))
            verifier = step / "tests" / "test.sh"
            shutil.copyfile(TEMPLATES / "verify.sh", verifier)
            verifier.chmod(0o755)
        task.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip", type=Path)
    parser.add_argument("task", type=Path, help="new task directory, e.g. work/stone")
    parser.add_argument("--image", type=Path, help="original material image used with --prompt")
    parser.add_argument("--prompt", help="text describing the material in the clip")
    parser.add_argument("--critic", choices=("claude", "codex"), default="claude")
    parser.add_argument("--critic-model", help="vision-capable critic model ID (default: CLI default)")
    args = parser.parse_args()
    prepare(args.clip, args.task, image=args.image, prompt=args.prompt,
            critic=args.critic, critic_model=args.critic_model)
