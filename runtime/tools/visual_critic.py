"""Review one round of material renders with Claude Code or Codex CLI."""

import argparse
import base64
import json
import os
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps


PROMPT = """Review this procedural material for the shader writer in one response using
the attached images. Each labeled pair shows the reference on the left and the
candidate on the right. light_N has a frontal camera and a moving light; view_N
has an oblique camera and fixed lighting. Compare material identity, pattern
scale and orientation, color, highlights and relief. Judge relief from the central
tile in the oblique views. Cite the pair labels that support your observations.
If evidence is missing, say so. Use the supplied observations directly, without tools.

Use these Markdown bullet labels, with the answer on the same line:
- Family match: Yes or No, followed by a brief reason
- Structure:
- Alignment:
- Color/tone:
- Lighting/material response:
- Relief reality (views):
- What is already correct:
- Single most important fix: one concrete edit
"""


def run_critic(refset: Path, verifier: Path, agent: str, model: str | None = None) -> str:
    with tempfile.TemporaryDirectory(prefix="matduet-critic-") as tmp:
        work = Path(tmp)
        images = []
        labels = [f"{kind}_{i}" for kind in ("light", "view") for i in range(6)]
        pairs = [(label, refset / f"{label}.png", verifier / f"verifier_{label}.png")
                 for label in labels]
        for label, ref, render in pairs:
            if not (ref.is_file() and render.is_file()):
                continue
            with Image.open(ref) as left, Image.open(render) as right:
                pair = Image.new("RGB", (1024, 536))
                pair.paste(ImageOps.pad(left.convert("RGB"), (512, 512)), (0, 24))
                pair.paste(ImageOps.pad(right.convert("RGB"), (512, 512)), (512, 24))
            draw = ImageDraw.Draw(pair)
            draw.text((8, 4), f"{label} | reference", fill="white")
            draw.text((520, 4), f"{label} | candidate", fill="white")
            path = work / f"{label}.jpg"
            pair.save(path, quality=92)
            images.append(path)
        if not images:
            raise ValueError("No matching reference/render pairs")
        prompt = PROMPT + "\nAvailable pairs: " + ", ".join(p.stem for p in images)
        inputs = refset / "inputs"
        source = inputs / "source.png"
        if source.is_file():
            with Image.open(source) as image:
                image.thumbnail((1536, 1536))
                photo = work / "original.jpg"
                image.convert("RGB").save(photo, quality=95)
            images.append(photo)
            prompt += ("\nThe final attachment is the original material image. If a video frame "
                       "conflicts with it, follow the original image and identify the video drift.")
        description = inputs / "description.txt"
        if description.is_file():
            prompt += "\nUser's material description:\n" + description.read_text(encoding="utf-8")

        model_args = ["--model", model] if model else []
        effort = os.environ.get("MA_CRITIC_EFFORT")
        if effort and agent == "codex":
            model_args.extend(["-c", f"model_reasoning_effort={json.dumps(effort)}"])
        elif effort and agent == "claude":
            model_args.extend(["--effort", effort])
        if agent == "claude":
            blocks = [{"type": "text", "text": prompt}]
            for path in images:
                data = base64.b64encode(path.read_bytes()).decode("ascii")
                blocks.append({"type": "image", "source": {
                    "type": "base64", "media_type": "image/jpeg", "data": data}})
            request = json.dumps({"type": "user", "message": {"role": "user", "content": blocks}}) + "\n"
            cmd = ["claude", "-p", "--tools", "", "--strict-mcp-config", "--max-turns", "1",
                   "--no-session-persistence", "--input-format", "stream-json",
                   "--output-format", "stream-json", "--verbose", *model_args]
        elif agent == "codex":
            request = prompt
            cmd = ["codex", "exec", "--ephemeral", "--skip-git-repo-check", "--sandbox", "read-only",
                   "--disable", "shell_tool", "-o", str(work / "reply.md"), *model_args]
            for path in images:
                cmd.extend(["--image", str(path)])
            cmd.append("-")
        else:
            raise ValueError(f"Unknown critic: {agent}")

        proc = subprocess.run(cmd, cwd=work, input=request, text=True, capture_output=True,
                              timeout=240)
        if proc.returncode:
            raise RuntimeError(f"{agent} exited with status {proc.returncode}. Check CLI credentials and model.")
        if agent == "claude":
            events = (json.loads(line) for line in proc.stdout.splitlines() if line.strip())
            result = next((e for e in events if e.get("type") == "result"), {})
            if result.get("is_error") or result.get("subtype") != "success":
                raise ValueError("Claude did not complete the critique")
            report = result.get("result", "").strip()
        else:
            report = (work / "reply.md").read_text(encoding="utf-8").strip()
        if not report:
            raise ValueError(f"{agent} returned an empty critique")
        return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("refset", type=Path)
    parser.add_argument("verifier", type=Path, help="round directory containing verifier_*.png")
    parser.add_argument("--agent", choices=("claude", "codex"), default="claude")
    parser.add_argument("--model", help="vision-capable model ID for the selected CLI")
    args = parser.parse_args()
    print(run_critic(args.refset, args.verifier, args.agent, args.model))
