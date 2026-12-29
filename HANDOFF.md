# MatDuet and diff-bpy

MatDuet turns material observations into an editable procedural Blender shader. The [MatDuet repository](https://github.com/iamNCJ/MatDuet) contains the writer prompts, render rig, verifier, and scoring code. [diff-bpy](https://github.com/iamNCJ/diff-bpy) provides differentiable rendering and parameter write-back. Its Python import name is `diff_bpy`.

## Set up and run

Follow the [local setup instructions](https://github.com/iamNCJ/MatDuet#run-one-material-locally) to clone MatDuet and install Python 3.13, PyTorch, Blender, and the pinned diff-bpy revision. You can also use a local diff-bpy checkout or wheel. With the environment active, run these commands from the MatDuet checkout after setting `CLIP` and `OUT`.

```bash
python -c "from diff_bpy.trace import trace_code; from diff_bpy.engine import execute"
python run_material.py "$CLIP" -o "$OUT" --agent codex
```

Set `CLIP` to a square, 81-frame VideoNeuMat observation video and `OUT` to a new output directory. The local runner uses your Codex login, or your Claude Code login with `--agent claude`. Add `--prompt` for a description. For image-conditioned input, supply both `--image` and `--prompt` alongside the video. The writer and critic give the original image priority when a video frame conflicts with it. For parallel experiments, use the [Harbor entry point](https://github.com/iamNCJ/MatDuet#batch-runs-with-harbor).

## Where the two codebases meet

- `run_material.py` runs the writer and verifier loop. The writer creates the node graph in `shader_material(material)` and exposes adjustable values in its nested `main_params()` function.
- `runtime/tools/shader_diff_opt.py` calls diff-bpy to trace the shader, differentiate its rendered appearance, tune the exposed parameters, and write the resulting values back into a candidate shader.
- `runtime/refine.py` renders the writer’s shader and the candidate in Cycles. It keeps the candidate only if it passes validation and lowers mean LPIPS across the six lighting conditions. Each round’s `verifier/refine_report.json` records which version was kept and why.
- `runtime/score.py` scores the retained shader and requests a single-turn visual critique when revision is needed. The local runner saves the best valid shader to `$OUT/best_shader.py`. Per-round scores and renders are under `$OUT/steps/round_*/verifier/`.
