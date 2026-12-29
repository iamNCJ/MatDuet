#!/usr/bin/env bash
# Validator round: re-render the writer's shader from source, score it, and write
# a verdict the next round's writer reads.
set -euo pipefail
task_dir="${MATDUET_TASK_DIR:-/task}"
runtime_dir="${MATDUET_RUNTIME_DIR:-$task_dir/agentcode}"
python_bin="${MATDUET_PYTHON:-python}"
export MA_SHADER="$task_dir/output/shader.py"
export MA_REFERENCE="$task_dir/reference.png"
export MA_TARGET_PRIMARY="0.05"
export MA_MULTILIGHT="$task_dir/refset"
export MA_VERDICT_OUT="$task_dir/output/verdict.md"
export MA_TOOLS="$runtime_dir/tools"
export MA_REWARD_DIR="${MA_REWARD_DIR:-/logs/verifier}"
"$python_bin" "$runtime_dir/refine.py"   # deterministic diff-opt polish (take-best) each round
"$python_bin" "$runtime_dir/score.py"     # grade the (possibly refined) shader
