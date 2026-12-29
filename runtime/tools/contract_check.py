"""Deterministic shader contract gate.

Checks a shader source file for contract compliance and (optionally) that it
renders to a non-degenerate image. No LLM involved.

Usage:
    python /task/agentcode/tools/contract_check.py shader.py [--no-render] [--render-out out.png] [-o contract.json]

Exit code 0 when the contract passes, 1 when it fails (violations present).
JSON report goes to stdout, or to -o if given.
"""

from __future__ import annotations

import argparse
import ast
import io
import json
import os
import sys
from pathlib import Path

NODE_WHITELIST = {
    "ShaderNodeTexCoord", "ShaderNodeMapping",
    "ShaderNodeTexChecker", "ShaderNodeTexNoise", "ShaderNodeTexVoronoi",
    "ShaderNodeTexWave", "ShaderNodeTexBrick", "ShaderNodeTexGradient",
    "ShaderNodeTexMagic",
    "ShaderNodeValToRGB", "ShaderNodeMixRGB", "ShaderNodeMix",
    "ShaderNodeMath", "ShaderNodeVectorMath",
    "ShaderNodeSeparateXYZ", "ShaderNodeCombineXYZ",
    "ShaderNodeSeparateColor", "ShaderNodeCombineColor",
    "ShaderNodeMapRange", "ShaderNodeClamp",
    "ShaderNodeRGB", "ShaderNodeValue", "ShaderNodeRGBCurve",
    "ShaderNodeHueSaturation", "ShaderNodeInvert", "ShaderNodeGamma",
    "ShaderNodeBrightContrast",
    "ShaderNodeBump", "ShaderNodeNormalMap",
    "ShaderNodeDisplacement", "ShaderNodeVectorDisplacement",
    "ShaderNodeEmission", "ShaderNodeBsdfPrincipled", "ShaderNodeBsdfDiffuse",
    "ShaderNodeBsdfGlossy", "ShaderNodeMixShader", "ShaderNodeAddShader",
    "ShaderNodeFresnel", "ShaderNodeLayerWeight",
    "ShaderNodeNewGeometry", "ShaderNodeObjectInfo",
    "ShaderNodeOutputMaterial",
}

ALLOWED_IMPORTS = {"bpy", "math"}
FORBIDDEN_CALLS = {"exec", "eval", "open", "__import__", "compile", "getattr", "setattr", "globals", "locals"}
FORBIDDEN_BPY_ATTRS = {"ops", "context", "data", "app"}

NODE_BUDGET_WARN = 60
# Degeneracy: flag a render only if it is far flatter than the target. Absolute
# floor catches all-black/white; the reference-relative fraction (when a reference
# std is supplied) adapts to smooth materials whose reference is itself near-uniform.
DEGENERATE_ABS_FLOOR = 0.5       # grayscale stddev in 0..255
DEGENERATE_REF_FRACTION = 0.25   # render must exceed 25% of the reference's stddev
RENDER_CHECK_SIZE = 192
RENDER_CHECK_SAMPLES = 16


MAIN_PARAMS_MIN = 3
MAIN_PARAMS_WARN_MAX = 16

# These nodes expose editable controls that diff-bpy can trace and write back.
PARAM_NODE_TYPES = {"ShaderNodeValue": "outputs", "ShaderNodeRGB": "outputs",
                    "ShaderNodeCombineXYZ": "inputs"}
PARAM_VAR_PREFIX = "p_"
PARAM_LABEL_PREFIX = "PARAM "


def _is_plain_literal(node: ast.AST) -> bool:
    """Mirrors diff-bpy trace/from_code._is_literal EXACTLY: only these RHS shapes
    get a literal_ok SourceSpan, i.e. only these survive diff-opt code write-back.
    The two definitions must not drift — a value this function accepts but diff-bpy
    rejects would pass the contract yet stay invisible to the optimizer."""
    if isinstance(node, ast.Constant):
        return isinstance(node.value, (int, float))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return _is_plain_literal(node.operand)
    if isinstance(node, (ast.Tuple, ast.List)):
        return len(node.elts) > 0 and all(_is_plain_literal(e) for e in node.elts)
    return False


def _last_real_stmt(body: list[ast.stmt]) -> ast.stmt | None:
    """Last statement ignoring a trailing bare return / pass."""
    for stmt in reversed(body):
        if isinstance(stmt, ast.Pass):
            continue
        if isinstance(stmt, ast.Return) and stmt.value is None:
            continue
        return stmt
    return None


def _chain_root_and_attrs(expr: ast.expr) -> tuple[str | None, set[str]]:
    """Root variable name and the attribute names along an access chain,
    e.g. ``p_x.outputs[0].default_value`` -> ("p_x", {"outputs", "default_value"})."""
    attrs: set[str] = set()
    cur = expr
    while True:
        if isinstance(cur, ast.Attribute):
            attrs.add(cur.attr)
            cur = cur.value
        elif isinstance(cur, ast.Subscript):
            cur = cur.value
        else:
            break
    return (cur.id, attrs) if isinstance(cur, ast.Name) else (None, attrs)


def _scan_param_nodes(tree: ast.Module) -> tuple[dict, set, set, list[dict]]:
    """File-wide scan for the p_* parameter-node convention.

    Returns (created: var -> ShaderNode type, labeled vars, linked vars,
    violations). Creation must be a direct ``p_x = nodes.new("ShaderNode...")`` —
    helper-function indirection is invisible to this static check and therefore
    non-compliant by construction.
    """
    created: dict[str, str] = {}
    labeled: set[str] = set()
    linked: set[str] = set()
    violations: list[dict] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            # p_x = nodes.new("ShaderNode...")   (any of several chained targets)
            p_targets = [t.id for t in node.targets
                         if isinstance(t, ast.Name) and t.id.startswith(PARAM_VAR_PREFIX)]
            if p_targets and isinstance(node.value, ast.Call) \
                    and isinstance(node.value.func, ast.Attribute) and node.value.func.attr == "new" \
                    and node.value.args and isinstance(node.value.args[0], ast.Constant) \
                    and isinstance(node.value.args[0].value, str):
                ntype = node.value.args[0].value
                for name in p_targets:
                    created[name] = ntype
                if ntype not in PARAM_NODE_TYPES:
                    violations.append({"code": "param_node_bad_type", "detail":
                        f"line {node.lineno}: {p_targets[0]} = nodes.new({ntype!r}) — a p_* "
                        "variable is reserved for parameter nodes: ShaderNodeValue (scalar), "
                        "ShaderNodeRGB (color) or ShaderNodeCombineXYZ (vector)"})
            # p_x.label = "PARAM ..."   (also matches p_x.name = p_x.label = "...")
            for t in node.targets:
                if isinstance(t, ast.Attribute) and t.attr == "label":
                    root, _ = _chain_root_and_attrs(t)
                    if root and root.startswith(PARAM_VAR_PREFIX):
                        if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str) \
                                and node.value.value.startswith(PARAM_LABEL_PREFIX):
                            labeled.add(root)
                        else:
                            violations.append({"code": "param_node_label_prefix", "detail":
                                f"line {node.lineno}: {root}.label must be a string literal "
                                f"starting with {PARAM_LABEL_PREFIX!r} (it is what identifies "
                                "the knob in Blender's shader editor)"})
        elif isinstance(node, ast.Call):
            # links.new(p_x.outputs[...], <consumer socket>)
            if isinstance(node.func, ast.Attribute) and node.func.attr == "new" and node.args:
                root, attrs = _chain_root_and_attrs(node.args[0])
                if root and root.startswith(PARAM_VAR_PREFIX) and "outputs" in attrs:
                    linked.add(root)
    return created, labeled, linked, violations


def _check_main_params(tree: ast.Module, code: str,
                       shader_fn: ast.FunctionDef | None) -> tuple[list[dict], list[dict], int]:
    """Check that main_params assigns literals to labeled, connected control nodes."""
    violations: list[dict] = []
    warnings: list[dict] = []
    defs = [n for n in ast.walk(tree)
            if isinstance(n, ast.FunctionDef) and n.name == "main_params"]
    created, labeled, linked, pv = _scan_param_nodes(tree)
    violations += pv
    if not defs:
        violations.append({"code": "main_params_missing", "detail":
            "no `def main_params():` found. Expose the material's semantic controls as "
            "labeled parameter nodes (p_* = nodes.new(\"ShaderNodeValue\"/\"ShaderNodeRGB\"/"
            "\"ShaderNodeCombineXYZ\"), .label = \"PARAM ...\", wired via links.new), and "
            "declare their values in a main_params() closure defined inside "
            "shader_material and called as its last statement"})
        return violations, warnings, 0
    if len(defs) > 1:
        violations.append({"code": "main_params_duplicate",
                           "detail": f"{len(defs)} definitions of main_params — exactly one allowed"})
    fn = defs[0]
    a = fn.args
    if a.args or a.vararg or a.kwarg or a.kwonlyargs or a.posonlyargs:
        violations.append({"code": "main_params_signature", "detail":
            "main_params must take no arguments: define it INSIDE shader_material, "
            "closing over the p_* node variables"})
    if shader_fn is not None and not any(n is fn for n in ast.walk(shader_fn)):
        violations.append({"code": "main_params_not_closure", "detail":
            "main_params must be defined INSIDE shader_material (a closure over the "
            "p_* node variables), so its socket references cannot go stale"})

    src_lines = code.splitlines()
    values_set: dict[str, int] = {}
    uncommented: list[int] = []
    body = fn.body
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
            and isinstance(body[0].value.value, str):
        body = body[1:]  # docstring
    for stmt in body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            tgt = stmt.targets[0]
            if isinstance(tgt, ast.Attribute) and tgt.attr == "default_value":
                root, attrs = _chain_root_and_attrs(tgt)
                if root is None or not root.startswith(PARAM_VAR_PREFIX) or root not in created:
                    violations.append({"code": "main_params_not_param_node", "detail":
                        f"line {stmt.lineno}: main_params may only set sockets of p_* "
                        "parameter nodes (created as p_x = nodes.new(\"ShaderNodeValue\" / "
                        "\"ShaderNodeRGB\" / \"ShaderNodeCombineXYZ\")) — route this value "
                        "through a labeled parameter node instead"})
                    continue
                side = PARAM_NODE_TYPES.get(created[root])
                if side and side not in attrs:
                    violations.append({"code": "main_params_wrong_socket", "detail":
                        f"line {stmt.lineno}: {root} is a {created[root]} — set its value via "
                        f"`.{side}[...]` (Value/RGB constants live on the output socket; "
                        "CombineXYZ components are the X/Y/Z input sockets)"})
                    continue
                if _is_plain_literal(stmt.value):
                    values_set[root] = values_set.get(root, 0) + 1
                    line = src_lines[stmt.lineno - 1] if stmt.lineno - 1 < len(src_lines) else ""
                    if "#" not in line:
                        uncommented.append(stmt.lineno)
                else:
                    violations.append({"code": "main_params_nonliteral", "detail":
                        f"line {stmt.lineno}: default_value inside main_params must be a plain "
                        "numeric literal or tuple of them — a variable or arithmetic expression "
                        "here is invisible to diff-opt write-back, which defeats the block"})
                continue
            if isinstance(tgt, ast.Name):
                continue  # local alias
        violations.append({"code": "main_params_impure", "detail":
            f"line {stmt.lineno}: only `p_x...default_value = <plain literal>` assignments "
            "belong in main_params — no loops, conditionals, calls, or other statements"})

    n_params = len(values_set)
    # Assign all three XYZ sockets so each has a writable source location.
    _REQUIRED_SOCKETS = {"ShaderNodeValue": 1, "ShaderNodeRGB": 1,
                         "ShaderNodeCombineXYZ": 3}
    for var in sorted(created):
        if created[var] not in PARAM_NODE_TYPES:
            continue
        need = _REQUIRED_SOCKETS.get(created[var], 1)
        got = values_set.get(var, 0)
        if got == 0:
            violations.append({"code": "param_node_unset", "detail":
                f"parameter node {var} has no value declaration inside main_params — every "
                "param's value must live in the block (one editable place)"})
        elif got < need:
            violations.append({"code": "param_node_partial", "detail":
                f"parameter node {var} ({created[var]}) assigns {got} of {need} required "
                f"sockets inside main_params — every socket (X/Y/Z for CombineXYZ) must be "
                "declared there, or diff-opt cannot write the unassigned ones back"})
        if var not in labeled:
            violations.append({"code": "param_node_unlabeled", "detail":
                f"parameter node {var} needs `.label = \"{PARAM_LABEL_PREFIX}<name>\"` — the "
                "label is what identifies the knob in Blender's shader editor"})
        if var not in linked:
            violations.append({"code": "param_node_unlinked", "detail":
                f"parameter node {var} is never wired into the graph "
                f"(no links.new({var}.outputs[...], ...)) — an unconnected knob is a lie"})
    if n_params < MAIN_PARAMS_MIN:
        violations.append({"code": "main_params_too_few", "detail":
            f"{n_params} parameter node(s) declared in main_params; at least "
            f"{MAIN_PARAMS_MIN} required (typical materials expose 5-12)"})
    if n_params > MAIN_PARAMS_WARN_MAX:
        warnings.append({"code": "main_params_large", "detail":
            f"{n_params} main params — 'main' means the handful a person would tweak "
            f"first; consider trimming to <= {MAIN_PARAMS_WARN_MAX}"})
    if uncommented:
        warnings.append({"code": "main_params_uncommented", "detail":
            "main params should each carry a trailing `# comment` naming the semantic "
            f"control; missing on line(s) {uncommented}"})
    # The call must be the LAST statement of shader_material: values set there must
    # be what the graph actually uses (last write wins), or the block lies.
    if shader_fn is not None:
        last = _last_real_stmt(shader_fn.body)
        is_call = (isinstance(last, ast.Expr) and isinstance(last.value, ast.Call)
                   and isinstance(last.value.func, ast.Name)
                   and last.value.func.id == "main_params")
        if not is_call:
            violations.append({"code": "main_params_not_called_last", "detail":
                "the last statement of shader_material must be the `main_params()` call "
                "— it must run after the builder so its values win"})
    return violations, warnings, n_params


def _attr_chain(node: ast.Attribute) -> list[str]:
    parts: list[str] = []
    cur: ast.expr = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
    return list(reversed(parts))


def check_source(code: str) -> dict:
    violations: list[dict] = []
    warnings: list[dict] = []
    node_count = 0

    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return {
            "pass": False,
            "violations": [{"code": "parse_error", "detail": f"line {e.lineno}: {e.msg}"}],
            "warnings": [],
            "node_count": 0,
        }

    shader_fn = None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "shader_material":
            shader_fn = node
    if shader_fn is None:
        violations.append({"code": "missing_shader_material",
                           "detail": "no `def shader_material(material):` found"})
    else:
        a = shader_fn.args
        if len(a.args) != 1 or a.vararg or a.kwarg or a.kwonlyargs:
            violations.append({"code": "bad_signature",
                               "detail": "shader_material must take exactly one positional argument"})

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in ALLOWED_IMPORTS:
                    violations.append({"code": "forbidden_import",
                                       "detail": f"import {alias.name} (only bpy, math allowed)"})
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root not in ALLOWED_IMPORTS:
                violations.append({"code": "forbidden_import",
                                   "detail": f"from {node.module} import ... (only bpy, math allowed)"})
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
                violations.append({"code": "forbidden_call", "detail": f"{node.func.id}(...)"})
            if isinstance(node.func, ast.Attribute) and node.func.attr == "new":
                first = node.args[0] if node.args else None
                is_str = isinstance(first, ast.Constant) and isinstance(first.value, str)
                if is_str and first.value.startswith("ShaderNode"):
                    node_count += 1
                    if first.value not in NODE_WHITELIST:
                        violations.append({"code": "node_not_whitelisted",
                                           "detail": f"nodes.new({first.value!r})"})
                else:
                    target = node.func.value
                    is_nodes = (isinstance(target, ast.Name) and target.id == "nodes") or \
                               (isinstance(target, ast.Attribute) and target.attr == "nodes")
                    if is_nodes:
                        violations.append({"code": "nodes_new_not_literal",
                                           "detail": f"line {node.lineno}: nodes.new must be called "
                                                     "with a ShaderNode string literal"})
        elif isinstance(node, ast.Attribute):
            chain = _attr_chain(node)
            if len(chain) >= 2 and chain[0] == "bpy" and chain[1] in FORBIDDEN_BPY_ATTRS:
                violations.append({"code": "forbidden_attribute",
                                   "detail": f"line {node.lineno}: bpy.{chain[1]} access is not allowed "
                                             "in shader code"})

    pv, pw, n_params = _check_main_params(tree, code, shader_fn)
    violations += pv
    warnings += pw

    # De-duplicate identical findings (ast.walk visits nested Attribute nodes repeatedly).
    seen: set[tuple] = set()
    violations = [v for v in violations
                  if (key := (v["code"], v["detail"])) not in seen and not seen.add(key)]

    if node_count > NODE_BUDGET_WARN:
        warnings.append({"code": "node_budget",
                         "detail": f"{node_count} nodes exceeds the ~{NODE_BUDGET_WARN} soft budget"})

    return {"pass": not violations, "violations": violations, "warnings": warnings,
            "node_count": node_count, "main_params_count": n_params}


def reference_stddev(reference: str | Path) -> float:
    """Compute grayscale contrast for the shared render eligibility check."""
    from PIL import Image, ImageStat

    return ImageStat.Stat(
        Image.open(reference).convert("L").resize((192, 192))).stddev[0]


def render_stddev(render_png: str | Path) -> float:
    """Grayscale stddev of a candidate render at its NATIVE resolution — again the
    incumbent scorer's preprocessing (no resize, no antialias)."""
    from PIL import Image, ImageStat

    return ImageStat.Stat(Image.open(render_png).convert("L")).stddev[0]


def degeneracy_threshold(ref_std: float | None) -> float:
    """The adaptive floor a render must clear: an absolute floor that catches
    all-black/white output, raised to a fraction of the reference's own stddev when
    that is known, so legitimately smooth materials (plain steel) are not flagged."""
    if ref_std is None:
        return DEGENERATE_ABS_FLOOR
    return max(DEGENERATE_ABS_FLOOR, DEGENERATE_REF_FRACTION * ref_std)


def evaluate_degeneracy(ref_std: float | None, render_std: float) -> dict:
    """Compare unrounded contrast values for both refinement and scoring."""
    threshold = degeneracy_threshold(ref_std)
    return {"reference_std": None if ref_std is None else round(ref_std, 3),
            "render_std": round(render_std, 3),
            "degenerate_threshold": round(threshold, 3),
            "degenerate": render_std < threshold,
            "eligible": not (render_std < threshold)}


def check_render(code: str, render_out: str | None, ref_std: float | None = None) -> dict:
    """Render the shader and flag degenerate (near-uniform) output.

    A render is degenerate only if it is far flatter than the material warrants:
    below a low absolute floor (catches all-black/white), OR — when the reference's
    own grayscale stddev is known — below a fraction of it. This avoids false-
    positives on legitimately smooth materials (e.g. plain steel, whose reference
    itself has very low stddev).
    """
    from PIL import Image, ImageStat

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import render_videoneu
    import videoneu_rig

    result: dict = {"attempted": True, "ok": False, "degenerate": None, "std": None, "image_path": None}
    try:
        opts = videoneu_rig.scene_opts(resolution=RENDER_CHECK_SIZE, samples=RENDER_CHECK_SAMPLES,
                                       seed=int(os.environ.get("MA_SEED", "7")),
                                       device=os.environ.get("MA_DEVICE", "GPU"))
        png = render_videoneu.render_shader_multilight(code, opts=opts, only_index=0)[0][1]
    except Exception as e:  # surfaced as a violation by the caller
        result["error"] = f"{type(e).__name__}: {e}"
        return result
    result["ok"] = True
    img = Image.open(io.BytesIO(png)).convert("L")
    std = ImageStat.Stat(img).stddev[0]
    result["std"] = round(std, 3)
    verdict = evaluate_degeneracy(ref_std, std)
    result["degenerate"] = verdict["degenerate"]
    result["degenerate_threshold"] = verdict["degenerate_threshold"]
    if render_out:
        out = Path(render_out).resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(png)
        result["image_path"] = str(out)
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("shader", help="Path to shader .py")
    ap.add_argument("--no-render", action="store_true", help="Skip the render/degeneracy stage")
    ap.add_argument("--render-out", default=None, help="Save the check render PNG here")
    ap.add_argument("-o", "--output", default=None, help="Write the JSON report to this path")
    args = ap.parse_args()

    code = Path(args.shader).read_text()
    report = check_source(code)

    if args.no_render or not report["pass"]:
        report["render"] = {"attempted": False, "ok": None, "degenerate": None,
                            "std": None, "image_path": None}
    else:
        render = check_render(code, args.render_out)
        report["render"] = render
        if not render["ok"]:
            report["violations"].append({"code": "render_error",
                                         "detail": render.get("error", "render failed")})
        elif render["degenerate"]:
            report["violations"].append({"code": "degenerate_render",
                                         "detail": f"grayscale stddev {render['std']} < "
                                                   f"{render['degenerate_threshold']} (near-uniform image)"})
        report["pass"] = not report["violations"]

    text = json.dumps(report, indent=2)
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n")
    print(text)
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
