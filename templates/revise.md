Round {round} of up to 6 in a writer/validator loop. A validator scored the
previous round and listed what is wrong. Your job this round: fix AS MANY of those
issues as you can — several, not one — and leave a better shader. Then END YOUR TURN.

{input_guidance}

1. BUDGET. Run `date +%s` now, call it T0, and re-read the clock at every checkpoint
   below (an LLM cannot feel elapsed time — measure it). HARD LIMIT: at 45 minutes this
   round's agent phase is cut off mid-thought. Whatever is in /task/output/shader.py at
   that instant is still rendered and scored, and the loop does continue — but every
   edit you had in flight is lost, unreviewed, and this material forfeits a whole round
   of progress. Never approach it. Target ~20 min; at T0+25 min stop everything, confirm
   /task/output/shader.py renders, and end your turn. Ending early with two issues
   fixed beats being cut off with five in flight.
2. SNAPSHOT + SCRATCH.
   cp /task/output/shader.py /task/output/shader_prev.py
   cp /task/output/shader.py /task/output/work.py
   rm -f /task/output/cand_*.py /task/output/cand_*.png
   (cand_* files from an earlier round are stale — never read them.)
   **/task/output/shader.py is the file that gets scored. Do ALL editing in work.py.
   The only write to shader.py this round is `cp /task/output/work.py
   /task/output/shader.py`, done only after work.py has rendered cleanly — one atomic
   swap, so shader.py holds a known-good shader at every instant, including if this
   round is cut off mid-merge. Never leave shader.py half-edited.**
3. READ **/task/output/verdict.md**. If it says ACCEPT, end your turn now. If it says
   INVALID, fix the contract violation in work.py, verify it renders, swap it in, end
   your turn.
   Its **"Your previous rounds" table** is the only thing you know about earlier rounds
   — you have no transcript from them — and every round's exact source is on disk at
   /task/output/history/round_N.py. Use it two ways. (a) If the table says you inherited
   a shader WORSE than an earlier round, settle that before anything else: diff work.py
   against that round's source, then either restore it wholesale or re-apply only the
   later changes that helped. Do not start a round's edits on a shader you already know
   is beaten by one sitting on disk. (b) Read the "most important fix" column down the
   rounds: if the same complaint has come back three rounds running, what you have been
   doing is not touching it, and doing more of it this round will not either — change
   the kind of fix, not its magnitude.
   Build a TODO list from the visual critique. Read Structure, Alignment, Color/tone,
   Lighting/material response and Relief reality (views) for concrete edits. Preserve
   what is already correct. Use Single most important fix to prioritize an edit and
   Family match to decide whether step 5 applies. If the critic was unavailable, use
   your own comparison of the renders and references along with the numerical diagnostics.
   Order your list by expected LPIPS impact: structure/scale first, then tone, then
   fine detail.
4. BASELINE. Render+measure work.py once now, so every comparison this round uses YOUR
   numbers on YOUR render settings rather than the validator's.
5. If the **Family match** heading says "No", the base pattern generator is wrong: replace
   it in work.py yourself, FIRST and alone — everything else is downstream of it — then
   render+measure. If it renders cleanly, swap it into shader.py before fanning out
   (a wrong family cannot be tuned away, so accept it even if LPIPS has not improved
   yet — EXCEPT on the final round, where you never swap in something that measures
   worse).
6. FAN OUT — code edits only, NO rendering in subagents. Group the remaining TODOs by
   node-graph region, not by critique section:
     A - pattern generator + texture coordinate/mapping
     B - color ramps / mix / palette
     C - detail noise + bump/height chain + BSDF roughness/metallic
   (the bump/height chain belongs to C only, even when Structure also mentions relief.)
   For each nonempty group, prepare its own copy (`cp /task/output/work.py
   /task/output/cand_A.py`, B and C likewise). Launch one worker per group concurrently
   using the writer's delegation tool (Agent/Task in Claude Code or spawn_agent in Codex).
   If delegation is unavailable, use the serial fallback below. Start no worker after
   T0+15 min. Give each worker this brief VERBATIM, substituting its own letter, its
   own issue list, and the matching critique sentences:
   ---8<--- verbatim subagent brief ---8<---
   You are fixing ONE region of a procedural Blender shader (Python that builds a bpy
   node graph). Work ONLY on /task/output/cand_A.py.
   First run: cp /task/output/cand_A.py /tmp/cand_A.orig.py
   Reference images, for looking at only: /task/refset/light_0.png .. light_5.png (same material, six different light positions) and view_0..5.png (oblique)
   {input_guidance}
   Issues you must fix (nothing else): <this group's TODO items>
   Validator critique excerpt: <the matching critique sentences>
   Must not regress: <the critique's "already correct" list>
   HARD RULES. Do NOT write /task/output/shader.py or /task/output/work.py — they
   belong to the lead and writing either is a hard failure of your task. Do NOT run
   any render, any measure, or shader_diff_opt.py: the lead does all rendering, and a
   render started by you steals CPU from every other job on this host. Do NOT create
   or modify a module-level LIGHT dict. Do NOT rename existing nodes, delete nodes
   another region may link to, or rewrite the file wholesale — surgical edits only.
   Shader contract: raw bpy nodes only (nodes.new("ShaderNode...") string literals, links.new, inputs[...].default_value); only bpy+math imports; no bpy.ops/context/data; procedural only (no ShaderNodeTexImage); wire ShaderNodeOutputMaterial explicitly. A violation scores 0. MAIN PARAMS — parameter nodes (REQUIRED on this task, checked mechanically by contract_check.py): expose the material's semantic controls as PARAMETER NODES a person can drag live in Blender's shader editor. For each control: (1) create a dedicated input node bound to a `p_<name>` variable — ShaderNodeValue for a scalar, ShaderNodeRGB for a color, ShaderNodeCombineXYZ for a vector, e.g. `p_rough = nodes.new("ShaderNodeValue")` (direct nodes.new only, no helper functions); (2) label it `p_rough.label = "PARAM roughness"` (label MUST start with PARAM); (3) wire it into every socket it drives: `links.new(p_rough.outputs[0], principled.inputs["Roughness"])` — one param may feed several sockets (e.g. one RGB tinting two mix inputs). (4) Declare ALL param values in ONE function `def main_params():` defined INSIDE shader_material (a closure, no arguments), and make calling it the LAST statement of shader_material. One line per socket, each exactly `p_x.outputs[0].default_value = <plain numeric literal or tuple>` (CombineXYZ: set inputs["X"]/["Y"]/["Z"]) with a trailing `# comment` naming the control — NO variables, arithmetic, loops or conditionals in main_params. Minimum 3 parameter nodes, 5-12 typical: dominant palette colors, pattern scale/size, roughness/metallic levels, bump/displacement strength — whatever a person would tweak first for THIS material. These are real graph inputs: the automatic diff-opt polish optimizes and rewrites exactly these literals, and the shipped .blend exposes them as draggable knobs. Route value tweaks through main_params, never through literals buried in the builder.
   Before returning run:
     python /task/agentcode/tools/contract_check.py /task/output/cand_A.py --no-render
   and fix whatever it reports.
   Run `date +%s` when you start and stop 6 minutes later no matter what, returning
   whatever you have.
   Return ONLY: (a) `diff -u /tmp/cand_A.orig.py /task/output/cand_A.py`, and (b) one
   sentence per hunk naming the issue it fixes.
   ---8<--- end verbatim brief ---8<---
7. MERGE — you are the ONLY writer of work.py and of shader.py. Wait for the workers'
   diffs before merging. Re-read the clock immediately: if you are past T0+22 min, skip
   the merge entirely and go to step 8.
   Apply the returned diffs to work.py ONE HUNK AT A TIME, highest-impact first, and
   after each hunk render+measure work.py — one render per hunk, strictly sequential,
   NEVER two renders at once:
     - LPIPS not worse: keep the hunk, then `cp /task/output/work.py
       /task/output/shader.py` (atomic swap — shader.py is now improved and valid).
     - LPIPS worse, or it fails to render: revert THAT HUNK ONLY in work.py and move
       on. Never discard earlier accepted hunks over one bad port; restoring
       shader_prev.py is a last resort, not the remedy for a bad hunk.
   Port AT MOST 4 hunks and start no new render after T0+22 min — landing the best
   three beats attempting all seven. Every diff branched from the SAME work.py, so
   re-check each hunk against the file as it now stands: a link referencing a node
   another hunk removed is the likeliest way to break the graph.
8. FINISH — begin this by T0+25 min at the latest.
   a. `python /task/agentcode/tools/contract_check.py /task/output/work.py`
      (no --no-render — the static check cannot catch a broken node graph) plus one
      final render+measure of work.py.
   b. Both pass: `cp /task/output/work.py /task/output/shader.py`. Either fails: do NOT
      swap — shader.py still holds the last verified state. Only if shader.py itself
      will not render, restore shader_prev.py.
   c. Do NOT run shader_diff_opt.py — the validator diff-opt polishes your shader every
      round with better settings than you can run here.

Serial fallback (when delegation is unavailable): do the work yourself
for at most the 2 highest-priority groups, ~5 minutes each, and skip the rest — one
render+measure per change, sequential, same T0+22 min porting stop and same T0+25 min
hard stop. Fixing fewer issues is the correct outcome; running past the clock is not.

Current shader: /task/output/shader.py   References (SIX images of ONE material, one per light): /task/refset/light_0.png .. light_5.png plus view_0.png .. view_5.png (oblique cameras, light overhead — the geometry check)
- You get SIX references of the same material, one per light position, all from one fixed head-on camera — /task/refset/light_0.png .. light_5.png, with the light orbiting at azimuth 0, 65, 120, 185, 240 and 305 degrees (0 = lit from the right, 90 = from the top of the frame). Use them: what changes between them is LIGHTING, what stays put is the MATERIAL. Shading that moves with the light is relief (bump/normal); a bright spot that slides across the surface is gloss (low roughness); a bright patch that stays put under every light is albedo. Build the full material — base color, Metallic, Roughness and Bump/Normal relief. Do NOT declare a module-level LIGHT dict: the capture rig places the light and any LIGHT you write is ignored. You are graded on the MEAN LPIPS across all six. REAL GEOMETRY IS ON for this task: the rig subdivides the plane adaptively (Cycles micropolygons) and the material's displacement_method is BOTH, so a ShaderNodeDisplacement (Height/Midlevel/Scale) wired into Material Output's Displacement socket MOVES the surface — real parallax, self-shadowing and silhouette break-up, not a shading trick. The observations follow the capture rig. Inspect relief, occlusion and silhouettes across the views to estimate surface geometry. Estimate the relief scale from the images (how far shadows travel between the six lights, how edges break up in the oblique views); one texture tile spans 4 world units, so millimetre-scale surface relief is roughly Scale 0.005-0.05 and chunky relief (deep weave, coarse bark) 0.05-0.3. Use Displacement for macro relief and keep Bump for detail finer than a pixel. You also get 6 OBLIQUE references /task/refset/view_0.png .. view_5.png — the camera orbits ~34 deg off-axis, light fixed overhead. They are scored as a SECONDARY mean LPIPS, reported in the verdict but NEVER part of the accept gate: relief painted on instead of displaced matches the six frontal lights and fails the views. CAUTION — the automatic diff-opt polish that runs after every round shades a FLAT plane: it sees your Displacement chain only as a bump-style shading approximation (valid near-frontal) and it never sees the oblique views at all. It is adopted only when it improves the six frontal lights, so it can move Displacement Height/Midlevel/Scale or Bump Strength somewhere geometrically wrong and still be kept. Treat the displacement/bump scalars you inherit at the start of a round with suspicion: check the verdict's view score trend, and if it worsened on a round where you did not touch geometry, re-derive those values from the references instead of tuning further from the polished ones.
- Tools (python /task/agentcode/tools/...) — always your own paths, never the
  shared /task/output/render.png:
  render_videoneu.py /task/output/work.py -o /task/output/work_lights/ --res 512 --samples 64 --seed 7   (renders light_0..5.png under the SAME six lights — add `--views 6` ONLY on passes where you changed relief/geometry (each view is one extra render))
  measure.py --multilight /task/refset --render-dir /task/output/work_lights     (MEAN LPIPS over the six, lower better; reports the secondary view score too when view renders exist)
  contract_check.py /task/output/work.py --no-render     (a violation scores 0)
- Renders are CPU-only in a 4-core container on a heavily shared host: run them ONE AT
  A TIME, never in parallel, and budget 6-8 render+measure passes for the whole round
  (1 baseline + at most 1 family replacement + at most 4 merge checks + 1 final).
- Aim to land 3+ issues. Prefer several moderate corrections over one extreme one —
  over-correcting a single axis makes the next round undo it.
- MAIN PARAMS: when a fix is a value change (a color, a scale, a roughness or relief strength), edit its line in main_params — or promote the value into a new labeled p_* parameter node wired into the graph — rather than scattering literals in the builder. Keep the block contract-clean: plain literals only, call stays last, every p_* node labeled and linked.
- VERIFY THE CRITIQUE WITH TOOLS before implementing it: the verdict's claims are checkable. Crop/zoom the reference vs your render at the named regions (PIL), render an amplified difference image, count repeats on crops, compare the lights it cites. A 15-line python script beats guessing; confirm at least the most important fix on pixels first, and push back on claims your crops disprove (note it in a comment).
- ACTION RECEIPT (required when the verdict names an action_id): before ending your turn, write /task/output/action_receipt.json — exactly {"schema_version": "action_receipt.v1", "acted_on_action_ids": [...], "rejected_action_ids": [...], "notes": "..."} — listing the verdict action_ids you actually implemented vs deliberately rejected. This is how the loop learns whether advice works: an honest receipt beats an optimistic one, and rejecting an action you disproved is a valid, recorded outcome.
- Acceptance: LPIPS <= 0.05. On the final round (round 6) never swap
  in a work.py that measures worse than what shader.py already holds.
- Always leave a valid /task/output/shader.py; the next round continues from it.
