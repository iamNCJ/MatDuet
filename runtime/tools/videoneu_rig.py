"""VideoNeuMat capture geometry, illumination and calibration for Cycles.

The protocol, for an 81-frame clip:

  Phase 1, frames 0-39   camera fixed frontal at (0, 0, 6), horizontal FOV 37;
                         the light orbits z=6 at radius 4, theta = 2*pi*i/39.
  Phase 2, frames 40-80  light fixed co-located overhead at (0, 0, 6);
                         the camera orbits at radius 4, height 6, FOV 30.
"""

from __future__ import annotations

import math
import sys
import os
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np

GT_TOTAL_FRAMES = 81                       # every released gt clip
GT_PHASE1_FRAMES = GT_TOTAL_FRAMES // 2    # 40: frames 0-39 are the light orbit


@dataclass(frozen=True)
class Rig:
    """Reference geometry. Heights come from the reference's `camera_height + 2`
    and `lightgeight * 2 + 2`, both 6."""

    base_size: float = 4.0          # one texture tile spans base_size^2 at z=0
    tiles: int = 3                  # tiles per axis (reference: 3x3 instances)
    camera_radius: float = 4.0      # phase-2 orbit radius
    camera_z: float = 6.0           # camera height, both phases
    light_radius: float = 4.0       # phase-1 orbit radius (= camera_radius)
    light_z: float = 6.0            # light height, both phases
    light_size: float = 0.25        # reference emitter is a sphere of this radius
    fov_light_phase: float = 37.0   # horizontal FOV in degrees, phase 1
    fov_view_phase: float = 30.0    # horizontal FOV in degrees, phase 2
    up: tuple = (0.0, 1.0, 0.0)

    @property
    def ref_distance(self) -> float:
        """Distance the light intensity is normalised to (reference: base_distance)."""
        return self.light_z


@dataclass(frozen=True)
class SceneOpts:
    """Everything about *how* to render that is not the rig itself."""

    resolution: int = 512
    device: str = "GPU"             # Cycles compute device
    samples: int = 64
    seed: int = 7
    clamp: float = 2.0              # reference integrator: radiance_clamp 2 (0 = off)
    denoise: bool = True
    # OpenImageDenoise defaults to running on the CPU, once per frame, with the
    # ACCURATE prefilter. At 512px/32spp that costs more wall clock than the path
    # tracing it is cleaning up: the GPU coasts at ~2% while the denoise saturates
    # every core. Putting it on the GPU is what makes the render GPU-bound rather
    # than nominally-GPU. Falls back to CPU if no compute device is available.
    denoise_gpu: bool = True
    flip_v: bool = False            # v-flip UVs to match the reference base mesh

    # Simple subdivision preserves the plane's UV bounds. Use displacement
    # for large features and bump mapping for details below the dicing rate.
    dicing_rate: float = 1.0        # Cycles micropolygon target, in pixels
    max_subdivisions: int = 12
    displacement_method: str = "BOTH"
    # Keep the Cycles session, device, BVH and shader data alive across the light/view
    # loop. This cache is process-local: it speeds repeated renders of one built scene,
    # but cannot survive a new Python/bpy process. Kept last for positional compatibility.
    persistent_data: bool = True


# Light power (W) that satisfies the reference's calibration -- a flat 0.2-albedo
# Lambertian plane under the overhead light reads 0.2 linear at frame centre. Keyed
# by the settings that actually move it, so a changed rig recalibrates rather than
# silently reusing a stale number. Analytically a Blender point light gives
# irradiance P/(4*pi*d^2) and Lambertian radiance albedo*E/pi, so the answer is
# 4*pi^2*d^2 = 1421.2 W at d=6; the measured values absorb light radius and clamping.
_CALIBRATED_ENERGY: dict[tuple, float] = {
    # (engine, light_z, light_size, camera_z, fov_light_phase, clamp) -> watts
    ("CYCLES", 6.0, 0.25, 6.0, 37.0, 2.0): 1424.89,
}


def _energy_key(rig: Rig, opts: SceneOpts) -> tuple:
    return ("CYCLES", rig.light_z, rig.light_size, rig.camera_z,
            rig.fov_light_phase, opts.clamp)


# ---------------------------------------------------------------------------
# Light schedule (pure data)
# ---------------------------------------------------------------------------


def phase1_theta(frame: int, phase1_frames: int = GT_PHASE1_FRAMES) -> float:
    """Light azimuth (radians) at phase-1 frame index. Reference: t = i/(n-1), theta = 2*pi*t."""
    if phase1_frames <= 1:
        return 0.0
    return 2.0 * math.pi * frame / (phase1_frames - 1)


def light_at(rig: Rig, theta: float) -> tuple[tuple[float, float, float], float]:
    """Light position at azimuth `theta`, and the energy scale that holds centre
    irradiance constant (reference: intensity *= (actual_distance/base_distance)^2)."""
    location = (rig.light_radius * math.cos(theta),
                rig.light_radius * math.sin(theta),
                rig.light_z)
    distance = math.sqrt(sum(c * c for c in location))
    return location, (distance / rig.ref_distance) ** 2


def phase1_light_frames(num_lights: int,
                        phase1_frames: int = GT_PHASE1_FRAMES) -> list[int]:
    """`num_lights` frame indices spread evenly over the light orbit.

    The last phase-1 frame repeats the first (theta spans [0, 2pi] inclusive), so
    candidates come from [0, phase1_frames-1) to avoid handing back a duplicate.
    """
    if num_lights < 1:
        raise ValueError("num_lights must be >= 1")
    span = phase1_frames - 1                      # frame `span` == frame 0
    if num_lights > span:
        raise ValueError(f"num_lights {num_lights} exceeds the {span} distinct phase-1 lights")
    return [int(math.floor(span * k / num_lights + 0.5)) for k in range(num_lights)]


def phase1_lights(rig: Rig, num_lights: int = 6,
                  phase1_frames: int = GT_PHASE1_FRAMES) -> list[dict]:
    """The known-light reference set: `num_lights` frontal views under distinct lights.

    Every entry shares one camera (phase 1 never moves it) and one energy scale (the
    light never changes distance), so a renderer only has to move the light.
    """
    states = []
    for index, frame in enumerate(phase1_light_frames(num_lights, phase1_frames)):
        theta = phase1_theta(frame, phase1_frames)
        location, energy_scale = light_at(rig, theta)
        states.append({
            "index": index,
            "frame": frame,
            "theta_deg": math.degrees(theta),
            "location": location,
            "energy_scale": energy_scale,
            "camera": (0.0, 0.0, rig.camera_z),
            "fov": rig.fov_light_phase,
        })
    return states


def phase2_view_frames(num_views: int, total_frames: int = GT_TOTAL_FRAMES,
                       phase1_frames: int = GT_PHASE1_FRAMES) -> list[int]:
    """`num_views` frame indices spread evenly over the phase-2 camera orbit.

    Absolute indices into the 81-frame gt clip, so they can be cut straight out of a
    released mp4. Like phase 1 the orbit closes on itself (the last view repeats the
    first), so candidates stop one short of the end.
    """
    if num_views < 1:
        raise ValueError("num_views must be >= 1")
    span = total_frames - phase1_frames - 1       # last view == first view
    if num_views > span:
        raise ValueError(f"num_views {num_views} exceeds the {span} distinct phase-2 views")
    return [phase1_frames + int(math.floor(span * k / num_views + 0.5))
            for k in range(num_views)]


def phase2_views(rig: Rig, num_views: int = 6, total_frames: int = GT_TOTAL_FRAMES,
                 phase1_frames: int = GT_PHASE1_FRAMES) -> list[dict]:
    """The multi-view reference set: `num_views` camera positions, light co-located.

    Phase 1 pins the camera and moves the light, which constrains the BRDF but shows
    the surface from one direction only — relief and a painted-on imitation of relief
    look identical there. Phase 2 is the complement: it moves the CAMERA with the light
    fixed overhead, so parallax, self-occlusion and silhouette break-up appear, and
    those are the only cues that separate real height from a shading trick.

    Note the differences from phase1_lights(): every entry has its own camera, and the
    phase uses a different FOV, so a renderer cannot batch these the way it batches
    lights — each view is a full camera change.
    """
    states = []
    for index, frame in enumerate(phase2_view_frames(num_views, total_frames, phase1_frames)):
        n_view = total_frames - phase1_frames
        t = (frame - phase1_frames) / (n_view - 1) if n_view > 1 else 0.0
        theta = 2.0 * math.pi * t
        states.append({
            "index": index,
            "frame": frame,
            "theta_deg": math.degrees(theta),
            "camera": (rig.camera_radius * math.cos(theta),
                       -rig.camera_radius * math.sin(theta),
                       rig.camera_z),
            "location": (0.0, 0.0, rig.light_z),
            "energy_scale": 1.0,
            "fov": rig.fov_view_phase,
        })
    return states


@contextmanager
def quiet_stdout():
    """Blender's C code writes render progress to fd 1; keep tool output parseable."""
    saved, devnull = os.dup(1), os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 1)
    try:
        yield
    finally:
        os.dup2(saved, 1)
        os.close(saved)
        os.close(devnull)


def look_at(origin, target, up):
    """World matrix for a Blender camera at `origin` aimed at `target` (looks -Z).

    Returns a `mathutils.Matrix` deliberately: assigning a nested list or a numpy
    array to `object.matrix_world` is accepted without error and then silently does
    nothing, so the object stays at the origin.
    """
    import bpy  # noqa: F401  — importing bpy is what puts mathutils on the path
    from mathutils import Matrix, Vector

    origin, target, up = Vector(origin), Vector(target), Vector(up)
    back = (origin - target).normalized()          # camera +Z points away from target
    right = up.cross(back)
    if right.length < 1e-8:                        # up parallel to view axis
        right = Vector((1.0, 0.0, 0.0))
    right.normalize()
    true_up = back.cross(right)
    return Matrix((
        (right.x, true_up.x, back.x, origin.x),
        (right.y, true_up.y, back.y, origin.y),
        (right.z, true_up.z, back.z, origin.z),
        (0.0, 0.0, 0.0, 1.0),
    ))


def _enable_gpu() -> str:
    """Turn on the first available Cycles GPU backend. Returns the backend name."""
    import bpy

    prefs = bpy.context.preferences.addons.get("cycles")
    if prefs is None:
        return "CPU"
    cprefs = prefs.preferences
    for backend in ("CUDA", "OPTIX", "HIP", "METAL", "ONEAPI"):
        try:
            devices = cprefs.get_devices_for_type(backend)
        except Exception:
            continue
        if not devices:
            continue
        cprefs.compute_device_type = backend
        for device in cprefs.devices:
            device.use = device.type == backend
        return backend
    return "CPU"


def build_scene(rig: Rig = Rig(), opts: SceneOpts = SceneOpts(), *,
                resolution: int | None = None):
    """Empty scene + tiled plane + camera + point light. Returns (scene, plane, cam, light)."""
    import bpy

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    res = int(opts.resolution if resolution is None else resolution)

    scene.render.engine = "CYCLES"
    scene.render.resolution_x = scene.render.resolution_y = res
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = False
    scene.render.image_settings.color_mode = "RGB"
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"

    scene.render.use_persistent_data = bool(opts.persistent_data)
    scene.cycles.samples = int(opts.samples)
    scene.cycles.seed = int(opts.seed)
    scene.cycles.use_animated_seed = False
    scene.cycles.max_bounces = 4               # reference integrator: max_depth 4
    if opts.clamp > 0:                         # reference: radiance_clamp 2
        scene.cycles.sample_clamp_direct = opts.clamp
        scene.cycles.sample_clamp_indirect = opts.clamp
    scene.cycles.use_denoising = opts.denoise
    _backend = _enable_gpu() if opts.device == "GPU" else "CPU"
    scene.cycles.device = "GPU" if opts.device == "GPU" and _backend != "CPU" else "CPU"
    if scene.cycles.device == "CPU" and opts.device == "GPU":
        print("MA_RENDER_DEVICE=CPU  (GPU requested but unavailable -- renders will "
              "be far slower; results are still valid but not comparable on time)",
              file=sys.stderr, flush=True)
    else:
        print(f"MA_RENDER_DEVICE={scene.cycles.device}:{_backend}",
              file=sys.stderr, flush=True)
    if opts.denoise and hasattr(scene.cycles, "denoising_use_gpu"):
        scene.cycles.denoising_use_gpu = bool(opts.denoise_gpu) and scene.cycles.device == "GPU"

    # Plane: a single quad spanning tiles x tiles copies of the material, with the
    # centre tile at UV [0,1]^2 so it frames exactly like the reference's centre
    # instance. Built without bpy.ops (headless-safe), following diff-bpy.
    half = rig.base_size * rig.tiles / 2.0
    mesh = bpy.data.meshes.new("videoneu_plane")
    mesh.from_pydata(
        [(-half, -half, 0.0), (half, -half, 0.0), (half, half, 0.0), (-half, half, 0.0)],
        [], [(0, 1, 2, 3)],
    )
    mesh.update()
    uv = mesh.uv_layers.new(name="UVMap")
    for loop in mesh.loops:
        co = mesh.vertices[loop.vertex_index].co
        u = co.x / rig.base_size + 0.5
        v = co.y / rig.base_size + 0.5
        uv.data[loop.index].uv = (u, 1.0 - v if opts.flip_v else v)
    plane = bpy.data.objects.new("videoneu_plane", mesh)
    scene.collection.objects.link(plane)

    # Adaptive subdivision keeps detail proportional to the projected surface area.
    mod = plane.modifiers.new("Subdivision", "SUBSURF")
    mod.subdivision_type = "SIMPLE"
    mod.use_adaptive_subdivision = True
    mod.adaptive_space = "PIXEL"
    scene.cycles.dicing_rate = float(opts.dicing_rate)
    scene.cycles.max_subdivisions = int(opts.max_subdivisions)

    cam_data = bpy.data.cameras.new("videoneu_cam")
    cam_data.type = "PERSP"
    cam_data.sensor_fit = "HORIZONTAL"             # reference sets sensor.x_fov
    cam_data.angle_x = math.radians(rig.fov_light_phase)
    cam = bpy.data.objects.new("videoneu_cam", cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam

    # The reference emitter is a sphere of radius 0.25 -> a point light of that radius.
    light_data = bpy.data.lights.new("videoneu_light", type="POINT")
    light_data.shadow_soft_size = rig.light_size
    light = bpy.data.objects.new("videoneu_light", light_data)
    scene.collection.objects.link(light)
    light.visible_camera = False                   # reference: hide_emitters=True
    return scene, plane, cam, light


def set_state(rig: Rig, cam, light, state: dict, base_energy: float) -> None:
    """Aim the camera and place the light for one trajectory/`phase1_lights` entry."""
    cam.matrix_world = look_at(state["camera"], (0.0, 0.0, 0.0), rig.up)
    cam.data.angle_x = math.radians(state["fov"])
    light.location = state["location"] if "location" in state else state["light"]
    light.data.energy = base_energy * state["energy_scale"]


def scene_opts(**kwargs) -> SceneOpts:
    """Apply the process-local Cycles cache setting to the capture rig."""
    env: dict = {}
    persistent = os.environ.get("MA_PERSISTENT_DATA")
    if persistent is not None and "persistent_data" not in kwargs:
        env["persistent_data"] = persistent.strip().lower() not in ("", "0", "false", "no")
    return SceneOpts(**{**kwargs, **env})


def apply_displacement_method(plane, opts: SceneOpts = SceneOpts()) -> None:
    """Enable displacement on the shader material assigned to the capture plane."""
    for slot_material in plane.data.materials:
        if slot_material is not None and hasattr(slot_material, "displacement_method"):
            slot_material.displacement_method = opts.displacement_method


def assign(plane, material, opts: SceneOpts = SceneOpts()) -> None:
    """Attach the material and set how its Displacement output is interpreted.

    displacement_method lives on the MATERIAL, not the scene, so it has to be set
    here rather than in build_scene — a shader that wires Displacement gets bump-only
    shading and no geometry unless this says otherwise, which fails silently and looks
    like the shader not working.
    """
    plane.data.materials.clear()
    plane.data.materials.append(material)
    if hasattr(material, "displacement_method"):
        material.displacement_method = opts.displacement_method


def flat_material(albedo: float = 0.2):
    """Reference calibration target: Lambertian, roughness 1, metallic 0."""
    import bpy

    mat = bpy.data.materials.new("videoneu_calibration")
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfDiffuse")
    bsdf.inputs["Color"].default_value = (albedo, albedo, albedo, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.0
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


# ---------------------------------------------------------------------------
# Render / calibrate
# ---------------------------------------------------------------------------


def render_to_png(scene, path) -> None:
    import bpy

    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_depth = "8"
    scene.render.use_file_extension = False
    scene.render.filepath = str(path)
    with quiet_stdout():
        bpy.ops.render.render(write_still=True)


def render_to_linear(scene, resolution: int) -> np.ndarray:
    """Render to EXR and read it back as linear RGB (H, W, 3), row 0 = bottom."""
    import bpy

    path = Path(tempfile.gettempdir()) / f"videoneu_probe_{os.getpid()}.exr"
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "32"
    scene.render.use_file_extension = False
    scene.render.filepath = str(path)
    with quiet_stdout():
        bpy.ops.render.render(write_still=True)
    image = bpy.data.images.load(str(path), check_existing=False)
    try:
        pixels = np.array(image.pixels[:], dtype=np.float32).reshape(resolution, resolution, 4)
    finally:
        bpy.data.images.remove(image)
        path.unlink(missing_ok=True)
    return pixels[..., :3]


def calibrate_light_energy(rig: Rig = Rig(), opts: SceneOpts = SceneOpts(), *,
                           albedo: float = 0.2, resolution: int = 256) -> float:
    """Solve for the energy making a flat `albedo` plane read `albedo` at frame centre.

    This is the reference's `calibrate_light_intensity`: it normalises away the
    renderer's units so a Lambertian surface reproduces its own albedo under the
    overhead light, which is what makes our absolute levels comparable to the gt clips.
    """
    scene, plane, cam, light = build_scene(rig, opts, resolution=resolution)
    assign(plane, flat_material(albedo))
    probe = 1000.0
    cam.matrix_world = look_at((0.0, 0.0, rig.camera_z), (0.0, 0.0, 0.0), rig.up)
    cam.data.angle_x = math.radians(rig.fov_light_phase)
    light.location = (0.0, 0.0, rig.light_z)
    light.data.energy = probe

    linear = render_to_linear(scene, resolution)
    patch = max(4, resolution // 32)
    start = resolution // 2 - patch // 2
    measured = float(linear[start:start + patch, start:start + patch].mean())
    if measured <= 1e-6:
        raise RuntimeError(f"Light calibration failed: centre reads {measured:.3g} (expected > 0)")
    return probe * albedo / measured


def light_energy(rig: Rig = Rig(), opts: SceneOpts = SceneOpts()) -> tuple[float, bool]:
    """Return the calibrated power in watts and whether a fresh measurement was needed."""
    known = _CALIBRATED_ENERGY.get(_energy_key(rig, opts))
    if known is not None:
        return known, False
    return calibrate_light_energy(rig, opts), True
