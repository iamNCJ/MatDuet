"""Build a Blender material from a procedural shader on the capture plane."""

import math

import bpy


def apply_shader_code_to_plane(plane: bpy.types.Object, code: str) -> None:
    """Execute trusted shader code and assign the resulting material."""
    namespace = {"bpy": bpy, "math": math}
    exec(code, namespace)
    if "shader_material" not in namespace:
        raise ValueError("Shader code must define 'shader_material(material)'")
    mat = bpy.data.materials.new(name="Material")
    namespace["shader_material"](mat)
    plane.active_material = mat
