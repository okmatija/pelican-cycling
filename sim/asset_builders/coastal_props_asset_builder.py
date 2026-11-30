# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Headless Blender builder for 7 standalone MuJoCo coastal environment props.

Builds seven `.mjz`-ready MuJoCo asset bundles under `assets/coastal_props/`:
  - `fresh_mackerel`
  - `coastal_lighthouse`
  - `palm_tree`
  - `beach_umbrella`
  - `coastal_bench`
  - `pier_lamp`
  - `lifeguard_tower`

Run via:
  PYTHONDONTWRITEBYTECODE=1 /usr/bin/blender -b -P
  coastal_props_asset_builder.py
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
import math
import os
import sys

sys.dont_write_bytecode = True

_BMU_DIR = (
    "~/.gemini/config/plugins/robotics/"
    "skills/blender-creation/scripts"
)
if _BMU_DIR not in sys.path:
  sys.path.insert(0, _BMU_DIR)

import blender_mesh_utils as bmu  # pylint: disable=import-error,g-import-not-at-top
import bmesh  # pylint: disable=import-error,g-import-not-at-top
import bpy  # pylint: disable=import-error,g-import-not-at-top
import mathutils  # pylint: disable=import-error,g-import-not-at-top

_DEFAULT_ASSETS_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "assets", "coastal_props")
)

_ALL_PROP_NAMES = (
    "fresh_mackerel",
    "coastal_lighthouse",
    "palm_tree",
    "beach_umbrella",
    "coastal_bench",
    "pier_lamp",
    "lifeguard_tower",
)


@dataclass(frozen=True)
class TexturedMaterialSpec:
  """MJCF material backed by baked 4-channel PBR texture PNGs."""

  name: str
  tex_prefix: str
  emission: float = 0.0


@dataclass(frozen=True)
class ScalarMaterialSpec:
  """MJCF material with scalar optical properties (translucent glass / beacon)."""

  name: str
  rgba: tuple[float, float, float, float]
  roughness: float
  metallic: float = 0.0
  specular: float = 0.5
  emission: float = 0.0


@dataclass(frozen=True)
class VisualGeomSpec:
  """Visual mesh geom entry for `model.xml` (`group="2"`, zero mass)."""

  name: str
  mesh_name: str
  obj_filename: str
  material_name: str


@dataclass(frozen=True)
class CollisionGeomSpec:
  """Collision geom entry for `model.xml` (`group="3"`, carries mass)."""

  name: str
  geom_type: str  # "mesh" | "box" | "cylinder" | "capsule" | "sphere"
  mass_kg: float
  rgba: tuple[float, float, float, float] = (0.20, 0.75, 0.35, 0.45)
  mesh_name: str = ""
  obj_filename: str = ""
  pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
  quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
  size: tuple[float, ...] = ()
  friction: tuple[float, float, float] | None = None


@dataclass
class PropBuildSummary:
  """Recorded telemetry for one built prop bundle."""

  prop_name: str
  asset_dir: str
  dims_m: tuple[float, float, float]
  z_min_m: float
  total_mass_kg: float
  visual_tris: int
  visual_geoms: int
  collision_geoms: int
  textures: list[str] = field(default_factory=list)


class PbrShaderLibrary:
  """Builds Blender 5.0 procedural `Principled BSDF` shader graphs for baking."""

  @staticmethod
  def srgb_to_linear(
      rgb: tuple[float, float, float], alpha: float = 1.0
  ) -> tuple[float, float, float, float]:
    """Converts 8-bit `0..255` or `0..1` sRGB tuple into linear RGBA."""
    scale = 1.0 / 255.0 if max(rgb) > 1.001 else 1.0
    out: list[float] = []
    for ch in rgb:
      c = max(0.0, min(1.0, float(ch) * scale))
      if c <= 0.04045:
        out.append(c / 12.92)
      else:
        out.append(((c + 0.055) / 1.055) ** 2.4)
    return (out[0], out[1], out[2], max(0.0, min(1.0, float(alpha))))

  @staticmethod
  def _new_material(
      name: str,
  ) -> tuple[bpy.types.Material, bpy.types.NodeTree, bpy.types.Node]:
    """Creates a clean Blender material with Principled BSDF connected."""
    mat = bpy.data.materials.get(name)
    if mat is None:
      mat = bpy.data.materials.new(name)
    if mat.node_tree is None:
      mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out_node = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])
    mat["mujoco_authored_pbr"] = True
    return mat, nt, bsdf

  @classmethod
  def _make_mix_rgba(
      cls,
      nt: bpy.types.NodeTree,
      color_a: tuple[float, float, float],
      color_b: tuple[float, float, float],
  ) -> bpy.types.Node:
    """Creates a Blender 5.0 RGBA `ShaderNodeMix` node with linear endpoints."""
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.clamp_factor = True
    mix.inputs[6].default_value = cls.srgb_to_linear(color_a)
    mix.inputs[7].default_value = cls.srgb_to_linear(color_b)
    return mix

  @classmethod
  def make_noise_pbr(
      cls,
      name: str,
      color_a: tuple[float, float, float],
      color_b: tuple[float, float, float],
      *,
      roughness_range: tuple[float, float] = (0.50, 0.65),
      metallic: float = 0.0,
      scale_xyz: tuple[float, float, float] = (12.0, 12.0, 12.0),
      noise_detail: float = 5.0,
      noise_roughness: float = 0.6,
      bump_strength: float = 0.35,
      bump_distance_m: float = 0.002,
  ) -> bpy.types.Material:
    """General 3D procedural noise PBR material with anisotropic scaling."""
    mat, nt, bsdf = cls._new_material(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = scale_xyz
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])

    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 1.0
    noise.inputs["Detail"].default_value = noise_detail
    noise.inputs["Roughness"].default_value = noise_roughness
    nt.links.new(mp.outputs["Vector"], noise.inputs["Vector"])

    mix = cls._make_mix_rgba(nt, color_a, color_b)
    nt.links.new(noise.outputs["Factor"], mix.inputs[0])
    nt.links.new(mix.outputs[2], bsdf.inputs["Base Color"])

    rmap = nt.nodes.new("ShaderNodeMapRange")
    rmap.inputs["From Min"].default_value = 0.25
    rmap.inputs["From Max"].default_value = 0.75
    rmap.inputs["To Min"].default_value = roughness_range[0]
    rmap.inputs["To Max"].default_value = roughness_range[1]
    nt.links.new(noise.outputs["Factor"], rmap.inputs["Value"])
    nt.links.new(rmap.outputs["Result"], bsdf.inputs["Roughness"])

    bsdf.inputs["Metallic"].default_value = float(metallic)

    if bump_strength > 0.0:
      bump = nt.nodes.new("ShaderNodeBump")
      bump.inputs["Strength"].default_value = bump_strength
      bump.inputs["Distance"].default_value = bump_distance_m
      nt.links.new(noise.outputs["Factor"], bump.inputs["Height"])
      nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat

  @classmethod
  def make_wood_grain(
      cls,
      name: str,
      color_light: tuple[float, float, float],
      color_dark: tuple[float, float, float],
      *,
      grain_axis: str = "Z",
      grain_scale: float = 18.0,
      stretch: float = 0.14,
      roughness_range: tuple[float, float] = (0.58, 0.78),
      bump_strength: float = 0.35,
      bump_distance_m: float = 0.0025,
  ) -> bpy.types.Material:
    """Procedural directional coastal wood grain with rings and micro-fibers."""
    mat, nt, bsdf = cls._new_material(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    if grain_axis == "X":
      mp.inputs["Scale"].default_value = (stretch, 1.0, 1.0)
    elif grain_axis == "Y":
      mp.inputs["Scale"].default_value = (1.0, stretch, 1.0)
    else:
      mp.inputs["Scale"].default_value = (1.0, 1.0, stretch)
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])

    wave = nt.nodes.new("ShaderNodeTexWave")
    wave.wave_type = "RINGS"
    wave.rings_direction = grain_axis
    wave.inputs["Scale"].default_value = grain_scale * 0.28
    wave.inputs["Distortion"].default_value = 6.5
    wave.inputs["Detail"].default_value = 4.0
    nt.links.new(mp.outputs["Vector"], wave.inputs["Vector"])

    fine = nt.nodes.new("ShaderNodeTexNoise")
    fine.inputs["Scale"].default_value = grain_scale * 2.2
    fine.inputs["Detail"].default_value = 6.0
    fine.inputs["Roughness"].default_value = 0.65
    nt.links.new(mp.outputs["Vector"], fine.inputs["Vector"])

    blend_fac = nt.nodes.new("ShaderNodeMath")
    blend_fac.operation = "MULTIPLY_ADD"
    blend_fac.inputs[1].default_value = 0.62
    nt.links.new(wave.outputs["Factor"], blend_fac.inputs[0])
    blend_fine = nt.nodes.new("ShaderNodeMath")
    blend_fine.operation = "MULTIPLY"
    blend_fine.inputs[1].default_value = 0.38
    nt.links.new(fine.outputs["Factor"], blend_fine.inputs[0])
    nt.links.new(blend_fine.outputs["Value"], blend_fac.inputs[2])

    mix = cls._make_mix_rgba(nt, color_dark, color_light)
    nt.links.new(blend_fac.outputs["Value"], mix.inputs[0])
    nt.links.new(mix.outputs[2], bsdf.inputs["Base Color"])

    rmap = nt.nodes.new("ShaderNodeMapRange")
    rmap.inputs["From Min"].default_value = 0.15
    rmap.inputs["From Max"].default_value = 0.85
    rmap.inputs["To Min"].default_value = roughness_range[1]
    rmap.inputs["To Max"].default_value = roughness_range[0]
    nt.links.new(blend_fac.outputs["Value"], rmap.inputs["Value"])
    nt.links.new(rmap.outputs["Result"], bsdf.inputs["Roughness"])
    bsdf.inputs["Metallic"].default_value = 0.0

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = bump_strength
    bump.inputs["Distance"].default_value = bump_distance_m
    nt.links.new(blend_fac.outputs["Value"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat

  @classmethod
  def make_stone_masonry(
      cls,
      name: str,
      color_a: tuple[float, float, float],
      color_b: tuple[float, float, float],
      mortar_color: tuple[float, float, float],
      *,
      block_scale: float = 3.2,
  ) -> bpy.types.Material:
    """Coastal granite block masonry using Voronoi ashlar cells + grain bump."""
    mat, nt, bsdf = cls._new_material(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (1.0, 1.0, 2.2)
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])

    vor_edge = nt.nodes.new("ShaderNodeTexVoronoi")
    vor_edge.feature = "DISTANCE_TO_EDGE"
    vor_edge.inputs["Scale"].default_value = block_scale
    vor_edge.inputs["Randomness"].default_value = 0.45
    nt.links.new(mp.outputs["Vector"], vor_edge.inputs["Vector"])

    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = block_scale * 7.5
    noise.inputs["Detail"].default_value = 6.0
    nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])

    stone_mix = cls._make_mix_rgba(nt, color_a, color_b)
    nt.links.new(noise.outputs["Factor"], stone_mix.inputs[0])

    mortar_mask = nt.nodes.new("ShaderNodeMapRange")
    mortar_mask.clamp = True
    mortar_mask.inputs["From Min"].default_value = 0.025
    mortar_mask.inputs["From Max"].default_value = 0.075
    mortar_mask.inputs["To Min"].default_value = 0.0
    mortar_mask.inputs["To Max"].default_value = 1.0
    nt.links.new(vor_edge.outputs["Distance"], mortar_mask.inputs["Value"])

    final_mix = nt.nodes.new("ShaderNodeMix")
    final_mix.data_type = "RGBA"
    final_mix.inputs[6].default_value = cls.srgb_to_linear(mortar_color)
    nt.links.new(mortar_mask.outputs["Result"], final_mix.inputs[0])
    nt.links.new(stone_mix.outputs[2], final_mix.inputs[7])
    nt.links.new(final_mix.outputs[2], bsdf.inputs["Base Color"])

    bsdf.inputs["Roughness"].default_value = 0.86
    bsdf.inputs["Metallic"].default_value = 0.0

    h_add = nt.nodes.new("ShaderNodeMath")
    h_add.operation = "MULTIPLY_ADD"
    h_add.inputs[1].default_value = 0.72
    nt.links.new(mortar_mask.outputs["Result"], h_add.inputs[0])
    h_noise = nt.nodes.new("ShaderNodeMath")
    h_noise.operation = "MULTIPLY"
    h_noise.inputs[1].default_value = 0.28
    nt.links.new(noise.outputs["Factor"], h_noise.inputs[0])
    nt.links.new(h_noise.outputs["Value"], h_add.inputs[2])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.55
    bump.inputs["Distance"].default_value = 0.008
    nt.links.new(h_add.outputs["Value"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat

  @classmethod
  def make_canvas_weave(
      cls,
      name: str,
      color_a: tuple[float, float, float],
      color_b: tuple[float, float, float],
      *,
      weave_scale: float = 85.0,
      roughness: float = 0.84,
  ) -> bpy.types.Material:
    """Woven outdoor duck canvas with subtle cross-hatch micro-texture."""
    mat, nt, bsdf = cls._new_material(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")

    wave_x = nt.nodes.new("ShaderNodeTexWave")
    wave_x.wave_type = "BANDS"
    wave_x.bands_direction = "X"
    wave_x.inputs["Scale"].default_value = weave_scale
    nt.links.new(tc.outputs["Object"], wave_x.inputs["Vector"])

    wave_y = nt.nodes.new("ShaderNodeTexWave")
    wave_y.wave_type = "BANDS"
    wave_y.bands_direction = "Y"
    wave_y.inputs["Scale"].default_value = weave_scale
    nt.links.new(tc.outputs["Object"], wave_y.inputs["Vector"])

    weave_sum = nt.nodes.new("ShaderNodeMath")
    weave_sum.operation = "ADD"
    nt.links.new(wave_x.outputs["Factor"], weave_sum.inputs[0])
    nt.links.new(wave_y.outputs["Factor"], weave_sum.inputs[1])

    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 8.0
    noise.inputs["Detail"].default_value = 4.0
    nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])

    mix = cls._make_mix_rgba(nt, color_a, color_b)
    nt.links.new(noise.outputs["Factor"], mix.inputs[0])
    nt.links.new(mix.outputs[2], bsdf.inputs["Base Color"])

    bsdf.inputs["Roughness"].default_value = float(roughness)
    bsdf.inputs["Metallic"].default_value = 0.0

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.25
    bump.inputs["Distance"].default_value = 0.0012
    nt.links.new(weave_sum.outputs["Value"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat

  @classmethod
  def make_mackerel_skin(cls, name: str) -> bpy.types.Material:
    """Iridescent Pacific mackerel skin: tiger-striped turquoise back + metallic silver belly."""
    mat, nt, bsdf = cls._new_material(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Object"], sep.inputs["Vector"])

    # Height factor: 0 at ventral belly (z=0.005), 1 at dorsal crest (z=0.042)
    z_norm = nt.nodes.new("ShaderNodeMapRange")
    z_norm.clamp = True
    z_norm.inputs["From Min"].default_value = 0.010
    z_norm.inputs["From Max"].default_value = 0.041
    z_norm.inputs["To Min"].default_value = 0.0
    z_norm.inputs["To Max"].default_value = 1.0
    nt.links.new(sep.outputs["Z"], z_norm.inputs["Value"])

    # Base vertical iridescence ramp: silver belly -> seafoam -> turquoise -> deep marine blue
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    elems = ramp.color_ramp.elements
    elems[0].position = 0.0
    elems[0].color = cls.srgb_to_linear((230, 236, 242))
    elems[1].position = 0.48
    elems[1].color = cls.srgb_to_linear((162, 206, 212))
    e2 = elems.new(0.68)
    e2.color = cls.srgb_to_linear((42, 146, 152))
    e3 = elems.new(0.88)
    e3.color = cls.srgb_to_linear((18, 86, 124))
    nt.links.new(z_norm.outputs["Result"], ramp.inputs["Factor"])

    # Wavy dark navy-teal mackerel tiger stripes along X on upper dorsal back
    wave = nt.nodes.new("ShaderNodeTexWave")
    wave.wave_type = "BANDS"
    wave.bands_direction = "X"
    wave.wave_profile = "SIN"
    wave.inputs["Scale"].default_value = 16.0
    wave.inputs["Distortion"].default_value = 5.2
    wave.inputs["Detail"].default_value = 2.5
    nt.links.new(tc.outputs["Object"], wave.inputs["Vector"])

    stripe_sharp = nt.nodes.new("ShaderNodeMapRange")
    stripe_sharp.clamp = True
    stripe_sharp.inputs["From Min"].default_value = 0.56
    stripe_sharp.inputs["From Max"].default_value = 0.78
    stripe_sharp.inputs["To Min"].default_value = 0.0
    stripe_sharp.inputs["To Max"].default_value = 1.0
    nt.links.new(wave.outputs["Factor"], stripe_sharp.inputs["Value"])

    dorsal_mask = nt.nodes.new("ShaderNodeMapRange")
    dorsal_mask.clamp = True
    dorsal_mask.inputs["From Min"].default_value = 0.54
    dorsal_mask.inputs["From Max"].default_value = 0.76
    dorsal_mask.inputs["To Min"].default_value = 0.0
    dorsal_mask.inputs["To Max"].default_value = 0.88
    nt.links.new(z_norm.outputs["Result"], dorsal_mask.inputs["Value"])

    stripe_fac = nt.nodes.new("ShaderNodeMath")
    stripe_fac.operation = "MULTIPLY"
    nt.links.new(stripe_sharp.outputs["Result"], stripe_fac.inputs[0])
    nt.links.new(dorsal_mask.outputs["Result"], stripe_fac.inputs[1])

    stripe_mix = nt.nodes.new("ShaderNodeMix")
    stripe_mix.data_type = "RGBA"
    stripe_mix.inputs[7].default_value = cls.srgb_to_linear((10, 32, 54))
    nt.links.new(stripe_fac.outputs["Value"], stripe_mix.inputs[0])
    nt.links.new(ramp.outputs["Color"], stripe_mix.inputs[6])
    nt.links.new(stripe_mix.outputs[2], bsdf.inputs["Base Color"])

    # Metallic: high silver shimmer on belly/flanks (0.82), moderate iridescent sheen on back (0.38)
    metal_map = nt.nodes.new("ShaderNodeMapRange")
    metal_map.clamp = True
    metal_map.inputs["From Min"].default_value = 0.25
    metal_map.inputs["From Max"].default_value = 0.85
    metal_map.inputs["To Min"].default_value = 0.82
    metal_map.inputs["To Max"].default_value = 0.36
    nt.links.new(z_norm.outputs["Result"], metal_map.inputs["Value"])
    nt.links.new(metal_map.outputs["Result"], bsdf.inputs["Metallic"])

    # Wet glossy fresh fish roughness (0.14 on silver belly, 0.24 on dorsal stripes)
    rough_map = nt.nodes.new("ShaderNodeMapRange")
    rough_map.clamp = True
    rough_map.inputs["From Min"].default_value = 0.0
    rough_map.inputs["From Max"].default_value = 1.0
    rough_map.inputs["To Min"].default_value = 0.14
    rough_map.inputs["To Max"].default_value = 0.24
    nt.links.new(z_norm.outputs["Result"], rough_map.inputs["Value"])
    nt.links.new(rough_map.outputs["Result"], bsdf.inputs["Roughness"])

    # Fine overlapping fish-scale Voronoi bump
    scales = nt.nodes.new("ShaderNodeTexVoronoi")
    scales.inputs["Scale"].default_value = 260.0
    scales.inputs["Randomness"].default_value = 0.22
    nt.links.new(tc.outputs["Object"], scales.inputs["Vector"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.20
    bump.inputs["Distance"].default_value = 0.0004
    nt.links.new(scales.outputs["Distance"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat

  @classmethod
  def make_palm_bark(cls, name: str) -> bpy.types.Material:
    """Ringed fibrous California coastal palm bark shader."""
    mat, nt, bsdf = cls._new_material(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")

    # Annular bark ring bands along Z
    ring_wave = nt.nodes.new("ShaderNodeTexWave")
    ring_wave.wave_type = "BANDS"
    ring_wave.bands_direction = "Z"
    ring_wave.inputs["Scale"].default_value = 2.4
    ring_wave.inputs["Distortion"].default_value = 1.8
    ring_wave.inputs["Detail"].default_value = 3.0
    nt.links.new(tc.outputs["Object"], ring_wave.inputs["Vector"])

    # Vertical fibrous grain
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (14.0, 14.0, 2.5)
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    fibers = nt.nodes.new("ShaderNodeTexNoise")
    fibers.inputs["Scale"].default_value = 1.6
    fibers.inputs["Detail"].default_value = 6.0
    fibers.inputs["Roughness"].default_value = 0.68
    nt.links.new(mp.outputs["Vector"], fibers.inputs["Vector"])

    comb = nt.nodes.new("ShaderNodeMath")
    comb.operation = "MULTIPLY_ADD"
    comb.inputs[1].default_value = 0.55
    nt.links.new(ring_wave.outputs["Factor"], comb.inputs[0])
    f_mul = nt.nodes.new("ShaderNodeMath")
    f_mul.operation = "MULTIPLY"
    f_mul.inputs[1].default_value = 0.45
    nt.links.new(fibers.outputs["Factor"], f_mul.inputs[0])
    nt.links.new(f_mul.outputs["Value"], comb.inputs[2])

    mix = cls._make_mix_rgba(nt, (88, 62, 42), (156, 122, 86))
    nt.links.new(comb.outputs["Value"], mix.inputs[0])
    nt.links.new(mix.outputs[2], bsdf.inputs["Base Color"])

    bsdf.inputs["Roughness"].default_value = 0.86
    bsdf.inputs["Metallic"].default_value = 0.0

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.58
    bump.inputs["Distance"].default_value = 0.008
    nt.links.new(comb.outputs["Value"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat

  @classmethod
  def make_palm_foliage(cls, name: str) -> bpy.types.Material:
    """Sunlit vibrant California palm frond foliage shader with vein bump."""
    mat, nt, bsdf = cls._new_material(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Object"], sep.inputs["Vector"])

    # Sunlit height gradient + organic noise variation across fronds
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 2.8
    noise.inputs["Detail"].default_value = 4.5
    nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])

    z_sun = nt.nodes.new("ShaderNodeMapRange")
    z_sun.clamp = True
    z_sun.inputs["From Min"].default_value = 4.6
    z_sun.inputs["From Max"].default_value = 6.5
    z_sun.inputs["To Min"].default_value = 0.15
    z_sun.inputs["To Max"].default_value = 0.90
    nt.links.new(sep.outputs["Z"], z_sun.inputs["Value"])

    fac = nt.nodes.new("ShaderNodeMath")
    fac.operation = "MULTIPLY_ADD"
    fac.inputs[1].default_value = 0.55
    nt.links.new(z_sun.outputs["Result"], fac.inputs[0])
    n_mul = nt.nodes.new("ShaderNodeMath")
    n_mul.operation = "MULTIPLY"
    n_mul.inputs[1].default_value = 0.45
    nt.links.new(noise.outputs["Factor"], n_mul.inputs[0])
    nt.links.new(n_mul.outputs["Value"], fac.inputs[2])

    mix = cls._make_mix_rgba(nt, (24, 112, 30), (92, 178, 48))
    nt.links.new(fac.outputs["Value"], mix.inputs[0])
    nt.links.new(mix.outputs[2], bsdf.inputs["Base Color"])

    bsdf.inputs["Roughness"].default_value = 0.40
    bsdf.inputs["Metallic"].default_value = 0.0

    vein = nt.nodes.new("ShaderNodeTexNoise")
    vein.inputs["Scale"].default_value = 32.0
    vein.inputs["Detail"].default_value = 5.0
    nt.links.new(tc.outputs["Object"], vein.inputs["Vector"])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.28
    bump.inputs["Distance"].default_value = 0.0025
    nt.links.new(vein.outputs["Factor"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


class MeshGeometryKit:
  """Watertight `bmesh` sculptural mesh construction utilities."""

  @staticmethod
  def add_box(
      bm: bmesh.types.BMesh,
      center: tuple[float, float, float],
      size: tuple[float, float, float],
      *,
      rot_euler: tuple[float, float, float] = (0.0, 0.0, 0.0),
      bevel_m: float = 0.0,
      bevel_segs: int = 2,
      mat_idx: int = 0,
      smooth: bool = False,
  ) -> list[bmesh.types.BMFace]:
    """Appends an oriented, optionally beveled watertight box to `bm`."""
    ret = bmesh.ops.create_cube(bm, size=1.0)
    verts = ret["verts"]
    mat_scale = mathutils.Matrix.Diagonal((size[0], size[1], size[2], 1.0))
    mat_rot = mathutils.Euler(rot_euler, "XYZ").to_matrix().to_4x4()
    mat_tr = mathutils.Matrix.Translation(center)
    bmesh.ops.transform(bm, matrix=mat_tr @ mat_rot @ mat_scale, verts=verts)
    vset = set(verts)
    faces = [f for f in bm.faces if all(v in vset for v in f.verts)]
    # Assign `material_index` BEFORE beveling so Blender propagates it to all
    # inset main faces, bevel strips, and corner polygons.
    for f in faces:
      f.material_index = mat_idx
      f.smooth = smooth
    if bevel_m > 0.0:
      edges = list({e for f in faces for e in f.edges})
      bev = bmesh.ops.bevel(
          bm,
          geom=edges,
          offset=bevel_m,
          offset_type="OFFSET",
          segments=bevel_segs,
          profile=0.5,
          affect="EDGES",
          clamp_overlap=True,
      )
      faces = list(set(faces) | set(bev.get("faces", [])))
      for f in faces:
        if f.is_valid:
          f.material_index = mat_idx
          f.smooth = smooth
    return [f for f in faces if f.is_valid]

  @staticmethod
  def add_box_between(
      bm: bmesh.types.BMesh,
      p0: tuple[float, float, float],
      p1: tuple[float, float, float],
      width_u: float,
      width_v: float,
      *,
      up_hint: tuple[float, float, float] = (0.0, 0.0, 1.0),
      mat_idx: int = 0,
      bevel_m: float = 0.0,
  ) -> list[bmesh.types.BMFace]:
    """Appends a rectangular beam running cleanly from `p0` to `p1`."""
    v0 = mathutils.Vector(p0)
    v1 = mathutils.Vector(p1)
    diff = v1 - v0
    length = diff.length
    if length < 1e-6:
      return []
    axis_z = diff / length
    hint = mathutils.Vector(up_hint)
    if abs(axis_z.dot(hint.normalized())) > 0.96:
      hint = mathutils.Vector((1.0, 0.0, 0.0))
    axis_x = hint.cross(axis_z).normalized()
    axis_y = axis_z.cross(axis_x).normalized()

    ret = bmesh.ops.create_cube(bm, size=1.0)
    verts = ret["verts"]
    scale_m = mathutils.Matrix.Diagonal((width_u, width_v, length, 1.0))
    rot_m = mathutils.Matrix((
        (axis_x.x, axis_y.x, axis_z.x, 0.0),
        (axis_x.y, axis_y.y, axis_z.y, 0.0),
        (axis_x.z, axis_y.z, axis_z.z, 0.0),
        (0.0, 0.0, 0.0, 1.0),
    ))
    mid = 0.5 * (v0 + v1)
    tr_m = mathutils.Matrix.Translation(mid)
    bmesh.ops.transform(bm, matrix=tr_m @ rot_m @ scale_m, verts=verts)
    vset = set(verts)
    faces = [f for f in bm.faces if all(v in vset for v in f.verts)]
    for f in faces:
      f.material_index = mat_idx
      f.smooth = False
    if bevel_m > 0.0:
      edges = list({e for f in faces for e in f.edges})
      bev = bmesh.ops.bevel(
          bm,
          geom=edges,
          offset=bevel_m,
          offset_type="OFFSET",
          segments=1,
          profile=0.5,
          affect="EDGES",
          clamp_overlap=True,
      )
      faces = list(set(faces) | set(bev.get("faces", [])))
      for f in faces:
        if f.is_valid:
          f.material_index = mat_idx
          f.smooth = False
    return [f for f in faces if f.is_valid]

  @staticmethod
  def add_loft_rings(
      bm: bmesh.types.BMesh,
      rings: Sequence[Sequence[tuple[float, float, float]]],
      *,
      cap_start: bool = True,
      cap_end: bool = True,
      smooth: bool = True,
      mat_idx: int = 0,
      ring_mat_fn: Callable[[int], int] | None = None,
      sector_mat_fn: Callable[[int, int], int] | None = None,
  ) -> list[bmesh.types.BMFace]:
    """Lofts a watertight tube/solid through ordered 3D vertex loops."""
    if len(rings) < 2:
      return []
    n_seg = len(rings[0])
    bm_rings: list[list[bmesh.types.BMVert]] = [
        [bm.verts.new(pt) for pt in ring] for ring in rings
    ]
    created: list[bmesh.types.BMFace] = []
    for i in range(len(bm_rings) - 1):
      r0 = bm_rings[i]
      r1 = bm_rings[i + 1]
      for j in range(n_seg):
        jn = (j + 1) % n_seg
        try:
          f = bm.faces.new((r0[j], r0[jn], r1[jn], r1[j]))
          if sector_mat_fn is not None:
            f.material_index = sector_mat_fn(i, j)
          elif ring_mat_fn is not None:
            f.material_index = ring_mat_fn(i)
          else:
            f.material_index = mat_idx
          f.smooth = smooth
          created.append(f)
        except ValueError:
          pass

    if cap_start:
      c0 = sum(
          (mathutils.Vector(p) for p in rings[0]), mathutils.Vector((0, 0, 0))
      ) / float(n_seg)
      vc = bm.verts.new(c0)
      for j in range(n_seg):
        jn = (j + 1) % n_seg
        try:
          f = bm.faces.new((bm_rings[0][jn], bm_rings[0][j], vc))
          f.material_index = (
              sector_mat_fn(0, j)
              if sector_mat_fn is not None
              else (ring_mat_fn(0) if ring_mat_fn is not None else mat_idx)
          )
          f.smooth = False
          created.append(f)
        except ValueError:
          pass
    if cap_end:
      c1 = sum(
          (mathutils.Vector(p) for p in rings[-1]), mathutils.Vector((0, 0, 0))
      ) / float(n_seg)
      vc = bm.verts.new(c1)
      last_idx = len(bm_rings) - 2
      for j in range(n_seg):
        jn = (j + 1) % n_seg
        try:
          f = bm.faces.new((bm_rings[-1][j], bm_rings[-1][jn], vc))
          f.material_index = (
              sector_mat_fn(last_idx, j)
              if sector_mat_fn is not None
              else (
                  ring_mat_fn(last_idx) if ring_mat_fn is not None else mat_idx
              )
          )
          f.smooth = False
          created.append(f)
        except ValueError:
          pass
    return created

  @classmethod
  def add_cylinder(
      cls,
      bm: bmesh.types.BMesh,
      p0: tuple[float, float, float],
      p1: tuple[float, float, float],
      r0: float,
      r1: float | None = None,
      *,
      segs: int = 24,
      smooth: bool = True,
      mat_idx: int = 0,
  ) -> list[bmesh.types.BMFace]:
    """Appends a watertight tapered cylinder between `p0` and `p1`."""
    rad1 = r0 if r1 is None else r1
    v0 = mathutils.Vector(p0)
    v1 = mathutils.Vector(p1)
    diff = v1 - v0
    if diff.length < 1e-6:
      return []
    z_axis = diff.normalized()
    hint = (
        mathutils.Vector((1.0, 0.0, 0.0))
        if abs(z_axis.z) > 0.95
        else mathutils.Vector((0.0, 0.0, 1.0))
    )
    x_axis = hint.cross(z_axis).normalized()
    y_axis = z_axis.cross(x_axis).normalized()

    ring0: list[tuple[float, float, float]] = []
    ring1: list[tuple[float, float, float]] = []
    for k in range(segs):
      ang = 2.0 * math.pi * k / float(segs)
      ca, sa = math.cos(ang), math.sin(ang)
      d = x_axis * ca + y_axis * sa
      ring0.append(tuple(v0 + d * r0))
      ring1.append(tuple(v1 + d * rad1))
    return cls.add_loft_rings(
        bm,
        [ring0, ring1],
        cap_start=True,
        cap_end=True,
        smooth=smooth,
        mat_idx=mat_idx,
    )

  @classmethod
  def add_lathe(
      cls,
      bm: bmesh.types.BMesh,
      profile_rz: Sequence[tuple[float, float]],
      *,
      segs: int = 32,
      center_xy: tuple[float, float] = (0.0, 0.0),
      phase_rad: float = 0.0,
      flute_amp: float = 0.0,
      flute_freq: int = 16,
      smooth: bool = True,
      mat_idx: int = 0,
      ring_mat_fn: Callable[[int], int] | None = None,
  ) -> list[bmesh.types.BMFace]:
    """Builds a watertight lathe solid around a vertical axis at `center_xy`."""
    cx, cy = center_xy
    rings: list[list[tuple[float, float, float]]] = []
    for r, z in profile_rz:
      r_safe = max(float(r), 1e-4)
      ring: list[tuple[float, float, float]] = []
      for k in range(segs):
        ang = phase_rad + 2.0 * math.pi * k / float(segs)
        r_eff = r_safe
        if flute_amp > 0.0:
          r_eff = max(
              1e-4,
              r_safe - flute_amp * (0.5 + 0.5 * math.cos(flute_freq * ang)),
          )
        ring.append(
            (cx + r_eff * math.cos(ang), cy + r_eff * math.sin(ang), float(z))
        )
      rings.append(ring)
    return cls.add_loft_rings(
        bm,
        rings,
        cap_start=True,
        cap_end=True,
        smooth=smooth,
        mat_idx=mat_idx,
        ring_mat_fn=ring_mat_fn,
    )

  @classmethod
  def add_swept_tube(
      cls,
      bm: bmesh.types.BMesh,
      path_pts: Sequence[tuple[float, float, float]],
      radii: Sequence[float] | float,
      *,
      segs: int = 12,
      aspect_uv: tuple[float, float] = (1.0, 1.0),
      cap_ends: bool = True,
      closed_loop: bool = False,
      smooth: bool = True,
      mat_idx: int = 0,
  ) -> list[bmesh.types.BMFace]:
    """Sweeps a parallel-transport (twist-free Bishop frame) tube along `path_pts`."""
    pts = [mathutils.Vector(p) for p in path_pts]
    n_pts = len(pts)
    if n_pts < 2:
      return []

    tangents: list[mathutils.Vector] = []
    for i in range(n_pts):
      if closed_loop:
        t = pts[(i + 1) % n_pts] - pts[(i - 1) % n_pts]
      elif i == 0:
        t = pts[1] - pts[0]
      elif i == n_pts - 1:
        t = pts[-1] - pts[-2]
      else:
        t = pts[i + 1] - pts[i - 1]
      tangents.append(
          t.normalized() if t.length > 1e-8 else mathutils.Vector((0, 0, 1))
      )

    # Initial frame via non-collinear hint
    t0 = tangents[0]
    hint = (
        mathutils.Vector((1.0, 0.0, 0.0))
        if abs(t0.z) > 0.9
        else mathutils.Vector((0.0, 0.0, 1.0))
    )
    u_vec = hint.cross(t0).normalized()
    v_vec = t0.cross(u_vec).normalized()

    rings: list[list[tuple[float, float, float]]] = []
    for i in range(n_pts):
      if i > 0:
        q = tangents[i - 1].rotation_difference(tangents[i])
        u_vec = (q @ u_vec).normalized()
        v_vec = tangents[i].cross(u_vec).normalized()
      r_i = float(radii[i]) if isinstance(radii, Sequence) else float(radii)
      ru = max(1e-4, r_i * aspect_uv[0])
      rv = max(1e-4, r_i * aspect_uv[1])
      ring: list[tuple[float, float, float]] = []
      for k in range(segs):
        ang = 2.0 * math.pi * k / float(segs)
        off = u_vec * (ru * math.cos(ang)) + v_vec * (rv * math.sin(ang))
        ring.append(tuple(pts[i] + off))
      rings.append(ring)

    if closed_loop:
      rings.append(rings[0])
      return cls.add_loft_rings(
          bm,
          rings,
          cap_start=False,
          cap_end=False,
          smooth=smooth,
          mat_idx=mat_idx,
      )
    return cls.add_loft_rings(
        bm,
        rings,
        cap_start=cap_ends,
        cap_end=cap_ends,
        smooth=smooth,
        mat_idx=mat_idx,
    )

  @staticmethod
  def add_ellipsoid(
      bm: bmesh.types.BMesh,
      center: tuple[float, float, float],
      radii_xyz: tuple[float, float, float],
      *,
      rot_euler: tuple[float, float, float] = (0.0, 0.0, 0.0),
      segs: int = 20,
      rings: int = 12,
      smooth: bool = True,
      mat_idx: int = 0,
  ) -> list[bmesh.types.BMFace]:
    """Appends an oriented watertight ellipsoid to `bm`."""
    ret = bmesh.ops.create_uvsphere(
        bm, u_segments=segs, v_segments=rings, radius=1.0
    )
    verts = ret["verts"]
    scale_m = mathutils.Matrix.Diagonal(
        (radii_xyz[0], radii_xyz[1], radii_xyz[2], 1.0)
    )
    rot_m = mathutils.Euler(rot_euler, "XYZ").to_matrix().to_4x4()
    tr_m = mathutils.Matrix.Translation(center)
    bmesh.ops.transform(bm, matrix=tr_m @ rot_m @ scale_m, verts=verts)
    vset = set(verts)
    faces = [f for f in bm.faces if all(v in vset for v in f.verts)]
    for f in faces:
      f.material_index = mat_idx
      f.smooth = smooth
    return faces

  @staticmethod
  def add_hollow_cylinder(
      bm: bmesh.types.BMesh,
      z0: float,
      z1: float,
      r_outer: float,
      r_inner: float,
      *,
      segs: int = 32,
      center_xy: tuple[float, float] = (0.0, 0.0),
      smooth: bool = True,
      mat_idx: int = 0,
  ) -> list[bmesh.types.BMFace]:
    """Appends a watertight thick-walled cylindrical shell (e.g.

    lantern glass).
    """
    cx, cy = center_xy
    ob = [
        bm.verts.new((
            cx + r_outer * math.cos(2.0 * math.pi * k / segs),
            cy + r_outer * math.sin(2.0 * math.pi * k / segs),
            z0,
        ))
        for k in range(segs)
    ]
    ot = [
        bm.verts.new((
            cx + r_outer * math.cos(2.0 * math.pi * k / segs),
            cy + r_outer * math.sin(2.0 * math.pi * k / segs),
            z1,
        ))
        for k in range(segs)
    ]
    ib = [
        bm.verts.new((
            cx + r_inner * math.cos(2.0 * math.pi * k / segs),
            cy + r_inner * math.sin(2.0 * math.pi * k / segs),
            z0,
        ))
        for k in range(segs)
    ]
    it = [
        bm.verts.new((
            cx + r_inner * math.cos(2.0 * math.pi * k / segs),
            cy + r_inner * math.sin(2.0 * math.pi * k / segs),
            z1,
        ))
        for k in range(segs)
    ]
    faces: list[bmesh.types.BMFace] = []
    for k in range(segs):
      kn = (k + 1) % segs
      f_out = bm.faces.new((ob[k], ob[kn], ot[kn], ot[k]))
      f_out.smooth = smooth
      f_in = bm.faces.new((ib[kn], ib[k], it[k], it[kn]))
      f_in.smooth = smooth
      f_top = bm.faces.new((ot[k], ot[kn], it[kn], it[k]))
      f_top.smooth = False
      f_bot = bm.faces.new((ib[k], ib[kn], ob[kn], ob[k]))
      f_bot.smooth = False
      for f in (f_out, f_in, f_top, f_bot):
        f.material_index = mat_idx
        faces.append(f)
    return faces

  @staticmethod
  def add_3d_blade(
      bm: bmesh.types.BMesh,
      p_base: tuple[float, float, float],
      p_mid: tuple[float, float, float],
      p_tip: tuple[float, float, float],
      side_vec: tuple[float, float, float],
      up_vec: tuple[float, float, float],
      half_w_base: float,
      half_w_mid: float,
      thick_base: float,
      thick_mid: float,
      *,
      mat_idx: int = 0,
  ) -> list[bmesh.types.BMFace]:
    """Creates a watertight 3D V-folded lanceolate leaflet or fin blade."""
    pb = mathutils.Vector(p_base)
    pm = mathutils.Vector(p_mid)
    pt = mathutils.Vector(p_tip)
    sv = mathutils.Vector(side_vec).normalized()
    uv = mathutils.Vector(up_vec).normalized()

    # Cross-section diamond at base (4 verts), mid (4 verts), converging to tip (1 vert)
    vb_l = bm.verts.new(pb - sv * half_w_base - uv * (0.25 * thick_base))
    vb_u = bm.verts.new(pb + uv * thick_base)
    vb_r = bm.verts.new(pb + sv * half_w_base - uv * (0.25 * thick_base))
    vb_d = bm.verts.new(pb - uv * (0.65 * thick_base))

    vm_l = bm.verts.new(pm - sv * half_w_mid - uv * (0.45 * thick_mid))
    vm_u = bm.verts.new(pm + uv * thick_mid)
    vm_r = bm.verts.new(pm + sv * half_w_mid - uv * (0.45 * thick_mid))
    vm_d = bm.verts.new(pm - uv * (0.60 * thick_mid))

    vt = bm.verts.new(pt)
    ring_b = [vb_l, vb_u, vb_r, vb_d]
    ring_m = [vm_l, vm_u, vm_r, vm_d]

    faces: list[bmesh.types.BMFace] = []
    # Base cap
    faces.append(bm.faces.new((vb_d, vb_r, vb_u, vb_l)))
    for k in range(4):
      kn = (k + 1) % 4
      faces.append(bm.faces.new((ring_b[k], ring_b[kn], ring_m[kn], ring_m[k])))
      faces.append(bm.faces.new((ring_m[k], ring_m[kn], vt)))
    for f in faces:
      f.material_index = mat_idx
      f.smooth = False
    return faces

  @staticmethod
  def finalize_bmesh_to_object(
      name: str,
      bm: bmesh.types.BMesh,
      materials: Sequence[bpy.types.Material],
  ) -> bpy.types.Object:
    """Recalculates outward normals, builds Blender mesh object, preserves material slots."""
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    bm.normal_update()
    mesh_data = bpy.data.meshes.new(name)
    # Append material slots BEFORE `bm.to_mesh()` so Blender preserves `face.material_index`.
    for mat in materials:
      mesh_data.materials.append(mat)
    bm.to_mesh(mesh_data)
    bm.free()
    mesh_data.update()

    old = bpy.data.objects.get(name)
    if old is not None:
      bpy.data.objects.remove(old, do_unlink=True)
    obj = bpy.data.objects.new(name, mesh_data)
    bpy.context.scene.collection.objects.link(obj)
    return obj

  @staticmethod
  def compute_world_bounds(
      objs: Sequence[bpy.types.Object],
  ) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Computes world-space `(min_xyz, max_xyz)` across mesh objects."""
    bmin = [1e9, 1e9, 1e9]
    bmax = [-1e9, -1e9, -1e9]
    for obj in objs:
      mat = obj.matrix_world
      for v in obj.data.vertices:
        w = mat @ v.co
        for k in range(3):
          bmin[k] = min(bmin[k], float(w[k]))
          bmax[k] = max(bmax[k], float(w[k]))
    return ((bmin[0], bmin[1], bmin[2]), (bmax[0], bmax[1], bmax[2]))

  @staticmethod
  def shift_objects_z_to_ground(objs: Sequence[bpy.types.Object]) -> float:
    """Translates mesh vertices in-place so minimum Z sits flush at `0.000 m`."""
    bmin, _ = MeshGeometryKit.compute_world_bounds(objs)
    dz = -bmin[2]
    if abs(dz) > 1e-7:
      for obj in objs:
        for v in obj.data.vertices:
          v.co.z += dz
        obj.data.update()
    return dz

  @staticmethod
  def mesh_volume_m3(obj: bpy.types.Object) -> float:
    """Computes enclosed 3D volume (`m^3`) of a closed Blender mesh object."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    vol = abs(float(bm.calc_volume(signed=True)))
    bm.free()
    return max(vol, 1e-9)

  @staticmethod
  def primitive_volume_m3(geom_type: str, size: tuple[float, ...]) -> float:
    """Computes analytical 3D volume (`m^3`) of a MuJoCo primitive collider."""
    if geom_type == "box":
      return 8.0 * size[0] * size[1] * size[2]
    if geom_type == "cylinder":
      return math.pi * (size[0] ** 2) * (2.0 * size[1])
    if geom_type == "sphere":
      return (4.0 / 3.0) * math.pi * (size[0] ** 3)
    if geom_type == "capsule":
      return math.pi * (size[0] ** 2) * (2.0 * size[1]) + (
          4.0 / 3.0
      ) * math.pi * (size[0] ** 3)
    return 1e-6


class MjcfModelWriter:
  """Writes canonical `.mjz`-ready `model.xml` files conforming to MuJoCo standards."""

  @staticmethod
  def write_model_xml(
      out_xml_path: str,
      *,
      model_name: str,
      textured_materials: Sequence[TexturedMaterialSpec],
      scalar_materials: Sequence[ScalarMaterialSpec],
      visual_geoms: Sequence[VisualGeomSpec],
      collision_geoms: Sequence[CollisionGeomSpec],
      default_friction: tuple[float, float, float] = (0.75, 0.02, 0.005),
  ) -> None:
    """Writes a self-contained, standards-compliant MJCF `model.xml`."""
    lines: list[str] = [
        f'<mujoco model="{model_name}">',
        (
            '  <compiler angle="radian" meshdir="meshes" texturedir="textures"'
            ' autolimits="true"/>'
        ),
        "",
        "  <default>",
        '    <default class="visual">',
        (
            '      <geom group="2" type="mesh" contype="0" conaffinity="0"'
            ' density="0" mass="0"/>'
        ),
        "    </default>",
        '    <default class="collision">',
        (
            '      <geom group="3" contype="1" conaffinity="1" condim="4"'
            f' friction="{default_friction[0]:.3f} {default_friction[1]:.4f}'
            f' {default_friction[2]:.4f}" solref="0.005 1" solimp="0.95 0.99'
            ' 0.001" margin="0" rgba="0.20 0.75 0.35 0.45"/>'
        ),
        "    </default>",
        "  </default>",
        "",
        "  <asset>",
    ]

    for mat in textured_materials:
      p = mat.tex_prefix
      lines.extend([
          (
              f'    <texture name="{p}_basecolor" type="2d"'
              f' file="{p}_basecolor.png" colorspace="sRGB"/>'
          ),
          (
              f'    <texture name="{p}_roughness" type="2d"'
              f' file="{p}_roughness.png" colorspace="linear"/>'
          ),
          (
              f'    <texture name="{p}_metallic" type="2d"'
              f' file="{p}_metallic.png" colorspace="linear"/>'
          ),
          (
              f'    <texture name="{p}_normal" type="2d" file="{p}_normal.png"'
              ' colorspace="linear"/>'
          ),
      ])
    for mat in textured_materials:
      p = mat.tex_prefix
      em_attr = f' emission="{mat.emission:.3f}"' if mat.emission > 0.0 else ""
      lines.extend([
          (
              f'    <material name="{mat.name}" rgba="1 1 1 1" metallic="1.0"'
              f' roughness="1.0"{em_attr}>'
          ),
          f'      <layer texture="{p}_basecolor" role="rgb"/>',
          f'      <layer texture="{p}_roughness" role="roughness"/>',
          f'      <layer texture="{p}_metallic" role="metallic"/>',
          f'      <layer texture="{p}_normal" role="normal"/>',
          "    </material>",
      ])
    for smat in scalar_materials:
      r, g, b, a = smat.rgba
      em_attr = (
          f' emission="{smat.emission:.3f}"' if smat.emission > 0.0 else ""
      )
      lines.append(
          f'    <material name="{smat.name}" rgba="{r:.3f} {g:.3f} {b:.3f}'
          f' {a:.3f}" metallic="{smat.metallic:.3f}"'
          f' roughness="{smat.roughness:.3f}"'
          f' specular="{smat.specular:.3f}"{em_attr}/>'
      )

    for vg in visual_geoms:
      lines.append(
          f'    <mesh name="{vg.mesh_name}" file="{vg.obj_filename}"'
          ' inertia="shell"/>'
      )
    for cg in collision_geoms:
      if cg.geom_type == "mesh":
        lines.append(
            f'    <mesh name="{cg.mesh_name}" file="{cg.obj_filename}"'
            ' maxhullvert="64"/>'
        )

    lines.extend([
        "  </asset>",
        "",
        "  <worldbody>",
        f'    <body name="{model_name}" pos="0 0 0" quat="1 0 0 0">',
    ])

    for vg in visual_geoms:
      lines.append(
          f'      <geom name="{vg.name}" class="visual" mesh="{vg.mesh_name}"'
          f' material="{vg.material_name}"/>'
      )
    for cg in collision_geoms:
      r, g, b, a = cg.rgba
      rgba_s = f"{r:.2f} {g:.2f} {b:.2f} {a:.2f}"
      fric_attr = ""
      if cg.friction is not None:
        fric_attr = (
            f' friction="{cg.friction[0]:.3f} {cg.friction[1]:.4f}'
            f' {cg.friction[2]:.4f}"'
        )
      if cg.geom_type == "mesh":
        lines.append(
            f'      <geom name="{cg.name}" class="collision" type="mesh"'
            f' mesh="{cg.mesh_name}" mass="{cg.mass_kg:.4f}"'
            f' rgba="{rgba_s}"{fric_attr}/>'
        )
      else:
        pos_s = f"{cg.pos[0]:.4f} {cg.pos[1]:.4f} {cg.pos[2]:.4f}"
        sz_s = " ".join(f"{x:.4f}" for x in cg.size)
        quat_attr = ""
        if any(
            abs(cg.quat[i] - (1.0 if i == 0 else 0.0)) > 1e-5 for i in range(4)
        ):
          quat_attr = (
              f' quat="{cg.quat[0]:.5f} {cg.quat[1]:.5f} {cg.quat[2]:.5f}'
              f' {cg.quat[3]:.5f}"'
          )
        lines.append(
            f'      <geom name="{cg.name}" class="collision"'
            f' type="{cg.geom_type}" pos="{pos_s}"{quat_attr} size="{sz_s}"'
            f' mass="{cg.mass_kg:.4f}" rgba="{rgba_s}"{fric_attr}/>'
        )

    lines.extend([
        "    </body>",
        "  </worldbody>",
        "</mujoco>",
        "",
    ])
    os.makedirs(os.path.dirname(os.path.abspath(out_xml_path)), exist_ok=True)
    with open(out_xml_path, "w", encoding="utf-8") as fh:
      fh.write("\n".join(lines))


class CoastalPropsAssetBuilder:
  """Builds all 7 sculptural coastal props in headless Blender with baked PBR maps."""

  def __init__(
      self,
      assets_root: str = _DEFAULT_ASSETS_ROOT,
      *,
      blend_dir: str | None = None,
      bake_samples: int = 4,
      primary_resolution: int = 1024,
      secondary_resolution: int = 512,
  ) -> None:
    self.assets_root = os.path.abspath(assets_root)
    self.blend_dir = os.path.abspath(blend_dir) if blend_dir else None
    self.bake_samples = max(1, int(bake_samples))
    self.primary_resolution = int(primary_resolution)
    self.secondary_resolution = int(secondary_resolution)
    self.kit = MeshGeometryKit()
    self.shaders = PbrShaderLibrary()
    self.writer = MjcfModelWriter()

  def _prepare_prop_dirs(self, prop_name: str) -> tuple[str, str, str]:
    asset_dir = os.path.join(self.assets_root, prop_name)
    mesh_dir = os.path.join(asset_dir, "meshes")
    tex_dir = os.path.join(asset_dir, "textures")
    os.makedirs(mesh_dir, exist_ok=True)
    os.makedirs(tex_dir, exist_ok=True)
    return asset_dir, mesh_dir, tex_dir

  def _save_optional_blend(self, prop_name: str) -> None:
    if self.blend_dir:
      os.makedirs(self.blend_dir, exist_ok=True)
      blend_path = os.path.join(self.blend_dir, f"{prop_name}.blend")
      bpy.ops.wm.save_as_mainfile(filepath=blend_path)

  def _unwrap_export_and_bake(
      self,
      *,
      mesh_dir: str,
      tex_dir: str,
      textured_entries: Sequence[tuple[bpy.types.Object, str, str, float, int]],
      scalar_entries: Sequence[tuple[bpy.types.Object, str, str, float]],
  ) -> tuple[list[VisualGeomSpec], list[TexturedMaterialSpec], int, list[str]]:
    """Unwraps UVs, exports `.obj`s with weighted normals, and bakes PBR textures.

    Args:
      mesh_dir: Target `meshes/` directory.
      tex_dir: Target `textures/` directory.
      textured_entries: `(obj, part_key, mat_name, crease_deg, bake_res)`.
      scalar_entries: `(obj, part_key, mat_name, crease_deg)` (untextured
        glass/beacon).
    """
    vis_geoms: list[VisualGeomSpec] = []
    tex_mats: list[TexturedMaterialSpec] = []
    baked_files: list[str] = []
    total_tris = 0

    for obj, part_key, mat_name, crease_deg, bake_res in textured_entries:
      bmu.smart_uv_project([obj], angle_limit_deg=66.0, island_margin=0.008)
      obj_filename = f"{part_key}_vis.obj"
      out_obj = os.path.join(mesh_dir, obj_filename)
      stats = bmu.finalize_and_export_obj(
          obj,
          out_obj,
          crease_deg=crease_deg,
          ensure_uvs=True,
          earclip_in_place=True,
      )
      total_tris += stats["tris"] + 2 * stats["quads"]
      res = bmu.bake_pbr_maps(
          tex_dir,
          material_groups={part_key: [obj]},
          resolution=bake_res,
          samples=self.bake_samples,
      )
      if part_key in res:
        baked_files.extend(os.path.basename(p) for p in res[part_key].values())
      tex_mats.append(TexturedMaterialSpec(name=mat_name, tex_prefix=part_key))
      vis_geoms.append(
          VisualGeomSpec(
              name=f"{part_key}_visual",
              mesh_name=f"{part_key}_vis",
              obj_filename=obj_filename,
              material_name=mat_name,
          )
      )

    for obj, part_key, mat_name, crease_deg in scalar_entries:
      bmu.smart_uv_project([obj], angle_limit_deg=66.0, island_margin=0.008)
      obj_filename = f"{part_key}_vis.obj"
      out_obj = os.path.join(mesh_dir, obj_filename)
      stats = bmu.finalize_and_export_obj(
          obj,
          out_obj,
          crease_deg=crease_deg,
          ensure_uvs=True,
          earclip_in_place=True,
      )
      total_tris += stats["tris"] + 2 * stats["quads"]
      vis_geoms.append(
          VisualGeomSpec(
              name=f"{part_key}_visual",
              mesh_name=f"{part_key}_vis",
              obj_filename=obj_filename,
              material_name=mat_name,
          )
      )

    return vis_geoms, tex_mats, total_tris, baked_files

  @staticmethod
  def _distribute_masses(
      entries: Sequence[tuple[CollisionGeomSpec, float, float]],
      total_mass_kg: float,
  ) -> list[CollisionGeomSpec]:
    """Scales `(spec, volume_m3, density_weight)` so total mass equals `total_mass_kg`."""
    raw = [max(vol * weight, 1e-9) for _, vol, weight in entries]
    denom = sum(raw)
    result: list[CollisionGeomSpec] = []
    for (spec, _, _), w in zip(entries, raw):
      m = total_mass_kg * (w / denom)
      result.append(
          CollisionGeomSpec(
              name=spec.name,
              geom_type=spec.geom_type,
              mass_kg=max(m, 1e-4),
              rgba=spec.rgba,
              mesh_name=spec.mesh_name,
              obj_filename=spec.obj_filename,
              pos=spec.pos,
              quat=spec.quat,
              size=spec.size,
              friction=spec.friction,
          )
      )
    return result

  # ---------------------------------------------------------------------------
  # 1. FRESH MACKEREL (L=0.24 m, W=0.042 m, H=0.058 m, mass=0.22 kg)
  # ---------------------------------------------------------------------------
  def build_fresh_mackerel(self) -> PropBuildSummary:
    """Builds gleaming iridescent silver-blue & sea-green Pacific mackerel."""
    prop_name = "fresh_mackerel"
    bmu.clear_scene()
    asset_dir, mesh_dir, tex_dir = self._prepare_prop_dirs(prop_name)

    mat_skin = self.shaders.make_mackerel_skin("mackerel_skin_shader")
    mat_fin = self.shaders.make_noise_pbr(
        "mackerel_fin_shader",
        (92, 126, 144),
        (146, 178, 190),
        roughness_range=(0.24, 0.34),
        metallic=0.32,
        scale_xyz=(80.0, 20.0, 20.0),
        bump_strength=0.22,
        bump_distance_m=0.0005,
    )
    mat_eye_iris = self.shaders.make_noise_pbr(
        "mackerel_iris_shader",
        (216, 206, 152),
        (242, 236, 208),
        roughness_range=(0.08, 0.14),
        metallic=0.72,
        scale_xyz=(60.0, 60.0, 60.0),
        bump_strength=0.0,
    )
    mat_eye_pupil = self.shaders.make_noise_pbr(
        "mackerel_pupil_shader",
        (10, 14, 22),
        (18, 24, 34),
        roughness_range=(0.04, 0.08),
        metallic=0.05,
        bump_strength=0.0,
    )

    # Pisciform fuselage lofted along X: snout at +0.120 m, tail peduncle at -0.076 m
    # Stations: (x, half_width_y, z_bottom, z_top, y_sway)
    body_stations = [
        (0.1200, 0.0012, 0.0225, 0.0250, 0.0000),  # Snout tip
        (0.1140, 0.0046, 0.0175, 0.0295, 0.0002),
        (0.1040, 0.0086, 0.0125, 0.0342, 0.0005),
        (0.0900, 0.0118, 0.0080, 0.0375, 0.0009),  # Eye level
        (0.0740, 0.0144, 0.0045, 0.0398, 0.0013),  # Gill plate
        (0.0680, 0.0156, 0.0032, 0.0408, 0.0014),  # Operculum flare
        (0.0500, 0.0172, 0.0010, 0.0426, 0.0015),
        (0.0280, 0.0178, 0.0000, 0.0434, 0.0012),  # Max girth (belly flush z=0)
        (0.0050, 0.0168, 0.0006, 0.0424, 0.0004),
        (-0.0180, 0.0145, 0.0028, 0.0398, -0.0006),
        (-0.0400, 0.0108, 0.0068, 0.0355, -0.0015),
        (-0.0580, 0.0068, 0.0118, 0.0306, -0.0020),
        (-0.0720, 0.0038, 0.0162, 0.0265, -0.0020),  # Caudal peduncle
        (-0.0800, 0.0024, 0.0186, 0.0242, -0.0018),
    ]

    bm_body = bmesh.new()
    n_ring = 24
    rings: list[list[tuple[float, float, float]]] = []
    for x, hy, zb, zt, yc in body_stations:
      zc = 0.5 * (zb + zt)
      hz = 0.5 * (zt - zb)
      ring: list[tuple[float, float, float]] = []
      for k in range(n_ring):
        ang = 2.0 * math.pi * k / float(n_ring)
        # Teardrop pisciform section: slightly narrower dorsal crest, rounder belly
        ca = math.cos(ang)
        sa = math.sin(ang)
        taper = 1.0 - 0.14 * max(0.0, sa)
        py = yc + hy * taper * ca
        pz = zc + hz * sa
        ring.append((x, py, pz))
      rings.append(ring)
    self.kit.add_loft_rings(
        bm_body, rings, cap_start=True, cap_end=True, smooth=True, mat_idx=0
    )

    # Deeply forked crescent caudal tail fin (x = -0.074 -> -0.120 m)
    # Upper tail lobe
    self.kit.add_3d_blade(
        bm_body,
        p_base=(-0.074, -0.0018, 0.0222),
        p_mid=(-0.097, -0.0012, 0.0345),
        p_tip=(-0.120, 0.0002, 0.0455),
        side_vec=(-0.40, 0.0, 0.92),
        up_vec=(0.0, 1.0, 0.0),
        half_w_base=0.0042,
        half_w_mid=0.0072,
        thick_base=0.0024,
        thick_mid=0.0014,
        mat_idx=1,
    )
    # Lower tail lobe (kept above z = 0.001 m so belly stays resting base)
    self.kit.add_3d_blade(
        bm_body,
        p_base=(-0.074, -0.0018, 0.0205),
        p_mid=(-0.097, -0.0012, 0.0105),
        p_tip=(-0.120, 0.0002, 0.0015),
        side_vec=(0.40, 0.0, 0.92),
        up_vec=(0.0, 1.0, 0.0),
        half_w_base=0.0042,
        half_w_mid=0.0070,
        thick_base=0.0024,
        thick_mid=0.0014,
        mat_idx=1,
    )
    # Central tail fork web
    self.kit.add_3d_blade(
        bm_body,
        p_base=(-0.075, -0.0018, 0.0214),
        p_mid=(-0.087, -0.0014, 0.0216),
        p_tip=(-0.096, -0.0010, 0.0218),
        side_vec=(0.0, 0.0, 1.0),
        up_vec=(0.0, 1.0, 0.0),
        half_w_base=0.0045,
        half_w_mid=0.0055,
        thick_base=0.0020,
        thick_mid=0.0012,
        mat_idx=1,
    )

    # First spiny dorsal fin (reaches exactly H = 0.058 m)
    self.kit.add_3d_blade(
        bm_body,
        p_base=(0.028, 0.0011, 0.0415),
        p_mid=(0.006, 0.0004, 0.0518),
        p_tip=(-0.014, -0.0004, 0.0580),
        side_vec=(1.0, 0.0, 0.15),
        up_vec=(0.0, 1.0, 0.0),
        half_w_base=0.0155,
        half_w_mid=0.0130,
        thick_base=0.0020,
        thick_mid=0.0012,
        mat_idx=1,
    )
    # Second dorsal fin
    self.kit.add_3d_blade(
        bm_body,
        p_base=(-0.032, -0.0012, 0.0355),
        p_mid=(-0.044, -0.0016, 0.0405),
        p_tip=(-0.056, -0.0019, 0.0390),
        side_vec=(1.0, 0.0, 0.25),
        up_vec=(0.0, 1.0, 0.0),
        half_w_base=0.0085,
        half_w_mid=0.0065,
        thick_base=0.0016,
        thick_mid=0.0010,
        mat_idx=1,
    )
    # Characteristic mackerel dorsal & ventral finlets near peduncle
    for fx, fz, dz_dir in (
        (-0.061, 0.0295, 0.0038),
        (-0.067, 0.0278, 0.0032),
        (-0.061, 0.0128, -0.0035),
        (-0.067, 0.0148, -0.0030),
    ):
      self.kit.add_3d_blade(
          bm_body,
          p_base=(fx, -0.0019, fz),
          p_mid=(fx - 0.0025, -0.0019, fz + 0.65 * dz_dir),
          p_tip=(fx - 0.0050, -0.0019, fz + dz_dir),
          side_vec=(1.0, 0.0, 0.0),
          up_vec=(0.0, 1.0, 0.0),
          half_w_base=0.0020,
          half_w_mid=0.0015,
          thick_base=0.0010,
          thick_mid=0.0007,
          mat_idx=1,
      )

    # Paired pectoral fins flaring out smoothly to W = 0.042 m (y = +/-0.021 m)
    for side in (-1.0, 1.0):
      self.kit.add_3d_blade(
          bm_body,
          p_base=(0.058, side * 0.0148 + 0.0014, 0.0170),
          p_mid=(0.038, side * 0.0195 + 0.0012, 0.0152),
          p_tip=(0.018, side * 0.0210 + 0.0008, 0.0140),
          side_vec=(0.0, 0.15 * side, 1.0),
          up_vec=(0.15, side, 0.0),
          half_w_base=0.0046,
          half_w_mid=0.0052,
          thick_base=0.0016,
          thick_mid=0.0010,
          mat_idx=1,
      )
      # Small ventral pelvic fin (kept above z = 0.0012 m)
      self.kit.add_3d_blade(
          bm_body,
          p_base=(0.046, side * 0.0070 + 0.0014, 0.0050),
          p_mid=(0.034, side * 0.0095 + 0.0012, 0.0032),
          p_tip=(0.023, side * 0.0102 + 0.0010, 0.0022),
          side_vec=(0.4, 0.0, 0.9),
          up_vec=(0.0, side, 0.0),
          half_w_base=0.0030,
          half_w_mid=0.0028,
          thick_base=0.0012,
          thick_mid=0.0008,
          mat_idx=1,
      )

    # Ventral anal fin
    self.kit.add_3d_blade(
        bm_body,
        p_base=(-0.032, -0.0012, 0.0072),
        p_mid=(-0.044, -0.0016, 0.0032),
        p_tip=(-0.056, -0.0019, 0.0050),
        side_vec=(1.0, 0.0, -0.25),
        up_vec=(0.0, 1.0, 0.0),
        half_w_base=0.0080,
        half_w_mid=0.0062,
        thick_base=0.0016,
        thick_mid=0.0010,
        mat_idx=1,
    )

    # Glossy paired eyes (bright silver-gold iris ring + glossy dark obsidian pupil)
    for side in (-1.0, 1.0):
      ex = 0.0955
      ey = side * 0.0086 + 0.0007
      ez = 0.0268
      self.kit.add_ellipsoid(
          bm_body,
          (ex, ey, ez),
          (0.0048, 0.0030, 0.0048),
          segs=16,
          rings=10,
          mat_idx=2,
      )
      self.kit.add_ellipsoid(
          bm_body,
          (ex + 0.0004, ey + side * 0.0020, ez),
          (0.0029, 0.0020, 0.0029),
          segs=14,
          rings=8,
          mat_idx=3,
      )

    obj_mackerel = self.kit.finalize_bmesh_to_object(
        "mackerel_body",
        bm_body,
        [mat_skin, mat_fin, mat_eye_iris, mat_eye_pupil],
    )
    self.kit.shift_objects_z_to_ground([obj_mackerel])

    vis_geoms, tex_mats, total_tris, baked_files = self._unwrap_export_and_bake(
        mesh_dir=mesh_dir,
        tex_dir=tex_dir,
        textured_entries=[
            (
                obj_mackerel,
                "mackerel_body",
                "mackerel_skin_mat",
                55.0,
                self.primary_resolution,
            ),
        ],
        scalar_entries=[],
    )

    # Two overlapping convex hulls covering head/mid-body and rear/tail fin
    col_front_path = os.path.join(mesh_dir, "mackerel_front_col.obj")
    col_tail_path = os.path.join(mesh_dir, "mackerel_tail_col.obj")
    c_front = bmu.export_convex_hull_col(
        obj_mackerel,
        col_front_path,
        clip_bounds_world_m=((-0.025, -0.05, -0.01), (0.130, 0.05, 0.07)),
        max_verts=64,
        name="mackerel_front_col",
    )
    c_tail = bmu.export_convex_hull_col(
        obj_mackerel,
        col_tail_path,
        clip_bounds_world_m=((-0.130, -0.05, -0.01), (-0.015, 0.05, 0.07)),
        max_verts=64,
        name="mackerel_tail_col",
    )
    col_specs = self._distribute_masses(
        [
            (
                CollisionGeomSpec(
                    name="mackerel_front_col",
                    geom_type="mesh",
                    mass_kg=0.16,
                    rgba=(0.20, 0.75, 0.35, 0.45),
                    mesh_name="mackerel_front_col",
                    obj_filename="mackerel_front_col.obj",
                ),
                self.kit.mesh_volume_m3(c_front),
                1.0,
            ),
            (
                CollisionGeomSpec(
                    name="mackerel_tail_col",
                    geom_type="mesh",
                    mass_kg=0.06,
                    rgba=(0.25, 0.55, 0.90, 0.45),
                    mesh_name="mackerel_tail_col",
                    obj_filename="mackerel_tail_col.obj",
                ),
                self.kit.mesh_volume_m3(c_tail),
                0.85,
            ),
        ],
        total_mass_kg=0.220,
    )

    self.writer.write_model_xml(
        os.path.join(asset_dir, "model.xml"),
        model_name=prop_name,
        textured_materials=tex_mats,
        scalar_materials=[],
        visual_geoms=vis_geoms,
        collision_geoms=col_specs,
        default_friction=(0.55, 0.015, 0.005),
    )
    self._save_optional_blend(prop_name)
    bmin, bmax = self.kit.compute_world_bounds([obj_mackerel])
    return PropBuildSummary(
        prop_name=prop_name,
        asset_dir=asset_dir,
        dims_m=(bmax[0] - bmin[0], bmax[1] - bmin[1], bmax[2] - bmin[2]),
        z_min_m=bmin[2],
        total_mass_kg=sum(c.mass_kg for c in col_specs),
        visual_tris=total_tris,
        visual_geoms=len(vis_geoms),
        collision_geoms=len(col_specs),
        textures=baked_files,
    )

  # ---------------------------------------------------------------------------
  # 2. COASTAL LIGHTHOUSE (H=11.50 m, base radius=1.65 m)
  # ---------------------------------------------------------------------------
  def build_coastal_lighthouse(self) -> PropBuildSummary:
    """Builds iconic red-and-white banded coastal lighthouse with Fresnel beacon."""
    prop_name = "coastal_lighthouse"
    bmu.clear_scene()
    asset_dir, mesh_dir, tex_dir = self._prepare_prop_dirs(prop_name)

    mat_stone = self.shaders.make_stone_masonry(
        "lh_stone_shader",
        (134, 130, 122),
        (170, 164, 154),
        (92, 88, 82),
        block_scale=2.2,
    )
    mat_white = self.shaders.make_noise_pbr(
        "lh_white_shader",
        (234, 229, 218),
        (248, 245, 238),
        roughness_range=(0.68, 0.80),
        scale_xyz=(5.0, 5.0, 5.0),
        bump_strength=0.25,
        bump_distance_m=0.004,
    )
    mat_red = self.shaders.make_noise_pbr(
        "lh_red_shader",
        (178, 28, 32),
        (214, 42, 44),
        roughness_range=(0.56, 0.70),
        scale_xyz=(5.0, 5.0, 5.0),
        bump_strength=0.25,
        bump_distance_m=0.004,
    )
    mat_door = self.shaders.make_wood_grain(
        "lh_door_shader",
        (142, 86, 48),
        (94, 54, 28),
        grain_axis="Z",
        grain_scale=12.0,
    )
    mat_cupola = self.shaders.make_noise_pbr(
        "lh_cupola_shader",
        (172, 26, 30),
        (202, 38, 40),
        roughness_range=(0.30, 0.42),
        metallic=0.35,
        scale_xyz=(8.0, 8.0, 8.0),
        bump_strength=0.14,
        bump_distance_m=0.002,
    )
    mat_brass = self.shaders.make_noise_pbr(
        "lh_brass_shader",
        (206, 166, 68),
        (234, 198, 96),
        roughness_range=(0.20, 0.30),
        metallic=0.90,
        scale_xyz=(12.0, 12.0, 12.0),
        bump_strength=0.08,
        bump_distance_m=0.001,
    )
    mat_win_dark = self.shaders.make_noise_pbr(
        "lh_win_dark_shader",
        (24, 42, 56),
        (36, 58, 76),
        roughness_range=(0.10, 0.16),
        metallic=0.18,
        bump_strength=0.0,
    )
    mat_iron = self.shaders.make_noise_pbr(
        "lh_iron_shader",
        (26, 30, 34),
        (44, 50, 56),
        roughness_range=(0.36, 0.48),
        metallic=0.84,
        scale_xyz=(10.0, 10.0, 10.0),
        bump_strength=0.22,
        bump_distance_m=0.002,
    )
    mat_beacon = self.shaders.make_noise_pbr(
        "lh_beacon_shader",
        (255, 224, 118),
        (255, 246, 186),
        roughness_range=(0.12, 0.20),
        metallic=0.25,
        bump_strength=0.0,
    )
    mat_glass_preview = self.shaders.make_noise_pbr(
        "lh_glass_shader",
        (215, 240, 250),
        (230, 248, 255),
        roughness_range=(0.06, 0.08),
    )

    # --- A. Masonry, Tower Bands, Doorway, Windows, Cupola & Spire ---
    bm_masonry = bmesh.new()
    # Octagonal coastal stone plinth (r = 1.65 m, z = 0.00 -> 0.96 m)
    self.kit.add_lathe(
        bm_masonry,
        [
            (1.65, 0.00),
            (1.65, 0.78),
            (1.58, 0.86),
            (1.54, 0.96),
            (1.42, 0.96),
        ],
        segs=8,
        phase_rad=math.pi / 8.0,
        smooth=False,
        mat_idx=0,
    )

    # Tapered circular lighthouse tower (z = 0.92 -> 8.38 m) with 5 crisp horizontal bands
    # Band cuts: White(0.92-2.36), Red(2.36-3.84), White(3.84-5.32), Red(5.32-6.80), White(6.80-8.38)
    tower_z_r = [
        (0.92, 1.38),
        (2.36, 1.29),
        (3.84, 1.20),
        (5.32, 1.11),
        (6.80, 1.02),
        (8.02, 0.95),
        (8.16, 1.06),  # Corbelled cornice step 1
        (8.30, 1.20),  # Corbelled cornice step 2
        (8.42, 1.28),  # Gallery underside lip
    ]
    # Insert doubled rings at color-band boundaries for razor-sharp material split
    band_mats = [1, 2, 1, 2, 1, 0, 0, 0]
    self.kit.add_lathe(
        bm_masonry,
        [(r, z) for z, r in tower_z_r],
        segs=32,
        smooth=True,
        ring_mat_fn=lambda i: band_mats[min(i, len(band_mats) - 1)],
    )

    # Front stone steps (+X) climbing from z=0.00 to plinth z=0.86 m
    for step_idx in range(4):
      z_top = 0.215 * (step_idx + 1)
      x_front = 2.18 - step_idx * 0.16
      x_back = 1.48
      self.kit.add_box(
          bm_masonry,
          center=(0.5 * (x_front + x_back), 0.0, 0.5 * z_top),
          size=(x_front - x_back, 1.08, z_top),
          bevel_m=0.012,
          mat_idx=0,
      )

    # Arched wooden entrance doorway on +X face (z = 0.86 -> 2.70 m)
    # Stone portico surround
    self.kit.add_box(
        bm_masonry,
        center=(1.36, -0.44, 1.62),
        size=(0.44, 0.16, 1.52),
        bevel_m=0.015,
        mat_idx=0,
    )
    self.kit.add_box(
        bm_masonry,
        center=(1.36, 0.44, 1.62),
        size=(0.44, 0.16, 1.52),
        bevel_m=0.015,
        mat_idx=0,
    )
    # Semicircular stone arch lintel (8 arch segments)
    arch_segs = 10
    for k in range(arch_segs):
      a0 = math.pi * k / arch_segs
      a1 = math.pi * (k + 1) / arch_segs
      am = 0.5 * (a0 + a1)
      p0 = (1.36, 0.44 * math.cos(a0), 2.34 + 0.44 * math.sin(a0))
      p1 = (1.36, 0.44 * math.cos(a1), 2.34 + 0.44 * math.sin(a1))
      self.kit.add_box_between(
          bm_masonry, p0, p1, 0.44, 0.16, up_hint=(1, 0, 0), mat_idx=0
      )
    # Recessed wooden plank door + arch fanlight
    self.kit.add_box(
        bm_masonry,
        center=(1.38, 0.0, 1.64),
        size=(0.14, 0.76, 1.54),
        bevel_m=0.008,
        mat_idx=3,
    )
    self.kit.add_cylinder(
        bm_masonry,
        (1.31, 0.0, 2.34),
        (1.45, 0.0, 2.34),
        0.37,
        0.37,
        segs=16,
        smooth=False,
        mat_idx=3,
    )
    # Brass door handle
    self.kit.add_ellipsoid(
        bm_masonry,
        (1.48, -0.26, 1.68),
        (0.04, 0.035, 0.035),
        segs=10,
        rings=8,
        mat_idx=5,
    )

    # 4 staggered coastal inset windows around the tower
    win_specs = [
        (3.12, -math.pi * 0.5),
        (4.58, 0.0),
        (6.05, math.pi * 0.5),
        (7.35, math.pi),
    ]
    for wz, wang in win_specs:
      # Interpolate tower radius at wz
      t_w = (wz - 0.92) / (8.02 - 0.92)
      wr = 1.38 * (1.0 - t_w) + 0.95 * t_w
      cx = (wr - 0.02) * math.cos(wang)
      cy = (wr - 0.02) * math.sin(wang)
      # Outer white frame
      self.kit.add_box(
          bm_masonry,
          center=(cx, cy, wz),
          size=(0.24, 0.46, 0.68),
          rot_euler=(0.0, 0.0, wang),
          bevel_m=0.01,
          mat_idx=1,
      )
      # Stone windowsill projecting slightly further
      sx = (wr + 0.08) * math.cos(wang)
      sy = (wr + 0.08) * math.sin(wang)
      self.kit.add_box(
          bm_masonry,
          center=(sx, sy, wz - 0.35),
          size=(0.22, 0.54, 0.08),
          rot_euler=(0.0, 0.0, wang),
          bevel_m=0.01,
          mat_idx=0,
      )
      # Dark recessed glass pane protruding slightly past outer frame face
      gx = (wr + 0.06) * math.cos(wang)
      gy = (wr + 0.06) * math.sin(wang)
      self.kit.add_box(
          bm_masonry,
          center=(gx, gy, wz),
          size=(0.14, 0.34, 0.54),
          rot_euler=(0.0, 0.0, wang),
          mat_idx=6,
      )
      # White cross mullions
      mx = (wr + 0.13) * math.cos(wang)
      my = (wr + 0.13) * math.sin(wang)
      self.kit.add_box(
          bm_masonry,
          center=(mx, my, wz),
          size=(0.03, 0.04, 0.54),
          rot_euler=(0.0, 0.0, wang),
          mat_idx=1,
      )
      self.kit.add_box(
          bm_masonry,
          center=(mx, my, wz),
          size=(0.03, 0.34, 0.04),
          rot_euler=(0.0, 0.0, wang),
          mat_idx=1,
      )

    # Crimson lantern service base drum (z = 8.48 -> 9.08 m)
    self.kit.add_lathe(
        bm_masonry,
        [(0.88, 8.48), (0.88, 9.04), (0.91, 9.08), (0.84, 9.08)],
        segs=24,
        smooth=True,
        mat_idx=4,
    )

    # Crimson domed cupola cap (z = 10.06 -> 10.95 m) + brass ventilator ball + spire to 11.50 m
    cupola_profile = [
        (0.95, 10.06),
        (0.96, 10.14),
        (0.88, 10.22),
        (0.80, 10.36),
        (0.66, 10.54),
        (0.46, 10.72),
        (0.24, 10.86),
        (0.09, 10.94),
    ]
    self.kit.add_lathe(
        bm_masonry, cupola_profile, segs=24, smooth=True, mat_idx=4
    )
    # Brass ventilator ball + lightning spire reaching exactly 11.500 m
    self.kit.add_ellipsoid(
        bm_masonry,
        (0.0, 0.0, 11.02),
        (0.125, 0.125, 0.125),
        segs=18,
        rings=12,
        mat_idx=5,
    )
    self.kit.add_cylinder(
        bm_masonry,
        (0.0, 0.0, 11.12),
        (0.0, 0.0, 11.500),
        0.032,
        0.006,
        segs=12,
        mat_idx=5,
    )

    obj_masonry = self.kit.finalize_bmesh_to_object(
        "lighthouse_masonry",
        bm_masonry,
        [
            mat_stone,
            mat_white,
            mat_red,
            mat_door,
            mat_cupola,
            mat_brass,
            mat_win_dark,
        ],
    )

    # --- B. Black-Iron Gallery Catwalk, Railing & Lantern Mullions ---
    bm_iron = bmesh.new()
    # Gallery catwalk deck ring (z = 8.40 -> 8.54 m, r = 1.36 m)
    self.kit.add_lathe(
        bm_iron,
        [(1.26, 8.38), (1.36, 8.44), (1.36, 8.54), (0.84, 8.54), (0.84, 8.42)],
        segs=32,
        smooth=False,
        mat_idx=0,
    )
    # 16 vertical iron railing posts & horizontal handrail rings
    n_posts = 16
    r_rail = 1.29
    ring_top: list[tuple[float, float, float]] = []
    ring_mid: list[tuple[float, float, float]] = []
    for k in range(n_posts):
      ang = 2.0 * math.pi * k / float(n_posts)
      px, py = r_rail * math.cos(ang), r_rail * math.sin(ang)
      self.kit.add_cylinder(
          bm_iron,
          (px, py, 8.52),
          (px, py, 9.42),
          0.022,
          0.020,
          segs=8,
          mat_idx=0,
      )
      # Corbel bracket beneath catwalk
      self.kit.add_box_between(
          bm_iron,
          (0.96 * math.cos(ang), 0.96 * math.sin(ang), 8.05),
          (1.30 * math.cos(ang), 1.30 * math.sin(ang), 8.44),
          0.06,
          0.07,
          mat_idx=0,
      )
      ring_top.append((px, py, 9.42))
      ring_mid.append((px, py, 8.98))
    self.kit.add_swept_tube(
        bm_iron,
        ring_top,
        0.026,
        segs=8,
        closed_loop=True,
        smooth=True,
        mat_idx=0,
    )
    self.kit.add_swept_tube(
        bm_iron,
        ring_mid,
        0.018,
        segs=8,
        closed_loop=True,
        smooth=True,
        mat_idx=0,
    )
    # 8 lantern room vertical mullions + horizontal astragal ring
    for k in range(8):
      ang = 2.0 * math.pi * k / 8.0
      mx, my = 0.85 * math.cos(ang), 0.85 * math.sin(ang)
      self.kit.add_cylinder(
          bm_iron,
          (mx, my, 9.06),
          (mx, my, 10.08),
          0.024,
          0.024,
          segs=8,
          mat_idx=0,
      )
    self.kit.add_swept_tube(
        bm_iron,
        [
            (
                0.85 * math.cos(2.0 * math.pi * k / 24),
                0.85 * math.sin(2.0 * math.pi * k / 24),
                9.57,
            )
            for k in range(24)
        ],
        0.018,
        segs=8,
        closed_loop=True,
        smooth=True,
        mat_idx=0,
    )
    obj_iron = self.kit.finalize_bmesh_to_object(
        "lighthouse_ironwork", bm_iron, [mat_iron]
    )

    # --- C. Glowing Gold Fresnel Beacon Core ---
    bm_beacon = bmesh.new()
    # Stepped concentric Fresnel lens drum (z = 9.14 -> 9.98 m)
    self.kit.add_lathe(
        bm_beacon,
        [
            (0.32, 9.14),
            (0.42, 9.24),
            (0.46, 9.38),
            (0.49, 9.56),
            (0.46, 9.74),
            (0.42, 9.88),
            (0.30, 9.98),
        ],
        segs=24,
        smooth=True,
        mat_idx=0,
    )
    # 4 iconic Fresnel bullseye optic lenses facing +-X, +-Y
    for ang in (0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi):
      self.kit.add_ellipsoid(
          bm_beacon,
          (0.46 * math.cos(ang), 0.46 * math.sin(ang), 9.56),
          (0.14, 0.14, 0.22),
          segs=14,
          rings=10,
          mat_idx=0,
      )
    obj_beacon = self.kit.finalize_bmesh_to_object(
        "lighthouse_beacon", bm_beacon, [mat_beacon]
    )

    # --- D. Translucent Marine Glass Lantern Enclosure ---
    bm_glass = bmesh.new()
    self.kit.add_hollow_cylinder(
        bm_glass,
        9.07,
        10.07,
        r_outer=0.835,
        r_inner=0.795,
        segs=28,
        smooth=True,
        mat_idx=0,
    )
    obj_glass = self.kit.finalize_bmesh_to_object(
        "lighthouse_glass", bm_glass, [mat_glass_preview]
    )

    all_vis = [obj_masonry, obj_iron, obj_beacon, obj_glass]
    self.kit.shift_objects_z_to_ground(all_vis)

    vis_geoms, tex_mats, total_tris, baked_files = self._unwrap_export_and_bake(
        mesh_dir=mesh_dir,
        tex_dir=tex_dir,
        textured_entries=[
            (
                obj_masonry,
                "lighthouse_masonry",
                "lighthouse_masonry_mat",
                38.0,
                self.primary_resolution,
            ),
            (
                obj_iron,
                "lighthouse_ironwork",
                "lighthouse_ironwork_mat",
                38.0,
                self.secondary_resolution,
            ),
        ],
        scalar_entries=[
            (obj_beacon, "lighthouse_beacon", "lighthouse_beacon_mat", 50.0),
            (obj_glass, "lighthouse_glass", "lighthouse_glass_mat", 50.0),
        ],
    )
    scalar_mats = [
        ScalarMaterialSpec(
            name="lighthouse_beacon_mat",
            rgba=(1.0, 0.82, 0.26, 1.0),
            roughness=0.14,
            metallic=0.15,
            specular=0.90,
            emission=2.60,
        ),
        ScalarMaterialSpec(
            name="lighthouse_glass_mat",
            rgba=(0.86, 0.95, 0.99, 0.28),
            roughness=0.06,
            metallic=0.05,
            specular=0.95,
        ),
    ]

    # Clean collision hulls: plinth, steps, tapered tower, gallery deck, lantern+cupola
    c_plinth = bmu.export_convex_hull_col(
        obj_masonry,
        os.path.join(mesh_dir, "lighthouse_plinth_col.obj"),
        clip_bounds_world_m=((-2.0, -2.0, -0.05), (1.70, 2.0, 0.98)),
        max_verts=64,
        name="lighthouse_plinth_col",
    )
    c_tower = bmu.export_convex_hull_col(
        obj_masonry,
        os.path.join(mesh_dir, "lighthouse_tower_col.obj"),
        clip_bounds_world_m=((-1.8, -1.8, 0.92), (1.8, 1.8, 8.44)),
        max_verts=64,
        name="lighthouse_tower_col",
    )
    c_cupola = bmu.export_convex_hull_col(
        [obj_masonry, obj_glass],
        os.path.join(mesh_dir, "lighthouse_cupola_col.obj"),
        clip_bounds_world_m=((-1.5, -1.5, 8.50), (1.5, 1.5, 11.55)),
        max_verts=64,
        name="lighthouse_cupola_col",
    )
    steps_sz = (0.35, 0.54, 0.43)
    gallery_sz = (1.36, 0.52)
    col_specs = self._distribute_masses(
        [
            (
                CollisionGeomSpec(
                    name="lighthouse_plinth_col",
                    geom_type="mesh",
                    mass_kg=45000.0,
                    rgba=(0.20, 0.75, 0.35, 0.45),
                    mesh_name="lighthouse_plinth_col",
                    obj_filename="lighthouse_plinth_col.obj",
                ),
                self.kit.mesh_volume_m3(c_plinth),
                2.4,
            ),
            (
                CollisionGeomSpec(
                    name="lighthouse_steps_col",
                    geom_type="box",
                    mass_kg=3000.0,
                    rgba=(0.25, 0.55, 0.90, 0.45),
                    pos=(1.83, 0.0, 0.43),
                    size=steps_sz,
                ),
                self.kit.primitive_volume_m3("box", steps_sz),
                2.0,
            ),
            (
                CollisionGeomSpec(
                    name="lighthouse_tower_col",
                    geom_type="mesh",
                    mass_kg=115000.0,
                    rgba=(0.20, 0.75, 0.35, 0.45),
                    mesh_name="lighthouse_tower_col",
                    obj_filename="lighthouse_tower_col.obj",
                ),
                self.kit.mesh_volume_m3(c_tower),
                1.6,
            ),
            (
                CollisionGeomSpec(
                    name="lighthouse_gallery_col",
                    geom_type="cylinder",
                    mass_kg=8000.0,
                    rgba=(0.95, 0.55, 0.15, 0.45),
                    pos=(0.0, 0.0, 8.90),
                    size=gallery_sz,
                ),
                self.kit.primitive_volume_m3("cylinder", gallery_sz),
                0.5,
            ),
            (
                CollisionGeomSpec(
                    name="lighthouse_cupola_col",
                    geom_type="mesh",
                    mass_kg=9000.0,
                    rgba=(0.25, 0.55, 0.90, 0.45),
                    mesh_name="lighthouse_cupola_col",
                    obj_filename="lighthouse_cupola_col.obj",
                ),
                self.kit.mesh_volume_m3(c_cupola),
                0.4,
            ),
        ],
        total_mass_kg=180000.0,
    )

    self.writer.write_model_xml(
        os.path.join(asset_dir, "model.xml"),
        model_name=prop_name,
        textured_materials=tex_mats,
        scalar_materials=scalar_mats,
        visual_geoms=vis_geoms,
        collision_geoms=col_specs,
    )
    self._save_optional_blend(prop_name)
    bmin, bmax = self.kit.compute_world_bounds(all_vis)
    return PropBuildSummary(
        prop_name=prop_name,
        asset_dir=asset_dir,
        dims_m=(bmax[0] - bmin[0], bmax[1] - bmin[1], bmax[2] - bmin[2]),
        z_min_m=bmin[2],
        total_mass_kg=sum(c.mass_kg for c in col_specs),
        visual_tris=total_tris,
        visual_geoms=len(vis_geoms),
        collision_geoms=len(col_specs),
        textures=baked_files,
    )

  # ---------------------------------------------------------------------------
  # 3. PALM TREE (H=6.60 m, curved ringed trunk, 3 coconuts, 12 feathery fronds)
  # ---------------------------------------------------------------------------
  def build_palm_tree(self) -> PropBuildSummary:
    """Builds sunlit California coastal palm tree with ringed trunk and 12 fronds."""
    prop_name = "palm_tree"
    bmu.clear_scene()
    asset_dir, mesh_dir, tex_dir = self._prepare_prop_dirs(prop_name)

    mat_bark = self.shaders.make_palm_bark("palm_bark_shader")
    mat_coconut = self.shaders.make_noise_pbr(
        "palm_coconut_shader",
        (82, 56, 32),
        (124, 88, 48),
        roughness_range=(0.76, 0.88),
        scale_xyz=(18.0, 18.0, 18.0),
        bump_strength=0.45,
        bump_distance_m=0.004,
    )
    mat_rachis = self.shaders.make_noise_pbr(
        "palm_rachis_shader",
        (114, 146, 48),
        (152, 178, 66),
        roughness_range=(0.48, 0.60),
        scale_xyz=(10.0, 10.0, 10.0),
        bump_strength=0.20,
        bump_distance_m=0.002,
    )
    mat_foliage = self.shaders.make_palm_foliage("palm_foliage_shader")

    def trunk_center(t: float) -> mathutils.Vector:
      z = 5.34 * t
      x = 0.56 * math.sin(math.pi * (t**0.88)) + 0.24 * (t**1.3)
      y = 0.14 * math.sin(math.pi * t)
      return mathutils.Vector((x, y, z))

    # --- A. Gracefully Curved Annular Ringed Trunk + 3 Coconuts ---
    bm_trunk = bmesh.new()
    n_annuli = 24
    trunk_rings: list[list[tuple[float, float, float]]] = []
    segs = 18

    # Construct sawtooth annular bark rings along trunk curve
    samples: list[tuple[float, float]] = [(0.0, 0.305), (0.03, 0.255)]
    for i in range(n_annuli):
      t0 = 0.04 + (0.95 * i) / n_annuli
      t1 = 0.04 + (0.95 * (i + 0.78)) / n_annuli
      t2 = 0.04 + (0.95 * (i + 0.96)) / n_annuli
      r_base = 0.235 * ((1.0 - t0) ** 0.55) + 0.142 * (t0**0.55)
      samples.append((t0, r_base * 0.93))
      samples.append((t1, r_base * 1.07))
      samples.append((t2, r_base * 0.95))
    samples.append((1.0, 0.165))

    for t, rad in samples:
      c = trunk_center(t)
      c_next = trunk_center(min(1.0, t + 0.005))
      c_prev = trunk_center(max(0.0, t - 0.005))
      tan = (c_next - c_prev).normalized()
      u = mathutils.Vector((0.0, 1.0, 0.0)).cross(tan).normalized()
      v = tan.cross(u).normalized()
      ring: list[tuple[float, float, float]] = []
      for k in range(segs):
        ang = 2.0 * math.pi * k / float(segs)
        # Keep base ring strictly flat at z = 0.000 m
        if t <= 1e-6:
          pt = (c.x + rad * math.cos(ang), c.y + rad * math.sin(ang), 0.0)
        else:
          pt = tuple(c + u * (rad * math.cos(ang)) + v * (rad * math.sin(ang)))
        ring.append(pt)
      trunk_rings.append(ring)

    self.kit.add_loft_rings(
        bm_trunk,
        trunk_rings,
        cap_start=True,
        cap_end=True,
        smooth=True,
        mat_idx=0,
    )

    # Crownshaft bulb at trunk apex
    apex = trunk_center(1.0)
    self.kit.add_ellipsoid(
        bm_trunk,
        (apex.x, apex.y, apex.z + 0.12),
        (0.19, 0.19, 0.24),
        segs=16,
        rings=10,
        mat_idx=0,
    )

    # Cluster of 3 sculpted dark-brown coconuts clearly visible beneath the crown
    for c_ang in (0.45, 2.55, 4.65):
      cx = apex.x + 0.23 * math.cos(c_ang)
      cy = apex.y + 0.23 * math.sin(c_ang)
      cz = apex.z - 0.12
      self.kit.add_ellipsoid(
          bm_trunk,
          (cx, cy, cz),
          (0.125, 0.120, 0.165),
          rot_euler=(0.30 * math.sin(c_ang), -0.30 * math.cos(c_ang), c_ang),
          segs=14,
          rings=10,
          mat_idx=1,
      )

    obj_trunk = self.kit.finalize_bmesh_to_object(
        "palm_trunk", bm_trunk, [mat_bark, mat_coconut]
    )

    # --- B. 12 Sculpted Arched Feathery Green Palm Fronds ---
    bm_fronds = bmesh.new()
    # 5 upper rising fronds + 7 lower sweeping fronds = 12 lush fronds peaking at ~6.60 m
    frond_configs: list[tuple[float, float, float, float]] = []
    # (azimuth_rad, reach_m, peak_rise_m, end_drop_m)
    for k in range(5):
      az = math.radians(18.0 + k * 72.0)
      frond_configs.append((az, 1.95, 1.02, 0.18))
    for k in range(7):
      az = math.radians(k * (360.0 / 7.0))
      frond_configs.append((az, 2.40, 0.54, -1.02))

    crown_origin = mathutils.Vector((apex.x, apex.y, apex.z + 0.12))
    for az, reach, rise, end_z_off in frond_configs:
      dir_xy = mathutils.Vector((math.cos(az), math.sin(az), 0.0))
      lat_xy = mathutils.Vector((-math.sin(az), math.cos(az), 0.0))

      # Smooth parabolic arching rachis spline (14 points)
      n_st = 14
      spine_pts: list[tuple[float, float, float]] = []
      spine_rads: list[float] = []
      for i in range(n_st):
        u = i / float(n_st - 1)
        r_dist = reach * u
        # Arch rises smoothly then sweeps gracefully downward
        z_off = rise * math.sin(math.pi * (u**0.72)) + end_z_off * (u**2.1)
        pt = (
            crown_origin + dir_xy * r_dist + mathutils.Vector((0.0, 0.0, z_off))
        )
        spine_pts.append(tuple(pt))
        spine_rads.append(0.040 * (1.0 - 0.76 * u))

      self.kit.add_swept_tube(
          bm_fronds,
          spine_pts,
          spine_rads,
          segs=6,
          aspect_uv=(1.15, 0.85),
          cap_ends=True,
          smooth=True,
          mat_idx=0,
      )

      # 18 pairs of lush sculpted 3D V-folded lanceolate leaflets along the rachis
      n_pairs = 18
      for p_idx in range(n_pairs):
        u = 0.12 + 0.85 * (p_idx / float(n_pairs - 1))
        # Interpolate along rachis spline
        f_idx = u * (n_st - 1)
        i0 = min(n_st - 2, int(f_idx))
        frac = f_idx - i0
        p_a = mathutils.Vector(spine_pts[i0])
        p_b = mathutils.Vector(spine_pts[i0 + 1])
        p_root = p_a.lerp(p_b, frac)
        tang = (p_b - p_a).normalized()
        up_local = lat_xy.cross(tang).normalized()
        if up_local.z < 0.0:
          up_local = -up_local

        # Envelope: longest, fullest leaflets near mid-frond, tapering at base & tip
        env = math.sin(math.pi * ((u - 0.06) / 0.94))
        leaf_len = 0.30 + 0.42 * max(0.0, env)
        half_w = 0.036 + 0.026 * max(0.0, env)

        for side in (-1.0, 1.0):
          # Angle forward along rachis + splay outward + graceful tropical droop
          out_dir = (
              lat_xy * (side * 0.78) + tang * 0.54 + up_local * 0.22
          ).normalized()
          p_mid = (
              p_root
              + out_dir * (0.50 * leaf_len)
              + mathutils.Vector((0.0, 0.0, -0.05 * leaf_len))
          )
          p_tip = (
              p_root
              + out_dir * leaf_len
              + mathutils.Vector((0.0, 0.0, -0.28 * leaf_len))
          )
          blade_side = tang
          blade_up = (out_dir.cross(blade_side)).normalized()
          if blade_up.z < 0.0:
            blade_up = -blade_up
          self.kit.add_3d_blade(
              bm_fronds,
              p_base=tuple(p_root),
              p_mid=tuple(p_mid),
              p_tip=tuple(p_tip),
              side_vec=tuple(blade_side),
              up_vec=tuple(blade_up),
              half_w_base=0.60 * half_w,
              half_w_mid=half_w,
              thick_base=0.009,
              thick_mid=0.006,
              mat_idx=1,
          )

    obj_fronds = self.kit.finalize_bmesh_to_object(
        "palm_fronds", bm_fronds, [mat_rachis, mat_foliage]
    )

    all_vis = [obj_trunk, obj_fronds]
    self.kit.shift_objects_z_to_ground(all_vis)

    vis_geoms, tex_mats, total_tris, baked_files = self._unwrap_export_and_bake(
        mesh_dir=mesh_dir,
        tex_dir=tex_dir,
        textured_entries=[
            (
                obj_trunk,
                "palm_trunk",
                "palm_trunk_mat",
                50.0,
                self.primary_resolution,
            ),
            (
                obj_fronds,
                "palm_fronds",
                "palm_fronds_mat",
                45.0,
                self.primary_resolution,
            ),
        ],
        scalar_entries=[],
    )

    # 4 overlapping trunk hulls along curved spine + 1 crown canopy envelope hull
    col_entries: list[tuple[CollisionGeomSpec, float, float]] = []
    z_bands = [(0.0, 1.45), (1.38, 2.85), (2.78, 4.20), (4.12, 5.55)]
    for idx, (z0, z1) in enumerate(z_bands):
      c_name = f"palm_trunk_{idx}_col"
      c_path = os.path.join(mesh_dir, f"{c_name}.obj")
      c_obj = bmu.export_convex_hull_col(
          obj_trunk,
          c_path,
          clip_bounds_world_m=((-2.0, -2.0, z0 - 0.02), (2.0, 2.0, z1 + 0.02)),
          max_verts=64,
          name=c_name,
      )
      col_entries.append((
          CollisionGeomSpec(
              name=c_name,
              geom_type="mesh",
              mass_kg=80.0,
              rgba=(0.20, 0.75, 0.35, 0.45),
              mesh_name=c_name,
              obj_filename=f"{c_name}.obj",
          ),
          self.kit.mesh_volume_m3(c_obj),
          1.2 if idx == 0 else 1.0,
      ))

    c_crown = bmu.export_convex_hull_col(
        obj_fronds,
        os.path.join(mesh_dir, "palm_crown_col.obj"),
        max_verts=64,
        name="palm_crown_col",
    )
    col_entries.append((
        CollisionGeomSpec(
            name="palm_crown_col",
            geom_type="mesh",
            mass_kg=75.0,
            rgba=(0.25, 0.55, 0.90, 0.40),
            mesh_name="palm_crown_col",
            obj_filename="palm_crown_col.obj",
        ),
        self.kit.mesh_volume_m3(c_crown),
        0.04,  # Airy foliage canopy density much lighter than solid timber trunk
    ))
    col_specs = self._distribute_masses(col_entries, total_mass_kg=420.0)

    self.writer.write_model_xml(
        os.path.join(asset_dir, "model.xml"),
        model_name=prop_name,
        textured_materials=tex_mats,
        scalar_materials=[],
        visual_geoms=vis_geoms,
        collision_geoms=col_specs,
    )
    self._save_optional_blend(prop_name)
    bmin, bmax = self.kit.compute_world_bounds(all_vis)
    return PropBuildSummary(
        prop_name=prop_name,
        asset_dir=asset_dir,
        dims_m=(bmax[0] - bmin[0], bmax[1] - bmin[1], bmax[2] - bmin[2]),
        z_min_m=bmin[2],
        total_mass_kg=sum(c.mass_kg for c in col_specs),
        visual_tris=total_tris,
        visual_geoms=len(vis_geoms),
        collision_geoms=len(col_specs),
        textures=baked_files,
    )

  # ---------------------------------------------------------------------------
  # 4. BEACH UMBRELLA (H=2.35 m, canopy D=2.20 m, red & cream 8-panel scalloped)
  # ---------------------------------------------------------------------------
  def build_beach_umbrella(self) -> PropBuildSummary:
    """Builds classic 8-panel red-and-cream striped scalloped canvas beach umbrella."""
    prop_name = "beach_umbrella"
    bmu.clear_scene()
    asset_dir, mesh_dir, tex_dir = self._prepare_prop_dirs(prop_name)

    mat_red = self.shaders.make_canvas_weave(
        "umb_red_shader", (188, 30, 36), (220, 44, 48), roughness=0.82
    )
    mat_cream = self.shaders.make_canvas_weave(
        "umb_cream_shader", (236, 224, 198), (250, 244, 226), roughness=0.84
    )
    mat_teak = self.shaders.make_wood_grain(
        "umb_teak_shader",
        (174, 114, 58),
        (118, 68, 32),
        grain_axis="Z",
        grain_scale=22.0,
        roughness_range=(0.34, 0.46),
    )
    mat_brass = self.shaders.make_noise_pbr(
        "umb_brass_shader",
        (214, 174, 72),
        (238, 206, 108),
        roughness_range=(0.20, 0.28),
        metallic=0.90,
        bump_strength=0.06,
    )
    mat_base = self.shaders.make_noise_pbr(
        "umb_base_shader",
        (56, 54, 52),
        (78, 74, 70),
        roughness_range=(0.50, 0.62),
        metallic=0.55,
        bump_strength=0.22,
    )

    # --- A. 8-Panel Scalloped Domed Canvas Canopy (D = 2.20 m, r = 1.10 m) ---
    bm_canopy = bmesh.new()
    n_panels = 8
    sub_per_panel = 4
    n_ang = n_panels * sub_per_panel  # 32 angular samples
    r_max = 1.100
    z_peak = 2.250
    z_eave = 1.810
    valance_drop = 0.145
    shell_thick = 0.008

    # Radial stations along top dome (7 rings) + hanging scalloped valance (2 rings)
    u_dome = [0.025, 0.18, 0.36, 0.54, 0.72, 0.88, 1.00]
    outer_rings: list[list[tuple[float, float, float]]] = []
    inner_rings: list[list[tuple[float, float, float]]] = []

    def canopy_point(
        u_rad: float, k: int, is_valance: bool, val_frac: float
    ) -> tuple[float, float, float]:
      ang = 2.0 * math.pi * k / float(n_ang)
      panel_u = (k % sub_per_panel) / float(sub_per_panel)
      # Gentle fabric sag between radial ribs (0 at ribs, max at panel center)
      sag = math.sin(math.pi * panel_u)
      if not is_valance:
        r = r_max * u_rad * (1.0 - 0.015 * sag * u_rad)
        z = (
            z_peak
            - (z_peak - z_eave) * (u_rad**1.55)
            - 0.022 * sag * (u_rad**1.3)
        )
      else:
        r = r_max * (1.0 - 0.015 * sag) * (1.0 + 0.012 * val_frac)
        # Iconic scalloped bottom edge (2 graceful lobes per panel)
        scallop = 0.048 * abs(math.sin(2.0 * math.pi * panel_u))
        z = z_eave - val_frac * (valance_drop - scallop)
      return (r * math.cos(ang), r * math.sin(ang), z)

    for u_r in u_dome:
      o_r: list[tuple[float, float, float]] = []
      i_r: list[tuple[float, float, float]] = []
      for k in range(n_ang):
        px, py, pz = canopy_point(u_r, k, False, 0.0)
        o_r.append((px, py, pz))
        i_r.append((px * 0.994, py * 0.994, pz - shell_thick))
      outer_rings.append(o_r)
      inner_rings.append(i_r)

    for vf in (0.5, 1.0):
      o_r = []
      i_r = []
      for k in range(n_ang):
        px, py, pz = canopy_point(1.0, k, True, vf)
        o_r.append((px, py, pz))
        i_r.append((px * 0.992, py * 0.992, pz))
      outer_rings.append(o_r)
      inner_rings.append(i_r)

    # Stitch outer surface -> bottom valance hem -> inner surface -> peak hub cap
    # forming one watertight closed canopy shell!
    all_rings = outer_rings + list(reversed(inner_rings))

    def panel_mat_fn(ring_idx: int, sec_idx: int) -> int:
      del ring_idx
      panel_id = sec_idx // sub_per_panel
      return 0 if (panel_id % 2 == 0) else 1

    self.kit.add_loft_rings(
        bm_canopy,
        all_rings,
        cap_start=True,
        cap_end=True,
        smooth=True,
        sector_mat_fn=panel_mat_fn,
    )
    obj_canopy = self.kit.finalize_bmesh_to_object(
        "umbrella_canopy", bm_canopy, [mat_red, mat_cream]
    )

    # --- B. Turned Teak Wood Pole, Weighted Coastal Base, Ribs & Acorn Finial ---
    bm_pole = bmesh.new()
    # Weighted coastal sand/boardwalk stand base (flush z = 0.000 m)
    self.kit.add_lathe(
        bm_pole,
        [
            (0.165, 0.000),
            (0.165, 0.025),
            (0.145, 0.048),
            (0.055, 0.060),
            (0.036, 0.095),
        ],
        segs=24,
        smooth=True,
        mat_idx=2,
    )
    # Main turned teak wood pole (z = 0.08 -> 2.26 m)
    self.kit.add_lathe(
        bm_pole,
        [
            (0.022, 0.080),
            (0.022, 1.090),
            (0.025, 1.110),
            (0.022, 1.180),
            (0.022, 1.660),
            (0.036, 1.685),  # Lower runner hub
            (0.036, 1.745),
            (0.022, 1.765),
            (0.022, 2.245),
        ],
        segs=20,
        smooth=True,
        mat_idx=0,
    )
    # Brass locking ferrule at mid-pole + peak brass washer collar
    self.kit.add_lathe(
        bm_pole,
        [(0.0255, 1.095), (0.0265, 1.135), (0.0255, 1.175)],
        segs=20,
        smooth=True,
        mat_idx=1,
    )
    self.kit.add_lathe(
        bm_pole,
        [(0.048, 2.242), (0.048, 2.256), (0.030, 2.262)],
        segs=20,
        smooth=True,
        mat_idx=1,
    )
    # Classic turned wooden acorn finial peaking at exactly H = 2.350 m
    self.kit.add_lathe(
        bm_pole,
        [
            (0.026, 2.260),
            (0.018, 2.275),
            (0.032, 2.305),
            (0.028, 2.328),
            (0.014, 2.342),
            (0.004, 2.350),
        ],
        segs=20,
        smooth=True,
        mat_idx=0,
    )
    # 8 curved wooden ribs + 8 stretcher struts under canopy
    for p_idx in range(n_panels):
      ang = 2.0 * math.pi * p_idx / float(n_panels)
      ca, sa = math.cos(ang), math.sin(ang)
      rib_pts = [
          (
              r_max * u * ca,
              r_max * u * sa,
              z_peak - (z_peak - z_eave) * (u**1.55) - 0.016,
          )
          for u in (0.03, 0.25, 0.50, 0.75, 0.98)
      ]
      self.kit.add_swept_tube(
          bm_pole, rib_pts, 0.008, segs=6, smooth=False, mat_idx=0
      )
      # Stretcher arm from runner hub (z=1.715) to mid-rib
      mid_rib = rib_pts[2]
      self.kit.add_cylinder(
          bm_pole,
          (0.034 * ca, 0.034 * sa, 1.715),
          (mid_rib[0], mid_rib[1], mid_rib[2]),
          0.007,
          0.007,
          segs=6,
          mat_idx=0,
      )

    obj_pole = self.kit.finalize_bmesh_to_object(
        "umbrella_pole", bm_pole, [mat_teak, mat_brass, mat_base]
    )

    all_vis = [obj_canopy, obj_pole]
    self.kit.shift_objects_z_to_ground(all_vis)

    vis_geoms, tex_mats, total_tris, baked_files = self._unwrap_export_and_bake(
        mesh_dir=mesh_dir,
        tex_dir=tex_dir,
        textured_entries=[
            (
                obj_canopy,
                "umbrella_canopy",
                "umbrella_canopy_mat",
                38.0,
                self.primary_resolution,
            ),
            (
                obj_pole,
                "umbrella_pole",
                "umbrella_pole_mat",
                38.0,
                self.secondary_resolution,
            ),
        ],
        scalar_entries=[],
    )

    c_canopy = bmu.export_convex_hull_col(
        obj_canopy,
        os.path.join(mesh_dir, "umbrella_canopy_col.obj"),
        max_verts=64,
        name="umbrella_canopy_col",
    )
    base_sz = (0.165, 0.028)
    pole_sz = (0.025, 1.150)
    col_specs = self._distribute_masses(
        [
            (
                CollisionGeomSpec(
                    name="umbrella_base_col",
                    geom_type="cylinder",
                    mass_kg=3.0,
                    rgba=(0.20, 0.75, 0.35, 0.45),
                    pos=(0.0, 0.0, 0.028),
                    size=base_sz,
                ),
                self.kit.primitive_volume_m3("cylinder", base_sz),
                4.5,
            ),
            (
                CollisionGeomSpec(
                    name="umbrella_pole_col",
                    geom_type="cylinder",
                    mass_kg=1.4,
                    rgba=(0.95, 0.55, 0.15, 0.45),
                    pos=(0.0, 0.0, 1.200),
                    size=pole_sz,
                ),
                self.kit.primitive_volume_m3("cylinder", pole_sz),
                1.0,
            ),
            (
                CollisionGeomSpec(
                    name="umbrella_canopy_col",
                    geom_type="mesh",
                    mass_kg=1.1,
                    rgba=(0.25, 0.55, 0.90, 0.40),
                    mesh_name="umbrella_canopy_col",
                    obj_filename="umbrella_canopy_col.obj",
                ),
                self.kit.mesh_volume_m3(c_canopy),
                0.008,  # Hollow fabric dome is much lighter per hull m^3 than solid base
            ),
        ],
        total_mass_kg=5.5,
    )

    self.writer.write_model_xml(
        os.path.join(asset_dir, "model.xml"),
        model_name=prop_name,
        textured_materials=tex_mats,
        scalar_materials=[],
        visual_geoms=vis_geoms,
        collision_geoms=col_specs,
    )
    self._save_optional_blend(prop_name)
    bmin, bmax = self.kit.compute_world_bounds(all_vis)
    return PropBuildSummary(
        prop_name=prop_name,
        asset_dir=asset_dir,
        dims_m=(bmax[0] - bmin[0], bmax[1] - bmin[1], bmax[2] - bmin[2]),
        z_min_m=bmin[2],
        total_mass_kg=sum(c.mass_kg for c in col_specs),
        visual_tris=total_tris,
        visual_geoms=len(vis_geoms),
        collision_geoms=len(col_specs),
        textures=baked_files,
    )

  # ---------------------------------------------------------------------------
  # 5. COASTAL BENCH (L=1.65 m along Y, D=0.62 m along X, H=0.84 m, +X front)
  # ---------------------------------------------------------------------------
  def build_coastal_bench(self) -> PropBuildSummary:
    """Builds classic boardwalk park bench with cedar slats and ornate iron legs."""
    prop_name = "coastal_bench"
    bmu.clear_scene()
    asset_dir, mesh_dir, tex_dir = self._prepare_prop_dirs(prop_name)

    mat_cedar_a = self.shaders.make_wood_grain(
        "bench_cedar_a_shader",
        (184, 122, 70),
        (132, 78, 42),
        grain_axis="Y",
        grain_scale=18.0,
        roughness_range=(0.60, 0.74),
    )
    mat_cedar_b = self.shaders.make_wood_grain(
        "bench_cedar_b_shader",
        (168, 108, 60),
        (118, 68, 36),
        grain_axis="Y",
        grain_scale=16.0,
        roughness_range=(0.64, 0.78),
    )
    mat_iron = self.shaders.make_noise_pbr(
        "bench_iron_shader",
        (28, 32, 36),
        (46, 52, 58),
        roughness_range=(0.36, 0.48),
        metallic=0.84,
        scale_xyz=(14.0, 14.0, 14.0),
        bump_strength=0.24,
        bump_distance_m=0.0018,
    )

    bench_len_y = 1.650

    # --- A. 9 Sculpted Weathered Cedar Wood Slats ---
    bm_slats = bmesh.new()
    # Seat slats: (x, z, pitch_deg_around_Y) forming ergonomic contoured waterfall seat
    seat_slats = [
        (0.245, 0.415, 22.0),  # Rolled front waterfall edge
        (0.162, 0.432, 4.0),
        (0.072, 0.428, -4.0),
        (-0.018, 0.418, -8.0),
        (-0.106, 0.408, -10.0),
    ]
    # Backrest slats: reclined comfortably toward -X up to H = 0.840 m
    back_slats = [
        (-0.172, 0.525, 72.0),
        (-0.205, 0.618, 71.0),
        (-0.238, 0.712, 70.0),
        (-0.272, 0.806, 69.0),
    ]
    for idx, (sx, sz, pitch_deg) in enumerate(seat_slats + back_slats):
      self.kit.add_box(
          bm_slats,
          center=(sx, 0.0, sz),
          size=(0.074, bench_len_y, 0.026),
          rot_euler=(0.0, math.radians(pitch_deg), 0.0),
          bevel_m=0.004,
          mat_idx=(idx % 2),
      )

    obj_slats = self.kit.finalize_bmesh_to_object(
        "bench_slats", bm_slats, [mat_cedar_a, mat_cedar_b]
    )

    # --- B. Ornate Dark Cast-Iron Curved Legs, Scrolled Armrests & Center Strap ---
    bm_iron = bmesh.new()
    for side_y in (-0.695, 0.695):
      # Seat-to-back continuous curved iron spine supporting all 9 slats
      spine_pts = [
          (0.268, side_y, 0.395),
          (0.165, side_y, 0.412),
          (0.055, side_y, 0.405),
          (-0.065, side_y, 0.390),
          (-0.148, side_y, 0.405),
          (-0.192, side_y, 0.530),
          (-0.228, side_y, 0.630),
          (-0.262, side_y, 0.730),
          (-0.294, side_y, 0.822),
      ]
      self.kit.add_swept_tube(
          bm_iron,
          spine_pts,
          0.022,
          segs=8,
          aspect_uv=(0.75, 1.25),
          smooth=True,
          mat_idx=0,
      )
      # Curved cabriole front leg (splaying gracefully to x = +0.295, z = 0.015)
      front_leg = [
          (0.205, side_y, 0.405),
          (0.245, side_y, 0.270),
          (0.262, side_y, 0.130),
          (0.292, side_y, 0.014),
      ]
      self.kit.add_swept_tube(
          bm_iron,
          front_leg,
          [0.022, 0.020, 0.018, 0.020],
          segs=8,
          smooth=True,
          mat_idx=0,
      )
      # Front flat cast-iron foot pad flush at z = 0.000 m
      self.kit.add_box(
          bm_iron,
          center=(0.292, side_y, 0.010),
          size=(0.066, 0.052, 0.020),
          bevel_m=0.003,
          mat_idx=0,
      )
      # Curved rear leg (splaying gracefully to x = -0.295, z = 0.015)
      rear_leg = [
          (-0.155, side_y, 0.405),
          (-0.205, side_y, 0.270),
          (-0.245, side_y, 0.130),
          (-0.290, side_y, 0.014),
      ]
      self.kit.add_swept_tube(
          bm_iron,
          rear_leg,
          [0.022, 0.020, 0.018, 0.020],
          segs=8,
          smooth=True,
          mat_idx=0,
      )
      # Rear flat foot pad flush at z = 0.000 m
      self.kit.add_box(
          bm_iron,
          center=(-0.290, side_y, 0.010),
          size=(0.066, 0.052, 0.020),
          bevel_m=0.003,
          mat_idx=0,
      )
      # Graceful scrolled armrest rising from front leg up to back spine
      arm_pts = [
          (0.215, side_y, 0.410),
          (0.228, side_y, 0.515),
          (0.242, side_y, 0.590),
          (0.205, side_y, 0.625),
          (0.080, side_y, 0.628),
          (-0.065, side_y, 0.618),
          (-0.218, side_y, 0.608),
      ]
      self.kit.add_swept_tube(
          bm_iron,
          arm_pts,
          0.019,
          segs=8,
          aspect_uv=(1.3, 0.8),
          smooth=True,
          mat_idx=0,
      )
      # Front decorative armrest scroll curl
      scroll_arm = [
          (0.242, side_y, 0.588),
          (0.276, side_y, 0.562),
          (0.268, side_y, 0.525),
          (0.236, side_y, 0.528),
      ]
      self.kit.add_swept_tube(
          bm_iron, scroll_arm, 0.012, segs=8, smooth=True, mat_idx=0
      )

      # Decorative Victorian S-scroll brace between front and rear legs
      brace_pts = [
          (0.240, side_y, 0.240),
          (0.115, side_y, 0.300),
          (0.000, side_y, 0.225),
          (-0.115, side_y, 0.295),
          (-0.210, side_y, 0.235),
      ]
      self.kit.add_swept_tube(
          bm_iron, brace_pts, 0.012, segs=8, smooth=True, mat_idx=0
      )
      # Lower horizontal stretcher bar
      self.kit.add_cylinder(
          bm_iron,
          (0.260, side_y, 0.145),
          (-0.245, side_y, 0.145),
          0.013,
          0.013,
          segs=8,
          mat_idx=0,
      )

      # Carriage bolt heads on the visible face of every cedar slat
      for sx, sz, pitch_deg in seat_slats + back_slats:
        pr = math.radians(pitch_deg)
        nx = math.sin(pr)
        nz = math.cos(pr)
        self.kit.add_ellipsoid(
            bm_iron,
            (sx + 0.014 * nx, side_y, sz + 0.014 * nz),
            (0.008, 0.008, 0.008),
            segs=8,
            rings=6,
            mat_idx=0,
        )

    # Center iron reinforcement strap & diagonal under-seat tie rods
    center_strap = [
        (0.245, 0.0, 0.398),
        (0.070, 0.0, 0.408),
        (-0.125, 0.0, 0.395),
        (-0.205, 0.0, 0.560),
        (-0.285, 0.0, 0.805),
    ]
    self.kit.add_swept_tube(
        bm_iron,
        center_strap,
        0.014,
        segs=8,
        aspect_uv=(0.6, 1.4),
        smooth=True,
        mat_idx=0,
    )
    for side_y in (-0.695, 0.695):
      self.kit.add_cylinder(
          bm_iron,
          (0.04, 0.0, 0.395),
          (-0.08, side_y, 0.255),
          0.010,
          0.010,
          segs=8,
          mat_idx=0,
      )

    obj_iron = self.kit.finalize_bmesh_to_object(
        "bench_iron", bm_iron, [mat_iron]
    )

    all_vis = [obj_slats, obj_iron]
    self.kit.shift_objects_z_to_ground(all_vis)

    vis_geoms, tex_mats, total_tris, baked_files = self._unwrap_export_and_bake(
        mesh_dir=mesh_dir,
        tex_dir=tex_dir,
        textured_entries=[
            (
                obj_slats,
                "bench_slats",
                "bench_slats_mat",
                35.0,
                self.primary_resolution,
            ),
            (
                obj_iron,
                "bench_iron",
                "bench_iron_mat",
                40.0,
                self.secondary_resolution,
            ),
        ],
        scalar_entries=[],
    )

    # 5 clean convex hulls: seat, backrest, center iron strap, left & right iron frames
    c_seat = bmu.export_convex_hull_col(
        [obj_slats, obj_iron],
        os.path.join(mesh_dir, "bench_seat_col.obj"),
        clip_bounds_world_m=((-0.18, -0.90, 0.35), (0.35, 0.90, 0.48)),
        max_verts=64,
        name="bench_seat_col",
    )
    c_back = bmu.export_convex_hull_col(
        [obj_slats, obj_iron],
        os.path.join(mesh_dir, "bench_back_col.obj"),
        clip_bounds_world_m=((-0.36, -0.90, 0.45), (-0.11, 0.90, 0.90)),
        max_verts=64,
        name="bench_back_col",
    )
    c_center = bmu.export_convex_hull_col(
        obj_iron,
        os.path.join(mesh_dir, "bench_center_brace_col.obj"),
        clip_bounds_world_m=((-0.20, -0.72, 0.23), (0.12, 0.72, 0.42)),
        max_verts=64,
        name="bench_center_brace_col",
    )
    c_left = bmu.export_convex_hull_col(
        obj_iron,
        os.path.join(mesh_dir, "bench_left_frame_col.obj"),
        clip_bounds_world_m=((-0.36, 0.55, -0.02), (0.36, 0.85, 0.86)),
        max_verts=64,
        name="bench_left_frame_col",
    )
    c_right = bmu.export_convex_hull_col(
        obj_iron,
        os.path.join(mesh_dir, "bench_right_frame_col.obj"),
        clip_bounds_world_m=((-0.36, -0.85, -0.02), (0.36, -0.55, 0.86)),
        max_verts=64,
        name="bench_right_frame_col",
    )
    col_specs = self._distribute_masses(
        [
            (
                CollisionGeomSpec(
                    name="bench_seat_col",
                    geom_type="mesh",
                    mass_kg=7.0,
                    rgba=(0.25, 0.55, 0.90, 0.45),
                    mesh_name="bench_seat_col",
                    obj_filename="bench_seat_col.obj",
                ),
                self.kit.mesh_volume_m3(c_seat),
                0.7,
            ),
            (
                CollisionGeomSpec(
                    name="bench_back_col",
                    geom_type="mesh",
                    mass_kg=5.5,
                    rgba=(0.25, 0.55, 0.90, 0.45),
                    mesh_name="bench_back_col",
                    obj_filename="bench_back_col.obj",
                ),
                self.kit.mesh_volume_m3(c_back),
                0.7,
            ),
            (
                CollisionGeomSpec(
                    name="bench_center_brace_col",
                    geom_type="mesh",
                    mass_kg=1.5,
                    rgba=(0.95, 0.55, 0.15, 0.45),
                    mesh_name="bench_center_brace_col",
                    obj_filename="bench_center_brace_col.obj",
                ),
                self.kit.mesh_volume_m3(c_center),
                0.4,
            ),
            (
                CollisionGeomSpec(
                    name="bench_left_frame_col",
                    geom_type="mesh",
                    mass_kg=10.0,
                    rgba=(0.20, 0.75, 0.35, 0.45),
                    mesh_name="bench_left_frame_col",
                    obj_filename="bench_left_frame_col.obj",
                ),
                self.kit.mesh_volume_m3(c_left),
                2.8,
            ),
            (
                CollisionGeomSpec(
                    name="bench_right_frame_col",
                    geom_type="mesh",
                    mass_kg=10.0,
                    rgba=(0.20, 0.75, 0.35, 0.45),
                    mesh_name="bench_right_frame_col",
                    obj_filename="bench_right_frame_col.obj",
                ),
                self.kit.mesh_volume_m3(c_right),
                2.8,
            ),
        ],
        total_mass_kg=34.0,
    )

    self.writer.write_model_xml(
        os.path.join(asset_dir, "model.xml"),
        model_name=prop_name,
        textured_materials=tex_mats,
        scalar_materials=[],
        visual_geoms=vis_geoms,
        collision_geoms=col_specs,
    )
    self._save_optional_blend(prop_name)
    bmin, bmax = self.kit.compute_world_bounds(all_vis)
    return PropBuildSummary(
        prop_name=prop_name,
        asset_dir=asset_dir,
        dims_m=(bmax[0] - bmin[0], bmax[1] - bmin[1], bmax[2] - bmin[2]),
        z_min_m=bmin[2],
        total_mass_kg=sum(c.mass_kg for c in col_specs),
        visual_tris=total_tris,
        visual_geoms=len(vis_geoms),
        collision_geoms=len(col_specs),
        textures=baked_files,
    )

  # ---------------------------------------------------------------------------
  # 6. PIER LAMP (H=3.45 m, fluted cast-iron base, gooseneck + amber globe)
  # ---------------------------------------------------------------------------
  def build_pier_lamp(self) -> PropBuildSummary:
    """Builds vintage coastal boardwalk streetlamp with gooseneck & amber lantern."""
    prop_name = "pier_lamp"
    bmu.clear_scene()
    asset_dir, mesh_dir, tex_dir = self._prepare_prop_dirs(prop_name)

    mat_iron = self.shaders.make_noise_pbr(
        "lamp_iron_shader",
        (26, 32, 35),
        (48, 56, 54),
        roughness_range=(0.34, 0.46),
        metallic=0.86,
        scale_xyz=(12.0, 12.0, 12.0),
        bump_strength=0.22,
        bump_distance_m=0.002,
    )
    mat_brass = self.shaders.make_noise_pbr(
        "lamp_brass_shader",
        (198, 160, 72),
        (228, 192, 98),
        roughness_range=(0.24, 0.34),
        metallic=0.88,
        bump_strength=0.10,
    )
    mat_bulb_preview = self.shaders.make_noise_pbr(
        "lamp_bulb_shader",
        (255, 224, 120),
        (255, 245, 190),
        roughness_range=(0.12, 0.16),
    )
    mat_glass_preview = self.shaders.make_noise_pbr(
        "lamp_glass_shader",
        (255, 232, 168),
        (255, 244, 200),
        roughness_range=(0.10, 0.14),
    )

    # --- A. Fluted Cast-Iron Base, Tapered Post, Gooseneck & Lantern Cage ---
    bm_iron = bmesh.new()
    # Octagonal stepped cast-iron plinth (z = 0.00 -> 0.24 m)
    self.kit.add_lathe(
        bm_iron,
        [
            (0.235, 0.000),
            (0.235, 0.110),
            (0.205, 0.145),
            (0.185, 0.220),
            (0.158, 0.245),
        ],
        segs=8,
        phase_rad=math.pi / 8.0,
        smooth=False,
        mat_idx=0,
    )
    # 16-fluted pedestal column (z = 0.24 -> 0.86 m)
    self.kit.add_lathe(
        bm_iron,
        [(0.156, 0.240), (0.142, 0.450), (0.122, 0.680), (0.105, 0.860)],
        segs=32,
        flute_amp=0.011,
        flute_freq=16,
        smooth=True,
        mat_idx=0,
    )
    # Decorative cast-iron & brass collar transition + tapered post (z = 0.86 -> 2.74 m)
    self.kit.add_lathe(
        bm_iron,
        [
            (0.118, 0.860),
            (0.124, 0.900),
            (0.095, 0.945),
            (0.072, 1.020),
            (0.062, 1.800),
            (0.076, 1.840),  # Mid decorative collar
            (0.076, 1.880),
            (0.056, 1.915),
            (0.044, 2.740),
        ],
        segs=20,
        smooth=True,
        ring_mat_fn=lambda i: 1 if i in (0, 5) else 0,
    )

    # Vintage ladder-rest crossbar (along +-Y at z = 2.48 m) with spherical finials
    self.kit.add_cylinder(
        bm_iron,
        (0.0, -0.24, 2.48),
        (0.0, 0.24, 2.48),
        0.016,
        0.016,
        segs=10,
        mat_idx=0,
    )
    for sy in (-0.25, 0.25):
      self.kit.add_ellipsoid(
          bm_iron,
          (0.0, sy, 2.48),
          (0.026, 0.026, 0.026),
          segs=10,
          rings=8,
          mat_idx=1,
      )

    # Graceful curved gooseneck arch overhanging +X to x = 0.52 m, peaking at z = 3.41 m
    gooseneck_pts: list[tuple[float, float, float]] = []
    for i in range(17):
      t = i / 16.0
      ang = math.pi * t
      # Smooth arch from (0, 0, 2.72) up to crest (0.27, 0, 3.38) down to (0.52, 0, 3.22)
      gx = 0.52 * (0.5 * (1.0 - math.cos(ang)))
      gz = 2.72 + 0.50 * t + 0.44 * math.sin(ang)
      gooseneck_pts.append((gx, 0.0, gz))
    self.kit.add_swept_tube(
        bm_iron,
        gooseneck_pts,
        [0.042 * (1.0 - 0.36 * (i / 16.0)) for i in range(17)],
        segs=12,
        smooth=True,
        mat_idx=0,
    )
    # Decorative crest finial at top of gooseneck arch reaching exactly H = 3.450 m
    crest = gooseneck_pts[8]
    self.kit.add_cylinder(
        bm_iron,
        (crest[0], 0.0, crest[2] + 0.02),
        (crest[0], 0.0, 3.450),
        0.016,
        0.004,
        segs=10,
        mat_idx=1,
    )

    # Ornate wrought-iron S-scroll bracket supporting the gooseneck
    scroll_pts = [
        (0.038, 0.0, 2.66),
        (0.115, 0.0, 2.72),
        (0.165, 0.0, 2.86),
        (0.195, 0.0, 3.04),
        (0.255, 0.0, 3.19),
        (0.350, 0.0, 3.28),
    ]
    self.kit.add_swept_tube(
        bm_iron, scroll_pts, 0.013, segs=8, smooth=True, mat_idx=0
    )
    # Decorative scroll curl loop inside bracket
    curl_pts = [
        (0.165, 0.0, 2.86),
        (0.220, 0.0, 2.83),
        (0.235, 0.0, 2.91),
        (0.195, 0.0, 2.95),
    ]
    self.kit.add_swept_tube(
        bm_iron, curl_pts, 0.010, segs=8, smooth=True, mat_idx=0
    )

    # Classical hexagonal hanging lantern hood + 6 cage ribs + bottom finial (x = 0.52 m)
    lx = 0.520
    self.kit.add_lathe(
        bm_iron,
        [
            (0.195, 3.035),
            (0.215, 3.055),
            (0.175, 3.110),
            (0.110, 3.175),
            (0.055, 3.210),
            (0.034, 3.245),
        ],
        segs=6,
        center_xy=(lx, 0.0),
        smooth=False,
        mat_idx=0,
    )
    # Bottom lantern cup & finial pendant
    self.kit.add_lathe(
        bm_iron,
        [(0.010, 2.625), (0.028, 2.660), (0.072, 2.700), (0.088, 2.725)],
        segs=12,
        center_xy=(lx, 0.0),
        smooth=True,
        mat_idx=0,
    )
    # 6 slender wrought-iron lantern cage ribs curving around the glass globe
    for k in range(6):
      ang = 2.0 * math.pi * k / 6.0
      ca, sa = math.cos(ang), math.sin(ang)
      rib = [
          (lx + 0.175 * ca, 0.175 * sa, 3.045),
          (lx + 0.168 * ca, 0.168 * sa, 2.940),
          (lx + 0.142 * ca, 0.142 * sa, 2.820),
          (lx + 0.085 * ca, 0.085 * sa, 2.715),
      ]
      self.kit.add_swept_tube(
          bm_iron, rib, 0.008, segs=6, smooth=True, mat_idx=0
      )

    obj_iron = self.kit.finalize_bmesh_to_object(
        "lamp_iron", bm_iron, [mat_iron, mat_brass]
    )

    # --- B. Warm Glowing Amber-Cream Filament Bulb Core ---
    bm_bulb = bmesh.new()
    self.kit.add_ellipsoid(
        bm_bulb,
        (lx, 0.0, 2.905),
        (0.068, 0.068, 0.095),
        segs=16,
        rings=12,
        mat_idx=0,
    )
    obj_bulb = self.kit.finalize_bmesh_to_object(
        "lamp_bulb", bm_bulb, [mat_bulb_preview]
    )

    # --- C. Translucent Acorn Amber-Cream Glass Globe ---
    bm_glass = bmesh.new()
    globe_r_z = [
        (0.082, 2.725),
        (0.118, 2.785),
        (0.146, 2.875),
        (0.152, 2.965),
        (0.136, 3.040),
    ]
    # Build watertight double-walled glass acorn shell
    g_segs = 20
    outer_g: list[list[tuple[float, float, float]]] = []
    inner_g: list[list[tuple[float, float, float]]] = []
    for r, z in globe_r_z:
      o_ring = [
          (
              lx + r * math.cos(2.0 * math.pi * k / g_segs),
              r * math.sin(2.0 * math.pi * k / g_segs),
              z,
          )
          for k in range(g_segs)
      ]
      ri = max(0.01, r - 0.010)
      i_ring = [
          (
              lx + ri * math.cos(2.0 * math.pi * k / g_segs),
              ri * math.sin(2.0 * math.pi * k / g_segs),
              z,
          )
          for k in range(g_segs)
      ]
      outer_g.append(o_ring)
      inner_g.append(i_ring)
    self.kit.add_loft_rings(
        bm_glass,
        outer_g + list(reversed(inner_g)),
        cap_start=True,
        cap_end=True,
        smooth=True,
        mat_idx=0,
    )
    obj_glass = self.kit.finalize_bmesh_to_object(
        "lamp_glass", bm_glass, [mat_glass_preview]
    )

    all_vis = [obj_iron, obj_bulb, obj_glass]
    self.kit.shift_objects_z_to_ground(all_vis)

    vis_geoms, tex_mats, total_tris, baked_files = self._unwrap_export_and_bake(
        mesh_dir=mesh_dir,
        tex_dir=tex_dir,
        textured_entries=[
            (
                obj_iron,
                "lamp_iron",
                "lamp_iron_mat",
                38.0,
                self.primary_resolution,
            ),
        ],
        scalar_entries=[
            (obj_bulb, "lamp_bulb", "lamp_bulb_mat", 50.0),
            (obj_glass, "lamp_glass", "lamp_glass_mat", 50.0),
        ],
    )
    scalar_mats = [
        ScalarMaterialSpec(
            name="lamp_bulb_mat",
            rgba=(1.0, 0.84, 0.36, 1.0),
            roughness=0.12,
            metallic=0.0,
            specular=0.80,
            emission=2.80,
        ),
        ScalarMaterialSpec(
            name="lamp_glass_mat",
            rgba=(1.0, 0.87, 0.56, 0.46),
            roughness=0.12,
            metallic=0.02,
            specular=0.90,
            emission=0.45,
        ),
    ]

    c_base = bmu.export_convex_hull_col(
        obj_iron,
        os.path.join(mesh_dir, "lamp_base_col.obj"),
        clip_bounds_world_m=((-0.30, -0.30, -0.02), (0.30, 0.30, 0.98)),
        max_verts=64,
        name="lamp_base_col",
    )
    c_arm = bmu.export_convex_hull_col(
        obj_iron,
        os.path.join(mesh_dir, "lamp_arm_col.obj"),
        clip_bounds_world_m=((-0.08, -0.08, 2.64), (0.58, 0.08, 3.48)),
        max_verts=64,
        name="lamp_arm_col",
    )
    c_lantern = bmu.export_convex_hull_col(
        [obj_iron, obj_glass],
        os.path.join(mesh_dir, "lamp_lantern_col.obj"),
        clip_bounds_world_m=((0.28, -0.26, 2.60), (0.78, 0.26, 3.26)),
        max_verts=64,
        name="lamp_lantern_col",
    )
    post_sz = (0.064, 0.88)
    crossbar_sz = (0.026, 0.270)
    col_specs = self._distribute_masses(
        [
            (
                CollisionGeomSpec(
                    name="lamp_base_col",
                    geom_type="mesh",
                    mass_kg=24.0,
                    rgba=(0.20, 0.75, 0.35, 0.45),
                    mesh_name="lamp_base_col",
                    obj_filename="lamp_base_col.obj",
                ),
                self.kit.mesh_volume_m3(c_base),
                3.2,
            ),
            (
                CollisionGeomSpec(
                    name="lamp_post_col",
                    geom_type="cylinder",
                    mass_kg=14.0,
                    rgba=(0.25, 0.55, 0.90, 0.45),
                    pos=(0.0, 0.0, 1.84),
                    size=post_sz,
                ),
                self.kit.primitive_volume_m3("cylinder", post_sz),
                1.8,
            ),
            (
                CollisionGeomSpec(
                    name="lamp_crossbar_col",
                    geom_type="cylinder",
                    mass_kg=1.2,
                    rgba=(0.25, 0.55, 0.90, 0.45),
                    pos=(0.0, 0.0, 2.48),
                    quat=(0.70711, 0.70711, 0.0, 0.0),
                    size=crossbar_sz,
                ),
                self.kit.primitive_volume_m3("cylinder", crossbar_sz),
                1.5,
            ),
            (
                CollisionGeomSpec(
                    name="lamp_arm_col",
                    geom_type="mesh",
                    mass_kg=4.4,
                    rgba=(0.95, 0.55, 0.15, 0.45),
                    mesh_name="lamp_arm_col",
                    obj_filename="lamp_arm_col.obj",
                ),
                self.kit.mesh_volume_m3(c_arm),
                0.45,
            ),
            (
                CollisionGeomSpec(
                    name="lamp_lantern_col",
                    geom_type="mesh",
                    mass_kg=4.4,
                    rgba=(0.90, 0.80, 0.15, 0.45),
                    mesh_name="lamp_lantern_col",
                    obj_filename="lamp_lantern_col.obj",
                ),
                self.kit.mesh_volume_m3(c_lantern),
                0.45,
            ),
        ],
        total_mass_kg=48.0,
    )

    self.writer.write_model_xml(
        os.path.join(asset_dir, "model.xml"),
        model_name=prop_name,
        textured_materials=tex_mats,
        scalar_materials=scalar_mats,
        visual_geoms=vis_geoms,
        collision_geoms=col_specs,
    )
    self._save_optional_blend(prop_name)
    bmin, bmax = self.kit.compute_world_bounds(all_vis)
    return PropBuildSummary(
        prop_name=prop_name,
        asset_dir=asset_dir,
        dims_m=(bmax[0] - bmin[0], bmax[1] - bmin[1], bmax[2] - bmin[2]),
        z_min_m=bmin[2],
        total_mass_kg=sum(c.mass_kg for c in col_specs),
        visual_tris=total_tris,
        visual_geoms=len(vis_geoms),
        collision_geoms=len(col_specs),
        textures=baked_files,
    )

  # ---------------------------------------------------------------------------
  # 7. LIFEGUARD TOWER (H=4.60 m, W=2.40 m, turquoise & white on timber pilings)
  # ---------------------------------------------------------------------------
  def build_lifeguard_tower(self) -> PropBuildSummary:
    """Builds classic California turquoise-and-white beach lifeguard tower."""
    prop_name = "lifeguard_tower"
    bmu.clear_scene()
    asset_dir, mesh_dir, tex_dir = self._prepare_prop_dirs(prop_name)

    mat_piling = self.shaders.make_wood_grain(
        "lg_piling_shader",
        (148, 128, 102),
        (98, 82, 64),
        grain_axis="Z",
        grain_scale=10.0,
        roughness_range=(0.76, 0.88),
    )
    mat_deck = self.shaders.make_wood_grain(
        "lg_deck_shader",
        (176, 136, 96),
        (130, 94, 60),
        grain_axis="Y",
        grain_scale=12.0,
        roughness_range=(0.70, 0.82),
    )
    mat_turquoise = self.shaders.make_wood_grain(
        "lg_turquoise_shader",
        (56, 184, 194),
        (36, 152, 164),
        grain_axis="Y",
        grain_scale=14.0,
        roughness_range=(0.50, 0.62),
        bump_strength=0.22,
    )
    mat_white = self.shaders.make_noise_pbr(
        "lg_white_shader",
        (238, 236, 228),
        (250, 248, 242),
        roughness_range=(0.48, 0.60),
        scale_xyz=(6.0, 6.0, 6.0),
        bump_strength=0.16,
        bump_distance_m=0.002,
    )
    mat_roof = self.shaders.make_noise_pbr(
        "lg_roof_shader",
        (132, 126, 118),
        (164, 158, 148),
        roughness_range=(0.76, 0.86),
        scale_xyz=(14.0, 4.0, 14.0),
        bump_strength=0.40,
        bump_distance_m=0.005,
    )
    mat_buoy_red = self.shaders.make_noise_pbr(
        "lg_buoy_red_shader",
        (214, 24, 28),
        (238, 38, 42),
        roughness_range=(0.20, 0.28),
        metallic=0.02,
        scale_xyz=(10.0, 10.0, 10.0),
        bump_strength=0.08,
    )
    mat_rope = self.shaders.make_noise_pbr(
        "lg_rope_shader",
        (230, 224, 206),
        (246, 242, 230),
        roughness_range=(0.82, 0.90),
        scale_xyz=(30.0, 30.0, 30.0),
        bump_strength=0.35,
    )
    mat_glass_preview = self.shaders.make_noise_pbr(
        "lg_glass_shader",
        (42, 86, 112),
        (62, 114, 142),
        roughness_range=(0.06, 0.08),
    )

    z_deck_top = 1.860
    z_deck_bot = 1.800
    deck_half = 1.200  # Total width W = 2.400 m

    # --- A. Heavy Timber Pilings, X-Braces, Deck Joists, Deck Planks & Ladder ---
    bm_timber = bmesh.new()
    # 4 sturdy vertical/splayed timber pilings with flush horizontal bottoms at z=0.000
    piling_xy = [(-1.02, -1.02), (1.02, -1.02), (1.02, 1.02), (-1.02, 1.02)]
    for px, py in piling_xy:
      # Lofted slightly battered square piling (base 1.08 outward -> deck 1.00)
      bx = 1.08 if px > 0 else -1.08
      by = 1.08 if py > 0 else -1.08
      hw = 0.082
      r_bot = [
          (bx - hw, by - hw, 0.0),
          (bx + hw, by - hw, 0.0),
          (bx + hw, by + hw, 0.0),
          (bx - hw, by + hw, 0.0),
      ]
      r_top = [
          (px - hw, py - hw, z_deck_bot),
          (px + hw, py - hw, z_deck_bot),
          (px + hw, py + hw, z_deck_bot),
          (px - hw, py + hw, z_deck_bot),
      ]
      self.kit.add_loft_rings(
          bm_timber,
          [r_bot, r_top],
          cap_start=True,
          cap_end=True,
          smooth=False,
          mat_idx=0,
      )

    # Heavy timber X-cross-bracing on back (-X), left (+Y), and right (-Y) bays
    brace_pairs = [
        ((-1.06, -1.02, 0.16), (-1.01, 1.02, 1.66)),
        ((-1.06, 1.02, 0.16), (-1.01, -1.02, 1.66)),
        ((-1.02, 1.06, 0.16), (1.02, 1.01, 1.66)),
        ((1.02, 1.06, 0.16), (-1.02, 1.01, 1.66)),
        ((-1.02, -1.06, 0.16), (1.02, -1.01, 1.66)),
        ((1.02, -1.06, 0.16), (-1.02, -1.01, 1.66)),
    ]
    for p0, p1 in brace_pairs:
      self.kit.add_box_between(bm_timber, p0, p1, 0.065, 0.115, mat_idx=0)

    # Perimeter deck support girders + 6 deck joists under deck planks
    for gy in (-1.02, 1.02):
      self.kit.add_box(
          bm_timber, center=(0.0, gy, 1.71), size=(2.32, 0.12, 0.18), mat_idx=0
      )
    for jx in (-1.08, -0.65, -0.22, 0.22, 0.65, 1.08):
      self.kit.add_box(
          bm_timber, center=(jx, 0.0, 1.74), size=(0.08, 2.34, 0.12), mat_idx=0
      )

    # Wrap-around boardwalk timber deck planks (14 planks across X, full W = 2.40 m)
    n_planks = 14
    plank_pitch = (2.0 * deck_half) / n_planks
    for i in range(n_planks):
      px = -deck_half + (i + 0.5) * plank_pitch
      self.kit.add_box(
          bm_timber,
          center=(px, 0.0, 0.5 * (z_deck_bot + z_deck_top)),
          size=(plank_pitch - 0.012, 2.400, z_deck_top - z_deck_bot),
          bevel_m=0.005,
          mat_idx=1,
      )

    # Front angled wooden access ladder on +X side (centered at y = -0.60 m)
    lad_y0, lad_y1 = -0.88, -0.32
    lad_x_bot, lad_x_top = 1.66, 1.18
    for ly in (lad_y0, lad_y1):
      # Watertight sloped stringer clipped flush at z = 0.000
      dx_s = 0.055
      dy_s = 0.025
      r_lb = [
          (lad_x_bot - dx_s, ly - dy_s, 0.0),
          (lad_x_bot + dx_s, ly - dy_s, 0.0),
          (lad_x_bot + dx_s, ly + dy_s, 0.0),
          (lad_x_bot - dx_s, ly + dy_s, 0.0),
      ]
      r_lt = [
          (lad_x_top - dx_s, ly - dy_s, z_deck_top),
          (lad_x_top + dx_s, ly - dy_s, z_deck_top),
          (lad_x_top + dx_s, ly + dy_s, z_deck_top),
          (lad_x_top - dx_s, ly + dy_s, z_deck_top),
      ]
      self.kit.add_loft_rings(
          bm_timber,
          [r_lb, r_lt],
          cap_start=True,
          cap_end=True,
          smooth=False,
          mat_idx=1,
      )
    # 6 horizontal wooden ladder treads
    for r_idx in range(6):
      u = (r_idx + 1) / 7.0
      rx = lad_x_bot + (lad_x_top - lad_x_bot) * u
      rz = z_deck_top * u
      self.kit.add_box(
          bm_timber,
          center=(rx, 0.5 * (lad_y0 + lad_y1), rz),
          size=(0.125, lad_y1 - lad_y0 - 0.02, 0.036),
          bevel_m=0.004,
          mat_idx=1,
      )

    obj_timber = self.kit.finalize_bmesh_to_object(
        "tower_timber", bm_timber, [mat_piling, mat_deck]
    )

    # --- B. Turquoise & White Lookout Cabin, White Deck Railings & Pitched Roof ---
    bm_cabin = bmesh.new()
    # Cabin footprint: x in [-0.92, +0.58] (generous front deck porch), y in [-0.88, +0.88]
    cx_min, cx_max = -0.92, 0.58
    cy_min, cy_max = -0.88, 0.88
    cx_mid = 0.5 * (cx_min + cx_max)
    cx_len = cx_max - cx_min
    cy_len = cy_max - cy_min

    # Lower turquoise clapboard cabin walls (z = 1.86 -> 2.86 m)
    self.kit.add_box(
        bm_cabin,
        center=(cx_mid, 0.0, 2.36),
        size=(cx_len, cy_len, 1.00),
        mat_idx=0,
    )
    # Sculpted horizontal clapboard siding ribs on lower walls
    for k in range(6):
      cz = 1.94 + k * 0.16
      self.kit.add_box(
          bm_cabin,
          center=(cx_mid, 0.0, cz),
          size=(cx_len + 0.025, cy_len + 0.025, 0.035),
          mat_idx=0,
      )

    # Upper cabin corner posts + header band above panoramic windows (z = 2.86 -> 3.88 m)
    for wx in (cx_min + 0.09, cx_max - 0.09):
      for wy in (cy_min + 0.09, cy_max - 0.09):
        self.kit.add_box(
            bm_cabin, center=(wx, wy, 3.36), size=(0.18, 0.18, 1.00), mat_idx=0
        )
    # Solid rear turquoise wall (-X) full height
    self.kit.add_box(
        bm_cabin,
        center=(cx_min + 0.06, 0.0, 3.36),
        size=(0.12, cy_len, 1.00),
        mat_idx=0,
    )
    # Upper turquoise header fascia band (z = 3.64 -> 3.88 m)
    self.kit.add_box(
        bm_cabin,
        center=(cx_mid, 0.0, 3.76),
        size=(cx_len, cy_len, 0.24),
        mat_idx=0,
    )

    # Crisp white corner trim boards, window sills, and mullions
    for wx in (cx_min, cx_max):
      for wy in (cy_min, cy_max):
        self.kit.add_box(
            bm_cabin,
            center=(wx, wy, 2.87),
            size=(0.11, 0.11, 2.02),
            bevel_m=0.006,
            mat_idx=1,
        )
    # White window sill & header trim around front & sides
    self.kit.add_box(
        bm_cabin,
        center=(cx_mid, 0.0, 2.85),
        size=(cx_len + 0.08, cy_len + 0.08, 0.06),
        mat_idx=1,
    )
    self.kit.add_box(
        bm_cabin,
        center=(cx_mid, 0.0, 3.64),
        size=(cx_len + 0.06, cy_len + 0.06, 0.06),
        mat_idx=1,
    )
    # Front window vertical white mullions (+X)
    for my in (-0.30, 0.30):
      self.kit.add_box(
          bm_cabin,
          center=(cx_max - 0.01, my, 3.25),
          size=(0.06, 0.06, 0.76),
          mat_idx=1,
      )
    # Side window vertical white mullions (+Y, -Y)
    for sy in (cy_min + 0.01, cy_max - 0.01):
      self.kit.add_box(
          bm_cabin,
          center=(cx_mid, sy, 3.25),
          size=(0.06, 0.06, 0.76),
          mat_idx=1,
      )

    # Iconic California propped-open turquoise sun-visor shutters (front +X, left +Y, right -Y)
    # Front propped visor angled upward 34 deg
    self.kit.add_box(
        bm_cabin,
        center=(cx_max + 0.34, 0.0, 3.46),
        size=(0.76, 1.54, 0.045),
        rot_euler=(0.0, math.radians(32.0), 0.0),
        bevel_m=0.005,
        mat_idx=0,
    )
    # White prop struts holding front visor open
    for sy in (-0.64, 0.64):
      self.kit.add_box_between(
          bm_cabin,
          (cx_max, sy, 2.88),
          (cx_max + 0.52, sy, 3.30),
          0.035,
          0.035,
          mat_idx=1,
      )
    # Left (+Y) & Right (-Y) propped visors
    for side in (-1.0, 1.0):
      self.kit.add_box(
          bm_cabin,
          center=(cx_mid + 0.04, side * (cy_max + 0.30), 3.48),
          size=(1.22, 0.68, 0.045),
          rot_euler=(math.radians(-side * 30.0), 0.0, 0.0),
          bevel_m=0.005,
          mat_idx=0,
      )
      for sx in (cx_min + 0.25, cx_max - 0.20):
        self.kit.add_box_between(
            bm_cabin,
            (sx, side * cy_max, 2.88),
            (sx, side * (cy_max + 0.46), 3.32),
            0.032,
            0.032,
            mat_idx=1,
        )

    # White wrap-around deck railing (z = 1.86 -> 2.78 m), leaving front-right ladder gap y in [-0.90, -0.30]
    r_lim = 1.14
    z_rail_top = 2.76
    z_rail_bot = 1.98
    rail_segments = [
        # Back rail (-X)
        ((-r_lim, -r_lim), (-r_lim, r_lim)),
        # Left rail (+Y)
        ((-r_lim, r_lim), (r_lim, r_lim)),
        # Right rail (-Y)
        ((-r_lim, -r_lim), (r_lim, -r_lim)),
        # Front rail (+X) left of ladder opening
        ((r_lim, -0.28), (r_lim, r_lim)),
        # Front rail (+X) short stub right of ladder opening
        ((r_lim, -r_lim), (r_lim, -0.92)),
    ]
    for (x0, y0), (x1, y1) in rail_segments:
      self.kit.add_box_between(
          bm_cabin,
          (x0, y0, z_rail_top),
          (x1, y1, z_rail_top),
          0.075,
          0.055,
          mat_idx=1,
      )
      self.kit.add_box_between(
          bm_cabin,
          (x0, y0, z_rail_bot),
          (x1, y1, z_rail_bot),
          0.055,
          0.045,
          mat_idx=1,
      )
      seg_len = math.hypot(x1 - x0, y1 - y0)
      n_bal = max(2, int(round(seg_len / 0.19)))
      for b_i in range(n_bal + 1):
        u = b_i / float(n_bal)
        bx = x0 + (x1 - x0) * u
        by = y0 + (y1 - y0) * u
        is_post = b_i in (0, n_bal)
        w = 0.085 if is_post else 0.036
        self.kit.add_box(
            bm_cabin,
            center=(bx, by, 0.5 * (z_deck_top + z_rail_top)),
            size=(w, w, z_rail_top - z_deck_top + (0.04 if is_post else 0.0)),
            mat_idx=1,
        )

    # Pitched gabled overhanging coastal roof (ridge along Y at x = cx_mid, peak H = 4.600 m!)
    roof_eave_z = 3.840
    roof_peak_z = 4.540
    roof_half_x = 1.120  # Generous overhanging sun eaves
    roof_half_y = 1.160
    # Gable triangular end walls (turquoise infill)
    for gy in (cy_min + 0.06, cy_max - 0.06):
      r_g0 = [
          (cx_min, gy - 0.05, 3.86),
          (cx_max, gy - 0.05, 3.86),
          (cx_mid, gy - 0.05, roof_peak_z - 0.04),
      ]
      r_g1 = [
          (cx_min, gy + 0.05, 3.86),
          (cx_max, gy + 0.05, 3.86),
          (cx_mid, gy + 0.05, roof_peak_z - 0.04),
      ]
      self.kit.add_loft_rings(
          bm_cabin,
          [r_g0, r_g1],
          cap_start=True,
          cap_end=True,
          smooth=False,
          mat_idx=0,
      )
    # Two pitched shingled roof slabs (front +X slope & back -X slope)
    slope_dx = roof_half_x
    slope_dz = roof_peak_z - roof_eave_z
    slope_len = math.hypot(slope_dx, slope_dz)
    slope_ang = math.atan2(slope_dz, slope_dx)
    for side_x in (-1.0, 1.0):
      self.kit.add_box(
          bm_cabin,
          center=(
              cx_mid + side_x * 0.5 * slope_dx,
              0.0,
              0.5 * (roof_eave_z + roof_peak_z),
          ),
          size=(slope_len + 0.06, 2.0 * roof_half_y, 0.095),
          rot_euler=(0.0, side_x * slope_ang, 0.0),
          bevel_m=0.008,
          mat_idx=2,
      )
    # Crisp white roof ridge cap reaching exactly H = 4.600 m + white eave fascia trim
    self.kit.add_box(
        bm_cabin,
        center=(cx_mid, 0.0, 4.565),
        size=(0.14, 2.0 * roof_half_y + 0.04, 0.070),
        bevel_m=0.008,
        mat_idx=1,
    )
    for side_x in (-1.0, 1.0):
      self.kit.add_box(
          bm_cabin,
          center=(cx_mid + side_x * roof_half_x, 0.0, roof_eave_z - 0.02),
          size=(0.06, 2.0 * roof_half_y + 0.02, 0.11),
          mat_idx=1,
      )

    obj_cabin = self.kit.finalize_bmesh_to_object(
        "tower_cabin", bm_cabin, [mat_turquoise, mat_white, mat_roof]
    )

    # --- C. Bright Red Rescue Buoy ("Torpedo Can") Hanging on Front Railing ---
    bm_buoy = bmesh.new()
    bx = r_lim + 0.095
    by = 0.44
    # Hydrodynamic tapered torpedo rescue buoy (z = 2.02 -> 2.70 m)
    buoy_profile = [
        (0.015, 2.020),
        (0.048, 2.065),
        (0.072, 2.160),
        (0.078, 2.360),
        (0.072, 2.560),
        (0.048, 2.655),
        (0.015, 2.700),
    ]
    self.kit.add_lathe(
        bm_buoy,
        buoy_profile,
        segs=18,
        center_xy=(bx, by),
        smooth=True,
        mat_idx=0,
    )
    # Side grip handle rails molded on buoy
    for sy_off in (-0.082, 0.082):
      self.kit.add_swept_tube(
          bm_buoy,
          [
              (bx, by + 0.65 * sy_off, 2.18),
              (bx, by + sy_off, 2.24),
              (bx, by + sy_off, 2.48),
              (bx, by + 0.65 * sy_off, 2.54),
          ],
          0.013,
          segs=8,
          smooth=True,
          mat_idx=0,
      )
    # White polypropylene rescue strap looped over the top front deck rail
    rope_pts = [
        (bx, by, 2.695),
        (bx + 0.015, by - 0.02, 2.790),
        (r_lim, by - 0.02, 2.815),
        (r_lim - 0.055, by, 2.760),
        (r_lim, by + 0.02, 2.720),
        (bx, by + 0.02, 2.695),
    ]
    self.kit.add_swept_tube(
        bm_buoy, rope_pts, 0.010, segs=8, smooth=True, mat_idx=1
    )
    obj_buoy = self.kit.finalize_bmesh_to_object(
        "tower_buoy", bm_buoy, [mat_buoy_red, mat_rope]
    )

    # --- D. Panoramic Cabin Lookout Windows (Recessed Dark Ocean-Tint Glass) ---
    bm_glass = bmesh.new()
    # Front window (+X)
    self.kit.add_box(
        bm_glass,
        center=(cx_max - 0.04, 0.0, 3.25),
        size=(0.03, 1.46, 0.74),
        mat_idx=0,
    )
    # Side windows (+Y, -Y)
    for sy in (cy_min + 0.04, cy_max - 0.04):
      self.kit.add_box(
          bm_glass,
          center=(cx_mid + 0.02, sy, 3.25),
          size=(1.18, 0.03, 0.74),
          mat_idx=0,
      )
    obj_glass = self.kit.finalize_bmesh_to_object(
        "tower_glass", bm_glass, [mat_glass_preview]
    )

    all_vis = [obj_timber, obj_cabin, obj_buoy, obj_glass]
    self.kit.shift_objects_z_to_ground(all_vis)

    vis_geoms, tex_mats, total_tris, baked_files = self._unwrap_export_and_bake(
        mesh_dir=mesh_dir,
        tex_dir=tex_dir,
        textured_entries=[
            (
                obj_timber,
                "tower_timber",
                "tower_timber_mat",
                35.0,
                self.primary_resolution,
            ),
            (
                obj_cabin,
                "tower_cabin",
                "tower_cabin_mat",
                35.0,
                self.primary_resolution,
            ),
            (
                obj_buoy,
                "tower_buoy",
                "tower_buoy_mat",
                45.0,
                self.secondary_resolution,
            ),
        ],
        scalar_entries=[
            (obj_glass, "tower_glass", "tower_glass_mat", 35.0),
        ],
    )
    scalar_mats = [
        ScalarMaterialSpec(
            name="tower_glass_mat",
            rgba=(0.18, 0.36, 0.48, 0.76),
            roughness=0.06,
            metallic=0.18,
            specular=0.95,
        ),
    ]

    # Clean collision decomposition preserving walk-under space beneath pilings,
    # while covering deck railings, propped storm-visor shutters, X-braces & rescue buoy!
    c_ladder = bmu.export_convex_hull_col(
        obj_timber,
        os.path.join(mesh_dir, "tower_ladder_col.obj"),
        clip_bounds_world_m=((1.12, -0.95, -0.02), (1.76, -0.26, 1.90)),
        max_verts=64,
        name="tower_ladder_col",
    )
    c_roof = bmu.export_convex_hull_col(
        obj_cabin,
        os.path.join(mesh_dir, "tower_roof_col.obj"),
        clip_bounds_world_m=((-1.50, -1.30, 3.78), (1.50, 1.30, 4.65)),
        max_verts=64,
        name="tower_roof_col",
    )
    c_visor_front = bmu.export_convex_hull_col(
        obj_cabin,
        os.path.join(mesh_dir, "tower_visor_front_col.obj"),
        clip_bounds_world_m=((0.55, -0.84, 2.86), (1.35, 0.84, 3.74)),
        max_verts=64,
        name="tower_visor_front_col",
    )
    c_visor_left = bmu.export_convex_hull_col(
        obj_cabin,
        os.path.join(mesh_dir, "tower_visor_left_col.obj"),
        clip_bounds_world_m=((-0.82, 0.85, 2.86), (0.60, 1.56, 3.74)),
        max_verts=64,
        name="tower_visor_left_col",
    )
    c_visor_right = bmu.export_convex_hull_col(
        obj_cabin,
        os.path.join(mesh_dir, "tower_visor_right_col.obj"),
        clip_bounds_world_m=((-0.82, -1.56, 2.86), (0.60, -0.85, 3.74)),
        max_verts=64,
        name="tower_visor_right_col",
    )
    col_entries: list[tuple[CollisionGeomSpec, float, float]] = []
    # 4 corner timber pilings + thin X-brace side/back frames (open front under-tower bay)
    for label, (px, py) in zip(("bl", "fl", "fr", "br"), piling_xy):
      psz = (0.11, 0.11, 0.90)
      col_entries.append((
          CollisionGeomSpec(
              name=f"tower_piling_{label}_col",
              geom_type="box",
              mass_kg=40.0,
              rgba=(0.20, 0.75, 0.35, 0.45),
              pos=(px * 1.03, py * 1.03, 0.90),
              size=psz,
          ),
          self.kit.primitive_volume_m3("box", psz),
          1.4,
      ))
    for b_name, b_pos, b_sz in (
        ("tower_xbrace_back_col", (-1.04, 0.0, 0.91), (0.08, 1.04, 0.78)),
        ("tower_xbrace_left_col", (0.0, 1.04, 0.91), (1.04, 0.08, 0.78)),
        ("tower_xbrace_right_col", (0.0, -1.04, 0.91), (1.04, 0.08, 0.78)),
    ):
      col_entries.append((
          CollisionGeomSpec(
              name=b_name,
              geom_type="box",
              mass_kg=30.0,
              rgba=(0.20, 0.75, 0.35, 0.38),
              pos=b_pos,
              size=b_sz,
          ),
          self.kit.primitive_volume_m3("box", b_sz),
          0.35,
      ))
    deck_sz = (1.20, 1.20, 0.11)
    cabin_sz = (0.79, 0.92, 1.00)
    col_entries.extend([
        (
            CollisionGeomSpec(
                name="tower_ladder_col",
                geom_type="mesh",
                mass_kg=35.0,
                rgba=(0.95, 0.55, 0.15, 0.45),
                mesh_name="tower_ladder_col",
                obj_filename="tower_ladder_col.obj",
            ),
            self.kit.mesh_volume_m3(c_ladder),
            0.35,
        ),
        (
            CollisionGeomSpec(
                name="tower_deck_col",
                geom_type="box",
                mass_kg=200.0,
                rgba=(0.25, 0.55, 0.90, 0.45),
                pos=(0.0, 0.0, 1.75),
                size=deck_sz,
            ),
            self.kit.primitive_volume_m3("box", deck_sz),
            1.1,
        ),
        # Wrap-around white deck railings (leaving ladder entry open at +X, y in [-0.90, -0.30])
        (
            CollisionGeomSpec(
                name="tower_rail_back_col",
                geom_type="box",
                mass_kg=20.0,
                rgba=(0.90, 0.80, 0.15, 0.42),
                pos=(-1.14, 0.0, 2.33),
                size=(0.055, 1.18, 0.47),
            ),
            self.kit.primitive_volume_m3("box", (0.055, 1.18, 0.47)),
            0.25,
        ),
        (
            CollisionGeomSpec(
                name="tower_rail_left_col",
                geom_type="box",
                mass_kg=20.0,
                rgba=(0.90, 0.80, 0.15, 0.42),
                pos=(0.0, 1.14, 2.33),
                size=(1.18, 0.055, 0.47),
            ),
            self.kit.primitive_volume_m3("box", (1.18, 0.055, 0.47)),
            0.25,
        ),
        (
            CollisionGeomSpec(
                name="tower_rail_right_col",
                geom_type="box",
                mass_kg=20.0,
                rgba=(0.90, 0.80, 0.15, 0.42),
                pos=(0.0, -1.14, 2.33),
                size=(1.18, 0.055, 0.47),
            ),
            self.kit.primitive_volume_m3("box", (1.18, 0.055, 0.47)),
            0.25,
        ),
        (
            CollisionGeomSpec(
                name="tower_rail_front_buoy_col",
                geom_type="box",
                mass_kg=20.0,
                rgba=(0.90, 0.80, 0.15, 0.42),
                pos=(1.19, 0.44, 2.34),
                size=(0.13, 0.76, 0.48),
            ),
            self.kit.primitive_volume_m3("box", (0.13, 0.76, 0.48)),
            0.22,
        ),
        (
            CollisionGeomSpec(
                name="tower_rail_front_stub_col",
                geom_type="box",
                mass_kg=8.0,
                rgba=(0.90, 0.80, 0.15, 0.42),
                pos=(1.14, -1.03, 2.34),
                size=(0.06, 0.16, 0.48),
            ),
            self.kit.primitive_volume_m3("box", (0.06, 0.16, 0.48)),
            0.25,
        ),
        (
            CollisionGeomSpec(
                name="tower_cabin_col",
                geom_type="box",
                mass_kg=310.0,
                rgba=(0.25, 0.55, 0.90, 0.45),
                pos=(cx_mid, 0.0, 2.86),
                size=cabin_sz,
            ),
            self.kit.primitive_volume_m3("box", cabin_sz),
            0.30,
        ),
        (
            CollisionGeomSpec(
                name="tower_visor_front_col",
                geom_type="mesh",
                mass_kg=18.0,
                rgba=(0.95, 0.55, 0.15, 0.42),
                mesh_name="tower_visor_front_col",
                obj_filename="tower_visor_front_col.obj",
            ),
            self.kit.mesh_volume_m3(c_visor_front),
            0.12,
        ),
        (
            CollisionGeomSpec(
                name="tower_visor_left_col",
                geom_type="mesh",
                mass_kg=15.0,
                rgba=(0.95, 0.55, 0.15, 0.42),
                mesh_name="tower_visor_left_col",
                obj_filename="tower_visor_left_col.obj",
            ),
            self.kit.mesh_volume_m3(c_visor_left),
            0.12,
        ),
        (
            CollisionGeomSpec(
                name="tower_visor_right_col",
                geom_type="mesh",
                mass_kg=15.0,
                rgba=(0.95, 0.55, 0.15, 0.42),
                mesh_name="tower_visor_right_col",
                obj_filename="tower_visor_right_col.obj",
            ),
            self.kit.mesh_volume_m3(c_visor_right),
            0.12,
        ),
        (
            CollisionGeomSpec(
                name="tower_roof_col",
                geom_type="mesh",
                mass_kg=135.0,
                rgba=(0.95, 0.55, 0.15, 0.45),
                mesh_name="tower_roof_col",
                obj_filename="tower_roof_col.obj",
            ),
            self.kit.mesh_volume_m3(c_roof),
            0.20,
        ),
    ])
    col_specs = self._distribute_masses(col_entries, total_mass_kg=950.0)

    self.writer.write_model_xml(
        os.path.join(asset_dir, "model.xml"),
        model_name=prop_name,
        textured_materials=tex_mats,
        scalar_materials=scalar_mats,
        visual_geoms=vis_geoms,
        collision_geoms=col_specs,
    )
    self._save_optional_blend(prop_name)
    bmin, bmax = self.kit.compute_world_bounds(all_vis)
    return PropBuildSummary(
        prop_name=prop_name,
        asset_dir=asset_dir,
        dims_m=(bmax[0] - bmin[0], bmax[1] - bmin[1], bmax[2] - bmin[2]),
        z_min_m=bmin[2],
        total_mass_kg=sum(c.mass_kg for c in col_specs),
        visual_tris=total_tris,
        visual_geoms=len(vis_geoms),
        collision_geoms=len(col_specs),
        textures=baked_files,
    )

  def build_all(
      self, prop_names: Sequence[str] | None = None
  ) -> list[PropBuildSummary]:
    """Builds the requested coastal props (defaults to all 7)."""
    builders: dict[str, Callable[[], PropBuildSummary]] = {
        "fresh_mackerel": self.build_fresh_mackerel,
        "coastal_lighthouse": self.build_coastal_lighthouse,
        "palm_tree": self.build_palm_tree,
        "beach_umbrella": self.build_beach_umbrella,
        "coastal_bench": self.build_coastal_bench,
        "pier_lamp": self.build_pier_lamp,
        "lifeguard_tower": self.build_lifeguard_tower,
    }
    selected = list(prop_names) if prop_names else list(_ALL_PROP_NAMES)
    summaries: list[PropBuildSummary] = []
    for name in selected:
      if name not in builders:
        raise ValueError(
            f"Unknown coastal prop {name!r}; expected one of {_ALL_PROP_NAMES}"
        )
      print(f"[CoastalPropsAssetBuilder] Building {name}...", flush=True)
      summary = builders[name]()
      summaries.append(summary)
      print(
          f"  -> {summary.prop_name}: dims=({summary.dims_m[0]:.3f},"
          f" {summary.dims_m[1]:.3f}, {summary.dims_m[2]:.3f}) m,"
          f" z_min={summary.z_min_m:.4f} m, mass={summary.total_mass_kg:.2f}"
          f" kg, vis_tris={summary.visual_tris},"
          f" vis_geoms={summary.visual_geoms},"
          f" col_geoms={summary.collision_geoms}",
          flush=True,
      )
    return summaries


def _parse_args(argv: Sequence[str]) -> argparse.Namespace:
  """Parses optional arguments passed after Blender's `--` separator."""
  if "--" in argv:
    idx = argv.index("--")
    user_argv = list(argv[idx + 1 :])
  else:
    user_argv = []
  parser = argparse.ArgumentParser(
      description="Build 7 standalone coastal props."
  )
  parser.add_argument(
      "--assets_root",
      default=_DEFAULT_ASSETS_ROOT,
      help="Output root directory for standalone prop bundles.",
  )
  parser.add_argument(
      "--blend_dir",
      default=None,
      help="Optional scratch directory for diagnostic .blend files.",
  )
  parser.add_argument(
      "--props",
      nargs="*",
      default=None,
      help="Optional subset of prop names to build.",
  )
  parser.add_argument(
      "--samples",
      type=int,
      default=4,
      help="Cycles bake sample count (default: 4).",
  )
  return parser.parse_args(user_argv)


def main() -> None:
  args = _parse_args(sys.argv)
  builder = CoastalPropsAssetBuilder(
      assets_root=args.assets_root,
      blend_dir=args.blend_dir,
      bake_samples=args.samples,
  )
  builder.build_all(args.props)


if __name__ == "__main__":
  main()
