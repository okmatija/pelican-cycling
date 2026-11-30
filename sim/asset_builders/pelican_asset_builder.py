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
"""Headless Blender builder for the articulated `coastal_pelican` MuJoCo asset.

Run via:
  PYTHONDONTWRITEBYTECODE=1 /usr/bin/blender -b -P pelican_asset_builder.py -- \
    --out_dir=/path/to/assets/coastal_pelican \
    --blend_out=/path/to/scratch/coastal_pelican.blend
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
import os
import sys
import xml.etree.ElementTree as ET

sys.dont_write_bytecode = True

_PLUGIN_SCRIPTS_DIR = (
    "~/.gemini/config/plugins/robotics/skills/"
    "blender-creation/scripts"
)
_PACKAGE_ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _extra_path in (_PLUGIN_SCRIPTS_DIR, _PACKAGE_ROOT_DIR):
  if os.path.isdir(_extra_path) and _extra_path not in sys.path:
    sys.path.insert(0, _extra_path)

import blender_mesh_utils as bmu  # pylint: disable=import-error,g-import-not-at-top
import bmesh  # pylint: disable=import-error,g-import-not-at-top
import bpy  # pylint: disable=import-error,g-import-not-at-top
from entity_names import EntityNames  # pylint: disable=g-import-not-at-top
import mathutils  # pylint: disable=import-error,g-import-not-at-top
import numpy as np  # pylint: disable=g-import-not-at-top
from pelican_config import PelicanGeometry  # pylint: disable=g-import-not-at-top

_COLOR_ATTR_NAME = "PelicanCol"


def _srgb_to_linear(channel: float) -> float:
  """Converts a single sRGB channel in [0, 1] to linear light."""
  c = max(0.0, min(1.0, float(channel)))
  if c <= 0.04045:
    return c / 12.92
  return ((c + 0.055) / 1.055) ** 2.4


def _srgb255_to_linear_rgba(
    r: float, g: float, b: float, a: float = 1.0
) -> tuple[float, float, float, float]:
  """Converts 8-bit sRGB (0..255) to Blender linear RGBA."""
  return (
      _srgb_to_linear(r / 255.0),
      _srgb_to_linear(g / 255.0),
      _srgb_to_linear(b / 255.0),
      max(0.0, min(1.0, float(a))),
  )


def _lerp_rgb(
    c0: tuple[float, float, float],
    c1: tuple[float, float, float],
    t: float,
) -> tuple[float, float, float]:
  """Linearly blends two sRGB 0..255 triples."""
  u = max(0.0, min(1.0, float(t)))
  return (
      c0[0] + (c1[0] - c0[0]) * u,
      c0[1] + (c1[1] - c0[1]) * u,
      c0[2] + (c1[2] - c0[2]) * u,
  )


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
  """Cubic Hermite smoothstep in [0, 1]."""
  if abs(edge1 - edge0) < 1e-9:
    return 1.0 if x >= edge1 else 0.0
  t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
  return t * t * (3.0 - 2.0 * t)


def _add_vec(
    a: tuple[float, float, float], b: tuple[float, float, float]
) -> tuple[float, float, float]:
  """Component-wise 3-vector addition."""
  return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _fmt_vec(v: Sequence[float]) -> str:
  """Formats a sequence of floats cleanly for MJCF XML."""
  return " ".join(f"{float(x):.5f}" for x in v)


@dataclass(frozen=True)
class JointSpec:
  """Declarative MuJoCo hinge joint specification."""

  name: str
  axis: tuple[float, float, float]
  range_rad: tuple[float, float]
  damping: float
  armature: float


@dataclass(frozen=True)
class SiteSpec:
  """Declarative MuJoCo group-4 affordance site specification."""

  name: str
  pos: tuple[float, float, float]
  site_type: str
  size: tuple[float, ...]
  rgba: tuple[float, float, float, float]


@dataclass(frozen=True)
class VisualGeomSpec:
  """Declarative exported visual mesh binding for a body."""

  mesh_name: str
  material_name: str
  blender_obj: bpy.types.Object


@dataclass(frozen=True)
class CollisionHullSpec:
  """Declarative exported convex collision hull binding for a body."""

  mesh_name: str
  mass_kg: float
  rgba: tuple[float, float, float, float]


@dataclass(frozen=True)
class BodySpec:
  """Declarative articulated body link in the pelican kinematic tree."""

  name: str
  parent_name: str | None
  local_pos: tuple[float, float, float]
  world_pos: tuple[float, float, float]
  joints: tuple[JointSpec, ...]
  target_mass_kg: float
  sites: tuple[SiteSpec, ...] = ()


class SculptMeshToolkit:
  """Reusable parametric `bmesh` sculpting helpers for organic avian anatomy."""

  @staticmethod
  def create_object_from_bm(
      name: str,
      bm: bmesh.types.BMesh,
      *,
      subsurf_levels: int = 0,
      color_fn: (
          Callable[[mathutils.Vector], tuple[float, float, float]] | None
      ) = None,
      pre_subsurf_color_fn: (
          Callable[[bmesh.types.BMVert], tuple[float, float, float]] | None
      ) = None,
      world_offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
  ) -> bpy.types.Object:
    """Finalizes a `BMesh` into a smooth-shaded Blender object with outward normals."""
    bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=1e-6)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    for face in bm.faces:
      face.smooth = True

    pre_colors: list[tuple[float, float, float, float]] | None = None
    if pre_subsurf_color_fn is not None:
      bm.verts.ensure_lookup_table()
      pre_colors = [
          _srgb255_to_linear_rgba(*pre_subsurf_color_fn(v), 1.0)
          for v in bm.verts
      ]

    mesh_data = bpy.data.meshes.new(name)
    bm.to_mesh(mesh_data)
    bm.free()
    mesh_data.update()

    obj = bpy.data.objects.new(name, mesh_data)
    bpy.context.scene.collection.objects.link(obj)
    obj.location = world_offset

    if pre_colors is not None:
      attr = mesh_data.color_attributes.new(
          name=_COLOR_ATTR_NAME, type="FLOAT_COLOR", domain="POINT"
      )
      for idx, rgba in enumerate(pre_colors):
        attr.data[idx].color = rgba
      mesh_data.update()

    if subsurf_levels > 0:
      bpy.context.view_layer.objects.active = obj
      for other in bpy.data.objects:
        other.select_set(other == obj)
      sub = obj.modifiers.new(name="Subsurf", type="SUBSURF")
      sub.levels = int(subsurf_levels)
      sub.render_levels = int(subsurf_levels)
      bpy.ops.object.modifier_apply(modifier=sub.name)

    bm_check = bmesh.new()
    bm_check.from_mesh(obj.data)
    bmesh.ops.recalc_face_normals(bm_check, faces=bm_check.faces[:])
    for face in bm_check.faces:
      face.smooth = True
    bm_check.to_mesh(obj.data)
    bm_check.free()
    obj.data.update()

    if color_fn is not None and pre_colors is None:
      SculptMeshToolkit.paint_color_attribute(obj, color_fn)
    return obj

  @staticmethod
  def paint_color_attribute(
      obj: bpy.types.Object,
      color_fn: Callable[[mathutils.Vector], tuple[float, float, float]],
  ) -> None:
    """Paints linear vertex colors from local coordinates via an sRGB(0..255) callback."""
    mesh = obj.data
    existing = mesh.color_attributes.get(_COLOR_ATTR_NAME)
    if existing is not None:
      mesh.color_attributes.remove(existing)
    attr = mesh.color_attributes.new(
        name=_COLOR_ATTR_NAME, type="FLOAT_COLOR", domain="POINT"
    )
    for idx, vert in enumerate(mesh.vertices):
      r, g, b = color_fn(vert.co)
      attr.data[idx].color = _srgb255_to_linear_rgba(r, g, b, 1.0)
    mesh.update()

  @staticmethod
  def join_objects(
      name: str,
      objs: Sequence[bpy.types.Object],
      *,
      world_offset: tuple[float, float, float],
  ) -> bpy.types.Object:
    """Joins multiple local-colored mesh objects into a single clean mesh at `world_offset`."""
    if not objs:
      raise ValueError(f"join_objects({name!r}) received no objects")
    if len(objs) == 1:
      single = objs[0]
      single.name = name
      single.data.name = name
      return single

    for other in bpy.data.objects:
      other.select_set(False)
    for o in objs:
      o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.object.join()
    joined = bpy.context.view_layer.objects.active
    joined.name = name
    joined.data.name = name
    joined.location = world_offset
    joined.data.update()
    return joined

  @staticmethod
  def add_lofted_tube_to_bm(
      bm: bmesh.types.BMesh,
      rings: Sequence[Sequence[tuple[float, float, float]]],
      *,
      cap_start: tuple[float, float, float] | None = None,
      cap_end: tuple[float, float, float] | None = None,
  ) -> None:
    """Adds a watertight lofted surface from ordered rings of equal vertex count."""
    n_rings = len(rings)
    if n_rings < 2:
      raise ValueError("Loft requires at least 2 rings")
    n_seg = len(rings[0])
    ring_verts: list[list[bmesh.types.BMVert]] = []
    for ring in rings:
      if len(ring) != n_seg:
        raise ValueError("All loft rings must share the same vertex count")
      ring_verts.append([bm.verts.new(pt) for pt in ring])

    for i in range(n_rings - 1):
      r0 = ring_verts[i]
      r1 = ring_verts[i + 1]
      for j in range(n_seg):
        jn = (j + 1) % n_seg
        bm.faces.new((r0[j], r0[jn], r1[jn], r1[j]))

    if cap_start is not None:
      c0 = bm.verts.new(cap_start)
      r0 = ring_verts[0]
      for j in range(n_seg):
        jn = (j + 1) % n_seg
        bm.faces.new((c0, r0[jn], r0[j]))

    if cap_end is not None:
      c1 = bm.verts.new(cap_end)
      rn = ring_verts[-1]
      for j in range(n_seg):
        jn = (j + 1) % n_seg
        bm.faces.new((c1, rn[j], rn[jn]))

  @staticmethod
  def add_sculpted_feather_to_bm(
      bm: bmesh.types.BMesh,
      *,
      root: tuple[float, float, float],
      direction: tuple[float, float, float],
      normal_up: tuple[float, float, float],
      length: float,
      max_width: float,
      thickness: float,
      arch_up: float = 0.012,
      droop_tip: float = 0.0,
      n_len: int = 8,
      n_circ: int = 10,
  ) -> None:
    """Adds a watertight 3D sculpted avian feather vane with central rachis ridge."""
    fwd = mathutils.Vector(direction).normalized()
    up_hint = mathutils.Vector(normal_up).normalized()
    side = fwd.cross(up_hint)
    if side.length < 1e-6:
      side = fwd.cross(mathutils.Vector((0.0, 1.0, 0.0)))
    side.normalize()
    up = side.cross(fwd).normalized()
    root_v = mathutils.Vector(root)

    rings: list[list[tuple[float, float, float]]] = []
    for i in range(n_len):
      u = (i + 0.5) / float(n_len)
      # Feather width envelope: narrow quill base -> full vane -> graceful rounded tip
      w_env = math.sin(math.pi * (u**0.72)) * (1.0 - 0.14 * u * u)
      w_half = max(0.0018, 0.5 * max_width * w_env)
      t_half = max(0.0012, 0.5 * thickness * (1.0 - 0.52 * u))
      camber = arch_up * math.sin(math.pi * u) - droop_tip * (u * u)
      center = root_v + fwd * (u * length) + up * camber

      ring: list[tuple[float, float, float]] = []
      for j in range(n_circ):
        ang = 2.0 * math.pi * j / float(n_circ)
        cy = math.cos(ang)
        cz = math.sin(ang)
        # Subtle dorsal rachis keel + slight upward edge cup
        rachis_bump = 0.35 * t_half * max(0.0, cz) * (1.0 - abs(cy)) ** 2
        cup = -0.08 * w_half * (cy * cy)
        pt = (
            center
            + side * (cy * w_half)
            + up * (cz * t_half + rachis_bump + cup)
        )
        ring.append((pt.x, pt.y, pt.z))
      rings.append(ring)

    cap_start = root_v - fwd * (0.04 * length)
    cap_end = root_v + fwd * (1.03 * length) + up * (-droop_tip * 1.05)
    SculptMeshToolkit.add_lofted_tube_to_bm(
        bm,
        rings,
        cap_start=(cap_start.x, cap_start.y, cap_start.z),
        cap_end=(cap_end.x, cap_end.y, cap_end.z),
    )

  @staticmethod
  def compute_mesh_volume(obj: bpy.types.Object) -> float:
    """Computes positive enclosed 3D volume (m^3) of a closed mesh object."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    vol = abs(float(bm.calc_volume(signed=True)))
    bm.free()
    return max(vol, 1e-9)


class PelicanMaterialFactory:
  """Constructs Cycles procedural PBR shader graphs for authentic avian materials."""

  @staticmethod
  def _rgba_mix_sockets(mix_node: bpy.types.Node) -> tuple[
      bpy.types.NodeSocket,
      bpy.types.NodeSocket,
      bpy.types.NodeSocket,
      bpy.types.NodeSocket,
  ]:
    """Returns `(Factor, A, B, Result)` RGBA sockets on a Blender 5 `ShaderNodeMix`."""
    fac_sock = mix_node.inputs[0]
    rgba_ins = [s for s in mix_node.inputs if s.type == "RGBA"]
    rgba_outs = [s for s in mix_node.outputs if s.type == "RGBA"]
    return fac_sock, rgba_ins[0], rgba_ins[1], rgba_outs[0]

  @staticmethod
  def _new_material(
      name: str,
  ) -> tuple[bpy.types.Material, bpy.types.NodeTree, bpy.types.Node]:
    """Creates a clean Principled BSDF material without Blender 5 deprecation noise."""
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    if mat.node_tree is None:
      mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out_node = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Metallic"].default_value = 0.0
    nt.links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])
    return mat, nt, bsdf

  @staticmethod
  def _bind_material(
      mat: bpy.types.Material, objs: Sequence[bpy.types.Object]
  ) -> bpy.types.Material:
    """Assigns `mat` as sole material slot across `objs`."""
    for obj in objs:
      obj.data.materials.clear()
      obj.data.materials.append(mat)
    return mat

  @classmethod
  def build_plumage_material(
      cls, name: str, objs: Sequence[bpy.types.Object]
  ) -> bpy.types.Material:
    """Multi-layer pearl-white plumage with directional feather barbs and downy roughness."""
    mat, nt, bsdf = cls._new_material(name)
    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = _COLOR_ATTR_NAME

    coord = nt.nodes.new("ShaderNodeTexCoord")
    mapping = nt.nodes.new("ShaderNodeMapping")
    # Stretch along X/Z to create delicate overlapping feather-barb striations
    mapping.inputs["Scale"].default_value = (18.0, 42.0, 26.0)
    nt.links.new(coord.outputs["Object"], mapping.inputs["Vector"])

    wave = nt.nodes.new("ShaderNodeTexWave")
    wave.wave_type = "BANDS"
    wave.bands_direction = "DIAGONAL"
    wave.wave_profile = "SIN"
    wave.inputs["Scale"].default_value = 14.0
    wave.inputs["Distortion"].default_value = 3.2
    wave.inputs["Detail"].default_value = 5.0
    wave.inputs["Detail Scale"].default_value = 2.0
    nt.links.new(mapping.outputs["Vector"], wave.inputs["Vector"])

    vor = nt.nodes.new("ShaderNodeTexVoronoi")
    vor.feature = "F1"
    vor.inputs["Scale"].default_value = 22.0
    vor.inputs["Randomness"].default_value = 0.55
    nt.links.new(coord.outputs["Object"], vor.inputs["Vector"])

    fine_noise = nt.nodes.new("ShaderNodeTexNoise")
    fine_noise.inputs["Scale"].default_value = 65.0
    fine_noise.inputs["Detail"].default_value = 6.0
    fine_noise.inputs["Roughness"].default_value = 0.6
    nt.links.new(coord.outputs["Object"], fine_noise.inputs["Vector"])

    # Combine feather scallop (Voronoi) + barb wave into subtle luminance modulation
    h_mix = nt.nodes.new("ShaderNodeMath")
    h_mix.operation = "MULTIPLY_ADD"
    h_mix.inputs[1].default_value = 0.55
    nt.links.new(wave.outputs["Fac"], h_mix.inputs[0])
    nt.links.new(vor.outputs["Distance"], h_mix.inputs[2])

    # Tint modulation in [0.92, 1.03] so pearl-white plumage keeps warm feathery depth
    tint_map = nt.nodes.new("ShaderNodeMapRange")
    tint_map.inputs["From Min"].default_value = 0.0
    tint_map.inputs["From Max"].default_value = 1.6
    tint_map.inputs["To Min"].default_value = 0.91
    tint_map.inputs["To Max"].default_value = 1.02
    nt.links.new(h_mix.outputs["Value"], tint_map.inputs["Value"])

    col_mix = nt.nodes.new("ShaderNodeMix")
    col_mix.data_type = "RGBA"
    col_mix.blend_type = "MULTIPLY"
    fac_s, a_s, b_s, res_s = cls._rgba_mix_sockets(col_mix)
    fac_s.default_value = 1.0
    nt.links.new(attr.outputs["Color"], a_s)
    nt.links.new(tint_map.outputs["Result"], b_s)
    nt.links.new(res_s, bsdf.inputs["Base Color"])

    # Soft matte-satin plumage roughness [0.68..0.84]
    rough_map = nt.nodes.new("ShaderNodeMapRange")
    rough_map.inputs["From Min"].default_value = 0.0
    rough_map.inputs["From Max"].default_value = 1.0
    rough_map.inputs["To Min"].default_value = 0.68
    rough_map.inputs["To Max"].default_value = 0.84
    nt.links.new(fine_noise.outputs["Fac"], rough_map.inputs["Value"])
    nt.links.new(rough_map.outputs["Result"], bsdf.inputs["Roughness"])

    # Crisp subtle feather-barb + scallop normal map
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.55
    bump.inputs["Distance"].default_value = 0.0014
    nt.links.new(h_mix.outputs["Value"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    return cls._bind_material(mat, objs)

  @classmethod
  def build_primaries_material(
      cls, name: str, objs: Sequence[bpy.types.Object]
  ) -> bpy.types.Material:
    """Jet-black American White Pelican primary flight feathers with sleek barb sheen."""
    mat, nt, bsdf = cls._new_material(name)
    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = _COLOR_ATTR_NAME

    coord = nt.nodes.new("ShaderNodeTexCoord")
    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = (14.0, 60.0, 28.0)
    nt.links.new(coord.outputs["Object"], mapping.inputs["Vector"])

    wave = nt.nodes.new("ShaderNodeTexWave")
    wave.wave_type = "BANDS"
    wave.bands_direction = "DIAGONAL"
    wave.inputs["Scale"].default_value = 26.0
    wave.inputs["Distortion"].default_value = 1.6
    wave.inputs["Detail"].default_value = 4.0
    nt.links.new(mapping.outputs["Vector"], wave.inputs["Vector"])

    tint_map = nt.nodes.new("ShaderNodeMapRange")
    tint_map.inputs["To Min"].default_value = 0.80
    tint_map.inputs["To Max"].default_value = 1.18
    nt.links.new(wave.outputs["Fac"], tint_map.inputs["Value"])

    col_mix = nt.nodes.new("ShaderNodeMix")
    col_mix.data_type = "RGBA"
    col_mix.blend_type = "MULTIPLY"
    fac_s, a_s, b_s, res_s = cls._rgba_mix_sockets(col_mix)
    fac_s.default_value = 1.0
    nt.links.new(attr.outputs["Color"], a_s)
    nt.links.new(tint_map.outputs["Result"], b_s)
    nt.links.new(res_s, bsdf.inputs["Base Color"])

    rough_map = nt.nodes.new("ShaderNodeMapRange")
    rough_map.inputs["To Min"].default_value = 0.40
    rough_map.inputs["To Max"].default_value = 0.54
    nt.links.new(wave.outputs["Fac"], rough_map.inputs["Value"])
    nt.links.new(rough_map.outputs["Result"], bsdf.inputs["Roughness"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.65
    bump.inputs["Distance"].default_value = 0.0012
    nt.links.new(wave.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    return cls._bind_material(mat, objs)

  @classmethod
  def build_bill_material(
      cls, name: str, objs: Sequence[bpy.types.Object]
  ) -> bpy.types.Material:
    """Semi-gloss golden-tangerine keratin bill with subtle striations and coral tip."""
    mat, nt, bsdf = cls._new_material(name)
    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = _COLOR_ATTR_NAME

    coord = nt.nodes.new("ShaderNodeTexCoord")
    # Longitudinal keratin fibers + faint transverse growth bands
    map_long = nt.nodes.new("ShaderNodeMapping")
    map_long.inputs["Scale"].default_value = (4.0, 32.0, 32.0)
    nt.links.new(coord.outputs["Object"], map_long.inputs["Vector"])

    noise_long = nt.nodes.new("ShaderNodeTexNoise")
    noise_long.inputs["Scale"].default_value = 12.0
    noise_long.inputs["Detail"].default_value = 6.0
    noise_long.inputs["Roughness"].default_value = 0.55
    nt.links.new(map_long.outputs["Vector"], noise_long.inputs["Vector"])

    wave_band = nt.nodes.new("ShaderNodeTexWave")
    wave_band.wave_type = "BANDS"
    wave_band.bands_direction = "X"
    wave_band.inputs["Scale"].default_value = 18.0
    wave_band.inputs["Distortion"].default_value = 2.4
    wave_band.inputs["Detail"].default_value = 3.0
    nt.links.new(coord.outputs["Object"], wave_band.inputs["Vector"])

    h_blend = nt.nodes.new("ShaderNodeMath")
    h_blend.operation = "MULTIPLY_ADD"
    h_blend.inputs[1].default_value = 0.35
    nt.links.new(wave_band.outputs["Fac"], h_blend.inputs[0])
    nt.links.new(noise_long.outputs["Fac"], h_blend.inputs[2])

    tint_map = nt.nodes.new("ShaderNodeMapRange")
    tint_map.inputs["From Max"].default_value = 1.35
    tint_map.inputs["To Min"].default_value = 0.90
    tint_map.inputs["To Max"].default_value = 1.06
    nt.links.new(h_blend.outputs["Value"], tint_map.inputs["Value"])

    col_mix = nt.nodes.new("ShaderNodeMix")
    col_mix.data_type = "RGBA"
    col_mix.blend_type = "MULTIPLY"
    fac_s, a_s, b_s, res_s = cls._rgba_mix_sockets(col_mix)
    fac_s.default_value = 1.0
    nt.links.new(attr.outputs["Color"], a_s)
    nt.links.new(tint_map.outputs["Result"], b_s)
    nt.links.new(res_s, bsdf.inputs["Base Color"])

    rough_map = nt.nodes.new("ShaderNodeMapRange")
    rough_map.inputs["To Min"].default_value = 0.26
    rough_map.inputs["To Max"].default_value = 0.40
    nt.links.new(noise_long.outputs["Fac"], rough_map.inputs["Value"])
    nt.links.new(rough_map.outputs["Result"], bsdf.inputs["Roughness"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.42
    bump.inputs["Distance"].default_value = 0.0008
    nt.links.new(h_blend.outputs["Value"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    return cls._bind_material(mat, objs)

  @classmethod
  def build_pouch_material(
      cls, name: str, objs: Sequence[bpy.types.Object]
  ) -> bpy.types.Material:
    """Warm glowing tangerine-amber gular pouch skin with longitudinal throat pleats."""
    mat, nt, bsdf = cls._new_material(name)
    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = _COLOR_ATTR_NAME

    coord = nt.nodes.new("ShaderNodeTexCoord")
    map_pleat = nt.nodes.new("ShaderNodeMapping")
    map_pleat.inputs["Scale"].default_value = (4.5, 22.0, 18.0)
    nt.links.new(coord.outputs["Object"], map_pleat.inputs["Vector"])

    wave_pleat = nt.nodes.new("ShaderNodeTexWave")
    wave_pleat.wave_type = "BANDS"
    wave_pleat.bands_direction = "Z"
    wave_pleat.inputs["Scale"].default_value = 9.0
    wave_pleat.inputs["Distortion"].default_value = 2.8
    wave_pleat.inputs["Detail"].default_value = 4.0
    nt.links.new(map_pleat.outputs["Vector"], wave_pleat.inputs["Vector"])

    skin_noise = nt.nodes.new("ShaderNodeTexNoise")
    skin_noise.inputs["Scale"].default_value = 75.0
    skin_noise.inputs["Detail"].default_value = 5.0
    skin_noise.inputs["Roughness"].default_value = 0.65
    nt.links.new(coord.outputs["Object"], skin_noise.inputs["Vector"])

    h_blend = nt.nodes.new("ShaderNodeMath")
    h_blend.operation = "MULTIPLY_ADD"
    h_blend.inputs[1].default_value = 0.65
    nt.links.new(wave_pleat.outputs["Fac"], h_blend.inputs[0])
    nt.links.new(skin_noise.outputs["Fac"], h_blend.inputs[2])

    tint_map = nt.nodes.new("ShaderNodeMapRange")
    tint_map.inputs["From Max"].default_value = 1.65
    tint_map.inputs["To Min"].default_value = 0.87
    tint_map.inputs["To Max"].default_value = 1.06
    nt.links.new(h_blend.outputs["Value"], tint_map.inputs["Value"])

    col_mix = nt.nodes.new("ShaderNodeMix")
    col_mix.data_type = "RGBA"
    col_mix.blend_type = "MULTIPLY"
    fac_s, a_s, b_s, res_s = cls._rgba_mix_sockets(col_mix)
    fac_s.default_value = 1.0
    nt.links.new(attr.outputs["Color"], a_s)
    nt.links.new(tint_map.outputs["Result"], b_s)
    nt.links.new(res_s, bsdf.inputs["Base Color"])

    rough_map = nt.nodes.new("ShaderNodeMapRange")
    rough_map.inputs["To Min"].default_value = 0.42
    rough_map.inputs["To Max"].default_value = 0.58
    nt.links.new(skin_noise.outputs["Fac"], rough_map.inputs["Value"])
    nt.links.new(rough_map.outputs["Result"], bsdf.inputs["Roughness"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.58
    bump.inputs["Distance"].default_value = 0.0014
    nt.links.new(h_blend.outputs["Value"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    return cls._bind_material(mat, objs)

  @classmethod
  def build_legs_feet_material(
      cls, name: str, objs: Sequence[bpy.types.Object]
  ) -> bpy.types.Material:
    """Vibrant tangerine-orange avian tarsus scutella scales and webbed foot leather."""
    mat, nt, bsdf = cls._new_material(name)
    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = _COLOR_ATTR_NAME

    coord = nt.nodes.new("ShaderNodeTexCoord")
    map_scales = nt.nodes.new("ShaderNodeMapping")
    # Compress vertically (Z) to form horizontal reptilian-avian scutella scales
    map_scales.inputs["Scale"].default_value = (14.0, 14.0, 34.0)
    nt.links.new(coord.outputs["Object"], map_scales.inputs["Vector"])

    vor_scale = nt.nodes.new("ShaderNodeTexVoronoi")
    vor_scale.feature = "DISTANCE_TO_EDGE"
    vor_scale.inputs["Scale"].default_value = 9.0
    vor_scale.inputs["Randomness"].default_value = 0.45
    nt.links.new(map_scales.outputs["Vector"], vor_scale.inputs["Vector"])

    pebble = nt.nodes.new("ShaderNodeTexNoise")
    pebble.inputs["Scale"].default_value = 85.0
    pebble.inputs["Detail"].default_value = 5.0
    nt.links.new(coord.outputs["Object"], pebble.inputs["Vector"])

    h_blend = nt.nodes.new("ShaderNodeMath")
    h_blend.operation = "MULTIPLY_ADD"
    h_blend.inputs[1].default_value = 0.72
    nt.links.new(vor_scale.outputs["Distance"], h_blend.inputs[0])
    nt.links.new(pebble.outputs["Fac"], h_blend.inputs[2])

    tint_map = nt.nodes.new("ShaderNodeMapRange")
    tint_map.inputs["From Max"].default_value = 1.5
    tint_map.inputs["To Min"].default_value = 0.84
    tint_map.inputs["To Max"].default_value = 1.07
    nt.links.new(h_blend.outputs["Value"], tint_map.inputs["Value"])

    col_mix = nt.nodes.new("ShaderNodeMix")
    col_mix.data_type = "RGBA"
    col_mix.blend_type = "MULTIPLY"
    fac_s, a_s, b_s, res_s = cls._rgba_mix_sockets(col_mix)
    fac_s.default_value = 1.0
    nt.links.new(attr.outputs["Color"], a_s)
    nt.links.new(tint_map.outputs["Result"], b_s)
    nt.links.new(res_s, bsdf.inputs["Base Color"])

    rough_map = nt.nodes.new("ShaderNodeMapRange")
    rough_map.inputs["To Min"].default_value = 0.40
    rough_map.inputs["To Max"].default_value = 0.56
    nt.links.new(pebble.outputs["Fac"], rough_map.inputs["Value"])
    nt.links.new(rough_map.outputs["Result"], bsdf.inputs["Roughness"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.62
    bump.inputs["Distance"].default_value = 0.0012
    nt.links.new(h_blend.outputs["Value"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    return cls._bind_material(mat, objs)

  @classmethod
  def build_orbital_material(
      cls, name: str, objs: Sequence[bpy.types.Object]
  ) -> bpy.types.Material:
    """Soft bare sky-blue and golden-amber orbital skin patch around the eyes."""
    mat, nt, bsdf = cls._new_material(name)
    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = _COLOR_ATTR_NAME
    nt.links.new(attr.outputs["Color"], bsdf.inputs["Base Color"])

    coord = nt.nodes.new("ShaderNodeTexCoord")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 90.0
    noise.inputs["Detail"].default_value = 4.0
    nt.links.new(coord.outputs["Object"], noise.inputs["Vector"])

    rough_map = nt.nodes.new("ShaderNodeMapRange")
    rough_map.inputs["To Min"].default_value = 0.50
    rough_map.inputs["To Max"].default_value = 0.64
    nt.links.new(noise.outputs["Fac"], rough_map.inputs["Value"])
    nt.links.new(rough_map.outputs["Result"], bsdf.inputs["Roughness"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.25
    bump.inputs["Distance"].default_value = 0.0005
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    return cls._bind_material(mat, objs)

  @classmethod
  def build_eyes_material(
      cls, name: str, objs: Sequence[bpy.types.Object]
  ) -> bpy.types.Material:
    """Glossy obsidian eye globes with crisp catchlight specular finish."""
    mat, nt, bsdf = cls._new_material(name)
    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = _COLOR_ATTR_NAME
    nt.links.new(attr.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.06
    return cls._bind_material(mat, objs)


class PelicanAssetBuilder:
  """Builds the sculptural articulated `coastal_pelican` MuJoCo asset bundle."""

  MODEL_NAME = "coastal_pelican"

  # Named anatomical & visual styling constants (SI meters, sRGB 0..255)
  P = {
      "torso_mass_kg": (
          4.05
      ),  # Total asset mass = exact 7.80 kg (PelicanGeometry)
      "tail_mass_kg": 0.25,
      "neck_lower_mass_kg": 0.35,
      "neck_upper_mass_kg": 0.25,
      "head_mass_kg": 0.45,
      "jaw_mass_kg": 0.25,
      "upper_leg_mass_kg": 0.26,
      "lower_leg_mass_kg": 0.16,
      "foot_mass_kg": 0.10,
      "upper_wing_mass_kg": 0.32,
      "fore_wing_mass_kg": 0.26,
      "eye_pos_head": (0.024, 0.045, 0.033),
      "eye_radius_m": 0.0145,
      "bill_tip_site_pos": (0.415, 0.000, -0.025),
      "col_torso_rgba": (0.20, 0.75, 0.35, 0.48),
      "col_limb_rgba": (0.25, 0.55, 0.90, 0.48),
      "col_head_rgba": (0.95, 0.55, 0.15, 0.48),
      "col_foot_rgba": (0.90, 0.80, 0.15, 0.52),
  }

  # Color palette (8-bit sRGB)
  C_PEARL_WHITE = (247.0, 244.0, 237.0)
  C_WARM_CREAM = (240.0, 233.0, 218.0)
  C_DOVE_SHADOW = (224.0, 228.0, 234.0)
  C_BREAST_LEMON = (250.0, 224.0, 146.0)
  C_CREST_LEMON = (252.0, 232.0, 156.0)
  C_TAIL_SILVER = (188.0, 195.0, 206.0)
  C_PRIMARY_BLACK = (26.0, 30.0, 38.0)
  C_PRIMARY_SLATE = (44.0, 52.0, 66.0)
  C_BILL_SAFFRON = (248.0, 184.0, 48.0)
  C_BILL_TANGERINE = (246.0, 148.0, 24.0)
  C_BILL_CULMEN = (238.0, 114.0, 20.0)
  C_BILL_CORAL_HOOK = (218.0, 54.0, 34.0)
  C_POUCH_AMBER = (244.0, 138.0, 30.0)
  C_POUCH_DEEP = (232.0, 100.0, 22.0)
  C_POUCH_RIM = (248.0, 170.0, 58.0)
  C_MOUTH_CORAL = (236.0, 128.0, 116.0)
  C_LEG_ORANGE = (242.0, 126.0, 18.0)
  C_LEG_DEEP = (218.0, 92.0, 14.0)
  C_CLAW_HORN = (46.0, 40.0, 36.0)
  C_ORBITAL_SKY = (114.0, 180.0, 218.0)
  C_ORBITAL_GOLD = (246.0, 192.0, 72.0)
  C_EYE_OBSIDIAN = (14.0, 16.0, 20.0)
  C_EYE_IRIS = (82.0, 54.0, 26.0)
  C_EYE_GLINT = (252.0, 253.0, 255.0)

  def __init__(
      self,
      out_dir: str,
      *,
      blend_out: str | None = None,
      bake_resolution: int = 1024,
      bake_samples: int = 8,
  ) -> None:
    self.out_dir = os.path.abspath(out_dir)
    self.meshes_dir = os.path.join(self.out_dir, "meshes")
    self.textures_dir = os.path.join(self.out_dir, "textures")
    self.blend_out = os.path.abspath(blend_out) if blend_out else None
    self.bake_resolution = int(bake_resolution)
    self.bake_samples = int(bake_samples)
    self.names = EntityNames()
    self.geom = PelicanGeometry()
    self.bodies: dict[str, BodySpec] = self._define_kinematic_tree()
    self.visual_geoms: dict[str, list[VisualGeomSpec]] = {
        b: [] for b in self.bodies
    }
    self.collision_hulls: dict[str, list[CollisionHullSpec]] = {
        b: [] for b in self.bodies
    }
    self.material_groups: dict[str, list[bpy.types.Object]] = {
        "pelican_plumage": [],
        "pelican_primaries": [],
        "pelican_bill": [],
        "pelican_pouch": [],
        "pelican_legs_feet": [],
        "pelican_orbital": [],
        "pelican_eyes": [],
    }
    self.exported_mesh_stats: dict[str, dict[str, int]] = {}

  def _define_kinematic_tree(self) -> dict[str, BodySpec]:
    """Builds the exact 16-body, 21-joint, 5-site kinematic tree from config."""
    n = self.names
    g = self.geom
    p = self.P

    torso_w = (0.0, 0.0, 0.0)
    tail_w = _add_vec(torso_w, g.tail_base_offset)
    neck_lo_w = _add_vec(torso_w, g.neck_base_offset)
    neck_up_w = _add_vec(neck_lo_w, g.neck_lower_to_upper)
    head_w = _add_vec(neck_up_w, g.neck_upper_to_head)
    jaw_w = _add_vec(head_w, g.head_to_jaw_pivot)

    l_uleg_w = _add_vec(torso_w, g.hip_offset_left)
    l_lleg_w = _add_vec(l_uleg_w, (0.0, 0.0, -g.upper_leg_length_m))
    l_foot_w = _add_vec(l_lleg_w, (0.0, 0.0, -g.lower_leg_length_m))

    r_uleg_w = _add_vec(torso_w, g.hip_offset_right)
    r_lleg_w = _add_vec(r_uleg_w, (0.0, 0.0, -g.upper_leg_length_m))
    r_foot_w = _add_vec(r_lleg_w, (0.0, 0.0, -g.lower_leg_length_m))

    l_uwing_w = _add_vec(torso_w, g.shoulder_offset_left)
    l_fwing_w = _add_vec(l_uwing_w, (g.upper_wing_length_m, 0.0, 0.0))

    r_uwing_w = _add_vec(torso_w, g.shoulder_offset_right)
    r_fwing_w = _add_vec(r_uwing_w, (g.upper_wing_length_m, 0.0, 0.0))

    specs = (
        BodySpec(
            name=n.pelican_torso_local,
            parent_name=None,
            local_pos=(0.0, 0.0, 0.0),
            world_pos=torso_w,
            joints=(),
            target_mass_kg=p["torso_mass_kg"],
        ),
        BodySpec(
            name=n.pelican_tail_local,
            parent_name=n.pelican_torso_local,
            local_pos=g.tail_base_offset,
            world_pos=tail_w,
            joints=(
                JointSpec(
                    n.tail_pitch_local,
                    (0.0, 1.0, 0.0),
                    (-0.35, 0.35),
                    0.08,
                    0.004,
                ),
            ),
            target_mass_kg=p["tail_mass_kg"],
        ),
        BodySpec(
            name=n.pelican_neck_lower_local,
            parent_name=n.pelican_torso_local,
            local_pos=g.neck_base_offset,
            world_pos=neck_lo_w,
            joints=(
                JointSpec(
                    n.neck_lower_pitch_local,
                    (0.0, 1.0, 0.0),
                    (-0.45, 0.45),
                    0.18,
                    0.008,
                ),
                JointSpec(
                    n.neck_lower_yaw_local,
                    (0.0, 0.0, 1.0),
                    (-0.60, 0.60),
                    0.18,
                    0.008,
                ),
            ),
            target_mass_kg=p["neck_lower_mass_kg"],
        ),
        BodySpec(
            name=n.pelican_neck_upper_local,
            parent_name=n.pelican_neck_lower_local,
            local_pos=g.neck_lower_to_upper,
            world_pos=neck_up_w,
            joints=(
                JointSpec(
                    n.neck_upper_pitch_local,
                    (0.0, 1.0, 0.0),
                    (-0.55, 0.55),
                    0.14,
                    0.006,
                ),
            ),
            target_mass_kg=p["neck_upper_mass_kg"],
        ),
        BodySpec(
            name=n.pelican_head_local,
            parent_name=n.pelican_neck_upper_local,
            local_pos=g.neck_upper_to_head,
            world_pos=head_w,
            joints=(
                JointSpec(
                    n.head_yaw_local,
                    (0.0, 0.0, 1.0),
                    (-0.75, 0.75),
                    0.12,
                    0.005,
                ),
                JointSpec(
                    n.head_pitch_local,
                    (0.0, 1.0, 0.0),
                    (-0.50, 0.50),
                    0.12,
                    0.005,
                ),
            ),
            target_mass_kg=p["head_mass_kg"],
            sites=(
                SiteSpec(
                    name=n.bill_tip_site_local,
                    pos=p["bill_tip_site_pos"],
                    site_type="sphere",
                    size=(0.012,),
                    rgba=(0.95, 0.25, 0.25, 0.40),
                ),
            ),
        ),
        BodySpec(
            name=n.pelican_jaw_local,
            parent_name=n.pelican_head_local,
            local_pos=g.head_to_jaw_pivot,
            world_pos=jaw_w,
            joints=(
                JointSpec(
                    n.jaw_pitch_local,
                    (0.0, 1.0, 0.0),
                    (-0.05, 0.45),
                    0.08,
                    0.003,
                ),
            ),
            target_mass_kg=p["jaw_mass_kg"],
        ),
        BodySpec(
            name=n.left_upper_leg_local,
            parent_name=n.pelican_torso_local,
            local_pos=g.hip_offset_left,
            world_pos=l_uleg_w,
            joints=(
                JointSpec(
                    n.left_hip_pitch_local,
                    (0.0, 1.0, 0.0),
                    (-1.80, 1.20),
                    0.12,
                    0.008,
                ),
            ),
            target_mass_kg=p["upper_leg_mass_kg"],
        ),
        BodySpec(
            name=n.left_lower_leg_local,
            parent_name=n.left_upper_leg_local,
            local_pos=(0.0, 0.0, -g.upper_leg_length_m),
            world_pos=l_lleg_w,
            joints=(
                JointSpec(
                    n.left_knee_pitch_local,
                    (0.0, 1.0, 0.0),
                    (-0.10, 2.40),
                    0.10,
                    0.006,
                ),
            ),
            target_mass_kg=p["lower_leg_mass_kg"],
        ),
        BodySpec(
            name=n.left_foot_local,
            parent_name=n.left_lower_leg_local,
            local_pos=(0.0, 0.0, -g.lower_leg_length_m),
            world_pos=l_foot_w,
            joints=(
                JointSpec(
                    n.left_ankle_pitch_local,
                    (0.0, 1.0, 0.0),
                    (-1.40, 1.40),
                    0.06,
                    0.003,
                ),
            ),
            target_mass_kg=p["foot_mass_kg"],
            sites=(
                SiteSpec(
                    name=n.left_foot_sole_site_local,
                    pos=g.foot_sole_offset,
                    site_type="box",
                    size=(0.045, 0.036, 0.006),
                    rgba=(0.15, 0.80, 0.85, 0.35),
                ),
            ),
        ),
        BodySpec(
            name=n.right_upper_leg_local,
            parent_name=n.pelican_torso_local,
            local_pos=g.hip_offset_right,
            world_pos=r_uleg_w,
            joints=(
                JointSpec(
                    n.right_hip_pitch_local,
                    (0.0, 1.0, 0.0),
                    (-1.80, 1.20),
                    0.12,
                    0.008,
                ),
            ),
            target_mass_kg=p["upper_leg_mass_kg"],
        ),
        BodySpec(
            name=n.right_lower_leg_local,
            parent_name=n.right_upper_leg_local,
            local_pos=(0.0, 0.0, -g.upper_leg_length_m),
            world_pos=r_lleg_w,
            joints=(
                JointSpec(
                    n.right_knee_pitch_local,
                    (0.0, 1.0, 0.0),
                    (-0.10, 2.40),
                    0.10,
                    0.006,
                ),
            ),
            target_mass_kg=p["lower_leg_mass_kg"],
        ),
        BodySpec(
            name=n.right_foot_local,
            parent_name=n.right_lower_leg_local,
            local_pos=(0.0, 0.0, -g.lower_leg_length_m),
            world_pos=r_foot_w,
            joints=(
                JointSpec(
                    n.right_ankle_pitch_local,
                    (0.0, 1.0, 0.0),
                    (-1.40, 1.40),
                    0.06,
                    0.003,
                ),
            ),
            target_mass_kg=p["foot_mass_kg"],
            sites=(
                SiteSpec(
                    name=n.right_foot_sole_site_local,
                    pos=g.foot_sole_offset,
                    site_type="box",
                    size=(0.045, 0.036, 0.006),
                    rgba=(0.15, 0.80, 0.85, 0.35),
                ),
            ),
        ),
        BodySpec(
            name=n.left_upper_wing_local,
            parent_name=n.pelican_torso_local,
            local_pos=g.shoulder_offset_left,
            world_pos=l_uwing_w,
            joints=(
                JointSpec(
                    n.left_wing_yaw_local,
                    (0.0, 0.0, 1.0),
                    (-1.60, 1.60),
                    0.12,
                    0.006,
                ),
                JointSpec(
                    n.left_wing_roll_local,
                    (1.0, 0.0, 0.0),
                    (-1.60, 1.60),
                    0.12,
                    0.006,
                ),
                JointSpec(
                    n.left_wing_pitch_local,
                    (0.0, 1.0, 0.0),
                    (-1.60, 1.60),
                    0.12,
                    0.006,
                ),
            ),
            target_mass_kg=p["upper_wing_mass_kg"],
        ),
        BodySpec(
            name=n.left_fore_wing_local,
            parent_name=n.left_upper_wing_local,
            local_pos=(g.upper_wing_length_m, 0.0, 0.0),
            world_pos=l_fwing_w,
            joints=(
                JointSpec(
                    n.left_wing_elbow_local,
                    (0.0, 0.0, 1.0),
                    (-2.30, 2.30),
                    0.10,
                    0.005,
                ),
            ),
            target_mass_kg=p["fore_wing_mass_kg"],
            sites=(
                SiteSpec(
                    name=n.left_wing_grip_site_local,
                    pos=(g.fore_wing_length_m, 0.0, 0.0),
                    site_type="sphere",
                    size=(0.016,),
                    rgba=(0.95, 0.25, 0.25, 0.40),
                ),
            ),
        ),
        BodySpec(
            name=n.right_upper_wing_local,
            parent_name=n.pelican_torso_local,
            local_pos=g.shoulder_offset_right,
            world_pos=r_uwing_w,
            joints=(
                JointSpec(
                    n.right_wing_yaw_local,
                    (0.0, 0.0, 1.0),
                    (-1.60, 1.60),
                    0.12,
                    0.006,
                ),
                JointSpec(
                    n.right_wing_roll_local,
                    (1.0, 0.0, 0.0),
                    (-1.60, 1.60),
                    0.12,
                    0.006,
                ),
                JointSpec(
                    n.right_wing_pitch_local,
                    (0.0, 1.0, 0.0),
                    (-1.60, 1.60),
                    0.12,
                    0.006,
                ),
            ),
            target_mass_kg=p["upper_wing_mass_kg"],
        ),
        BodySpec(
            name=n.right_fore_wing_local,
            parent_name=n.right_upper_wing_local,
            local_pos=(g.upper_wing_length_m, 0.0, 0.0),
            world_pos=r_fwing_w,
            joints=(
                JointSpec(
                    n.right_wing_elbow_local,
                    (0.0, 0.0, 1.0),
                    (-2.30, 2.30),
                    0.10,
                    0.005,
                ),
            ),
            target_mass_kg=p["fore_wing_mass_kg"],
            sites=(
                SiteSpec(
                    name=n.right_wing_grip_site_local,
                    pos=(g.fore_wing_length_m, 0.0, 0.0),
                    site_type="sphere",
                    size=(0.016,),
                    rgba=(0.95, 0.25, 0.25, 0.40),
                ),
            ),
        ),
    )
    return {spec.name: spec for spec in specs}

  def _register_visual(
      self,
      body_name: str,
      mesh_name: str,
      material_name: str,
      obj: bpy.types.Object,
  ) -> None:
    """Registers a sculpted visual object to its owning body and material atlas."""
    self.visual_geoms[body_name].append(
        VisualGeomSpec(
            mesh_name=mesh_name,
            material_name=material_name,
            blender_obj=obj,
        )
    )
    self.material_groups[material_name].append(obj)

  # ------------------------------------------------------------------
  # Sculptural Organ Builders
  # ------------------------------------------------------------------

  def _build_torso(self) -> None:
    """Builds the plump seated pelican torso with scapular mantle feathers."""
    bname = self.names.pelican_torso_local
    wpos = self.bodies[bname].world_pos

    # 1. Core seated avian torso lofted along the curved rump-to-neck spine
    # Control stations: (cx, cz, rx_front, rx_back, ry_half, keel_bulge)
    stations = [
        (-0.228, 0.052, 0.032, 0.025, 0.048, 0.004),
        (-0.195, 0.064, 0.068, 0.048, 0.092, 0.008),
        (-0.138, 0.096, 0.116, 0.072, 0.132, 0.012),
        (-0.068, 0.142, 0.158, 0.092, 0.156, 0.016),
        (0.005, 0.198, 0.175, 0.105, 0.165, 0.022),
        (0.060, 0.256, 0.160, 0.104, 0.166, 0.024),
        (0.096, 0.312, 0.128, 0.096, 0.152, 0.016),
        (0.114, 0.362, 0.096, 0.082, 0.116, 0.008),
        (0.123, 0.402, 0.078, 0.070, 0.084, 0.003),
        (0.125, 0.428, 0.062, 0.058, 0.064, 0.000),
    ]
    n_seg = 24
    rings: list[list[tuple[float, float, float]]] = []
    for idx, (cx, cz, rx_f, rx_b, ry, keel) in enumerate(stations):
      # Spine tangent tilts smoothly from horizontal-ish rump to vertical neck
      if idx == 0:
        tx = stations[1][0] - cx
        tz = stations[1][1] - cz
      elif idx == len(stations) - 1:
        tx = cx - stations[idx - 1][0]
        tz = cz - stations[idx - 1][1]
      else:
        tx = stations[idx + 1][0] - stations[idx - 1][0]
        tz = stations[idx + 1][1] - stations[idx - 1][1]
      t_len = math.hypot(tx, tz)
      tx, tz = tx / t_len, tz / t_len
      # Outward ventral/front normal perpendicular to spine in XZ plane
      nx_f, nz_f = tz, -tx

      ring: list[tuple[float, float, float]] = []
      for j in range(n_seg):
        ang = 2.0 * math.pi * j / float(n_seg)
        ca = math.cos(ang)  # +1 = ventral/front breast, -1 = dorsal/back
        sa = math.sin(ang)  # +/-1 = left/right flanks
        rx = rx_f if ca >= 0.0 else rx_b
        # Gentle pectoral keel puff on front breast + broad scapular back
        r_radial = rx * ca + keel * (max(0.0, ca) ** 3)
        y_val = ry * sa * (1.0 + 0.05 * math.cos(2.0 * ang))
        x_val = cx + nx_f * r_radial
        z_val = cz + nz_f * r_radial
        # Seat the pelvic underside smoothly flush at z >= 0.000 m on the saddle
        if z_val < 0.003:
          z_val = max(0.000, 0.003 * (z_val / 0.003) if z_val > 0.0 else 0.0)
          # Soft pelvic cushion spread around saddle
          x_val = max(-0.220, min(0.165, x_val))
        ring.append((x_val, y_val, z_val))
      rings.append(ring)

    bm_body = bmesh.new()
    SculptMeshToolkit.add_lofted_tube_to_bm(
        bm_body,
        rings,
        cap_start=(-0.242, 0.0, 0.048),
        cap_end=(0.125, 0.0, 0.438),
    )

    # 2. Sculpted overlapping scapular mantle feathers draping along the back/flanks
    mantle_specs = [
        # (root_xyz, dir_xyz, up_xyz, length, width, thick, arch, droop)
        (
            (0.025, 0.068, 0.340),
            (-0.84, 0.16, -0.52),
            (0.35, 0.65, 0.68),
            0.175,
            0.088,
            0.014,
            0.014,
            0.006,
        ),
        (
            (-0.025, 0.082, 0.275),
            (-0.86, 0.14, -0.49),
            (0.30, 0.72, 0.62),
            0.185,
            0.094,
            0.014,
            0.015,
            0.006,
        ),
        (
            (-0.082, 0.068, 0.205),
            (-0.88, 0.10, -0.46),
            (0.28, 0.62, 0.73),
            0.165,
            0.086,
            0.013,
            0.012,
            0.005,
        ),
        (
            (0.008, 0.105, 0.265),
            (-0.82, 0.20, -0.53),
            (0.20, 0.86, 0.46),
            0.165,
            0.078,
            0.013,
            0.012,
            0.005,
        ),
    ]
    for root, dvec, uvec, ln, wd, th, ar, dr in mantle_specs:
      for sy in (1.0, -1.0):
        SculptMeshToolkit.add_sculpted_feather_to_bm(
            bm_body,
            root=(root[0], sy * root[1], root[2]),
            direction=(dvec[0], sy * dvec[1], dvec[2]),
            normal_up=(uvec[0], sy * uvec[1], uvec[2]),
            length=ln,
            max_width=wd,
            thickness=th,
            arch_up=ar,
            droop_tip=dr,
            n_len=7,
            n_circ=8,
        )
    # Central dorsal saddle feather plume above rump
    SculptMeshToolkit.add_sculpted_feather_to_bm(
        bm_body,
        root=(-0.105, 0.0, 0.165),
        direction=(-0.92, 0.0, -0.39),
        normal_up=(0.39, 0.0, 0.92),
        length=0.145,
        max_width=0.088,
        thickness=0.014,
        arch_up=0.010,
        droop_tip=0.003,
        n_len=7,
        n_circ=8,
    )

    def _torso_color(co: mathutils.Vector) -> tuple[float, float, float]:
      # Pale golden-lemon breeding breast wash on the proud front chest
      chest_x = _smoothstep(0.055, 0.155, co.x)
      chest_z = _smoothstep(0.11, 0.20, co.z) * (
          1.0 - _smoothstep(0.32, 0.40, co.z)
      )
      chest_y = 1.0 - _smoothstep(0.05, 0.145, abs(co.y))
      lemon_w = 0.72 * chest_x * chest_z * chest_y
      # Warm cream underbelly shading near the saddle
      belly_w = 0.55 * (1.0 - _smoothstep(0.01, 0.11, co.z))
      # Delicate pearl-dove shadow along the dorsal back
      back_w = (
          0.35 * _smoothstep(-0.02, -0.14, co.x) * _smoothstep(0.08, 0.26, co.z)
      )
      col = _lerp_rgb(self.C_PEARL_WHITE, self.C_WARM_CREAM, belly_w)
      col = _lerp_rgb(col, self.C_DOVE_SHADOW, back_w)
      col = _lerp_rgb(col, self.C_BREAST_LEMON, lemon_w)
      return col

    torso_obj = SculptMeshToolkit.create_object_from_bm(
        "pelican_torso_vis",
        bm_body,
        subsurf_levels=1,
        color_fn=_torso_color,
        world_offset=wpos,
    )
    self._register_visual(
        bname, "pelican_torso_vis", "pelican_plumage", torso_obj
    )

  def _build_tail(self) -> None:
    """Builds a sculpted layered fan of 7 overlapping white & silver-grey tail feathers."""
    bname = self.names.pelican_tail_local
    wpos = self.bodies[bname].world_pos
    bm = bmesh.new()

    # Soft feathered tail covert cushion wrapping the root cleanly inside the rump
    cov_rings = []
    cov_stations = [
        (0.036, 0.008, 0.034, 0.028),
        (0.008, 0.008, 0.052, 0.036),
        (-0.032, 0.012, 0.056, 0.026),
        (-0.072, 0.018, 0.044, 0.015),
    ]
    for sx, sz, ry, rz in cov_stations:
      ring = []
      for j in range(14):
        ang = 2.0 * math.pi * j / 14.0
        ring.append((sx, ry * math.cos(ang), sz + rz * math.sin(ang)))
      cov_rings.append(ring)
    SculptMeshToolkit.add_lofted_tube_to_bm(
        bm,
        cov_rings,
        cap_start=(0.046, 0.0, 0.008),
        cap_end=(-0.088, 0.0, 0.020),
    )

    # 7 sculpted layered overlapping tail rectrices
    feather_specs = [
        # (yaw_deg, length, width, z_offset)
        (0.0, 0.240, 0.050, 0.014),
        (11.5, 0.232, 0.046, 0.010),
        (-11.5, 0.232, 0.046, 0.010),
        (22.5, 0.214, 0.043, 0.006),
        (-22.5, 0.214, 0.043, 0.006),
        (33.0, 0.190, 0.039, 0.002),
        (-33.0, 0.190, 0.039, 0.002),
    ]
    for yaw_deg, length, width, z_off in feather_specs:
      yaw = math.radians(yaw_deg)
      dx = -math.cos(yaw)
      dy = math.sin(yaw)
      dz = 0.22
      SculptMeshToolkit.add_sculpted_feather_to_bm(
          bm,
          root=(0.012, 0.022 * math.sin(yaw), z_off),
          direction=(dx, dy, dz),
          normal_up=(0.18, 0.0, 0.98),
          length=length,
          max_width=width,
          thickness=0.0075,
          arch_up=0.010,
          droop_tip=0.004,
          n_len=8,
          n_circ=8,
      )

    def _tail_color(co: mathutils.Vector) -> tuple[float, float, float]:
      tip_t = _smoothstep(-0.11, -0.225, co.x)
      edge_t = _smoothstep(0.055, 0.115, abs(co.y))
      silver_w = min(
          0.88, 0.65 * tip_t + 0.35 * edge_t * _smoothstep(-0.05, -0.15, co.x)
      )
      return _lerp_rgb(self.C_PEARL_WHITE, self.C_TAIL_SILVER, silver_w)

    tail_obj = SculptMeshToolkit.create_object_from_bm(
        "pelican_tail_vis",
        bm,
        subsurf_levels=1,
        color_fn=_tail_color,
        world_offset=wpos,
    )
    self._register_visual(
        bname, "pelican_tail_vis", "pelican_plumage", tail_obj
    )

  def _build_neck(self) -> None:
    """Builds the graceful organic two-segment S-curved pelican neck."""
    # --- Lower neck (pelican_neck_lower) ---
    b_lo = self.names.pelican_neck_lower_local
    w_lo = self.bodies[b_lo].world_pos
    bm_lo = bmesh.new()

    # Smooth S-sweep from deep chest socket (0,0,-0.055) back then up to (-0.015,0,0.228)
    lo_stations = [
        (0.002, -0.055, 0.072, 0.068),
        (0.000, -0.028, 0.078, 0.074),
        (-0.008, 0.010, 0.068, 0.063),
        (-0.020, 0.055, 0.058, 0.053),
        (-0.027, 0.102, 0.052, 0.048),
        (-0.024, 0.150, 0.048, 0.044),
        (-0.017, 0.195, 0.0455, 0.0425),
        (-0.015, 0.214, 0.0450, 0.0420),
        (-0.014, 0.230, 0.038, 0.036),
    ]
    n_seg = 20
    lo_rings: list[list[tuple[float, float, float]]] = []
    for cx, cz, rx, ry in lo_stations:
      ring = []
      for j in range(n_seg):
        ang = 2.0 * math.pi * j / float(n_seg)
        ca, sa = math.cos(ang), math.sin(ang)
        # Subtle feathered nape ridge on -X back of neck
        nape_ridge = 0.006 * (max(0.0, -ca) ** 4) * _smoothstep(-0.01, 0.08, cz)
        ring.append((cx + rx * ca - nape_ridge, ry * sa, cz))
      lo_rings.append(ring)
    SculptMeshToolkit.add_lofted_tube_to_bm(
        bm_lo,
        lo_rings,
        cap_start=(0.002, 0.0, -0.070),
        cap_end=(-0.015, 0.0, 0.236),
    )

    def _neck_lo_color(co: mathutils.Vector) -> tuple[float, float, float]:
      throat_w = (
          0.25
          * _smoothstep(0.01, 0.06, co.x)
          * (1.0 - _smoothstep(0.06, 0.18, co.z))
      )
      nape_w = 0.28 * _smoothstep(-0.03, -0.065, co.x)
      col = _lerp_rgb(self.C_PEARL_WHITE, self.C_BREAST_LEMON, throat_w)
      return _lerp_rgb(col, self.C_WARM_CREAM, nape_w)

    neck_lo_obj = SculptMeshToolkit.create_object_from_bm(
        "pelican_neck_lower_vis",
        bm_lo,
        subsurf_levels=1,
        color_fn=_neck_lo_color,
        world_offset=w_lo,
    )
    self._register_visual(
        b_lo, "pelican_neck_lower_vis", "pelican_plumage", neck_lo_obj
    )

    # --- Upper neck (pelican_neck_upper) ---
    b_up = self.names.pelican_neck_upper_local
    w_up = self.bodies[b_up].world_pos
    bm_up = bmesh.new()

    # Sweeps gracefully up and forward from (0,0,-0.028) to (+0.075, 0, +0.196)
    up_stations = [
        (-0.002, -0.028, 0.040, 0.038),
        (0.000, -0.004, 0.0450, 0.0420),
        (0.004, 0.022, 0.0455, 0.0425),
        (0.012, 0.056, 0.0445, 0.0415),
        (0.026, 0.094, 0.0435, 0.0410),
        (0.044, 0.130, 0.0435, 0.0415),
        (0.062, 0.164, 0.0445, 0.0430),
        (0.075, 0.192, 0.0430, 0.0420),
    ]
    up_rings: list[list[tuple[float, float, float]]] = []
    for idx, (cx, cz, rx, ry) in enumerate(up_stations):
      if idx == 0:
        tx, tz = up_stations[1][0] - cx, up_stations[1][1] - cz
      elif idx == len(up_stations) - 1:
        tx, tz = cx - up_stations[idx - 1][0], cz - up_stations[idx - 1][1]
      else:
        tx = up_stations[idx + 1][0] - up_stations[idx - 1][0]
        tz = up_stations[idx + 1][1] - up_stations[idx - 1][1]
      tl = math.hypot(tx, tz)
      tx, tz = tx / tl, tz / tl
      nx_f, nz_f = tz, -tx

      ring = []
      for j in range(n_seg):
        ang = 2.0 * math.pi * j / float(n_seg)
        ca, sa = math.cos(ang), math.sin(ang)
        # Soft feathery hind-neck mane ridge feeding into head crest
        mane = 0.009 * (max(0.0, -ca) ** 3) * _smoothstep(0.04, 0.16, cz)
        radial = rx * ca - mane
        ring.append((cx + nx_f * radial, ry * sa, cz + nz_f * radial))
      up_rings.append(ring)
    SculptMeshToolkit.add_lofted_tube_to_bm(
        bm_up,
        up_rings,
        cap_start=(0.000, 0.0, -0.040),
        cap_end=(0.080, 0.0, 0.198),
    )

    def _neck_up_color(co: mathutils.Vector) -> tuple[float, float, float]:
      mane_w = (
          0.38
          * _smoothstep(0.06, 0.17, co.z)
          * _smoothstep(0.02, -0.03, co.x - 0.42 * co.z)
      )
      return _lerp_rgb(self.C_PEARL_WHITE, self.C_CREST_LEMON, mane_w)

    neck_up_obj = SculptMeshToolkit.create_object_from_bm(
        "pelican_neck_upper_vis",
        bm_up,
        subsurf_levels=1,
        color_fn=_neck_up_color,
        world_offset=w_up,
    )
    self._register_visual(
        b_up, "pelican_neck_upper_vis", "pelican_plumage", neck_up_obj
    )

  def _build_head(self) -> None:
    """Builds the hero pelican head: cranium, nape crest, orbital patches, eyes, and 0.36m bill."""
    bname = self.names.pelican_head_local
    wpos = self.bodies[bname].world_pos

    # --- 1. Cranium + pale-lemon breeding nape crest + expressive brow arches ---
    bm_head = bmesh.new()
    # Loft cranium along X from occiput (-0.095) to forehead/bill junction (+0.072)
    # (x, cz, ry, rz_top, rz_bot)
    cranium_stations = [
        (-0.092, 0.026, 0.024, 0.024, 0.022),
        (-0.074, 0.024, 0.042, 0.044, 0.040),
        (-0.042, 0.022, 0.052, 0.056, 0.052),
        (-0.005, 0.022, 0.053, 0.059, 0.054),
        (0.028, 0.021, 0.048, 0.052, 0.044),
        (0.052, 0.018, 0.038, 0.037, 0.032),
        (0.068, 0.015, 0.026, 0.022, 0.022),
    ]
    n_seg = 22
    c_rings: list[list[tuple[float, float, float]]] = []
    for sx, cz, ry, rz_t, rz_b in cranium_stations:
      ring = []
      for j in range(n_seg):
        ang = 2.0 * math.pi * j / float(n_seg)
        cy = math.cos(ang)
        cz_s = math.sin(ang)
        rz = rz_t if cz_s >= 0.0 else rz_b
        # Slight feathered brow swell above eyes around x in [0.005, 0.040]
        brow = (
            0.0045
            * _smoothstep(-0.01, 0.022, sx)
            * (1.0 - _smoothstep(0.032, 0.055, sx))
            * max(0.0, cz_s)
            * (abs(cy) ** 1.2)
        )
        # Sleek slightly domed crown
        crown_dome = 0.004 * (max(0.0, cz_s) ** 4)
        ring.append((sx, (ry + brow) * cy, cz + (rz + crown_dome) * cz_s))
      c_rings.append(ring)
    SculptMeshToolkit.add_lofted_tube_to_bm(
        bm_head,
        c_rings,
        cap_start=(-0.102, 0.0, 0.026),
        cap_end=(0.075, 0.0, 0.014),
    )

    # Flowing 5-plume pale-lemon breeding nape crest sweeping gracefully off the back crown
    crest_plumes = [
        # (root_xyz, dir_xyz, up_xyz, len, width, thick, arch, droop)
        (
            (-0.032, 0.000, 0.068),
            (-0.90, 0.00, -0.34),
            (0.34, 0.00, 0.94),
            0.136,
            0.044,
            0.013,
            0.018,
            0.014,
        ),
        (
            (-0.040, 0.015, 0.060),
            (-0.88, 0.15, -0.40),
            (0.35, 0.24, 0.90),
            0.124,
            0.038,
            0.011,
            0.015,
            0.014,
        ),
        (
            (-0.040, -0.015, 0.060),
            (-0.88, -0.15, -0.40),
            (0.35, -0.24, 0.90),
            0.124,
            0.038,
            0.011,
            0.015,
            0.014,
        ),
        (
            (-0.054, 0.012, 0.044),
            (-0.86, 0.12, -0.48),
            (0.42, 0.20, 0.88),
            0.110,
            0.035,
            0.010,
            0.012,
            0.012,
        ),
        (
            (-0.054, -0.012, 0.044),
            (-0.86, -0.12, -0.48),
            (0.42, -0.20, 0.88),
            0.110,
            0.035,
            0.010,
            0.012,
            0.012,
        ),
    ]
    for root, dvec, uvec, ln, wd, th, ar, dr in crest_plumes:
      SculptMeshToolkit.add_sculpted_feather_to_bm(
          bm_head,
          root=root,
          direction=dvec,
          normal_up=uvec,
          length=ln,
          max_width=wd,
          thickness=th,
          arch_up=ar,
          droop_tip=dr,
          n_len=7,
          n_circ=8,
      )

    # Subtle sculpted white feathered upper eyelid hoods framing the eyes warmly
    ex_h, ey_h, ez_h = self.P["eye_pos_head"]
    for sy in (1.0, -1.0):
      lid_rings = []
      for i in range(6):
        u = i / 5.0
        lx = ex_h - 0.015 + 0.031 * u
        arch_z = ez_h + 0.010 + 0.0055 * math.sin(math.pi * u)
        rad_lid = 0.0052 * (0.45 + 0.55 * math.sin(math.pi * u))
        ly_c = sy * (ey_h + 0.0055 * math.sin(math.pi * u) - 0.003)
        ring = []
        for j in range(10):
          ang = 2.0 * math.pi * j / 10.0
          ring.append((
              lx,
              ly_c + sy * rad_lid * 1.15 * math.cos(ang),
              arch_z + rad_lid * 0.85 * math.sin(ang),
          ))
        lid_rings.append(ring)
      SculptMeshToolkit.add_lofted_tube_to_bm(
          bm_head,
          lid_rings,
          cap_start=(ex_h - 0.017, sy * (ey_h - 0.004), ez_h + 0.009),
          cap_end=(ex_h + 0.018, sy * (ey_h - 0.004), ez_h + 0.009),
      )

    def _head_plumage_color(co: mathutils.Vector) -> tuple[float, float, float]:
      crest_t = _smoothstep(-0.045, -0.115, co.x) * _smoothstep(
          -0.01, 0.05, co.z
      )
      crown_t = (
          0.45
          * _smoothstep(0.055, 0.082, co.z)
          * (1.0 - _smoothstep(0.00, 0.05, co.x))
      )
      return _lerp_rgb(
          self.C_PEARL_WHITE, self.C_CREST_LEMON, max(crest_t, crown_t)
      )

    head_plumage_obj = SculptMeshToolkit.create_object_from_bm(
        "pelican_head_plumage_vis",
        bm_head,
        subsurf_levels=1,
        color_fn=_head_plumage_color,
        world_offset=wpos,
    )
    self._register_visual(
        bname, "pelican_head_plumage_vis", "pelican_plumage", head_plumage_obj
    )

    # --- 2. Iconic Enormous 0.360m Upper Mandible (Bill) with Culmen Ridge & Coral Hook ---
    bm_bill = bmesh.new()
    # Stations along X from forehead junction (0.048) to curved coral nail hook (0.415)
    # (x, half_width_y, z_top_ridge, z_edge_tomia, z_under_arch, ridge_sharpness)
    bill_stations = [
        (0.046, 0.0285, 0.0360, -0.0080, -0.0110, 0.40),
        (0.075, 0.0275, 0.0315, -0.0095, -0.0090, 0.50),
        (0.115, 0.0245, 0.0250, -0.0100, -0.0080, 0.58),
        (0.165, 0.0218, 0.0205, -0.0100, -0.0075, 0.65),
        # Subtle iconic breeding culmen plate ridge elevation at mid-bill
        (0.215, 0.0204, 0.0215, -0.0100, -0.0075, 0.72),
        (0.265, 0.0205, 0.0200, -0.0100, -0.0075, 0.70),
        (0.315, 0.0216, 0.0155, -0.0100, -0.0080, 0.62),
        # Classic slightly broadened pelican paddle spatula near distal tip
        (0.358, 0.0226, 0.0122, -0.0100, -0.0085, 0.55),
        (0.386, 0.0185, 0.0088, -0.0105, -0.0095, 0.48),
        (0.403, 0.0112, 0.0030, -0.0135, -0.0130, 0.40),
        # Downward-curved sharp coral-red nail hook (unguis) arriving right at bill_tip_site!
        (0.412, 0.0058, -0.0070, -0.0195, -0.0195, 0.35),
        (0.415, 0.0026, -0.0175, -0.0245, -0.0245, 0.25),
    ]
    n_bseg = 20
    bill_rings: list[list[tuple[float, float, float]]] = []
    for sx, wy, z_top, z_edge, z_under, r_sharp in bill_stations:
      ring = []
      for j in range(n_bseg):
        ang = 2.0 * math.pi * j / float(n_bseg)
        cy = math.cos(ang)
        sz = math.sin(ang)
        y_val = wy * cy
        if sz >= 0.0:
          # Upper dorsal blade: distinct raised central culmen ridge + sleek concave latericorn flanges
          center_weight = (1.0 - abs(cy)) ** 1.85
          arch_weight = sz**0.75
          culmen_profile = (1.0 - r_sharp) * arch_weight + r_sharp * (
              0.38 * arch_weight + 0.62 * center_weight
          )
          z_val = z_edge + (z_top - z_edge) * culmen_profile
        else:
          # Gently arched/flattened underside so upper bill mates cleanly onto lower jaw rim
          z_val = z_edge + (z_under - z_edge) * (abs(sz) ** 0.85)
        ring.append((sx, y_val, z_val))
      bill_rings.append(ring)

    SculptMeshToolkit.add_lofted_tube_to_bm(
        bm_bill,
        bill_rings,
        cap_start=(0.036, 0.0, 0.012),
        cap_end=(0.415, 0.0, -0.0255),
    )

    def _bill_color(co: mathutils.Vector) -> tuple[float, float, float]:
      # Rich saffron-gold base -> vibrant golden-tangerine blade -> coral-red nail hook
      t_len = _smoothstep(0.055, 0.24, co.x)
      col = _lerp_rgb(self.C_BILL_SAFFRON, self.C_BILL_TANGERINE, t_len)
      # Deeper warm apricot-orange along raised central culmen ridge
      culmen_w = (1.0 - _smoothstep(0.004, 0.016, abs(co.y))) * _smoothstep(
          0.005, 0.019, co.z
      )
      col = _lerp_rgb(col, self.C_BILL_CULMEN, 0.65 * culmen_w)
      # Bright sunlit golden lateral tomia edges
      edge_w = _smoothstep(0.015, 0.022, abs(co.y)) * (
          1.0 - _smoothstep(0.35, 0.40, co.x)
      )
      col = _lerp_rgb(col, self.C_BILL_SAFFRON, 0.45 * edge_w)
      # Unmistakable coral-red curved nail hook at distal tip
      hook_w = _smoothstep(0.382, 0.404, co.x)
      col = _lerp_rgb(col, self.C_BILL_CORAL_HOOK, hook_w)
      return col

    bill_obj = SculptMeshToolkit.create_object_from_bm(
        "pelican_head_bill_vis",
        bm_bill,
        subsurf_levels=1,
        color_fn=_bill_color,
        world_offset=wpos,
    )
    self._register_visual(
        bname, "pelican_head_bill_vis", "pelican_bill", bill_obj
    )

    # --- 3. Bare Sky-Blue & Gold Orbital Skin Patches (+/-Y) ---
    ex, ey, ez = self.P["eye_pos_head"]
    bm_orb = bmesh.new()
    for sy in (1.0, -1.0):
      # Sculpted teardrop skin cushion extending from eye forward to bill lores
      o_stations = [
          (ex - 0.020, 0.006, 0.007, 0.004),
          (ex - 0.010, 0.015, 0.016, 0.008),
          (ex + 0.002, 0.018, 0.019, 0.010),
          (ex + 0.015, 0.015, 0.016, 0.009),
          (ex + 0.029, 0.010, 0.011, 0.007),
          (ex + 0.040, 0.005, 0.006, 0.004),
      ]
      o_rings: list[list[tuple[float, float, float]]] = []
      for sx, rx_z, rz, thick_y in o_stations:
        # Follow head cheek contour slightly inward as X advances toward bill
        y_base = ey - 0.003 - 0.28 * max(0.0, sx - ex)
        ring = []
        for j in range(14):
          ang = 2.0 * math.pi * j / 14.0
          cz_s = math.sin(ang)
          cy_out = math.cos(ang)
          y_val = sy * (y_base + thick_y * (0.3 + 0.7 * cy_out))
          z_val = ez - 0.001 + rz * cz_s
          ring.append((sx, y_val, z_val))
        o_rings.append(ring)
      SculptMeshToolkit.add_lofted_tube_to_bm(
          bm_orb,
          o_rings,
          cap_start=(ex - 0.024, sy * (ey - 0.006), ez),
          cap_end=(ex + 0.044, sy * (ey - 0.016), ez - 0.003),
      )

    def _orbital_color(co: mathutils.Vector) -> tuple[float, float, float]:
      # Clean sky-blue eye ring transitioning via warm pearl-cream into golden-saffron lores (no green mud!)
      lores_t = _smoothstep(ex + 0.010, ex + 0.026, co.x)
      if lores_t < 0.5:
        return _lerp_rgb(self.C_ORBITAL_SKY, self.C_WARM_CREAM, lores_t * 2.0)
      return _lerp_rgb(
          self.C_WARM_CREAM, self.C_ORBITAL_GOLD, (lores_t - 0.5) * 2.0
      )

    orbital_obj = SculptMeshToolkit.create_object_from_bm(
        "pelican_head_orbital_vis",
        bm_orb,
        subsurf_levels=1,
        color_fn=_orbital_color,
        world_offset=wpos,
    )
    self._register_visual(
        bname, "pelican_head_orbital_vis", "pelican_orbital", orbital_obj
    )

    # --- 4. Large Expressive Glossy Obsidian Eye Globes (+/-Y) with Catchlight ---
    r_eye = self.P["eye_radius_m"]
    bm_eyes = bmesh.new()
    for sy in (1.0, -1.0):
      mat_t = mathutils.Matrix.Translation((ex, sy * ey, ez))
      bmesh.ops.create_uvsphere(
          bm_eyes, u_segments=20, v_segments=14, radius=r_eye, matrix=mat_t
      )

    def _eye_color(co: mathutils.Vector) -> tuple[float, float, float]:
      sy = 1.0 if co.y >= 0.0 else -1.0
      dx = (co.x - ex) / r_eye
      dy = (co.y - sy * ey) / r_eye
      dz = (co.z - ez) / r_eye
      # Outward gaze axis slightly forward (+X) and lateral (+/-Y)
      gaze_dot = 0.24 * dx + 0.96 * dy + 0.08 * dz
      # Crisp Pixar-style bright catchlight glint on upper-front-outer cornea
      glint_dist = math.hypot(dx - 0.42, math.hypot(dy - 0.78, dz - 0.46))
      if glint_dist < 0.24:
        return self.C_EYE_GLINT
      if glint_dist < 0.34:
        return _lerp_rgb(
            self.C_EYE_GLINT, self.C_EYE_OBSIDIAN, (glint_dist - 0.24) / 0.10
        )
      # Subtle deep warm-amber iris ring framing the obsidian pupil
      if 0.38 < gaze_dot < 0.74:
        iris_w = math.sin(math.pi * (gaze_dot - 0.38) / 0.36)
        return _lerp_rgb(self.C_EYE_OBSIDIAN, self.C_EYE_IRIS, 0.78 * iris_w)
      return self.C_EYE_OBSIDIAN

    eyes_obj = SculptMeshToolkit.create_object_from_bm(
        "pelican_head_eyes_vis",
        bm_eyes,
        subsurf_levels=0,
        color_fn=_eye_color,
        world_offset=wpos,
    )
    self._register_visual(
        bname, "pelican_head_eyes_vis", "pelican_eyes", eyes_obj
    )

  def _build_jaw(self) -> None:
    """Builds the lower mandible rim and iconic voluminous tangerine-amber gular pouch."""
    bname = self.names.pelican_jaw_local
    wpos = self.bodies[bname].world_pos

    # --- 1. Slender U-shaped Lower Mandibular Keratin Rim ---
    # Local z = +0.0175 meets upper bill commissure (head z = -0.010 -> jaw z = +0.018)
    bm_rim = bmesh.new()
    # Trace U-loop along left arm (-0.01 -> +0.346), smoothly around tip, back right arm
    arm_pts = [
        (-0.012, 0.0255, 0.0145, 0.0052),
        (0.035, 0.0245, 0.0145, 0.0050),
        (0.095, 0.0218, 0.0145, 0.0046),
        (0.165, 0.0195, 0.0145, 0.0044),
        (0.235, 0.0196, 0.0145, 0.0043),
        (0.295, 0.0204, 0.0140, 0.0042),
        (0.330, 0.0165, 0.0125, 0.0040),
        (0.344, 0.0085, 0.0105, 0.0038),
        (0.348, 0.0000, 0.0095, 0.0038),
        (0.344, -0.0085, 0.0105, 0.0038),
        (0.330, -0.0165, 0.0125, 0.0040),
        (0.295, -0.0204, 0.0140, 0.0042),
        (0.235, -0.0196, 0.0145, 0.0043),
        (0.165, -0.0195, 0.0145, 0.0044),
        (0.095, -0.0218, 0.0145, 0.0046),
        (0.035, -0.0245, 0.0145, 0.0050),
        (-0.012, -0.0255, 0.0145, 0.0052),
    ]
    n_rseg = 12
    rim_rings: list[list[tuple[float, float, float]]] = []
    for idx, (px, py, pz, r_rad) in enumerate(arm_pts):
      if idx == 0:
        t = mathutils.Vector(
            (arm_pts[1][0] - px, arm_pts[1][1] - py, arm_pts[1][2] - pz)
        )
      elif idx == len(arm_pts) - 1:
        t = mathutils.Vector((
            px - arm_pts[idx - 1][0],
            py - arm_pts[idx - 1][1],
            pz - arm_pts[idx - 1][2],
        ))
      else:
        t = mathutils.Vector((
            arm_pts[idx + 1][0] - arm_pts[idx - 1][0],
            arm_pts[idx + 1][1] - arm_pts[idx - 1][1],
            arm_pts[idx + 1][2] - arm_pts[idx - 1][2],
        ))
      t.normalize()
      up = mathutils.Vector((0.0, 0.0, 1.0))
      out = t.cross(up)
      if out.length < 1e-6:
        out = mathutils.Vector((1.0, 0.0, 0.0))
      out.normalize()
      up_o = out.cross(t).normalized()
      center = mathutils.Vector((px, py, pz))
      ring = []
      for j in range(n_rseg):
        ang = 2.0 * math.pi * j / float(n_rseg)
        pt = (
            center
            + out * (r_rad * 0.85 * math.cos(ang))
            + up_o * (r_rad * 1.15 * math.sin(ang))
        )
        ring.append((pt.x, pt.y, pt.z))
      rim_rings.append(ring)

    SculptMeshToolkit.add_lofted_tube_to_bm(
        bm_rim,
        rim_rings,
        cap_start=(-0.018, 0.0255, 0.0145),
        cap_end=(-0.018, -0.0255, 0.0145),
    )

    def _rim_color(co: mathutils.Vector) -> tuple[float, float, float]:
      t = _smoothstep(0.0, 0.34, co.x)
      col = _lerp_rgb(self.C_BILL_SAFFRON, self.C_BILL_TANGERINE, t)
      return _lerp_rgb(
          col, self.C_BILL_CORAL_HOOK, 0.55 * _smoothstep(0.31, 0.35, co.x)
      )

    rim_obj = SculptMeshToolkit.create_object_from_bm(
        "pelican_jaw_rim_vis",
        bm_rim,
        subsurf_levels=1,
        color_fn=_rim_color,
        world_offset=wpos,
    )
    self._register_visual(bname, "pelican_jaw_rim_vis", "pelican_bill", rim_obj)

    # --- 2. Iconic Deep Voluptuous Tangerine-Amber Gular Throat Pouch ---
    # Watertight sculpted boat-keel solid with longitudinal pleats and exact-masked concave mouth bowl!
    bm_pouch = bmesh.new()
    mouth_layer = bm_pouch.verts.layers.float.new("mouth_mask")
    # (x, half_width_y, z_rim_top, z_interior_floor, z_keel_bottom)
    pouch_stations = [
        (-0.048, 0.026, 0.008, -0.006, -0.042),
        (-0.020, 0.032, 0.013, -0.014, -0.076),
        (0.022, 0.036, 0.014, -0.022, -0.108),
        (0.075, 0.039, 0.014, -0.028, -0.128),
        (0.130, 0.038, 0.014, -0.028, -0.129),
        (0.185, 0.033, 0.014, -0.022, -0.112),
        (0.240, 0.027, 0.014, -0.014, -0.080),
        (0.290, 0.021, 0.013, -0.006, -0.042),
        (0.324, 0.014, 0.011, 0.000, -0.014),
        (0.340, 0.006, 0.009, 0.004, 0.000),
    ]
    n_pseg = 24
    ring_verts: list[list[bmesh.types.BMVert]] = []
    for sx, wy, z_rim, z_floor, z_bot in pouch_stations:
      pleat_env = _smoothstep(-0.03, 0.06, sx) * (
          1.0 - _smoothstep(0.24, 0.33, sx)
      )
      tip_interior_fade = 1.0 - _smoothstep(0.27, 0.315, sx)
      rv: list[bmesh.types.BMVert] = []
      for j in range(n_pseg):
        ang = 2.0 * math.pi * j / float(n_pseg)
        cy = math.cos(ang)
        sz = math.sin(ang)
        if sz >= 0.0:
          # Upper concave coral-pink mouth interior bowl dipping cleanly below rim
          bowl_t = sz**0.9
          y_val = wy * 0.88 * cy
          z_val = z_rim + (z_floor - z_rim) * bowl_t
          m_mask = _smoothstep(0.12, 0.45, sz) * tip_interior_fade
        else:
          # Lush bulging rounded gular pouch belly with subtle longitudinal pleats
          t_down = abs(sz)
          cheek_bulge = 1.0 + 0.12 * math.sin(math.pi * t_down)
          pleat_wave = 0.0019 * pleat_env * math.sin(10.0 * ang) * (t_down**0.7)
          y_val = (wy * cheek_bulge + pleat_wave) * cy
          z_val = z_rim + (z_bot - z_rim) * (t_down**0.82) + 0.6 * pleat_wave
          m_mask = 0.0
        v = bm_pouch.verts.new((sx, y_val, z_val))
        v[mouth_layer] = m_mask
        rv.append(v)
      ring_verts.append(rv)

    for i in range(len(ring_verts) - 1):
      r0, r1 = ring_verts[i], ring_verts[i + 1]
      for j in range(n_pseg):
        jn = (j + 1) % n_pseg
        bm_pouch.faces.new((r0[j], r0[jn], r1[jn], r1[j]))
    c0 = bm_pouch.verts.new((-0.056, 0.0, -0.016))
    c0[mouth_layer] = 0.0
    for j in range(n_pseg):
      jn = (j + 1) % n_pseg
      bm_pouch.faces.new((c0, ring_verts[0][jn], ring_verts[0][j]))
    c1 = bm_pouch.verts.new((0.345, 0.0, 0.005))
    c1[mouth_layer] = 0.0
    for j in range(n_pseg):
      jn = (j + 1) % n_pseg
      bm_pouch.faces.new((c1, ring_verts[-1][j], ring_verts[-1][jn]))

    def _pouch_vert_color(v: bmesh.types.BMVert) -> tuple[float, float, float]:
      co = v.co
      m_mask = float(v[mouth_layer])
      keel_t = _smoothstep(-0.032, -0.122, co.z)
      rim_t = _smoothstep(-0.012, 0.012, co.z) * (1.0 - m_mask)
      ext_col = _lerp_rgb(self.C_POUCH_AMBER, self.C_POUCH_DEEP, 0.72 * keel_t)
      ext_col = _lerp_rgb(ext_col, self.C_POUCH_RIM, 0.50 * rim_t)
      return _lerp_rgb(ext_col, self.C_MOUTH_CORAL, 0.90 * m_mask)

    pouch_obj = SculptMeshToolkit.create_object_from_bm(
        "pelican_jaw_pouch_vis",
        bm_pouch,
        subsurf_levels=1,
        pre_subsurf_color_fn=_pouch_vert_color,
        world_offset=wpos,
    )
    self._register_visual(
        bname, "pelican_jaw_pouch_vis", "pelican_pouch", pouch_obj
    )

  def _build_leg_pair(self) -> None:
    """Builds mirrored left (+Y) and right (-Y) articulated avian legs & webbed feet."""
    for side_name, side_sign in (("left", 1.0), ("right", -1.0)):
      self._build_upper_leg(side_name, side_sign)
      self._build_lower_leg(side_name, side_sign)
      self._build_webbed_foot(side_name, side_sign)

  def _build_upper_leg(self, side_name: str, side_sign: float) -> None:
    """Builds feathered avian drumstick + scaly orange tibiotarsus knee."""
    bname = f"{side_name}_upper_leg"
    wpos = self.bodies[bname].world_pos

    # 1. Plump white feathered upper drumstick (z = +0.044 -> -0.222)
    bm_thigh = bmesh.new()
    thigh_stations = [
        (0.000, 0.000, 0.042, 0.056, 0.050),
        (0.002, -0.004 * side_sign, 0.005, 0.064, 0.056),
        (0.003, -0.004 * side_sign, -0.055, 0.058, 0.052),
        (0.002, -0.002 * side_sign, -0.120, 0.048, 0.044),
        (0.000, 0.000, -0.178, 0.037, 0.035),
        (0.000, 0.000, -0.214, 0.029, 0.028),
    ]
    n_seg = 18
    t_rings: list[list[tuple[float, float, float]]] = []
    for cx, cy, cz, rx, ry in thigh_stations:
      ring = []
      for j in range(n_seg):
        ang = 2.0 * math.pi * j / float(n_seg)
        # Subtle scalloped feathery cuff at lower edge
        scallop = 0.003 * math.sin(6.0 * ang) * _smoothstep(-0.15, -0.21, cz)
        ring.append(
            (cx + rx * math.cos(ang), cy + ry * math.sin(ang), cz + scallop)
        )
      t_rings.append(ring)
    SculptMeshToolkit.add_lofted_tube_to_bm(
        bm_thigh,
        t_rings,
        cap_start=(0.0, 0.0, 0.056),
        cap_end=(0.0, 0.0, -0.224),
    )

    def _thigh_color(co: mathutils.Vector) -> tuple[float, float, float]:
      cuff_w = 0.35 * _smoothstep(-0.14, -0.22, co.z)
      return _lerp_rgb(self.C_PEARL_WHITE, self.C_WARM_CREAM, cuff_w)

    thigh_obj = SculptMeshToolkit.create_object_from_bm(
        f"{side_name}_thigh_plumage_vis",
        bm_thigh,
        subsurf_levels=1,
        color_fn=_thigh_color,
        world_offset=wpos,
    )
    self._register_visual(
        bname, f"{side_name}_thigh_plumage_vis", "pelican_plumage", thigh_obj
    )

    # 2. Bright tangerine-orange scaled tibiotarsus shaft & sculpted knee condyle
    bm_tib = bmesh.new()
    tib_stations = [
        (-0.190, 0.0205, 0.0195),
        (-0.235, 0.0185, 0.0175),
        (-0.295, 0.0168, 0.0158),
        (-0.348, 0.0175, 0.0165),
        (
            -0.378,
            0.0205,
            0.0190,
        ),  # Rounded intertarsal knee condyle right at joint -0.380
        (-0.394, 0.0150, 0.0145),
    ]
    tib_rings = []
    for cz, rx, ry in tib_stations:
      ring = []
      for j in range(16):
        ang = 2.0 * math.pi * j / 16.0
        ring.append((rx * math.cos(ang), ry * math.sin(ang), cz))
      tib_rings.append(ring)
    SculptMeshToolkit.add_lofted_tube_to_bm(
        bm_tib,
        tib_rings,
        cap_start=(0.0, 0.0, -0.180),
        cap_end=(0.0, 0.0, -0.400),
    )

    def _tib_color(co: mathutils.Vector) -> tuple[float, float, float]:
      knob_w = 0.40 * _smoothstep(-0.34, -0.385, co.z)
      return _lerp_rgb(self.C_LEG_ORANGE, self.C_LEG_DEEP, knob_w)

    tib_obj = SculptMeshToolkit.create_object_from_bm(
        f"{side_name}_tibiotarsus_vis",
        bm_tib,
        subsurf_levels=1,
        color_fn=_tib_color,
        world_offset=wpos,
    )
    self._register_visual(
        bname, f"{side_name}_tibiotarsus_vis", "pelican_legs_feet", tib_obj
    )

  def _build_lower_leg(self, side_name: str, side_sign: float) -> None:
    """Builds the sleek scaly tangerine-orange avian tarsometatarsus."""
    del side_sign
    bname = f"{side_name}_lower_leg"
    wpos = self.bodies[bname].world_pos
    bm = bmesh.new()

    stations = [
        (0.014, 0.0175, 0.0165),
        (-0.010, 0.0195, 0.0180),
        (-0.075, 0.0155, 0.0138),
        (-0.185, 0.0138, 0.0118),  # Sleek laterally compressed avian tarsus
        (-0.300, 0.0146, 0.0128),
        (-0.365, 0.0178, 0.0168),
        (-0.388, 0.0185, 0.0175),  # Ankle dome at -0.385
    ]
    rings = []
    for cz, rx, ry in stations:
      ring = []
      for j in range(16):
        ang = 2.0 * math.pi * j / 16.0
        # Slight anterior tendon crest along +X
        crest = 0.0014 * (max(0.0, math.cos(ang)) ** 3)
        ring.append(((rx + crest) * math.cos(ang), ry * math.sin(ang), cz))
      rings.append(ring)
    SculptMeshToolkit.add_lofted_tube_to_bm(
        bm,
        rings,
        cap_start=(0.0, 0.0, 0.022),
        cap_end=(0.0, 0.0, -0.396),
    )

    def _leg_color(co: mathutils.Vector) -> tuple[float, float, float]:
      joint_w = 0.35 * (
          _smoothstep(-0.05, 0.01, co.z) + _smoothstep(-0.33, -0.39, co.z)
      )
      return _lerp_rgb(self.C_LEG_ORANGE, self.C_LEG_DEEP, min(1.0, joint_w))

    obj = SculptMeshToolkit.create_object_from_bm(
        f"{side_name}_lower_leg_vis",
        bm,
        subsurf_levels=1,
        color_fn=_leg_color,
        world_offset=wpos,
    )
    self._register_visual(
        bname, f"{side_name}_lower_leg_vis", "pelican_legs_feet", obj
    )

  def _build_webbed_foot(self, side_name: str, side_sign: float) -> None:
    """Builds the iconic broad 4-toed totipalmate tangerine-orange webbed pelican foot."""
    bname = f"{side_name}_foot"
    wpos = self.bodies[bname].world_pos
    bm = bmesh.new()

    # 1. Ankle bridge & cushioned flat plantar heel/metatarsus pad (sole flush at z = -0.024)
    heel_stations = [
        (-0.034, 0.000, -0.015, 0.016, 0.0085),
        (-0.012, 0.000, -0.004, 0.020, 0.0185),
        (0.004, 0.000, -0.004, 0.022, 0.0195),
        (0.028, 0.002 * side_sign, -0.013, 0.027, 0.0110),
        (0.048, 0.002 * side_sign, -0.016, 0.025, 0.0078),
    ]
    h_rings = []
    for sx, sy_off, cz, ry, rz in heel_stations:
      ring = []
      for j in range(16):
        ang = 2.0 * math.pi * j / 16.0
        z_v = cz + rz * math.sin(ang)
        z_v = max(-0.0240, z_v)
        ring.append((sx, sy_off + ry * math.cos(ang), z_v))
      h_rings.append(ring)
    SculptMeshToolkit.add_lofted_tube_to_bm(
        bm,
        h_rings,
        cap_start=(-0.042, 0.0, -0.017),
        cap_end=(0.056, 0.002 * side_sign, -0.018),
    )

    # 2. Four splayed pelican toes (totipalmate: 3 long forward + 1 inner hallux)
    # All coordinates in body-local foot frame; `side_sign` (+1 left, -1 right) mirrors Y cleanly.
    toes = [
        # (name_tag, base_xy, tip_xy, base_r, tip_r, claw_len)
        (
            "outer",
            (0.008, 0.014 * side_sign),
            (0.114, 0.056 * side_sign),
            0.0092,
            0.0064,
            0.012,
        ),
        (
            "mid",
            (0.010, 0.002 * side_sign),
            (0.130, 0.006 * side_sign),
            0.0100,
            0.0068,
            0.013,
        ),
        (
            "inner",
            (0.008, -0.010 * side_sign),
            (0.112, -0.036 * side_sign),
            0.0092,
            0.0064,
            0.012,
        ),
        (
            "hallux",
            (-0.006, -0.014 * side_sign),
            (0.064, -0.058 * side_sign),
            0.0084,
            0.0056,
            0.010,
        ),
    ]
    claw_tips: list[tuple[float, float, float]] = []

    for _, p0_xy, p1_xy, r0, r1, claw_len in toes:
      v0 = mathutils.Vector((p0_xy[0], p0_xy[1], -0.0145))
      v1 = mathutils.Vector((p1_xy[0], p1_xy[1], -0.0175))
      fwd = (v1 - v0).normalized()
      side_v = mathutils.Vector((-fwd.y, fwd.x, 0.0)).normalized()
      up_v = mathutils.Vector((0.0, 0.0, 1.0))

      toe_rings = []
      n_t = 7
      for i in range(n_t):
        u = i / float(n_t - 1)
        # Subtle phalangeal knuckle swells along the toe
        knuckle = 1.0 + 0.09 * math.sin(3.0 * math.pi * u) ** 2
        rad = (r0 + (r1 - r0) * u) * knuckle
        c = v0.lerp(v1, u)
        ring = []
        for j in range(12):
          ang = 2.0 * math.pi * j / 12.0
          pt = (
              c
              + side_v * (rad * math.cos(ang))
              + up_v * (rad * 0.85 * math.sin(ang))
          )
          pt.z = max(-0.0240, pt.z)
          ring.append((pt.x, pt.y, pt.z))
        toe_rings.append(ring)
      cap_s = v0 - fwd * 0.006
      cap_e = v1 + fwd * 0.004
      SculptMeshToolkit.add_lofted_tube_to_bm(
          bm,
          toe_rings,
          cap_start=(cap_s.x, cap_s.y, max(-0.024, cap_s.z)),
          cap_end=(cap_e.x, cap_e.y, max(-0.024, cap_e.z)),
      )

      # Curved dark-horn keratin claw at each toe tip
      claw_rings = []
      for i in range(4):
        u = i / 3.0
        cr = r1 * (0.62 * (1.0 - 0.72 * u))
        cc = (
            v1
            + fwd * (u * claw_len)
            + up_v * (-0.004 * u * u + 0.0015 * (1.0 - u))
        )
        ring = []
        for j in range(10):
          ang = 2.0 * math.pi * j / 10.0
          pt = (
              cc
              + side_v * (cr * 0.72 * math.cos(ang))
              + up_v * (cr * math.sin(ang))
          )
          pt.z = max(-0.0240, pt.z)
          ring.append((pt.x, pt.y, pt.z))
        claw_rings.append(ring)
      c_tip = v1 + fwd * (claw_len * 1.18) + up_v * (-0.005)
      c_tip.z = max(-0.0240, c_tip.z)
      SculptMeshToolkit.add_lofted_tube_to_bm(
          bm,
          claw_rings,
          cap_start=(v1.x, v1.y, v1.z),
          cap_end=(c_tip.x, c_tip.y, c_tip.z),
      )
      claw_tips.append((v1.x, v1.y, claw_len))

    # 3. Three taut sculpted watertight webbing membranes between all 4 toes
    for idx_w in range(len(toes) - 1):
      _, a0, a1, _, _, _ = toes[idx_w]
      _, b0, b1, _, _, _ = toes[idx_w + 1]
      # Build thick watertight sculpted membrane grid with scalloped concave leading edge
      nu, nv = 6, 7
      top_grid: list[list[bmesh.types.BMVert]] = []
      bot_grid: list[list[bmesh.types.BMVert]] = []
      for iu in range(nu):
        u = iu / float(nu - 1)
        row_t: list[bmesh.types.BMVert] = []
        row_b: list[bmesh.types.BMVert] = []
        # Scalloped leading edge curves gracefully inward (~8.5% pullback for generous paddle web!)
        scallop_pull = 1.0 - 0.085 * math.sin(math.pi * u)
        for iv in range(nv):
          v = (iv / float(nv - 1)) * 0.96 * scallop_pull
          ax = a0[0] + (a1[0] - a0[0]) * v
          ay = a0[1] + (a1[1] - a0[1]) * v
          bx = b0[0] + (b1[0] - b0[0]) * v
          by = b0[1] + (b1[1] - b0[1]) * v
          px = ax + (bx - ax) * u
          py = ay + (by - ay) * u
          # Membrane thickness tapers gracefully from 6.5 mm near metatarsus to 3.8 mm at edge
          thick = 0.0065 - 0.0027 * (iv / float(nv - 1))
          # Slight concave sag between toes on upper surface so toes stand proud visually!
          sag = 0.0014 * math.sin(math.pi * u)
          z_bot = -0.0238
          z_top = z_bot + thick - sag
          row_t.append(bm.verts.new((px, py, z_top)))
          row_b.append(bm.verts.new((px, py, z_bot)))
        top_grid.append(row_t)
        bot_grid.append(row_b)

      for iu in range(nu - 1):
        for iv in range(nv - 1):
          bm.faces.new((
              top_grid[iu][iv],
              top_grid[iu + 1][iv],
              top_grid[iu + 1][iv + 1],
              top_grid[iu][iv + 1],
          ))
          bm.faces.new((
              bot_grid[iu][iv],
              bot_grid[iu][iv + 1],
              bot_grid[iu + 1][iv + 1],
              bot_grid[iu + 1][iv],
          ))
      # Close all 4 perimeter walls cleanly so every webbing sheet is 100% watertight
      for iu in range(nu - 1):
        bm.faces.new((
            top_grid[iu][0],
            bot_grid[iu][0],
            bot_grid[iu + 1][0],
            top_grid[iu + 1][0],
        ))
        bm.faces.new((
            top_grid[iu][nv - 1],
            top_grid[iu + 1][nv - 1],
            bot_grid[iu + 1][nv - 1],
            bot_grid[iu][nv - 1],
        ))
      for iv in range(nv - 1):
        bm.faces.new((
            top_grid[0][iv],
            top_grid[0][iv + 1],
            bot_grid[0][iv + 1],
            bot_grid[0][iv],
        ))
        bm.faces.new((
            top_grid[nu - 1][iv],
            bot_grid[nu - 1][iv],
            bot_grid[nu - 1][iv + 1],
            top_grid[nu - 1][iv + 1],
        ))

    def _foot_color(co: mathutils.Vector) -> tuple[float, float, float]:
      # Dark keratin claws at the very tips of the 4 toes
      for tx, ty, _ in claw_tips:
        dist_tip = math.hypot(co.x - tx, co.y - ty)
        if dist_tip < 0.018 and co.x > tx - 0.002:
          claw_w = _smoothstep(tx - 0.001, tx + 0.005, co.x)
          return _lerp_rgb(self.C_LEG_ORANGE, self.C_CLAW_HORN, claw_w)
      # Subtle darker shading in the webbing recesses vs bright sunlit dorsal toe ridges
      web_w = 1.0 - _smoothstep(-0.0195, -0.0120, co.z)
      return _lerp_rgb(self.C_LEG_ORANGE, self.C_LEG_DEEP, 0.42 * web_w)

    foot_obj = SculptMeshToolkit.create_object_from_bm(
        f"{side_name}_foot_vis",
        bm,
        subsurf_levels=1,
        color_fn=_foot_color,
        world_offset=wpos,
    )
    self._register_visual(
        bname, f"{side_name}_foot_vis", "pelican_legs_feet", foot_obj
    )

  def _build_wing_pair(self) -> None:
    """Builds mirrored left (+Y) and right (-Y) articulated steering wings."""
    for side_name, side_sign in (("left", 1.0), ("right", -1.0)):
      self._build_upper_wing(side_name, side_sign)
      self._build_fore_wing(side_name, side_sign)

  def _build_upper_wing(self, side_name: str, side_sign: float) -> None:
    """Builds streamlined white feathered upper wing with layered secondary coverts."""
    bname = f"{side_name}_upper_wing"
    wpos = self.bodies[bname].world_pos
    bm = bmesh.new()

    # Cambered airfoil humeral wing from shoulder (-0.042) to elbow (+0.304)
    # (x, cy_off, cz_off, thick_y, chord_z_top, chord_z_bot)
    stations = [
        (-0.040, -0.010 * side_sign, 0.002, 0.042, 0.056, 0.052),
        (0.000, 0.000, 0.004, 0.044, 0.058, 0.058),
        (0.068, 0.006 * side_sign, 0.002, 0.040, 0.048, 0.064),
        (0.145, 0.008 * side_sign, 0.000, 0.036, 0.040, 0.058),
        (0.225, 0.004 * side_sign, -0.002, 0.031, 0.034, 0.048),
        (0.285, 0.000, 0.000, 0.027, 0.029, 0.032),
        (0.304, 0.000, 0.000, 0.020, 0.022, 0.022),
    ]
    n_seg = 18
    rings: list[list[tuple[float, float, float]]] = []
    for sx, cy, cz, ry, rz_t, rz_b in stations:
      ring = []
      for j in range(n_seg):
        ang = 2.0 * math.pi * j / float(n_seg)
        s_y = math.cos(ang)
        s_z = math.sin(ang)
        rz = rz_t if s_z >= 0.0 else rz_b
        # Cambered avian airfoil: fuller outer face (+side_sign), gently cupped inner face
        y_scale = 1.15 if (s_y * side_sign) >= 0.0 else 0.85
        # Sleeker trailing lower edge (-Z)
        taper_trail = 1.0 - 0.38 * max(0.0, -s_z)
        ring.append((
            sx,
            cy + ry * y_scale * taper_trail * s_y,
            cz + rz * s_z,
        ))
      rings.append(ring)
    SculptMeshToolkit.add_lofted_tube_to_bm(
        bm,
        rings,
        cap_start=(-0.052, -0.012 * side_sign, 0.002),
        cap_end=(0.312, 0.0, 0.0),
    )

    # 5 broad, tightly shingled white secondary covert feathers sweeping smoothly backward
    for k in range(5):
      fx = 0.042 + k * 0.055
      SculptMeshToolkit.add_sculpted_feather_to_bm(
          bm,
          root=(fx, (0.020 + 0.0025 * k) * side_sign, -0.014),
          direction=(-0.74, 0.14 * side_sign, -0.66),
          normal_up=(0.14, 0.96 * side_sign, -0.22),
          length=0.132 - 0.005 * k,
          max_width=0.068,
          thickness=0.0105,
          arch_up=0.010,
          droop_tip=0.005,
          n_len=6,
          n_circ=8,
      )

    def _uwing_color(co: mathutils.Vector) -> tuple[float, float, float]:
      trail_w = 0.35 * _smoothstep(-0.02, -0.10, co.z)
      return _lerp_rgb(self.C_PEARL_WHITE, self.C_DOVE_SHADOW, trail_w)

    obj = SculptMeshToolkit.create_object_from_bm(
        f"{side_name}_upper_wing_vis",
        bm,
        subsurf_levels=1,
        color_fn=_uwing_color,
        world_offset=wpos,
    )
    self._register_visual(
        bname, f"{side_name}_upper_wing_vis", "pelican_plumage", obj
    )

  def _build_fore_wing(self, side_name: str, side_sign: float) -> None:
    """Builds white feathered forearm + cupped grip pad AND jet-black primary flight feathers."""
    bname = f"{side_name}_fore_wing"
    wpos = self.bodies[bname].world_pos

    # --- 1. Sleek white forearm + alula + cupped wing-wrist grip pad at (0.285, 0, 0) ---
    bm_arm = bmesh.new()
    arm_stations = [
        (-0.022, 0.000, 0.000, 0.024, 0.027, 0.027),
        (0.020, 0.002 * side_sign, 0.002, 0.027, 0.032, 0.036),
        (0.095, 0.004 * side_sign, 0.003, 0.025, 0.030, 0.035),
        (0.175, 0.003 * side_sign, 0.002, 0.023, 0.026, 0.030),
        (0.242, 0.000, 0.001, 0.022, 0.024, 0.025),
        # Gently cupped wing-wrist grip mitten right around grip_site (0.285, 0, 0)
        (0.278, -0.004 * side_sign, -0.002, 0.023, 0.024, 0.024),
        (0.298, -0.006 * side_sign, -0.005, 0.018, 0.019, 0.018),
    ]
    n_seg = 16
    a_rings = []
    for sx, cy, cz, ry, rz_t, rz_b in arm_stations:
      ring = []
      for j in range(n_seg):
        ang = 2.0 * math.pi * j / float(n_seg)
        s_y, s_z = math.cos(ang), math.sin(ang)
        rz = rz_t if s_z >= 0.0 else rz_b
        # Gentle inward palm cup near x in [0.26, 0.30]
        cup = (
            -0.004
            * side_sign
            * _smoothstep(0.24, 0.29, sx)
            * max(0.0, -s_y * side_sign)
        )
        ring.append((sx, cy + ry * s_y + cup, cz + rz * s_z))
      a_rings.append(ring)
    SculptMeshToolkit.add_lofted_tube_to_bm(
        bm_arm,
        a_rings,
        cap_start=(-0.030, 0.0, 0.0),
        cap_end=(0.306, -0.006 * side_sign, -0.006),
    )

    # Small sculpted alula thumb-feather tuft near distal leading edge
    SculptMeshToolkit.add_sculpted_feather_to_bm(
        bm_arm,
        root=(0.205, 0.016 * side_sign, 0.016),
        direction=(-0.55, 0.25 * side_sign, 0.45),
        normal_up=(0.20, 0.90 * side_sign, 0.35),
        length=0.068,
        max_width=0.026,
        thickness=0.007,
        arch_up=0.005,
        droop_tip=0.002,
        n_len=5,
        n_circ=8,
    )
    # 4 broad white upper primary covert feathers draping smoothly over the black primary roots
    for k in range(4):
      fx = 0.048 + k * 0.058
      SculptMeshToolkit.add_sculpted_feather_to_bm(
          bm_arm,
          root=(fx, (0.016 + 0.0025 * k) * side_sign, -0.010),
          direction=(-0.80, 0.14 * side_sign, -0.58),
          normal_up=(0.16, 0.96 * side_sign, -0.20),
          length=0.112 - 0.004 * k,
          max_width=0.058,
          thickness=0.009,
          arch_up=0.008,
          droop_tip=0.004,
          n_len=6,
          n_circ=8,
      )

    def _farm_color(co: mathutils.Vector) -> tuple[float, float, float]:
      grip_w = 0.30 * _smoothstep(0.24, 0.295, co.x)
      return _lerp_rgb(self.C_PEARL_WHITE, self.C_WARM_CREAM, grip_w)

    arm_obj = SculptMeshToolkit.create_object_from_bm(
        f"{side_name}_fore_wing_plumage_vis",
        bm_arm,
        subsurf_levels=1,
        color_fn=_farm_color,
        world_offset=wpos,
    )
    self._register_visual(
        bname, f"{side_name}_fore_wing_plumage_vis", "pelican_plumage", arm_obj
    )

    # --- 2. Iconic Sculpted Layered JET-BLACK Primary Flight Feathers ---
    # Broad, tightly shingled blades sweeping gracefully backward & slightly down into a cohesive fan!
    bm_prim = bmesh.new()
    primary_specs = [
        # (root_x, y_shingle, dir_x, dir_y_mag, dir_z, length, width)
        (0.036, 0.006, -0.80, 0.12, -0.58, 0.172, 0.058),
        (0.072, 0.009, -0.83, 0.13, -0.54, 0.192, 0.058),
        (0.108, 0.012, -0.86, 0.15, -0.49, 0.208, 0.056),
        (0.144, 0.015, -0.88, 0.16, -0.45, 0.220, 0.054),
        (0.180, 0.018, -0.90, 0.18, -0.40, 0.222, 0.052),
        (0.214, 0.021, -0.92, 0.19, -0.35, 0.208, 0.048),
        (0.246, 0.024, -0.93, 0.20, -0.31, 0.184, 0.044),
    ]
    for rx, y_sh, dx, dy_m, dz, ln, wd in primary_specs:
      SculptMeshToolkit.add_sculpted_feather_to_bm(
          bm_prim,
          root=(rx, y_sh * side_sign, -0.014),
          direction=(dx, dy_m * side_sign, dz),
          normal_up=(0.16, 0.96 * side_sign, -0.18),
          length=ln,
          max_width=wd,
          thickness=0.0080,
          arch_up=0.011,
          droop_tip=0.006,
          n_len=8,
          n_circ=8,
      )

    def _prim_color(co: mathutils.Vector) -> tuple[float, float, float]:
      # Rich obsidian-black with subtle iridescent slate sheen near outer vanes
      sheen_w = _smoothstep(-0.04, -0.16, co.z) * 0.55
      return _lerp_rgb(self.C_PRIMARY_BLACK, self.C_PRIMARY_SLATE, sheen_w)

    prim_obj = SculptMeshToolkit.create_object_from_bm(
        f"{side_name}_fore_wing_primaries_vis",
        bm_prim,
        subsurf_levels=1,
        color_fn=_prim_color,
        world_offset=wpos,
    )
    self._register_visual(
        bname,
        f"{side_name}_fore_wing_primaries_vis",
        "pelican_primaries",
        prim_obj,
    )

  # ------------------------------------------------------------------
  # UV Packing, Procedural PBR Baking, Collision Hulls & MJCF Export
  # ------------------------------------------------------------------

  @staticmethod
  def _pack_material_group_uvs(
      objs: Sequence[bpy.types.Object], *, margin: float = 0.020
  ) -> None:
    """Packs smart-projected UV islands cleanly across `objs` without seam-less unwrap warnings."""
    if not objs:
      return
    if bpy.context.active_object and bpy.context.active_object.mode != "OBJECT":
      bpy.ops.object.mode_set(mode="OBJECT")
    for o in bpy.data.objects:
      o.select_set(False)
    for o in objs:
      o.hide_viewport = False
      o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_mode(type="FACE")
    bpy.ops.mesh.reveal()
    bpy.ops.mesh.select_all(action="SELECT")
    try:
      bpy.ops.uv.average_islands_scale()
    except RuntimeError:
      pass
    bpy.ops.uv.pack_islands(
        rotate=True,
        rotate_method="CARDINAL",
        scale=True,
        margin=float(margin),
        shape_method="AABB",
    )
    bpy.ops.object.mode_set(mode="OBJECT")
    for o in objs:
      o.data.update()

  def _setup_materials_and_bake(self) -> None:
    """Packs shared UV atlases per material group and bakes Cycles PBR maps."""
    # Unwrap each visual mesh cleanly with generous island margin before multi-object packing
    all_vis = [
        vg.blender_obj for vlist in self.visual_geoms.values() for vg in vlist
    ]
    bmu.smart_uv_project(all_vis, angle_limit_deg=58.0, island_margin=0.018)

    for objs in self.material_groups.values():
      self._pack_material_group_uvs(objs, margin=0.020)

    PelicanMaterialFactory.build_plumage_material(
        "pelican_plumage", self.material_groups["pelican_plumage"]
    )
    PelicanMaterialFactory.build_primaries_material(
        "pelican_primaries", self.material_groups["pelican_primaries"]
    )
    PelicanMaterialFactory.build_bill_material(
        "pelican_bill", self.material_groups["pelican_bill"]
    )
    PelicanMaterialFactory.build_pouch_material(
        "pelican_pouch", self.material_groups["pelican_pouch"]
    )
    PelicanMaterialFactory.build_legs_feet_material(
        "pelican_legs_feet", self.material_groups["pelican_legs_feet"]
    )
    PelicanMaterialFactory.build_orbital_material(
        "pelican_orbital", self.material_groups["pelican_orbital"]
    )
    PelicanMaterialFactory.build_eyes_material(
        "pelican_eyes", self.material_groups["pelican_eyes"]
    )

    hi_res_groups = {
        k: self.material_groups[k]
        for k in (
            "pelican_plumage",
            "pelican_bill",
            "pelican_pouch",
            "pelican_legs_feet",
        )
        if self.material_groups[k]
    }
    lo_res_groups = {
        k: self.material_groups[k]
        for k in ("pelican_primaries", "pelican_orbital", "pelican_eyes")
        if self.material_groups[k]
    }
    bmu.bake_pbr_maps(
        self.textures_dir,
        material_groups=hi_res_groups,
        resolution=self.bake_resolution,
        samples=self.bake_samples,
    )
    bmu.bake_pbr_maps(
        self.textures_dir,
        material_groups=lo_res_groups,
        resolution=max(512, self.bake_resolution // 2),
        samples=self.bake_samples,
    )
    # Remove unused metallic PNGs since all avian materials are pure dielectrics (metallic=0.0)
    for mat_name in self.material_groups:
      unused_met = os.path.join(self.textures_dir, f"{mat_name}_metallic.png")
      if os.path.exists(unused_met):
        os.remove(unused_met)
      self._fill_baked_uv_gutters(mat_name)

  def _fill_baked_uv_gutters(
      self, mat_name: str, *, dilate_steps: int = 24
  ) -> None:
    """Dilates valid UV island texels into empty black bake gutters to prevent mipmap bleed."""
    bc_path = os.path.join(self.textures_dir, f"{mat_name}_basecolor.png")
    rg_path = os.path.join(self.textures_dir, f"{mat_name}_roughness.png")
    nm_path = os.path.join(self.textures_dir, f"{mat_name}_normal.png")
    if not (os.path.isfile(bc_path) and os.path.isfile(nm_path)):
      return

    def _load_rgba_f32(path: str) -> tuple[bpy.types.Image, np.ndarray]:
      img = bpy.data.images.load(path, check_existing=False)
      w, h = int(img.size[0]), int(img.size[1])
      buf = np.empty(w * h * 4, dtype=np.float32)
      img.pixels.foreach_get(buf)
      return img, buf.reshape((h, w, 4))

    def _save_rgba_f32(
        img: bpy.types.Image, arr: np.ndarray, path: str, is_srgb: bool
    ) -> None:
      img.colorspace_settings.name = "sRGB" if is_srgb else "Non-Color"
      img.pixels.foreach_set(
          np.ascontiguousarray(arr, dtype=np.float32).ravel()
      )
      img.filepath_raw = path
      img.file_format = "PNG"
      img.save()
      bpy.data.images.remove(img)

    bc_img, bc_arr = _load_rgba_f32(bc_path)
    # Cycles clears unbaked basecolor gutters to pure black (0, 0, 0), whereas
    # normal bakes clear to flat (0.5, 0.5, 1.0); detect valid islands from basecolor!
    valid = np.max(bc_arr[..., :3], axis=-1) > 0.015
    if not np.any(valid) or np.all(valid):
      bpy.data.images.remove(bc_img)
      return

    def _dilate_and_fill(
        arr: np.ndarray, fallback_rgb: tuple[float, float, float]
    ) -> np.ndarray:
      out = arr.copy()
      mask = valid.copy()
      for _ in range(int(dilate_steps)):
        if np.all(mask):
          break
        acc = np.zeros_like(out[..., :3])
        cnt = np.zeros(mask.shape, dtype=np.float32)
        for dy, dx in (
            (-1, 0),
            (1, 0),
            (0, -1),
            (0, 1),
            (-1, -1),
            (-1, 1),
            (1, -1),
            (1, 1),
        ):
          m_sh = np.roll(np.roll(mask, dy, axis=0), dx, axis=1)
          if dy == 1:
            m_sh[0, :] = False
          elif dy == -1:
            m_sh[-1, :] = False
          if dx == 1:
            m_sh[:, 0] = False
          elif dx == -1:
            m_sh[:, -1] = False
          fill_here = (~mask) & m_sh
          if np.any(fill_here):
            v_sh = np.roll(np.roll(out[..., :3], dy, axis=0), dx, axis=1)
            acc[fill_here] += v_sh[fill_here]
            cnt[fill_here] += 1.0
        grow = cnt > 0.0
        if not np.any(grow):
          break
        out[grow, :3] = acc[grow] / cnt[grow, None]
        mask[grow] = True
      rem = ~mask
      if np.any(rem):
        out[rem, 0] = fallback_rgb[0]
        out[rem, 1] = fallback_rgb[1]
        out[rem, 2] = fallback_rgb[2]
      out[..., 3] = 1.0
      return out

    # Basecolor map: dilate & fill remaining far gutters with median valid color
    med_bc = tuple(float(x) for x in np.median(bc_arr[valid, :3], axis=0))
    bc_fixed = _dilate_and_fill(bc_arr, med_bc)
    _save_rgba_f32(bc_img, bc_fixed, bc_path, is_srgb=True)

    # Normal map: dilate & fill remaining far gutters with flat tangent normal (0.5, 0.5, 1.0)
    nm_img, nm_arr = _load_rgba_f32(nm_path)
    nm_fixed = _dilate_and_fill(nm_arr, (0.5, 0.5, 1.0))
    _save_rgba_f32(nm_img, nm_fixed, nm_path, is_srgb=False)

    # Roughness map: dilate & fill remaining far gutters with median valid roughness
    if os.path.isfile(rg_path):
      rg_img, rg_arr = _load_rgba_f32(rg_path)
      med_rg = tuple(float(x) for x in np.median(rg_arr[valid, :3], axis=0))
      rg_fixed = _dilate_and_fill(rg_arr, med_rg)
      _save_rgba_f32(rg_img, rg_fixed, rg_path, is_srgb=False)

  def _export_visual_meshes(self) -> None:
    """Exports every visual mesh in body-local coordinates via `bmu.finalize_and_export_obj`."""
    for bname, vlist in self.visual_geoms.items():
      body_pos = self.bodies[bname].world_pos
      for vg in vlist:
        out_path = os.path.join(self.meshes_dir, f"{vg.mesh_name}.obj")
        stats = bmu.finalize_and_export_obj(
            vg.blender_obj,
            out_path,
            crease_deg=None,
            body_pos=body_pos,
            ensure_uvs=True,
        )
        self.exported_mesh_stats[vg.mesh_name] = stats

  def _export_body_hulls(
      self,
      body_name: str,
      hull_defs: Sequence[
          tuple[
              str,
              Sequence[bpy.types.Object],
              tuple[tuple[float, float, float], tuple[float, float, float]]
              | None,
              tuple[float, float, float, float],
          ]
      ],
  ) -> None:
    """Exports plane-clipped convex hulls for `body_name` with volume-weighted masses."""
    body = self.bodies[body_name]
    created: list[tuple[str, float, tuple[float, float, float, float]]] = []
    for h_name, src_objs, clip_bounds, rgba in hull_defs:
      out_p = os.path.join(self.meshes_dir, f"{h_name}.obj")
      col_obj = bmu.export_convex_hull_col(
          src_objs,
          out_p,
          clip_bounds_world_m=clip_bounds,
          max_verts=64,
          name=h_name,
          body_pos=body.world_pos,
      )
      vol = SculptMeshToolkit.compute_mesh_volume(col_obj)
      created.append((h_name, vol, rgba))

    total_vol = sum(v for _, v, _ in created)
    for h_name, vol, rgba in created:
      mass_kg = body.target_mass_kg * (vol / max(total_vol, 1e-12))
      self.collision_hulls[body_name].append(
          CollisionHullSpec(mesh_name=h_name, mass_kg=mass_kg, rgba=rgba)
      )

  def _build_and_export_collision_hulls(self) -> None:
    """Constructs tight, gap-free, volume-calibrated convex hulls for all 16 bodies."""
    n = self.names
    p = self.P

    def _vis_objs(bname: str) -> list[bpy.types.Object]:
      return [vg.blender_obj for vg in self.visual_geoms[bname]]

    def _vis_by_name(mname: str) -> bpy.types.Object:
      return bpy.data.objects[mname]

    # 1. Torso: 3 overlapping Z-clipped hulls so rump, puffed chest, and upper neck collar fit tightly
    t_objs = _vis_objs(n.pelican_torso_local)
    self._export_body_hulls(
        n.pelican_torso_local,
        (
            (
                "pelican_torso_lower_col",
                t_objs,
                ((-0.30, -0.25, -0.02), (0.30, 0.25, 0.165)),
                p["col_torso_rgba"],
            ),
            (
                "pelican_torso_mid_col",
                t_objs,
                ((-0.30, -0.25, 0.155), (0.30, 0.25, 0.315)),
                p["col_torso_rgba"],
            ),
            (
                "pelican_torso_upper_col",
                t_objs,
                ((-0.30, -0.25, 0.305), (0.30, 0.25, 0.48)),
                p["col_torso_rgba"],
            ),
        ),
    )

    # 2. Tail
    self._export_body_hulls(
        n.pelican_tail_local,
        (
            (
                "pelican_tail_col",
                _vis_objs(n.pelican_tail_local),
                None,
                p["col_limb_rgba"],
            ),
        ),
    )

    # 3. Lower & upper neck (2 overlapping Z-slices each following the S-curve)
    w_nl = self.bodies[n.pelican_neck_lower_local].world_pos
    nl_objs = _vis_objs(n.pelican_neck_lower_local)
    self._export_body_hulls(
        n.pelican_neck_lower_local,
        (
            (
                "pelican_neck_lower_a_col",
                nl_objs,
                ((-0.2, -0.2, w_nl[2] - 0.10), (0.4, 0.2, w_nl[2] + 0.105)),
                p["col_torso_rgba"],
            ),
            (
                "pelican_neck_lower_b_col",
                nl_objs,
                ((-0.2, -0.2, w_nl[2] + 0.095), (0.4, 0.2, w_nl[2] + 0.28)),
                p["col_torso_rgba"],
            ),
        ),
    )

    w_nu = self.bodies[n.pelican_neck_upper_local].world_pos
    nu_objs = _vis_objs(n.pelican_neck_upper_local)
    self._export_body_hulls(
        n.pelican_neck_upper_local,
        (
            (
                "pelican_neck_upper_a_col",
                nu_objs,
                ((-0.2, -0.2, w_nu[2] - 0.06), (0.4, 0.2, w_nu[2] + 0.095)),
                p["col_torso_rgba"],
            ),
            (
                "pelican_neck_upper_b_col",
                nu_objs,
                ((-0.2, -0.2, w_nu[2] + 0.085), (0.4, 0.2, w_nu[2] + 0.24)),
                p["col_torso_rgba"],
            ),
        ),
    )

    # 4. Head: cranium+crest+eyes hull + separate sleek upper-bill hull
    self._export_body_hulls(
        n.pelican_head_local,
        (
            (
                "pelican_head_cranium_col",
                [
                    _vis_by_name("pelican_head_plumage_vis"),
                    _vis_by_name("pelican_head_orbital_vis"),
                    _vis_by_name("pelican_head_eyes_vis"),
                ],
                None,
                p["col_head_rgba"],
            ),
            (
                "pelican_head_bill_col",
                [_vis_by_name("pelican_head_bill_vis")],
                None,
                p["col_head_rgba"],
            ),
        ),
    )

    # 5. Jaw + Gular Pouch: single unified tight convex hull around the convex boat-keel silhouette
    jaw_objs = _vis_objs(n.pelican_jaw_local)
    self._export_body_hulls(
        n.pelican_jaw_local,
        (
            (
                "pelican_jaw_col",
                jaw_objs,
                None,
                p["col_head_rgba"],
            ),
        ),
    )

    # 6. Mirrored Left & Right Legs and Webbed Feet
    for side in ("left", "right"):
      self._export_body_hulls(
          f"{side}_upper_leg",
          (
              (
                  f"{side}_thigh_col",
                  [_vis_by_name(f"{side}_thigh_plumage_vis")],
                  None,
                  p["col_limb_rgba"],
              ),
              (
                  f"{side}_tibiotarsus_col",
                  [_vis_by_name(f"{side}_tibiotarsus_vis")],
                  None,
                  p["col_limb_rgba"],
              ),
          ),
      )
      self._export_body_hulls(
          f"{side}_lower_leg",
          (
              (
                  f"{side}_lower_leg_col",
                  _vis_objs(f"{side}_lower_leg"),
                  None,
                  p["col_limb_rgba"],
              ),
          ),
      )
      self._export_body_hulls(
          f"{side}_foot",
          (
              (
                  f"{side}_foot_col",
                  _vis_objs(f"{side}_foot"),
                  None,
                  p["col_foot_rgba"],
              ),
          ),
      )

    # 7. Mirrored Left & Right Steering Wings
    for side in ("left", "right"):
      self._export_body_hulls(
          f"{side}_upper_wing",
          (
              (
                  f"{side}_upper_wing_col",
                  _vis_objs(f"{side}_upper_wing"),
                  None,
                  p["col_limb_rgba"],
              ),
          ),
      )
      self._export_body_hulls(
          f"{side}_fore_wing",
          (
              (
                  f"{side}_fore_wing_arm_col",
                  [_vis_by_name(f"{side}_fore_wing_plumage_vis")],
                  None,
                  p["col_limb_rgba"],
              ),
              (
                  f"{side}_fore_wing_primaries_col",
                  [_vis_by_name(f"{side}_fore_wing_primaries_vis")],
                  None,
                  p["col_limb_rgba"],
              ),
          ),
      )

  def _write_model_xml(self) -> str:
    """Emits the canonical standalone `assets/coastal_pelican/model.xml`."""
    root = ET.Element("mujoco", {"model": self.MODEL_NAME})
    ET.SubElement(
        root,
        "compiler",
        {
            "angle": "radian",
            "meshdir": "meshes",
            "texturedir": "textures",
            "autolimits": "true",
        },
    )

    # Defaults
    defaults = ET.SubElement(root, "default")
    pel_def = ET.SubElement(defaults, "default", {"class": "coastal_pelican"})
    vis_def = ET.SubElement(pel_def, "default", {"class": "visual"})
    ET.SubElement(
        vis_def,
        "geom",
        {
            "group": "2",
            "type": "mesh",
            "contype": "0",
            "conaffinity": "0",
            "density": "0",
            "mass": "0",
        },
    )
    col_def = ET.SubElement(pel_def, "default", {"class": "collision"})
    ET.SubElement(
        col_def,
        "geom",
        {
            "group": "3",
            "type": "mesh",
            "contype": "1",
            "conaffinity": "1",
            "condim": "4",
            "friction": "0.75 0.02 0.005",
            "solref": "0.004 1",
            "solimp": "0.95 0.99 0.001",
            "margin": "0",
            "rgba": "0.20 0.75 0.35 0.48",
        },
    )

    # Assets: PBR textures, materials, visual meshes (inertia=shell), collision hulls
    asset_el = ET.SubElement(root, "asset")
    for mat_name in self.material_groups:
      if not self.material_groups[mat_name]:
        continue
      ET.SubElement(
          asset_el,
          "texture",
          {
              "name": f"{mat_name}_basecolor",
              "type": "2d",
              "file": f"{mat_name}_basecolor.png",
              "colorspace": "sRGB",
          },
      )
      ET.SubElement(
          asset_el,
          "texture",
          {
              "name": f"{mat_name}_roughness",
              "type": "2d",
              "file": f"{mat_name}_roughness.png",
              "colorspace": "linear",
          },
      )
      ET.SubElement(
          asset_el,
          "texture",
          {
              "name": f"{mat_name}_normal",
              "type": "2d",
              "file": f"{mat_name}_normal.png",
              "colorspace": "linear",
          },
      )
      # Scalar roughness="1.0" so Filament never double-multiplies the roughness texture!
      mat_el = ET.SubElement(
          asset_el,
          "material",
          {
              "name": mat_name,
              "rgba": "1 1 1 1",
              "metallic": "0.0",
              "roughness": "1.0",
          },
      )
      ET.SubElement(
          mat_el, "layer", {"texture": f"{mat_name}_basecolor", "role": "rgb"}
      )
      ET.SubElement(
          mat_el,
          "layer",
          {"texture": f"{mat_name}_roughness", "role": "roughness"},
      )
      ET.SubElement(
          mat_el, "layer", {"texture": f"{mat_name}_normal", "role": "normal"}
      )

    for vlist in self.visual_geoms.values():
      for vg in vlist:
        ET.SubElement(
            asset_el,
            "mesh",
            {
                "name": vg.mesh_name,
                "file": f"{vg.mesh_name}.obj",
                "inertia": "shell",
            },
        )
    for clist in self.collision_hulls.values():
      for ch in clist:
        ET.SubElement(
            asset_el,
            "mesh",
            {
                "name": ch.mesh_name,
                "file": f"{ch.mesh_name}.obj",
                "maxhullvert": "64",
            },
        )

    # Worldbody recursive tree
    worldbody = ET.SubElement(root, "worldbody")
    children_map: dict[str | None, list[str]] = {}
    for bname, bspec in self.bodies.items():
      children_map.setdefault(bspec.parent_name, []).append(bname)

    def _emit_body(parent_el: ET.Element, bname: str) -> None:
      bspec = self.bodies[bname]
      attrs = {
          "name": bspec.name,
          "pos": _fmt_vec(bspec.local_pos),
      }
      if bspec.parent_name is None:
        attrs["quat"] = "1 0 0 0"
        attrs["childclass"] = "coastal_pelican"
      body_el = ET.SubElement(parent_el, "body", attrs)

      for jspec in bspec.joints:
        ET.SubElement(
            body_el,
            "joint",
            {
                "name": jspec.name,
                "type": "hinge",
                "axis": _fmt_vec(jspec.axis),
                "range": f"{jspec.range_rad[0]:.4f} {jspec.range_rad[1]:.4f}",
                "damping": f"{jspec.damping:.4f}",
                "armature": f"{jspec.armature:.4f}",
            },
        )

      for vg in self.visual_geoms[bname]:
        ET.SubElement(
            body_el,
            "geom",
            {
                "name": vg.mesh_name,
                "class": "visual",
                "mesh": vg.mesh_name,
                "material": vg.material_name,
            },
        )

      for ch in self.collision_hulls[bname]:
        ET.SubElement(
            body_el,
            "geom",
            {
                "name": ch.mesh_name,
                "class": "collision",
                "mesh": ch.mesh_name,
                "mass": f"{ch.mass_kg:.5f}",
                "rgba": _fmt_vec(ch.rgba),
            },
        )

      for sspec in bspec.sites:
        ET.SubElement(
            body_el,
            "site",
            {
                "name": sspec.name,
                "group": "4",
                "type": sspec.site_type,
                "pos": _fmt_vec(sspec.pos),
                "size": _fmt_vec(sspec.size),
                "rgba": _fmt_vec(sspec.rgba),
            },
        )

      for child_name in children_map.get(bname, []):
        _emit_body(body_el, child_name)

    for root_name in children_map.get(None, []):
      _emit_body(worldbody, root_name)

    # Contact exclusions: exclude ALL internal pelican body pairs from self-collision
    contact_el = ET.SubElement(root, "contact")
    body_names = list(self.bodies.keys())
    for i in range(len(body_names)):
      for j in range(i + 1, len(body_names)):
        b1, b2 = body_names[i], body_names[j]
        ET.SubElement(
            contact_el,
            "exclude",
            {
                "name": f"excl_{b1}__{b2}",
                "body1": b1,
                "body2": b2,
            },
        )

    xml_path = os.path.join(self.out_dir, "model.xml")
    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    tree.write(xml_path, encoding="unicode", xml_declaration=False)
    with open(xml_path, "a", encoding="utf-8") as xml_file:
      xml_file.write("\n")
    return xml_path

  def build(self) -> str:
    """Executes the full headless Blender sculpt, bake, export, and MJCF build pipeline."""
    os.makedirs(self.meshes_dir, exist_ok=True)
    os.makedirs(self.textures_dir, exist_ok=True)
    # Remove any stale .obj meshes from prior builds so the bundle stays 100% clean
    for fname in os.listdir(self.meshes_dir):
      if fname.endswith(".obj"):
        os.remove(os.path.join(self.meshes_dir, fname))
    bmu.clear_scene()

    self._build_torso()
    self._build_tail()
    self._build_neck()
    self._build_head()
    self._build_jaw()
    self._build_leg_pair()
    self._build_wing_pair()

    self._setup_materials_and_bake()
    self._export_visual_meshes()
    self._build_and_export_collision_hulls()

    if self.blend_out:
      os.makedirs(os.path.dirname(self.blend_out), exist_ok=True)
      bpy.ops.wm.save_as_mainfile(filepath=self.blend_out)

    xml_path = self._write_model_xml()

    total_mass = sum(
        ch.mass_kg for clist in self.collision_hulls.values() for ch in clist
    )
    total_tris = sum(
        st.get("tris", 0) + 2 * st.get("quads", 0)
        for st in self.exported_mesh_stats.values()
    )
    print(
        f"[PelicanAssetBuilder] Built {xml_path} | bodies={len(self.bodies)} "
        f"| visual_meshes={len(self.exported_mesh_stats)} "
        f"| est_tris={total_tris} | total_mass={total_mass:.3f} kg"
    )
    return xml_path


def _parse_cli_args() -> argparse.Namespace:
  """Parses CLI arguments after Blender's `--` separator."""
  argv = sys.argv
  user_args = argv[argv.index("--") + 1 :] if "--" in argv else []
  default_out = os.path.join(_PACKAGE_ROOT_DIR, "assets", "coastal_pelican")
  parser = argparse.ArgumentParser(
      description="Build coastal_pelican MuJoCo asset."
  )
  parser.add_argument(
      "--out_dir", default=default_out, help="Asset output directory."
  )
  parser.add_argument(
      "--blend_out", default=None, help="Optional scratch .blend output."
  )
  parser.add_argument("--bake_resolution", type=int, default=1024)
  parser.add_argument("--bake_samples", type=int, default=8)
  return parser.parse_args(user_args)


def main() -> None:
  args = _parse_cli_args()
  builder = PelicanAssetBuilder(
      out_dir=args.out_dir,
      blend_out=args.blend_out,
      bake_resolution=args.bake_resolution,
      bake_samples=args.bake_samples,
  )
  builder.build()


if __name__ == "__main__":
  main()
