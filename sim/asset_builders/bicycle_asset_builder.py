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
"""Headless Blender builder for the standalone `coastal_bicycle` MuJoCo asset.

Run inside Blender 4.2+/5.0+:
  PYTHONDONTWRITEBYTECODE=1 /usr/bin/blender -b -P bicycle_asset_builder.py
Optional flags after `--`:
  --out_dir /path/to/assets/coastal_bicycle
  --blend_out /path/to/scratch/coastal_bicycle.blend
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
import math
import os
import struct
import sys
import xml.etree.ElementTree as ET
import zlib

sys.dont_write_bytecode = True

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PKG_DIR = os.path.dirname(_THIS_DIR)
_BMU_DIR = os.environ.get(
    "BLENDER_CREATION_SCRIPTS_DIR",
    "~/.gemini/config/plugins/robotics/skills/blender-creation/scripts",
)
for _extra_path in (_PKG_DIR, _BMU_DIR):
  if os.path.isdir(_extra_path) and _extra_path not in sys.path:
    sys.path.insert(0, _extra_path)

import bmesh  # pylint: disable=import-error,g-import-not-at-top
import bpy  # pylint: disable=import-error,g-import-not-at-top
import mathutils  # pylint: disable=import-error,g-import-not-at-top
import numpy as np  # pylint: disable=import-error,g-import-not-at-top

import blender_mesh_utils as bmu  # pylint: disable=import-error,g-import-not-at-top
from entity_names import EntityNames  # pylint: disable=import-error,g-import-not-at-top
from pelican_config import BicycleGeometry  # pylint: disable=import-error,g-import-not-at-top


@dataclass(frozen=True)
class BicycleParameters:
  """Named metric dimensions for the vintage coastal beach cruiser."""

  wheel_r: float = 0.340
  tire_tube_r: float = 0.028
  rim_r: float = 0.312
  fender_clearance_m: float = 0.018
  fender_thick_m: float = 0.0028
  fender_half_w: float = 0.035
  fender_skirt_m: float = 0.017
  head_tube_r: float = 0.0195
  head_tube_s_min: float = -0.078
  head_tube_s_max: float = 0.075
  fork_crown_s: float = -0.098
  fork_half_width_m: float = 0.052
  rear_dropout_half_y: float = 0.065
  bb_shell_r: float = 0.0245
  bb_shell_half_y: float = 0.036
  chainring_r: float = 0.095
  chainring_y: float = -0.055
  cassette_y_inner: float = -0.036
  cassette_y_outer: float = -0.056
  pedal_len_x: float = 0.105
  pedal_width_y: float = 0.085
  pedal_thick_z: float = 0.024
  basket_wall_t: float = 0.014
  basket_floor_t: float = 0.014
  basket_outer_h: float = 0.186
  basket_corner_r: float = 0.026
  saddle_center: tuple[float, float, float] = (-0.195, 0.0, 0.845)
  bell_local_pos: tuple[float, float, float] = (-0.140, -0.165, 0.245)
  bell_hammer_local_pos: tuple[float, float, float] = (-0.155, -0.150, 0.245)
  headlamp_site_local: tuple[float, float, float] = (0.085, 0.0, -0.110)
  headlamp_visual_local: tuple[float, float, float] = (0.190, 0.0, -0.044)
  spoke_count_per_wheel: int = 24
  spoke_radius_m: float = 0.0017


class PngImageWriter:
  """Deterministic 8-bit RGB PNG encoder using only stdlib `zlib` and `struct`."""

  @staticmethod
  def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return (
        struct.pack(">I", len(data))
        + chunk_type
        + data
        + struct.pack(">I", crc)
    )

  @classmethod
  def save_rgb(cls, out_path: str, rgb: np.ndarray) -> str:
    """Writes an `(H, W, 3)` `uint8` RGB array cleanly as an 8-bit PNG."""
    arr = np.ascontiguousarray(rgb, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3:
      raise ValueError(f"Expected (H, W, 3) uint8 RGB image, got {arr.shape}")
    height, width, _ = arr.shape
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    # Prepend filter byte 0 to each scanline
    row_bytes = width * 3
    raw = np.empty((height, row_bytes + 1), dtype=np.uint8)
    raw[:, 0] = 0
    raw[:, 1:] = arr.reshape(height, row_bytes)
    compressed = zlib.compress(raw.tobytes(), level=6)
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + cls._png_chunk(b"IHDR", ihdr)
        + cls._png_chunk(b"IDAT", compressed)
        + cls._png_chunk(b"IEND", b"")
    )
    with open(out_path, "wb") as f:
      f.write(png_bytes)
    return out_path


class HeroPbrTextureSynthesizer:
  """Generates analytical high-resolution PBR maps for tires, wicker, and leather."""

  @staticmethod
  def _height_to_normal(height: np.ndarray, strength: float) -> np.ndarray:
    """Converts a 2D float height map to an OpenGL tangent-space normal RGB uint8."""
    # np.gradient with axis 0 (downward in PNG = -V) and axis 1 (+U)
    grad_y, grad_x = np.gradient(height.astype(np.float32))
    nx = -grad_x * float(strength)
    ny = grad_y * float(strength)
    nz = np.ones_like(nx)
    inv = 1.0 / np.maximum(np.sqrt(nx * nx + ny * ny + nz * nz), 1e-8)
    n_rgb = np.stack(
        [
            (nx * inv * 0.5 + 0.5) * 255.0,
            (ny * inv * 0.5 + 0.5) * 255.0,
            (nz * inv * 0.5 + 0.5) * 255.0,
        ],
        axis=-1,
    )
    return np.clip(np.round(n_rgb), 0, 255).astype(np.uint8)

  @staticmethod
  def _value_noise_2d(
      h: int, w: int, cell_y: int, cell_x: int, seed: int
  ) -> np.ndarray:
    """Periodic smooth 2D value noise tiled seamlessly in `[0, 1]`."""
    rng = np.random.default_rng(seed)
    grid = rng.random((cell_y, cell_x), dtype=np.float32)
    yy = np.linspace(0.0, float(cell_y), h, endpoint=False, dtype=np.float32)
    xx = np.linspace(0.0, float(cell_x), w, endpoint=False, dtype=np.float32)
    y0 = np.floor(yy).astype(np.int32) % cell_y
    x0 = np.floor(xx).astype(np.int32) % cell_x
    y1 = (y0 + 1) % cell_y
    x1 = (x0 + 1) % cell_x
    fy = yy - np.floor(yy)
    fx = xx - np.floor(xx)
    sy = fy * fy * (3.0 - 2.0 * fy)
    sx = fx * fx * (3.0 - 2.0 * fx)
    c00 = grid[np.ix_(y0, x0)]
    c10 = grid[np.ix_(y0, x1)]
    c01 = grid[np.ix_(y1, x0)]
    c11 = grid[np.ix_(y1, x1)]
    top = c00 * (1.0 - sx[None, :]) + c10 * sx[None, :]
    bot = c01 * (1.0 - sx[None, :]) + c11 * sx[None, :]
    return top * (1.0 - sy[:, None]) + bot * sy[:, None]

  def write_whitewall_tire_maps(
      self, textures_dir: str, size: int = 1024
  ) -> dict[str, str]:
    """Synthesizes concentric vintage whitewall cruiser tire PBR textures.

    UV convention (Blender image V=0 at bottom, PNG row 0 at top -> v = 1 -
    row/H):
      - u in [0, 1]: wheel circumference angle (0..2pi)
      - v in [0, 1]: cross-section angle phi in [-pi, +pi], with:
          * v = 0.50 (phi = 0 deg): outer tread crown
          * v in [0.16..0.33] and [0.67..0.84]: crisp warm-cream whitewall bands
          * v near 0.0 / 1.0: inner bead rubber at chrome rim seat
    """
    h = w = int(size)
    u = np.linspace(0.0, 1.0, w, endpoint=False, dtype=np.float32)[None, :]
    # PNG row 0 corresponds to UV v=1.0
    v = np.linspace(1.0, 0.0, h, endpoint=False, dtype=np.float32)[:, None]
    dist_crown = np.abs(v - 0.5)  # 0 at tread crown, 0.5 at inner rim bead

    # Smooth whitewall sidewall mask: bold black tread crown framing crisp vintage cream band
    ww_inner = 0.210
    ww_outer = 0.362
    edge_s = 0.008
    m_in = np.clip((dist_crown - ww_inner) / edge_s, 0.0, 1.0)
    m_out = np.clip((ww_outer - dist_crown) / edge_s, 0.0, 1.0)
    whitewall_mask = (m_in * m_in * (3.0 - 2.0 * m_in)) * (
        m_out * m_out * (3.0 - 2.0 * m_out)
    )

    # Fine charcoal tread & chevron sipes on crown (|v-0.5| < 0.175)
    tread_zone = np.clip((0.178 - dist_crown) / 0.015, 0.0, 1.0)
    chevron_phase = np.sin(2.0 * math.pi * (48.0 * u - 3.6 * dist_crown))
    center_rib = np.exp(-((dist_crown / 0.020) ** 2))
    side_blocks = np.sin(2.0 * math.pi * (48.0 * u + 2.4 * dist_crown))
    tread_h = tread_zone * (
        0.55 * np.clip(chevron_phase, -0.4, 0.8)
        + 0.35 * center_rib
        + 0.25
        * np.clip(side_blocks, -0.3, 0.7)
        * np.clip((dist_crown - 0.04) / 0.05, 0.0, 1.0)
    )

    # Subtle concentric molding bead lines framing the cream whitewall
    rib1 = np.exp(-(((dist_crown - (ww_inner - 0.005)) / 0.004) ** 2))
    rib2 = np.exp(-(((dist_crown - (ww_outer + 0.005)) / 0.004) ** 2))
    micro = 0.08 * self._value_noise_2d(h, w, 64, 128, seed=11)
    height = tread_h + 0.28 * (rib1 + rib2) + micro

    # Basecolor: dark charcoal tread + crisp warm vintage cream whitewall
    grain = (self._value_noise_2d(h, w, 48, 96, seed=17) - 0.5) * 8.0
    charcoal_r = 38.0 + 4.0 * tread_h + grain
    charcoal_g = 40.0 + 4.0 * tread_h + grain
    charcoal_b = 44.0 + 4.0 * tread_h + grain
    cream_r = 240.0 + 0.6 * grain
    cream_g = 231.0 + 0.6 * grain
    cream_b = 208.0 + 0.6 * grain

    r = charcoal_r * (1.0 - whitewall_mask) + cream_r * whitewall_mask
    g = charcoal_g * (1.0 - whitewall_mask) + cream_g * whitewall_mask
    b = charcoal_b * (1.0 - whitewall_mask) + cream_b * whitewall_mask
    # Subtle dark molding groove right at whitewall border
    border_dark = 1.0 - 0.22 * (rib1 + rib2)
    basecolor = np.clip(
        np.stack([r * border_dark, g * border_dark, b * border_dark], axis=-1),
        0,
        255,
    ).astype(np.uint8)

    # Roughness: rubber tread 0.80, vintage whitewall 0.64
    rough_f = (
        0.80 * (1.0 - whitewall_mask)
        + 0.64 * whitewall_mask
        + 0.05 * (self._value_noise_2d(h, w, 32, 64, seed=23) - 0.5)
    )
    rough_u8 = np.clip(np.round(rough_f * 255.0), 0, 255).astype(np.uint8)
    rough_rgb = np.repeat(rough_u8[:, :, None], 3, axis=-1)
    normal_rgb = self._height_to_normal(height, strength=5.5)

    bc_p = PngImageWriter.save_rgb(
        os.path.join(textures_dir, "whitewall_tire_basecolor.png"), basecolor
    )
    rg_p = PngImageWriter.save_rgb(
        os.path.join(textures_dir, "whitewall_tire_roughness.png"), rough_rgb
    )
    nm_p = PngImageWriter.save_rgb(
        os.path.join(textures_dir, "whitewall_tire_normal.png"), normal_rgb
    )
    return {"basecolor": bc_p, "roughness": rg_p, "normal": nm_p}

  def write_honey_wicker_maps(
      self, textures_dir: str, size: int = 1024
  ) -> dict[str, str]:
    """Synthesizes authentic over-under woven honey-rattan basket PBR textures."""
    h = w = int(size)
    u = np.linspace(0.0, 1.0, w, endpoint=False, dtype=np.float32)[None, :]
    v = np.linspace(1.0, 0.0, h, endpoint=False, dtype=np.float32)[:, None]

    # Interlocking basketweave: 14 chunky horizontal reed courses x 20 vertical warp ribs
    n_warp = 20.0
    n_weft = 14.0
    wu = u * n_warp
    wv = v * n_weft
    iu = np.floor(wu).astype(np.int32)
    iv = np.floor(wv).astype(np.int32)
    fu = wu - iu  # [0, 1] across a single warp rib
    fv = wv - iv  # [0, 1] across a single horizontal weft strand

    # Alternating over-under parity
    parity = ((iu + iv) % 2).astype(np.float32)

    # Rounded cylindrical reed cross-sections with crisp separation gaps between strands
    weft_profile = (
        np.sqrt(np.clip(1.0 - (2.0 * fv - 1.0) ** 2, 0.0, 1.0)) ** 0.85
    )
    warp_profile = (
        np.sqrt(np.clip(1.0 - (2.0 * fu - 1.0) ** 2, 0.0, 1.0)) ** 0.85
    )

    # Strong undulating over-under wave so both horizontal & vertical woven reeds pop clearly
    weft_wave = 0.5 + 0.5 * np.cos(math.pi * (fu - 0.5) * 1.25)
    warp_wave = 0.5 + 0.5 * np.cos(math.pi * (fv - 0.5) * 1.25)

    h_weft = weft_profile * (
        0.20 + 0.80 * (parity * weft_wave + (1.0 - parity) * (1.0 - weft_wave))
    )
    h_warp = warp_profile * (
        0.20 + 0.80 * ((1.0 - parity) * warp_wave + parity * (1.0 - warp_wave))
    )

    is_weft_top = (h_weft >= h_warp).astype(np.float32)
    weave_h = np.maximum(h_weft, h_warp)
    crevice = np.clip(weave_h, 0.0, 1.0)

    # Fine reed fiber striations along each strand direction
    fiber_weft = 0.06 * np.sin(
        2.0 * math.pi * (fv * 6.0)
        + 2.0 * self._value_noise_2d(h, w, 16, 48, seed=31)
    )
    fiber_warp = 0.06 * np.sin(
        2.0 * math.pi * (fu * 6.0)
        + 2.0 * self._value_noise_2d(h, w, 48, 16, seed=37)
    )
    fiber = is_weft_top * fiber_weft + (1.0 - is_weft_top) * fiber_warp
    height = weave_h + fiber

    # Natural honey-rattan reed color variation per strand + warm contrast between weft & warp
    strand_rng = np.random.default_rng(43)
    weft_tone = strand_rng.uniform(-18.0, 18.0, size=(int(n_weft) + 2,)).astype(
        np.float32
    )
    warp_tone = strand_rng.uniform(-16.0, 16.0, size=(int(n_warp) + 2,)).astype(
        np.float32
    )
    tone = is_weft_top * (weft_tone[iv % int(n_weft)] + 8.0) + (
        1.0 - is_weft_top
    ) * (warp_tone[iu % int(n_warp)] - 10.0)
    var_noise = (self._value_noise_2d(h, w, 24, 24, seed=47) - 0.5) * 16.0

    # Deep warm honey-amber base with rich ambient-occlusion crevice darkening
    ao = 0.28 + 0.72 * (crevice**0.75)
    r = (206.0 + tone + var_noise) * ao
    g = (144.0 + 0.78 * tone + 0.75 * var_noise) * ao
    b = (72.0 + 0.52 * tone + 0.45 * var_noise) * ao
    basecolor = np.clip(np.stack([r, g, b], axis=-1), 0, 255).astype(np.uint8)

    # Wicker roughness: slight satin reed sheen on crests (~0.64), matte in crevices (~0.94)
    rough_f = (
        0.94
        - 0.30 * crevice
        + 0.04 * (self._value_noise_2d(h, w, 32, 32, seed=53) - 0.5)
    )
    rough_u8 = np.clip(np.round(rough_f * 255.0), 0, 255).astype(np.uint8)
    rough_rgb = np.repeat(rough_u8[:, :, None], 3, axis=-1)
    normal_rgb = self._height_to_normal(height, strength=8.5)

    bc_p = PngImageWriter.save_rgb(
        os.path.join(textures_dir, "honey_wicker_basecolor.png"), basecolor
    )
    rg_p = PngImageWriter.save_rgb(
        os.path.join(textures_dir, "honey_wicker_roughness.png"), rough_rgb
    )
    nm_p = PngImageWriter.save_rgb(
        os.path.join(textures_dir, "honey_wicker_normal.png"), normal_rgb
    )
    return {"basecolor": bc_p, "roughness": rg_p, "normal": nm_p}

  def write_saddle_leather_maps(
      self, textures_dir: str, size: int = 1024
  ) -> dict[str, str]:
    """Synthesizes warm-tan stitched pebbled cruiser saddle leather PBR textures."""
    h = w = int(size)
    u = np.linspace(0.0, 1.0, w, endpoint=False, dtype=np.float32)[None, :]
    v = np.linspace(1.0, 0.0, h, endpoint=False, dtype=np.float32)[:, None]

    # Multi-scale pebble grain for genuine full-grain saddle leather
    pebble_coarse = self._value_noise_2d(h, w, 64, 64, seed=61)
    pebble_fine = self._value_noise_2d(h, w, 192, 192, seed=67)
    patina = self._value_noise_2d(h, w, 8, 8, seed=71)

    # Elliptical distance from saddle deck center (u=0.5, v=0.5) for perimeter stitching
    du = (u - 0.5) / 0.42
    dv = (v - 0.5) / 0.40
    rad = np.sqrt(du * du + dv * dv)
    ang = np.arctan2(dv, du)

    # Contrast warm-cream perimeter stitch dashes around rad ~= 0.84
    stitch_ring = np.exp(-(((rad - 0.84) / 0.011) ** 2))
    stitch_dash = (np.sin(ang * 56.0) > 0.15).astype(np.float32)
    stitch_mask = np.clip(stitch_ring * stitch_dash * 1.4, 0.0, 1.0)
    seam_groove = np.exp(-(((rad - 0.84) / 0.018) ** 2))

    # Subtle edge darkening patina + warm worn center
    edge_burnish = np.clip((rad - 0.55) / 0.55, 0.0, 1.0)
    r = 176.0 + 18.0 * (patina - 0.5) - 34.0 * edge_burnish - 12.0 * seam_groove
    g = 104.0 + 12.0 * (patina - 0.5) - 24.0 * edge_burnish - 10.0 * seam_groove
    b = 52.0 + 8.0 * (patina - 0.5) - 14.0 * edge_burnish - 6.0 * seam_groove

    # Blend cream thread stitches
    r = r * (1.0 - stitch_mask) + 236.0 * stitch_mask
    g = g * (1.0 - stitch_mask) + 220.0 * stitch_mask
    b = b * (1.0 - stitch_mask) + 186.0 * stitch_mask
    basecolor = np.clip(np.stack([r, g, b], axis=-1), 0, 255).astype(np.uint8)

    height = (
        0.35 * pebble_coarse
        + 0.25 * pebble_fine
        - 0.35 * seam_groove
        + 0.55 * stitch_mask
    )
    rough_f = (
        0.52 + 0.12 * pebble_coarse + 0.08 * edge_burnish + 0.22 * stitch_mask
    )
    rough_u8 = np.clip(np.round(rough_f * 255.0), 0, 255).astype(np.uint8)
    rough_rgb = np.repeat(rough_u8[:, :, None], 3, axis=-1)
    normal_rgb = self._height_to_normal(height, strength=4.2)

    bc_p = PngImageWriter.save_rgb(
        os.path.join(textures_dir, "saddle_leather_basecolor.png"), basecolor
    )
    rg_p = PngImageWriter.save_rgb(
        os.path.join(textures_dir, "saddle_leather_roughness.png"), rough_rgb
    )
    nm_p = PngImageWriter.save_rgb(
        os.path.join(textures_dir, "saddle_leather_normal.png"), normal_rgb
    )
    return {"basecolor": bc_p, "roughness": rg_p, "normal": nm_p}

  def write_grip_leather_maps(
      self, textures_dir: str, size: int = 512
  ) -> dict[str, str]:
    """Synthesizes ribbed stitched warm-tan leather handlebar grip & strap textures."""
    h = w = int(size)
    u = np.linspace(0.0, 1.0, w, endpoint=False, dtype=np.float32)[None, :]
    v = np.linspace(1.0, 0.0, h, endpoint=False, dtype=np.float32)[:, None]

    # Axial leather wrap ribs along v + fine pebble grain + seam stitching along u=0.5
    ribs = 0.5 + 0.5 * np.sin(2.0 * math.pi * v * 14.0)
    pebble = self._value_noise_2d(h, w, 96, 96, seed=79)
    stitch_band = np.exp(-(((u - 0.5) / 0.018) ** 2))
    stitch_dash = (np.sin(2.0 * math.pi * v * 28.0) > 0.1).astype(np.float32)
    stitch = np.clip(stitch_band * stitch_dash * 1.3, 0.0, 1.0)

    tone = 0.88 + 0.16 * ribs + 0.08 * (pebble - 0.5)
    r = 172.0 * tone * (1.0 - stitch) + 234.0 * stitch
    g = 102.0 * tone * (1.0 - stitch) + 216.0 * stitch
    b = 50.0 * tone * (1.0 - stitch) + 182.0 * stitch
    basecolor = np.clip(np.stack([r, g, b], axis=-1), 0, 255).astype(np.uint8)

    height = 0.65 * ribs + 0.22 * pebble + 0.45 * stitch
    rough_f = 0.56 + 0.10 * (1.0 - ribs) + 0.08 * pebble + 0.18 * stitch
    rough_u8 = np.clip(np.round(rough_f * 255.0), 0, 255).astype(np.uint8)
    rough_rgb = np.repeat(rough_u8[:, :, None], 3, axis=-1)
    normal_rgb = self._height_to_normal(height, strength=5.0)

    bc_p = PngImageWriter.save_rgb(
        os.path.join(textures_dir, "grip_leather_basecolor.png"), basecolor
    )
    rg_p = PngImageWriter.save_rgb(
        os.path.join(textures_dir, "grip_leather_roughness.png"), rough_rgb
    )
    nm_p = PngImageWriter.save_rgb(
        os.path.join(textures_dir, "grip_leather_normal.png"), normal_rgb
    )
    return {"basecolor": bc_p, "roughness": rg_p, "normal": nm_p}


class MeshPrimitiveFactory:
  """Pure-`bmesh` watertight procedural geometry constructors in world meters."""

  @staticmethod
  def _vec(pt: Sequence[float]) -> mathutils.Vector:
    return mathutils.Vector((float(pt[0]), float(pt[1]), float(pt[2])))

  @classmethod
  def sample_catmull_rom(
      cls,
      ctrl_pts: Sequence[Sequence[float]],
      samples_per_seg: int = 8,
  ) -> list[tuple[mathutils.Vector, float]]:
    """Interpolates `(x, y, z, r)` points with centripetal Catmull-Rom splines."""
    pts = [cls._vec(p[:3]) for p in ctrl_pts]
    radii = [float(p[3]) for p in ctrl_pts]
    n = len(pts)
    if n < 2:
      return [(pts[0], radii[0])]

    out: list[tuple[mathutils.Vector, float]] = []
    for i in range(n - 1):
      p0 = pts[max(0, i - 1)]
      p1 = pts[i]
      p2 = pts[i + 1]
      p3 = pts[min(n - 1, i + 2)]
      r0 = radii[max(0, i - 1)]
      r1 = radii[i]
      r2 = radii[i + 1]
      r3 = radii[min(n - 1, i + 2)]
      steps = max(2, int(samples_per_seg))
      start_k = 0 if i == 0 else 1
      for k in range(start_k, steps + 1):
        t = float(k) / float(steps)
        t2 = t * t
        t3 = t2 * t
        pos = 0.5 * (
            (2.0 * p1)
            + (-p0 + p2) * t
            + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
            + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
        )
        rad = 0.5 * (
            (2.0 * r1)
            + (-r0 + r2) * t
            + (2.0 * r0 - 5.0 * r1 + 4.0 * r2 - r3) * t2
            + (-r0 + 3.0 * r1 - 3.0 * r2 + r3) * t3
        )
        out.append((pos, max(1e-4, float(rad))))
    return out

  @classmethod
  def add_swept_tube(
      cls,
      bm: bmesh.types.BMesh,
      points_xyzr: Sequence[Sequence[float]],
      *,
      n_sides: int = 16,
      samples_per_seg: int = 8,
      cap_ends: bool = True,
      closed_loop: bool = False,
      oval_ratio: float = 1.0,
      write_uv: bool = False,
  ) -> None:
    """Adds a smooth parallel-transport swept tube passing through `points_xyzr`."""
    if closed_loop:
      sampled = [(cls._vec(p[:3]), float(p[3])) for p in points_xyzr]
    elif samples_per_seg > 1 and len(points_xyzr) >= 3:
      sampled = cls.sample_catmull_rom(
          points_xyzr, samples_per_seg=samples_per_seg
      )
    else:
      sampled = [(cls._vec(p[:3]), float(p[3])) for p in points_xyzr]

    m = len(sampled)
    if m < 2:
      return

    # Compute tangents and parallel-transport orthonormal frames (N, B)
    tangents: list[mathutils.Vector] = []
    for i in range(m):
      if closed_loop:
        d = sampled[(i + 1) % m][0] - sampled[(i - 1) % m][0]
      elif i == 0:
        d = sampled[1][0] - sampled[0][0]
      elif i == m - 1:
        d = sampled[-1][0] - sampled[-2][0]
      else:
        d = sampled[i + 1][0] - sampled[i - 1][0]
      tangents.append(
          d.normalized() if d.length > 1e-9 else mathutils.Vector((1, 0, 0))
      )

    t0 = tangents[0]
    ref = mathutils.Vector((0.0, 1.0, 0.0))
    if abs(t0.dot(ref)) > 0.9:
      ref = mathutils.Vector((0.0, 0.0, 1.0))
    n_vec = (ref - t0 * ref.dot(t0)).normalized()
    b_vec = t0.cross(n_vec).normalized()

    frames: list[tuple[mathutils.Vector, mathutils.Vector]] = [(n_vec, b_vec)]
    for i in range(1, m):
      t_prev = tangents[i - 1]
      t_curr = tangents[i]
      axis = t_prev.cross(t_curr)
      if axis.length > 1e-8:
        angle = math.atan2(axis.length, max(-1.0, min(1.0, t_prev.dot(t_curr))))
        rot = mathutils.Matrix.Rotation(angle, 3, axis.normalized())
        n_vec = (rot @ n_vec).normalized()
      n_vec = (n_vec - t_curr * n_vec.dot(t_curr)).normalized()
      b_vec = t_curr.cross(n_vec).normalized()
      frames.append((n_vec, b_vec))

    # Arc-length parameterization for optional clean tube UVs
    arc_s = [0.0]
    for i in range(1, m):
      arc_s.append(arc_s[-1] + (sampled[i][0] - sampled[i - 1][0]).length)
    total_len = max(arc_s[-1], 1e-6)

    rings: list[list[bmesh.types.BMVert]] = []
    for i, (center, rad) in enumerate(sampled):
      nv, bv = frames[i]
      ring: list[bmesh.types.BMVert] = []
      for j in range(n_sides):
        phi = 2.0 * math.pi * float(j) / float(n_sides)
        offset = nv * (rad * oval_ratio * math.cos(phi)) + bv * (
            rad * math.sin(phi)
        )
        ring.append(bm.verts.new(center + offset))
      rings.append(ring)

    uv_layer = bm.loops.layers.uv.verify() if write_uv else None
    n_seg = m if closed_loop else (m - 1)
    for i in range(n_seg):
      r0 = rings[i]
      r1 = rings[(i + 1) % m]
      v0 = arc_s[i] / total_len
      v1 = (
          1.0
          if (closed_loop and i == m - 1)
          else (arc_s[(i + 1) % m] / total_len)
      )
      for j in range(n_sides):
        jn = (j + 1) % n_sides
        try:
          face = bm.faces.new((r0[j], r0[jn], r1[jn], r1[j]))
          face.smooth = True
          if uv_layer is not None:
            u0 = float(j) / float(n_sides)
            u1 = float(j + 1) / float(n_sides)
            face.loops[0][uv_layer].uv = (u0, v0)
            face.loops[1][uv_layer].uv = (u1, v0)
            face.loops[2][uv_layer].uv = (u1, v1)
            face.loops[3][uv_layer].uv = (u0, v1)
        except ValueError:
          pass

    if cap_ends and not closed_loop:
      for ring_verts, reverse_order in ((rings[0], True), (rings[-1], False)):
        c_pos = sum(
            (v.co for v in ring_verts), mathutils.Vector((0, 0, 0))
        ) / len(ring_verts)
        c_vert = bm.verts.new(c_pos)
        for j in range(n_sides):
          jn = (j + 1) % n_sides
          tri = (
              (c_vert, ring_verts[jn], ring_verts[j])
              if reverse_order
              else (c_vert, ring_verts[j], ring_verts[jn])
          )
          try:
            f = bm.faces.new(tri)
            f.smooth = False
            if uv_layer is not None:
              for lp in f.loops:
                lp[uv_layer].uv = (0.5, 0.0 if reverse_order else 1.0)
          except ValueError:
            pass

  @classmethod
  def add_cylinder_between(
      cls,
      bm: bmesh.types.BMesh,
      p0: Sequence[float],
      p1: Sequence[float],
      radius: float,
      *,
      r1: float | None = None,
      n_sides: int = 16,
      cap_ends: bool = True,
  ) -> None:
    """Adds a closed straight (optionally tapered) cylinder between `p0` and `p1`."""
    rad1 = float(radius) if r1 is None else float(r1)
    cls.add_swept_tube(
        bm,
        [(p0[0], p0[1], p0[2], radius), (p1[0], p1[1], p1[2], rad1)],
        n_sides=n_sides,
        samples_per_seg=1,
        cap_ends=cap_ends,
    )

  @classmethod
  def add_lathe(
      cls,
      bm: bmesh.types.BMesh,
      origin: Sequence[float],
      axis: Sequence[float],
      profile_zr: Sequence[tuple[float, float]],
      *,
      n_sides: int = 32,
      cap_start: bool = True,
      cap_end: bool = True,
  ) -> None:
    """Revolves a `(axial_offset, radius)` profile around `axis` through `origin`."""
    orig = cls._vec(origin)
    ax = cls._vec(axis).normalized()
    ref = mathutils.Vector((1.0, 0.0, 0.0))
    if abs(ax.dot(ref)) > 0.9:
      ref = mathutils.Vector((0.0, 1.0, 0.0))
    u_ax = (ref - ax * ref.dot(ax)).normalized()
    v_ax = ax.cross(u_ax).normalized()

    rings: list[list[bmesh.types.BMVert]] = []
    for z_off, rad in profile_zr:
      r_clamped = max(1e-5, float(rad))
      ring = []
      for j in range(n_sides):
        ang = 2.0 * math.pi * float(j) / float(n_sides)
        pt = (
            orig
            + ax * float(z_off)
            + (u_ax * math.cos(ang) + v_ax * math.sin(ang)) * r_clamped
        )
        ring.append(bm.verts.new(pt))
      rings.append(ring)

    for i in range(len(rings) - 1):
      r0, r1 = rings[i], rings[i + 1]
      for j in range(n_sides):
        jn = (j + 1) % n_sides
        try:
          f = bm.faces.new((r0[j], r0[jn], r1[jn], r1[j]))
          f.smooth = True
        except ValueError:
          pass

    if cap_start:
      c0 = bm.verts.new(orig + ax * float(profile_zr[0][0]))
      for j in range(n_sides):
        jn = (j + 1) % n_sides
        try:
          f = bm.faces.new((c0, rings[0][jn], rings[0][j]))
          f.smooth = False
        except ValueError:
          pass
    if cap_end:
      c1 = bm.verts.new(orig + ax * float(profile_zr[-1][0]))
      for j in range(n_sides):
        jn = (j + 1) % n_sides
        try:
          f = bm.faces.new((c1, rings[-1][j], rings[-1][jn]))
          f.smooth = False
        except ValueError:
          pass

  @classmethod
  def add_box(
      cls,
      bm: bmesh.types.BMesh,
      center: Sequence[float],
      half_extents: Sequence[float],
      *,
      bevel_m: float = 0.0,
      rot_euler: Sequence[float] = (0.0, 0.0, 0.0),
  ) -> None:
    """Adds a watertight box (optionally beveled) centered at `center`."""
    mat = (
        mathutils.Matrix.Translation(cls._vec(center))
        @ mathutils.Euler(rot_euler, "XYZ").to_matrix().to_4x4()
        @ mathutils.Matrix.Diagonal((
            2.0 * half_extents[0],
            2.0 * half_extents[1],
            2.0 * half_extents[2],
            1.0,
        ))
    )
    res = bmesh.ops.create_cube(bm, size=1.0, matrix=mat)
    verts = res["verts"]
    if bevel_m > 1e-5:
      vset = set(verts)
      edges = [e for e in bm.edges if e.verts[0] in vset and e.verts[1] in vset]
      bmesh.ops.bevel(
          bm,
          geom=edges,
          offset=float(bevel_m),
          offset_type="OFFSET",
          segments=2,
          profile=0.5,
          affect="EDGES",
          clamp_overlap=True,
      )

  @classmethod
  def add_whitewall_tire(
      cls,
      bm: bmesh.types.BMesh,
      axle_world: Sequence[float],
      *,
      r_major: float = 0.312,
      r_tube: float = 0.028,
      n_theta: int = 64,
      n_phi: int = 24,
  ) -> None:
    """Adds a rounded balloon cruiser tire with exact analytical torus UVs.

    UV `v = 0.5` is the outer tread crown (`+radial`), `v = 0.25 / 0.75` are
    the left/right whitewall sidewalls, and `v = 0.0 / 1.0` meet the chrome rim.
    """
    ax = cls._vec(axle_world)
    uv_layer = bm.loops.layers.uv.verify()
    grid: list[list[bmesh.types.BMVert]] = []
    for i in range(n_theta):
      theta = 2.0 * math.pi * float(i) / float(n_theta)
      ct, st = math.cos(theta), math.sin(theta)
      ring: list[bmesh.types.BMVert] = []
      for j in range(n_phi):
        # phi in [-pi, +pi), with phi = 0 at outer radial crown (v = 0.5)
        phi = -math.pi + 2.0 * math.pi * float(j) / float(n_phi)
        # Slightly broad, cushioned balloon-cruiser tire cross-section hitting exact r_major + r_tube
        r_radial = r_major + r_tube * math.cos(phi)
        y_lat = r_tube * 0.98 * math.sin(phi)
        pt = ax + mathutils.Vector((r_radial * ct, y_lat, r_radial * st))
        ring.append(bm.verts.new(pt))
      grid.append(ring)

    for i in range(n_theta):
      inext = (i + 1) % n_theta
      u0 = float(i) / float(n_theta)
      u1 = float(i + 1) / float(n_theta)
      for j in range(n_phi):
        jnext = (j + 1) % n_phi
        v0 = float(j) / float(n_phi)
        v1 = float(j + 1) / float(n_phi)
        f = bm.faces.new(
            (grid[i][j], grid[inext][j], grid[inext][jnext], grid[i][jnext])
        )
        f.smooth = True
        f.loops[0][uv_layer].uv = (u0, v0)
        f.loops[1][uv_layer].uv = (u1, v0)
        f.loops[2][uv_layer].uv = (u1, v1)
        f.loops[3][uv_layer].uv = (u0, v1)

  @classmethod
  def add_chrome_rim(
      cls,
      bm: bmesh.types.BMesh,
      axle_world: Sequence[float],
      *,
      r_outer: float = 0.312,
      r_inner: float = 0.294,
      half_w: float = 0.019,
      n_theta: int = 64,
  ) -> None:
    """Adds a watertight sculpted box-section curved chrome cruiser rim."""
    ax = cls._vec(axle_world)
    # 10-point closed cross-section in (radial_r, lateral_y)
    profile_ry = [
        (r_outer, -half_w),
        (r_outer - 0.004, -half_w * 1.05),
        (r_inner + 0.005, -half_w * 0.82),
        (r_inner, -half_w * 0.42),
        (r_inner - 0.002, 0.0),
        (r_inner, half_w * 0.42),
        (r_inner + 0.005, half_w * 0.82),
        (r_outer - 0.004, half_w * 1.05),
        (r_outer, half_w),
        (r_outer - 0.007, 0.0),
    ]
    n_prof = len(profile_ry)
    rings: list[list[bmesh.types.BMVert]] = []
    for i in range(n_theta):
      theta = 2.0 * math.pi * float(i) / float(n_theta)
      ct, st = math.cos(theta), math.sin(theta)
      ring = [
          bm.verts.new(ax + mathutils.Vector((rr * ct, yy, rr * st)))
          for rr, yy in profile_ry
      ]
      rings.append(ring)

    for i in range(n_theta):
      inext = (i + 1) % n_theta
      for j in range(n_prof):
        jnext = (j + 1) % n_prof
        f = bm.faces.new(
            (rings[i][j], rings[inext][j], rings[inext][jnext], rings[i][jnext])
        )
        f.smooth = True

  @classmethod
  def add_arched_fender(
      cls,
      bm: bmesh.types.BMesh,
      axle_world: Sequence[float],
      *,
      r_inner: float,
      thick: float,
      half_w: float,
      skirt_drop: float,
      angle_start_deg: float,
      angle_end_deg: float,
      n_arc: int = 44,
      n_arch: int = 10,
      flare_rear_tip: bool = False,
  ) -> None:
    """Adds a watertight thickened C-arch mudguard fender sweeping around an axle."""
    ax = cls._vec(axle_world)
    # Build closed cross-section of (dr, dy) around outer top & inner underside
    outer_pts: list[tuple[float, float]] = []
    inner_pts: list[tuple[float, float]] = []
    for k in range(n_arch + 1):
      t = -1.0 + 2.0 * float(k) / float(n_arch)  # -1..+1 across width
      ang = t * (math.pi * 0.5)
      dy_out = half_w * math.sin(ang)
      dr_out = -skirt_drop * (1.0 - math.cos(ang)) + thick
      dy_in = (half_w - thick) * math.sin(ang)
      dr_in = -(skirt_drop - thick * 0.6) * (1.0 - math.cos(ang))
      outer_pts.append((dr_out, dy_out))
      inner_pts.append((dr_in, dy_in))
    loop_prof = outer_pts + list(reversed(inner_pts))
    n_p = len(loop_prof)

    rings: list[list[bmesh.types.BMVert]] = []
    for i in range(n_arc + 1):
      u = float(i) / float(n_arc)
      ang_rad = math.radians(
          angle_start_deg + u * (angle_end_deg - angle_start_deg)
      )
      ct, st = math.cos(ang_rad), math.sin(ang_rad)
      # Optional vintage ducktail flare on last 10% of rear fender
      flare = 0.0
      if flare_rear_tip and u > 0.90:
        ft = (u - 0.90) / 0.10
        flare = 0.011 * (ft * ft)
      ring = []
      for dr, dy in loop_prof:
        rr = r_inner + dr + flare
        ring.append(bm.verts.new(ax + mathutils.Vector((rr * ct, dy, rr * st))))
      rings.append(ring)

    for i in range(n_arc):
      for j in range(n_p):
        jn = (j + 1) % n_p
        f = bm.faces.new(
            (rings[i][j], rings[i + 1][j], rings[i + 1][jn], rings[i][jn])
        )
        f.smooth = True

    # Watertight end caps bridging outer to inner skin at both fender tips
    for end_ring, flip in ((rings[0], True), (rings[-1], False)):
      half_len = n_arch + 1
      for k in range(half_len - 1):
        a, b = end_ring[k], end_ring[k + 1]
        c = end_ring[n_p - 2 - k]
        d = end_ring[n_p - 1 - k]
        quad = (a, d, c, b) if flip else (a, b, c, d)
        try:
          f = bm.faces.new(quad)
          f.smooth = False
        except ValueError:
          pass

  @classmethod
  def add_toothed_gear(
      cls,
      bm: bmesh.types.BMesh,
      center: Sequence[float],
      *,
      pitch_r: float,
      tooth_h: float,
      n_teeth: int,
      thickness: float,
      bore_r: float = 0.014,
      with_spokes: bool = False,
  ) -> None:
    """Adds a watertight toothed bicycle chainring or cassette cog aligned to Y."""
    cx, cy, cz = float(center[0]), float(center[1]), float(center[2])
    half_t = 0.5 * float(thickness)
    r_root = pitch_r - 0.45 * tooth_h
    r_tip = pitch_r + 0.55 * tooth_h

    # Outer toothed contour: 4 points per tooth (root, tip_l, tip_r, valley)
    outer_2d: list[tuple[float, float]] = []
    for i in range(n_teeth):
      base_a = 2.0 * math.pi * float(i) / float(n_teeth)
      da = 2.0 * math.pi / float(n_teeth)
      for frac, rr in (
          (0.00, r_root),
          (0.24, r_tip),
          (0.42, r_tip),
          (0.66, r_root),
      ):
        a = base_a + frac * da
        outer_2d.append((rr * math.cos(a), rr * math.sin(a)))

    n_o = len(outer_2d)
    r_inner_ring = pitch_r * 0.78 if with_spokes else bore_r

    # Build annular toothed rim from r_inner_ring to outer_2d
    v_out_l = [
        bm.verts.new((cx + px, cy + half_t, cz + pz)) for px, pz in outer_2d
    ]
    v_out_r = [
        bm.verts.new((cx + px, cy - half_t, cz + pz)) for px, pz in outer_2d
    ]
    v_in_l = []
    v_in_r = []
    for i in range(n_o):
      a = 2.0 * math.pi * float(i) / float(n_o)
      ix, iz = r_inner_ring * math.cos(a), r_inner_ring * math.sin(a)
      v_in_l.append(bm.verts.new((cx + ix, cy + half_t, cz + iz)))
      v_in_r.append(bm.verts.new((cx + ix, cy - half_t, cz + iz)))

    for i in range(n_o):
      inext = (i + 1) % n_o
      # Outer rim wall, inner bore wall, left face, right face
      bm.faces.new((v_out_l[i], v_out_r[i], v_out_r[inext], v_out_l[inext]))
      bm.faces.new((v_in_l[inext], v_in_r[inext], v_in_r[i], v_in_l[i]))
      bm.faces.new((v_in_l[i], v_out_l[i], v_out_l[inext], v_in_l[inext]))
      bm.faces.new((v_out_r[i], v_in_r[i], v_in_r[inext], v_out_r[inext]))

    if with_spokes:
      # Central chrome hub flange + 5 vintage cruiser spider arms
      cls.add_cylinder_between(
          bm,
          (cx, cy - half_t * 1.4, cz),
          (cx, cy + half_t * 1.4, cz),
          radius=bore_r * 1.65,
          n_sides=20,
      )
      for s_idx in range(5):
        ang = 2.0 * math.pi * float(s_idx) / 5.0 + 0.3
        p_start = (
            cx + bore_r * 1.2 * math.cos(ang),
            cy,
            cz + bore_r * 1.2 * math.sin(ang),
        )
        p_end = (
            cx + r_inner_ring * 1.03 * math.cos(ang),
            cy,
            cz + r_inner_ring * 1.03 * math.sin(ang),
        )
        cls.add_cylinder_between(
            bm, p_start, p_end, radius=0.0075, r1=0.0055, n_sides=10
        )

  @classmethod
  def add_helical_spring(
      cls,
      bm: bmesh.types.BMesh,
      base_xyz: Sequence[float],
      *,
      height: float = 0.060,
      r_bottom: float = 0.0175,
      r_top: float = 0.0145,
      wire_r: float = 0.0031,
      turns: float = 5.5,
      pts_per_turn: int = 16,
  ) -> None:
    """Adds a watertight 3D beehive-tapered helical coil spring along +Z."""
    bx, by, bz = float(base_xyz[0]), float(base_xyz[1]), float(base_xyz[2])
    n_pts = int(round(turns * pts_per_turn)) + 1
    pts_xyzr: list[tuple[float, float, float, float]] = []
    for k in range(n_pts):
      t = float(k) / float(n_pts - 1)
      ang = 2.0 * math.pi * turns * t
      # Classic cruiser beehive bulge in the middle-bottom of the spring
      coil_r = r_bottom * (1.0 - t) + r_top * t + 0.0022 * math.sin(math.pi * t)
      pts_xyzr.append((
          bx + coil_r * math.cos(ang),
          by + coil_r * math.sin(ang),
          bz + height * t,
          wire_r,
      ))
    cls.add_swept_tube(
        bm, pts_xyzr, n_sides=8, samples_per_seg=1, cap_ends=True
    )

  @classmethod
  def add_cruiser_saddle(
      cls,
      bm: bmesh.types.BMesh,
      center_xyz: Sequence[float],
  ) -> None:
    """Sculpts an iconic cushioned wide cruiser saddle with clean top-down UVs."""
    cx, cy, cz = (
        float(center_xyz[0]),
        float(center_xyz[1]),
        float(center_xyz[2]),
    )
    # Longitudinal stations: (dx_from_center, half_width_y, top_dz, bot_dz)
    # Center is (-0.195, 0, 0.845); top at center reaches +0.010 -> z=0.855 (saddle_mount_site!)
    stations = [
        (0.132, 0.012, -0.003, -0.014),  # nose tip
        (0.120, 0.024, 0.005, -0.018),
        (0.095, 0.032, 0.008, -0.020),
        (0.062, 0.039, 0.009, -0.021),
        (0.028, 0.052, 0.010, -0.022),
        (0.000, 0.072, 0.010, -0.022),  # center: top at cz + 0.010 = 0.855
        (-0.030, 0.096, 0.011, -0.022),
        (-0.062, 0.112, 0.015, -0.021),  # widest cruiser deck
        (-0.094, 0.114, 0.019, -0.020),
        (-0.118, 0.104, 0.022, -0.018),  # gently upturned cantle lip
        (-0.132, 0.082, 0.020, -0.014),
        (-0.140, 0.046, 0.014, -0.008),
        (-0.144, 0.018, 0.007, -0.002),  # rounded tail end
    ]
    n_ring = 20
    uv_layer = bm.loops.layers.uv.verify()
    rings: list[list[bmesh.types.BMVert]] = []
    for dx, hw, top_dz, bot_dz in stations:
      mid_z = 0.5 * (top_dz + bot_dz)
      half_h = 0.5 * (top_dz - bot_dz)
      ring = []
      for j in range(n_ring):
        phi = 2.0 * math.pi * float(j) / float(n_ring)
        # Crowned top cushion, slightly flatter underside pan
        c_p = math.cos(phi)
        s_p = math.sin(phi)
        yy = hw * c_p
        if s_p >= 0.0:
          # Cushioned dome top with twin anatomical sit-bone slight crown
          dome = (s_p**0.72) * (1.0 + 0.05 * math.sin(math.pi * abs(c_p)))
          zz = mid_z + half_h * dome
        else:
          zz = mid_z - half_h * (abs(s_p) ** 0.85)
        ring.append(bm.verts.new((cx + dx, cy + yy, cz + zz)))
      rings.append(ring)

    def _uv_of(v: bmesh.types.BMVert) -> tuple[float, float]:
      u_val = (v.co.x - (cx - 0.150)) / 0.290
      v_val = (v.co.y - (cy - 0.122)) / 0.244
      return (max(0.01, min(0.99, u_val)), max(0.01, min(0.99, v_val)))

    for i in range(len(rings) - 1):
      r0, r1 = rings[i], rings[i + 1]
      for j in range(n_ring):
        jn = (j + 1) % n_ring
        f = bm.faces.new((r0[j], r1[j], r1[jn], r0[jn]))
        f.smooth = True
        for lp in f.loops:
          lp[uv_layer].uv = _uv_of(lp.vert)

    # Cap front nose & rear tail
    for end_ring, flip in ((rings[0], False), (rings[-1], True)):
      c_pos = sum((v.co for v in end_ring), mathutils.Vector((0, 0, 0))) / len(
          end_ring
      )
      cv = bm.verts.new(c_pos)
      for j in range(n_ring):
        jn = (j + 1) % n_ring
        tri = (
            (cv, end_ring[jn], end_ring[j])
            if flip
            else (cv, end_ring[j], end_ring[jn])
        )
        f = bm.faces.new(tri)
        f.smooth = True
        for lp in f.loops:
          lp[uv_layer].uv = _uv_of(lp.vert)

  @classmethod
  def add_hollow_wicker_basket(
      cls,
      bm: bmesh.types.BMesh,
      center_world: Sequence[float],
      *,
      inner_x: float = 0.190,
      inner_y: float = 0.270,
      wall_t: float = 0.014,
      floor_t: float = 0.014,
      outer_h: float = 0.186,
      corner_r: float = 0.026,
  ) -> None:
    """Builds a genuine watertight hollow open-top woven wicker basket + braided rim."""
    cx, cy, cz = (
        float(center_world[0]),
        float(center_world[1]),
        float(center_world[2]),
    )
    uv_layer = bm.loops.layers.uv.verify()

    z_bot = (
        cz - 0.0965
    )  # Matches collider bottom: local -0.0115 when cz = 0.78 + 0.085 = 0.865
    z_floor_top = z_bot + floor_t  # local +0.0025
    z_rim = z_bot + outer_h  # local +0.1745

    def _rounded_rect_loop(
        hx: float, hy: float, r_c: float, per_corner: int = 5
    ) -> list[tuple[float, float]]:
      rc = min(r_c, hx * 0.45, hy * 0.45)
      corners = [
          (hx - rc, hy - rc, 0.0, 0.5 * math.pi),
          (-hx + rc, hy - rc, 0.5 * math.pi, math.pi),
          (-hx + rc, -hy + rc, math.pi, 1.5 * math.pi),
          (hx - rc, -hy + rc, 1.5 * math.pi, 2.0 * math.pi),
      ]
      pts: list[tuple[float, float]] = []
      for ox, oy, a0, a1 in corners:
        for k in range(per_corner):
          a = a0 + (a1 - a0) * float(k) / float(per_corner)
          pts.append((ox + rc * math.cos(a), oy + rc * math.sin(a)))
      return pts

    # Cross-section rings from outer bottom -> outer rim -> inner rim -> inner floor
    hx_in = 0.5 * inner_x
    hy_in = 0.5 * inner_y
    hx_out_bot = hx_in + wall_t
    hy_out_bot = hy_in + wall_t

    # Slight artisanal coastal basket outward taper (+4 mm at top rim)
    z_layers = [
        (z_bot, hx_out_bot - 0.003, hy_out_bot - 0.003, 0.00),
        (z_bot + 0.014, hx_out_bot, hy_out_bot, 0.08),
        (z_bot + 0.062, hx_out_bot + 0.002, hy_out_bot + 0.002, 0.30),
        (z_bot + 0.118, hx_out_bot + 0.003, hy_out_bot + 0.003, 0.54),
        (z_rim - 0.008, hx_out_bot + 0.005, hy_out_bot + 0.005, 0.78),
        (z_rim, hx_out_bot + 0.003, hy_out_bot + 0.003, 0.84),
        (
            z_rim + 0.003,
            hx_in + 0.5 * wall_t + 0.002,
            hy_in + 0.5 * wall_t + 0.002,
            0.88,
        ),
        (z_rim, hx_in + 0.003, hy_in + 0.003, 0.92),
        (z_rim - 0.010, hx_in + 0.002, hy_in + 0.002, 0.76),
        (z_bot + 0.118, hx_in + 0.001, hy_in + 0.001, 0.52),
        (z_bot + 0.062, hx_in, hy_in, 0.28),
        (z_floor_top, hx_in, hy_in, 0.06),
    ]

    ring_verts: list[list[bmesh.types.BMVert]] = []
    ring_vs: list[float] = []
    for zz, hx, hy, v_coord in z_layers:
      loop_xy = _rounded_rect_loop(hx, hy, corner_r, per_corner=5)
      ring_verts.append(
          [bm.verts.new((cx + x, cy + y, zz)) for x, y in loop_xy]
      )
      ring_vs.append(v_coord)

    n_pts = len(ring_verts[0])
    for i in range(len(ring_verts) - 1):
      r0, r1 = ring_verts[i], ring_verts[i + 1]
      v0, v1 = ring_vs[i], ring_vs[i + 1]
      for j in range(n_pts):
        jn = (j + 1) % n_pts
        u0 = float(j) / float(n_pts)
        u1 = float(j + 1) / float(n_pts)
        f = bm.faces.new((r0[j], r0[jn], r1[jn], r1[j]))
        f.smooth = True
        f.loops[0][uv_layer].uv = (u0, v0)
        f.loops[1][uv_layer].uv = (u1, v0)
        f.loops[2][uv_layer].uv = (u1, v1)
        f.loops[3][uv_layer].uv = (u0, v1)

    # Close outer bottom floor and inner bottom floor cleanly with radial quads/tris
    c_bot = bm.verts.new((cx, cy, z_bot))
    c_top = bm.verts.new((cx, cy, z_floor_top))
    for j in range(n_pts):
      jn = (j + 1) % n_pts
      f_bot = bm.faces.new((c_bot, ring_verts[0][jn], ring_verts[0][j]))
      f_bot.smooth = False
      for lp in f_bot.loops:
        lp[uv_layer].uv = (
            0.5 + (lp.vert.co.x - cx) * 2.2,
            0.5 + (lp.vert.co.y - cy) * 2.2,
        )
      f_in = bm.faces.new((c_top, ring_verts[-1][j], ring_verts[-1][jn]))
      f_in.smooth = False
      for lp in f_in.loops:
        lp[uv_layer].uv = (
            0.5 + (lp.vert.co.x - cx) * 2.2,
            0.5 + (lp.vert.co.y - cy) * 2.2,
        )

    # Braided rattan rim collar + two horizontal rattan accent ribs
    rim_xy = _rounded_rect_loop(
        hx_in + 0.5 * wall_t + 0.002,
        hy_in + 0.5 * wall_t + 0.002,
        corner_r,
        per_corner=8,
    )
    n_rim = len(rim_xy)
    braid_pts = []
    for k, (px, py) in enumerate(rim_xy):
      # Subtle woven braid ripple around the top rim lip
      ang = 2.0 * math.pi * float(k) / float(n_rim)
      rad = 0.011 + 0.0014 * math.sin(ang * 36.0)
      braid_pts.append((cx + px, cy + py, z_rim + 0.002, rad))
    cls.add_swept_tube(
        bm,
        braid_pts,
        n_sides=10,
        samples_per_seg=1,
        closed_loop=True,
        write_uv=True,
    )

    for z_band, r_band in ((z_bot + 0.020, 0.0048), (z_bot + 0.146, 0.0042)):
      band_xy = _rounded_rect_loop(
          hx_out_bot + 0.003, hy_out_bot + 0.003, corner_r, per_corner=6
      )
      band_pts = [(cx + px, cy + py, z_band, r_band) for px, py in band_xy]
      cls.add_swept_tube(
          bm,
          band_pts,
          n_sides=8,
          samples_per_seg=1,
          closed_loop=True,
          write_uv=True,
      )

  @classmethod
  def add_roller_chain(
      cls,
      bm: bmesh.types.BMesh,
      front_center: tuple[float, float, float],
      front_r: float,
      rear_center: tuple[float, float, float],
      rear_r: float,
      *,
      n_links: int = 64,
  ) -> None:
    """Builds a watertight linked bicycle roller chain wrapping front & rear cogs."""
    fx, fy, fz = front_center
    rx, ry, rz = rear_center
    dx = fx - rx
    dz = fz - rz
    dist = math.hypot(dx, dz)
    base_ang = math.atan2(dz, dx)
    # External tangent angle offset
    sin_alpha = max(-0.95, min(0.95, (front_r - rear_r) / max(dist, 1e-6)))
    alpha = math.asin(sin_alpha)

    # Sample closed chain path in (x, y, z)
    top_ang_f = base_ang + 0.5 * math.pi - alpha
    bot_ang_f = base_ang - 0.5 * math.pi + alpha

    path: list[mathutils.Vector] = []
    # 1. Front arc (from bottom tangent around front +X to top tangent)
    n_f = 18
    a_start = bot_ang_f
    a_end = top_ang_f
    if a_end < a_start:
      a_end += 2.0 * math.pi
    for k in range(n_f):
      a = a_start + (a_end - a_start) * float(k) / float(n_f)
      path.append(
          mathutils.Vector(
              (fx + front_r * math.cos(a), fy, fz + front_r * math.sin(a))
          )
      )

    # 2. Upper tangent straight run from front top to rear top
    p_ft = mathutils.Vector((
        fx + front_r * math.cos(top_ang_f),
        fy,
        fz + front_r * math.sin(top_ang_f),
    ))
    p_rt = mathutils.Vector((
        rx + rear_r * math.cos(top_ang_f),
        ry,
        rz + rear_r * math.sin(top_ang_f),
    ))
    n_top = 18
    for k in range(n_top):
      t = float(k) / float(n_top)
      path.append(p_ft.lerp(p_rt, t))

    # 3. Rear arc (from top tangent around rear -X to bottom tangent)
    n_r = 10
    r_start = top_ang_f
    r_end = bot_ang_f + 2.0 * math.pi
    for k in range(n_r):
      a = r_start + (r_end - r_start) * float(k) / float(n_r)
      path.append(
          mathutils.Vector(
              (rx + rear_r * math.cos(a), ry, rz + rear_r * math.sin(a))
          )
      )

    # 4. Lower tangent straight run from rear bottom to front bottom
    p_rb = mathutils.Vector((
        rx + rear_r * math.cos(bot_ang_f),
        ry,
        rz + rear_r * math.sin(bot_ang_f),
    ))
    p_fb = mathutils.Vector((
        fx + front_r * math.cos(bot_ang_f),
        fy,
        fz + front_r * math.sin(bot_ang_f),
    ))
    n_bot = 18
    for k in range(n_bot):
      t = float(k) / float(n_bot)
      path.append(p_rb.lerp(p_fb, t))

    # Resample uniformly around closed loop for crisp even chain links
    cum = [0.0]
    m = len(path)
    for i in range(m):
      cum.append(cum[-1] + (path[(i + 1) % m] - path[i]).length)
    perim = cum[-1]

    def _eval_path(s: float) -> mathutils.Vector:
      s_mod = s % perim
      for idx in range(m):
        if cum[idx] <= s_mod <= cum[idx + 1]:
          seg_len = max(cum[idx + 1] - cum[idx], 1e-8)
          return path[idx].lerp(
              path[(idx + 1) % m], (s_mod - cum[idx]) / seg_len
          )
      return path[0]

    pitch = perim / float(n_links)
    for k in range(n_links):
      p0 = _eval_path(k * pitch)
      p1 = _eval_path((k + 1) * pitch)
      mid = 0.5 * (p0 + p1)
      dvec = p1 - p0
      seg_l = max(dvec.length, 1e-5)
      pitch_ang = math.atan2(-dvec.z, dvec.x)
      # Alternating slightly wider outer plate vs narrower inner plate
      plate_hy = 0.0042 if (k % 2 == 0) else 0.0031
      plate_hz = 0.0044 if (k % 2 == 0) else 0.0036
      cls.add_box(
          bm,
          mid,
          (seg_l * 0.56, plate_hy, plate_hz),
          rot_euler=(0.0, pitch_ang, 0.0),
      )


class BicycleMjcfWriter:
  """Emits canonical, audit-clean `coastal_bicycle/model.xml` using `EntityNames`."""

  def __init__(
      self,
      geom: BicycleGeometry,
      names: EntityNames,
      params: BicycleParameters,
  ) -> None:
    self._geom = geom
    self._names = names
    self._p = params

  @staticmethod
  def _fmt(vals: Sequence[float]) -> str:
    return " ".join(
        f"{float(v):.6f}".rstrip("0").rstrip(".") or "0" for v in vals
    )

  def write_model_xml(self, out_xml_path: str) -> str:
    """Writes the complete standalone `coastal_bicycle` MJCF XML file."""
    n = self._names
    g = self._geom
    p = self._p
    sx, sy, sz = g.steering_axis

    root = ET.Element("mujoco", model="coastal_bicycle")
    ET.SubElement(
        root,
        "compiler",
        angle="radian",
        meshdir="meshes",
        texturedir="textures",
        autolimits="true",
    )

    # Defaults
    defaults = ET.SubElement(root, "default")
    d_bike = ET.SubElement(defaults, "default", **{"class": "coastal_bicycle"})
    ET.SubElement(d_bike, "joint", damping="0.03", armature="0.005")
    d_vis = ET.SubElement(d_bike, "default", **{"class": "visual"})
    ET.SubElement(
        d_vis,
        "geom",
        group="2",
        type="mesh",
        contype="0",
        conaffinity="0",
        density="0",
        mass="0",
    )
    d_col = ET.SubElement(d_bike, "default", **{"class": "collision"})
    ET.SubElement(
        d_col,
        "geom",
        group="3",
        contype="1",
        conaffinity="1",
        condim="4",
        friction="0.75 0.02 0.005",
        solref="0.004 1",
        solimp="0.95 0.99 0.001",
        margin="0",
        rgba="0.20 0.75 0.35 0.45",
    )

    # Assets: PBR Textures, Materials, Visual & Collision Meshes
    asset = ET.SubElement(root, "asset")

    # Baked 4-channel PBR texture materials
    for mat_key in (
        "seafoam_enamel",
        "polished_chrome",
        "polished_brass",
        "drivetrain_steel",
        "dark_rubber",
        "ruby_reflector",
        "amber_reflector",
    ):
      ET.SubElement(
          asset,
          "texture",
          name=f"{mat_key}_basecolor",
          type="2d",
          file=f"{mat_key}_basecolor.png",
          colorspace="sRGB",
      )
      ET.SubElement(
          asset,
          "texture",
          name=f"{mat_key}_roughness",
          type="2d",
          file=f"{mat_key}_roughness.png",
          colorspace="linear",
      )
      ET.SubElement(
          asset,
          "texture",
          name=f"{mat_key}_metallic",
          type="2d",
          file=f"{mat_key}_metallic.png",
          colorspace="linear",
      )
      ET.SubElement(
          asset,
          "texture",
          name=f"{mat_key}_normal",
          type="2d",
          file=f"{mat_key}_normal.png",
          colorspace="linear",
      )
      mat_el = ET.SubElement(
          asset,
          "material",
          name=f"{mat_key}_mat",
          rgba="1 1 1 1",
          metallic="1.0",
          roughness="1.0",
      )
      ET.SubElement(mat_el, "layer", texture=f"{mat_key}_basecolor", role="rgb")
      ET.SubElement(
          mat_el, "layer", texture=f"{mat_key}_roughness", role="roughness"
      )
      ET.SubElement(
          mat_el, "layer", texture=f"{mat_key}_metallic", role="metallic"
      )
      ET.SubElement(mat_el, "layer", texture=f"{mat_key}_normal", role="normal")

    # Hero 3-channel dielectric PBR texture materials (metallic=0.0, roughness=1.0)
    for mat_key in (
        "whitewall_tire",
        "honey_wicker",
        "saddle_leather",
        "grip_leather",
    ):
      ET.SubElement(
          asset,
          "texture",
          name=f"{mat_key}_basecolor",
          type="2d",
          file=f"{mat_key}_basecolor.png",
          colorspace="sRGB",
      )
      ET.SubElement(
          asset,
          "texture",
          name=f"{mat_key}_roughness",
          type="2d",
          file=f"{mat_key}_roughness.png",
          colorspace="linear",
      )
      ET.SubElement(
          asset,
          "texture",
          name=f"{mat_key}_normal",
          type="2d",
          file=f"{mat_key}_normal.png",
          colorspace="linear",
      )
      mat_el = ET.SubElement(
          asset,
          "material",
          name=f"{mat_key}_mat",
          rgba="1 1 1 1",
          metallic="0.0",
          roughness="1.0",
      )
      ET.SubElement(mat_el, "layer", texture=f"{mat_key}_basecolor", role="rgb")
      ET.SubElement(
          mat_el, "layer", texture=f"{mat_key}_roughness", role="roughness"
      )
      ET.SubElement(mat_el, "layer", texture=f"{mat_key}_normal", role="normal")

    # Warm glowing bullet headlamp glass lens (calibrated scalar material)
    ET.SubElement(
        asset,
        "material",
        name="headlamp_lens_mat",
        rgba="1.0 0.96 0.84 1.0",
        roughness="0.10",
        metallic="0.0",
        emission="0.65",
    )

    # Visual meshes (all inertia="shell" so thin fenders/spokes/chain never fail volume check)
    visual_mesh_names = (
        "frame_enamel_vis",
        "frame_chrome_vis",
        "frame_saddle_leather_vis",
        "frame_brass_vis",
        "frame_chain_vis",
        "frame_reflector_vis",
        "rear_tire_vis",
        "rear_wheel_chrome_vis",
        "rear_wheel_brass_vis",
        "rear_cassette_vis",
        "crankset_chrome_vis",
        "left_pedal_chrome_vis",
        "left_pedal_rubber_vis",
        "left_pedal_reflector_vis",
        "right_pedal_chrome_vis",
        "right_pedal_rubber_vis",
        "right_pedal_reflector_vis",
        "fork_enamel_vis",
        "fork_chrome_vis",
        "fork_grips_leather_vis",
        "fork_wicker_basket_vis",
        "fork_brass_vis",
        "fork_headlamp_lens_vis",
        "bell_hammer_brass_vis",
        "front_tire_vis",
        "front_wheel_chrome_vis",
        "front_wheel_brass_vis",
    )
    for mname in visual_mesh_names:
      ET.SubElement(
          asset, "mesh", name=mname, file=f"{mname}.obj", inertia="shell"
      )

    # Hand-authored convex hull collision meshes (maxhullvert="64")
    for cname in ("frame_saddle_col", "frame_rear_fender_col"):
      ET.SubElement(
          asset, "mesh", name=cname, file=f"{cname}.obj", maxhullvert="64"
      )

    # Worldbody & Kinematic Hierarchy
    worldbody = ET.SubElement(root, "worldbody")

    # 1. Root body: bicycle_frame at (0,0,0), quat=(1,0,0,0), NO freejoint
    b_frame = ET.SubElement(
        worldbody,
        "body",
        name=n.bicycle_frame_local,
        pos="0 0 0",
        quat="1 0 0 0",
        childclass="coastal_bicycle",
    )
    ET.SubElement(
        b_frame,
        "site",
        name=n.saddle_mount_site_local,
        group="4",
        type="sphere",
        pos=self._fmt(g.saddle_top_pos),
        size="0.018",
        rgba="0.15 0.80 0.85 0.40",
    )
    for gname, mname, matname in (
        ("frame_enamel_geom", "frame_enamel_vis", "seafoam_enamel_mat"),
        ("frame_chrome_geom", "frame_chrome_vis", "polished_chrome_mat"),
        (
            "frame_saddle_leather_geom",
            "frame_saddle_leather_vis",
            "saddle_leather_mat",
        ),
        ("frame_brass_geom", "frame_brass_vis", "polished_brass_mat"),
        ("frame_chain_geom", "frame_chain_vis", "drivetrain_steel_mat"),
        ("frame_reflector_geom", "frame_reflector_vis", "ruby_reflector_mat"),
    ):
      ET.SubElement(
          b_frame,
          "geom",
          name=gname,
          **{"class": "visual"},
          mesh=mname,
          material=matname,
      )

    # Frame colliders (total mass = 7.17 kg -> grand bike total = 15.20 kg)
    hx, hy, hz = g.head_tube_pos
    ht_bot = (hx + p.head_tube_s_min * sx, hy, hz + p.head_tube_s_min * sz)
    ht_top = (hx + p.head_tube_s_max * sx, hy, hz + p.head_tube_s_max * sz)
    frame_capsules = (
        ("frame_head_tube_col", ht_bot, ht_top, 0.022, 0.55),
        (
            "frame_top_tube_front_col",
            (0.422, 0.0, 0.826),
            (0.140, 0.0, 0.808),
            0.019,
            0.48,
        ),
        (
            "frame_top_tube_rear_col",
            (0.140, 0.0, 0.808),
            (-0.158, 0.0, 0.746),
            0.019,
            0.47,
        ),
        (
            "frame_down_tube_upper_col",
            (0.460, 0.0, 0.724),
            (0.265, 0.0, 0.530),
            0.021,
            0.60,
        ),
        (
            "frame_down_tube_lower_col",
            (0.265, 0.0, 0.530),
            (0.000, 0.0, 0.310),
            0.021,
            0.60,
        ),
        (
            "frame_seat_tube_col",
            (0.000, 0.0, 0.310),
            g.seat_tube_top_pos,
            0.020,
            1.00,
        ),
        (
            "frame_bb_shell_col",
            (0.0, -0.036, 0.310),
            (0.0, 0.036, 0.310),
            0.028,
            0.85,
        ),
        (
            "frame_rear_stay_left_col",
            (0.0, 0.030, 0.310),
            (-0.470, 0.065, 0.340),
            0.015,
            0.25,
        ),
        (
            "frame_rear_stay_right_col",
            (0.0, -0.030, 0.310),
            (-0.470, -0.065, 0.340),
            0.015,
            0.25,
        ),
        (
            "frame_seatstay_left_col",
            (-0.158, 0.016, 0.748),
            (-0.470, 0.065, 0.340),
            0.014,
            0.20,
        ),
        (
            "frame_seatstay_right_col",
            (-0.158, -0.016, 0.748),
            (-0.470, -0.065, 0.340),
            0.014,
            0.20,
        ),
    )
    for cname, p0, p1, rad, mass in frame_capsules:
      ET.SubElement(
          b_frame,
          "geom",
          name=cname,
          **{"class": "collision"},
          type="capsule",
          fromto=self._fmt((*p0, *p1)),
          size=f"{rad:.4f}",
          mass=f"{mass:.3f}",
          rgba="0.20 0.75 0.35 0.45",
      )
    ET.SubElement(
        b_frame,
        "geom",
        name="frame_saddle_col_geom",
        **{"class": "collision"},
        type="mesh",
        mesh="frame_saddle_col",
        mass="0.750",
        rgba="0.90 0.80 0.15 0.50",
    )
    ET.SubElement(
        b_frame,
        "geom",
        name="frame_rear_rack_col",
        **{"class": "collision"},
        type="box",
        pos="-0.580 0.000 0.736",
        size="0.225 0.076 0.010",
        mass="0.550",
        rgba="0.25 0.55 0.90 0.45",
    )
    ET.SubElement(
        b_frame,
        "geom",
        name="frame_rear_fender_col_geom",
        **{"class": "collision"},
        type="mesh",
        mesh="frame_rear_fender_col",
        mass="0.420",
        rgba="0.25 0.55 0.90 0.45",
    )

    # 2. Child body: rear_wheel
    b_rw = ET.SubElement(
        b_frame, "body", name=n.rear_wheel_local, pos=self._fmt(g.rear_axle_pos)
    )
    ET.SubElement(
        b_rw,
        "joint",
        name=n.rear_wheel_hinge_local,
        type="hinge",
        axis="0 1 0",
        damping="0.02",
        armature="0.008",
    )
    ET.SubElement(
        b_rw,
        "geom",
        name="rear_tire_col",
        **{"class": "collision"},
        type="ellipsoid",
        size=f"{p.wheel_r:.3f} {p.tire_tube_r:.3f} {p.wheel_r:.3f}",
        condim="6",
        friction="1.15 0.025 0.0015",
        solref="0.004 1",
        solimp="0.95 0.99 0.001",
        mass="2.100",
        rgba="0.20 0.75 0.35 0.45",
    )
    for gname, mname, matname in (
        ("rear_tire_geom", "rear_tire_vis", "whitewall_tire_mat"),
        (
            "rear_wheel_chrome_geom",
            "rear_wheel_chrome_vis",
            "polished_chrome_mat",
        ),
        ("rear_wheel_brass_geom", "rear_wheel_brass_vis", "polished_brass_mat"),
        ("rear_cassette_geom", "rear_cassette_vis", "drivetrain_steel_mat"),
    ):
      ET.SubElement(
          b_rw,
          "geom",
          name=gname,
          **{"class": "visual"},
          mesh=mname,
          material=matname,
      )

    # 3. Child body: crankset
    b_crank = ET.SubElement(
        b_frame,
        "body",
        name=n.crankset_local,
        pos=self._fmt(g.bottom_bracket_pos),
    )
    ET.SubElement(
        b_crank,
        "joint",
        name=n.crankset_hinge_local,
        type="hinge",
        axis="0 1 0",
        damping="0.04",
        armature="0.006",
    )
    ET.SubElement(
        b_crank,
        "geom",
        name="crankset_chrome_geom",
        **{"class": "visual"},
        mesh="crankset_chrome_vis",
        material="polished_chrome_mat",
    )
    ET.SubElement(
        b_crank,
        "geom",
        name="crankset_chainring_col",
        **{"class": "collision"},
        type="cylinder",
        pos=f"0 {p.chainring_y:.3f} 0",
        quat="0.707107 0.707107 0 0",
        size=f"{p.chainring_r:.3f} 0.006",
        mass="0.540",
        rgba="0.95 0.55 0.15 0.45",
    )
    ET.SubElement(
        b_crank,
        "geom",
        name="crankset_left_arm_col",
        **{"class": "collision"},
        type="capsule",
        fromto=f"0 0.068 0 {g.crank_length_m:.3f} 0.095 0",
        size="0.012",
        mass="0.180",
        rgba="0.95 0.55 0.15 0.45",
    )
    ET.SubElement(
        b_crank,
        "geom",
        name="crankset_right_arm_col",
        **{"class": "collision"},
        type="capsule",
        fromto=f"0 -0.082 0 {-g.crank_length_m:.3f} -0.095 0",
        size="0.012",
        mass="0.180",
        rgba="0.95 0.55 0.15 0.45",
    )

    # 4 & 5. Pedals: left_pedal and right_pedal
    pedal_specs = (
        (
            n.left_pedal_local,
            n.left_pedal_hinge_local,
            n.left_pedal_site_local,
            (g.crank_length_m, g.pedal_half_track_y_m, 0.0),
            "left_pedal",
        ),
        (
            n.right_pedal_local,
            n.right_pedal_hinge_local,
            n.right_pedal_site_local,
            (-g.crank_length_m, -g.pedal_half_track_y_m, 0.0),
            "right_pedal",
        ),
    )
    for b_name, j_name, s_name, b_pos, pref in pedal_specs:
      b_ped = ET.SubElement(b_crank, "body", name=b_name, pos=self._fmt(b_pos))
      ET.SubElement(
          b_ped,
          "joint",
          name=j_name,
          type="hinge",
          axis="0 1 0",
          damping="0.03",
          armature="0.001",
      )
      ET.SubElement(
          b_ped,
          "site",
          name=s_name,
          group="4",
          type="box",
          pos="0 0 0.015",
          size="0.045 0.035 0.004",
          rgba="0.95 0.25 0.25 0.35",
      )
      ET.SubElement(
          b_ped,
          "geom",
          name=f"{pref}_chrome_geom",
          **{"class": "visual"},
          mesh=f"{pref}_chrome_vis",
          material="polished_chrome_mat",
      )
      ET.SubElement(
          b_ped,
          "geom",
          name=f"{pref}_rubber_geom",
          **{"class": "visual"},
          mesh=f"{pref}_rubber_vis",
          material="dark_rubber_mat",
      )
      ET.SubElement(
          b_ped,
          "geom",
          name=f"{pref}_reflector_geom",
          **{"class": "visual"},
          mesh=f"{pref}_reflector_vis",
          material="amber_reflector_mat",
      )
      ET.SubElement(
          b_ped,
          "geom",
          name=f"{pref}_col",
          **{"class": "collision"},
          type="box",
          pos="0 0 0",
          size=(
              f"{0.5 * p.pedal_len_x:.4f} {0.5 * p.pedal_width_y:.4f}"
              f" {0.5 * p.pedal_thick_z:.4f}"
          ),
          friction="1.0 0.02 0.005",
          mass="0.250",
          rgba="0.90 0.80 0.15 0.50",
      )

    # 6. Child body: fork_handlebar
    b_fork = ET.SubElement(
        b_frame,
        "body",
        name=n.fork_handlebar_local,
        pos=self._fmt(g.head_tube_pos),
    )
    ET.SubElement(
        b_fork,
        "joint",
        name=n.steering_hinge_local,
        type="hinge",
        axis=f"{sx:.8f} {sy:.0f} {sz:.8f}",
        range="-0.78 0.78",
        damping="0.15",
        armature="0.015",
    )

    # Exact local site coordinates (= world - head_tube_pos)
    left_grip_l = tuple(
        g.grip_pos_left[k] - g.head_tube_pos[k] for k in range(3)
    )
    right_grip_l = tuple(
        g.grip_pos_right[k] - g.head_tube_pos[k] for k in range(3)
    )
    basket_c_l = tuple(
        g.basket_center_pos[k] - g.head_tube_pos[k] for k in range(3)
    )
    ET.SubElement(
        b_fork,
        "site",
        name=n.left_grip_site_local,
        group="4",
        type="sphere",
        pos=self._fmt(left_grip_l),
        size="0.016",
        rgba="0.95 0.25 0.25 0.38",
    )
    ET.SubElement(
        b_fork,
        "site",
        name=n.right_grip_site_local,
        group="4",
        type="sphere",
        pos=self._fmt(right_grip_l),
        size="0.016",
        rgba="0.95 0.25 0.25 0.38",
    )
    ET.SubElement(
        b_fork,
        "site",
        name=n.basket_center_site_local,
        group="4",
        type="box",
        pos=self._fmt(basket_c_l),
        size=self._fmt(tuple(0.5 * v for v in g.basket_inner_size)),
        rgba="0.15 0.80 0.85 0.25",
    )
    ET.SubElement(
        b_fork,
        "site",
        name=n.bell_site_local,
        group="4",
        type="sphere",
        pos=self._fmt(p.bell_local_pos),
        size="0.015",
        rgba="0.95 0.75 0.15 0.40",
    )
    ET.SubElement(
        b_fork,
        "site",
        name=n.headlamp_site_local,
        group="4",
        type="sphere",
        pos=self._fmt(p.headlamp_site_local),
        size="0.015",
        rgba="0.95 0.95 0.40 0.40",
    )

    for gname, mname, matname in (
        ("fork_enamel_geom", "fork_enamel_vis", "seafoam_enamel_mat"),
        ("fork_chrome_geom", "fork_chrome_vis", "polished_chrome_mat"),
        (
            "fork_grips_leather_geom",
            "fork_grips_leather_vis",
            "grip_leather_mat",
        ),
        (
            "fork_wicker_basket_geom",
            "fork_wicker_basket_vis",
            "honey_wicker_mat",
        ),
        ("fork_brass_geom", "fork_brass_vis", "polished_brass_mat"),
        (
            "fork_headlamp_lens_geom",
            "fork_headlamp_lens_vis",
            "headlamp_lens_mat",
        ),
    ):
      ET.SubElement(
          b_fork,
          "geom",
          name=gname,
          **{"class": "visual"},
          mesh=mname,
          material=matname,
      )

    # Fork & handlebar colliders + 5-wall HOLLOW open-top basket collider (total = 2.50 kg)
    crown_l = (p.fork_crown_s * sx, 0.0, p.fork_crown_s * sz)
    front_axle_l = tuple(
        g.front_axle_pos[k] - g.head_tube_pos[k] for k in range(3)
    )
    fork_capsules = (
        ("fork_crown_stem_col", crown_l, (-0.048, 0.0, 0.215), 0.020, 0.45),
        (
            "fork_blade_left_col",
            (crown_l[0], p.fork_half_width_m, crown_l[2]),
            (front_axle_l[0], p.fork_half_width_m, front_axle_l[2]),
            0.016,
            0.30,
        ),
        (
            "fork_blade_right_col",
            (crown_l[0], -p.fork_half_width_m, crown_l[2]),
            (front_axle_l[0], -p.fork_half_width_m, front_axle_l[2]),
            0.016,
            0.30,
        ),
        (
            "handlebar_left_inner_col",
            (-0.048, 0.0, 0.215),
            (-0.140, 0.165, 0.232),
            0.015,
            0.14,
        ),
        (
            "handlebar_left_grip_col",
            (-0.140, 0.165, 0.232),
            (-0.285, 0.322, 0.236),
            0.018,
            0.14,
        ),
        (
            "handlebar_right_inner_col",
            (-0.048, 0.0, 0.215),
            (-0.140, -0.165, 0.232),
            0.015,
            0.14,
        ),
        (
            "handlebar_right_grip_col",
            (-0.140, -0.165, 0.232),
            (-0.285, -0.322, 0.236),
            0.018,
            0.14,
        ),
    )
    for cname, p0, p1, rad, mass in fork_capsules:
      ET.SubElement(
          b_fork,
          "geom",
          name=cname,
          **{"class": "collision"},
          type="capsule",
          fromto=self._fmt((*p0, *p1)),
          size=f"{rad:.4f}",
          mass=f"{mass:.3f}",
          rgba="0.95 0.55 0.15 0.45",
      )
    ET.SubElement(
        b_fork,
        "geom",
        name="headlamp_col",
        **{"class": "collision"},
        type="capsule",
        fromto=self._fmt((
            p.headlamp_visual_local[0] - 0.032,
            0.0,
            p.headlamp_visual_local[2],
            p.headlamp_visual_local[0] + 0.032,
            0.0,
            p.headlamp_visual_local[2],
        )),
        size="0.028",
        mass="0.140",
        rgba="0.95 0.55 0.15 0.45",
    )

    # Genuine 5-wall HOLLOW basket collider (inner cavity = 0.190 x 0.270 x 0.172 m >= 0.165 m)
    bx, by, bz = basket_c_l
    in_hx = 0.5 * g.basket_inner_size[0]  # 0.095
    in_hy = 0.5 * g.basket_inner_size[1]  # 0.135
    wt = p.basket_wall_t  # 0.014
    half_wt = 0.5 * wt
    z_bot_l = bz - 0.0965  # -0.0115
    z_floor_top_l = z_bot_l + p.basket_floor_t  # +0.0025
    z_wall_top_l = z_bot_l + p.basket_outer_h  # +0.1745
    wall_cz = 0.5 * (z_bot_l + z_wall_top_l)
    wall_hz = 0.5 * (z_wall_top_l - z_bot_l)

    basket_walls = (
        (
            "basket_bottom_col",
            (bx, by, 0.5 * (z_bot_l + z_floor_top_l)),
            (in_hx + wt, in_hy + wt, 0.5 * p.basket_floor_t),
            0.230,
        ),
        (
            "basket_wall_front_col",
            (bx + in_hx + half_wt, by, wall_cz),
            (half_wt, in_hy + wt, wall_hz),
            0.140,
        ),
        (
            "basket_wall_back_col",
            (bx - in_hx - half_wt, by, wall_cz),
            (half_wt, in_hy + wt, wall_hz),
            0.140,
        ),
        (
            "basket_wall_left_col",
            (bx, by + in_hy + half_wt, wall_cz),
            (in_hx + wt, half_wt, wall_hz),
            0.120,
        ),
        (
            "basket_wall_right_col",
            (bx, by - in_hy - half_wt, wall_cz),
            (in_hx + wt, half_wt, wall_hz),
            0.120,
        ),
    )
    for wname, wpos, wsize, wmass in basket_walls:
      ET.SubElement(
          b_fork,
          "geom",
          name=wname,
          **{"class": "collision"},
          type="box",
          pos=self._fmt(wpos),
          size=self._fmt(wsize),
          friction="0.85 0.02 0.005",
          mass=f"{wmass:.3f}",
          rgba="0.25 0.55 0.90 0.45",
      )

    # 7. Child body of fork_handlebar: bell_hammer
    b_bell = ET.SubElement(
        b_fork,
        "body",
        name=n.bell_hammer_local,
        pos=self._fmt(p.bell_hammer_local_pos),
    )
    ET.SubElement(
        b_bell,
        "joint",
        name=n.bell_hammer_hinge_local,
        type="hinge",
        axis="0 0 1",
        range="-0.5 0.5",
        stiffness="0.5",
        damping="0.02",
    )
    ET.SubElement(
        b_bell,
        "geom",
        name="bell_hammer_brass_geom",
        **{"class": "visual"},
        mesh="bell_hammer_brass_vis",
        material="polished_brass_mat",
    )
    ET.SubElement(
        b_bell,
        "geom",
        name="bell_hammer_col",
        **{"class": "collision"},
        type="capsule",
        fromto="0 0 0 -0.024 0.012 0",
        size="0.006",
        mass="0.030",
        rgba="0.95 0.55 0.15 0.55",
    )

    # 8. Child body of fork_handlebar: front_wheel
    b_fw = ET.SubElement(
        b_fork, "body", name=n.front_wheel_local, pos=self._fmt(front_axle_l)
    )
    ET.SubElement(
        b_fw,
        "joint",
        name=n.front_wheel_hinge_local,
        type="hinge",
        axis="0 1 0",
        damping="0.02",
        armature="0.008",
    )
    ET.SubElement(
        b_fw,
        "geom",
        name="front_tire_col",
        **{"class": "collision"},
        type="ellipsoid",
        size=f"{p.wheel_r:.3f} {p.tire_tube_r:.3f} {p.wheel_r:.3f}",
        condim="6",
        friction="1.15 0.025 0.0015",
        solref="0.004 1",
        solimp="0.95 0.99 0.001",
        mass="2.000",
        rgba="0.20 0.75 0.35 0.45",
    )
    for gname, mname, matname in (
        ("front_tire_geom", "front_tire_vis", "whitewall_tire_mat"),
        (
            "front_wheel_chrome_geom",
            "front_wheel_chrome_vis",
            "polished_chrome_mat",
        ),
        (
            "front_wheel_brass_geom",
            "front_wheel_brass_vis",
            "polished_brass_mat",
        ),
    ):
      ET.SubElement(
          b_fw,
          "geom",
          name=gname,
          **{"class": "visual"},
          mesh=mname,
          material=matname,
      )

    # Contact exclusions: exclude ALL internal bicycle body pairs (28 pairs)
    contact = ET.SubElement(root, "contact")
    all_bodies = (
        n.bicycle_frame_local,
        n.rear_wheel_local,
        n.crankset_local,
        n.left_pedal_local,
        n.right_pedal_local,
        n.fork_handlebar_local,
        n.bell_hammer_local,
        n.front_wheel_local,
    )
    for i in range(len(all_bodies)):
      for j in range(i + 1, len(all_bodies)):
        b1, b2 = all_bodies[i], all_bodies[j]
        ET.SubElement(
            contact,
            "exclude",
            name=f"excl_{b1}_{b2}",
            body1=b1,
            body2=b2,
        )

    ET.indent(root, space="  ")
    os.makedirs(os.path.dirname(os.path.abspath(out_xml_path)), exist_ok=True)
    xml_str = ET.tostring(root, encoding="unicode")
    with open(out_xml_path, "w", encoding="utf-8") as f:
      f.write(xml_str + "\n")
    return out_xml_path


class BicycleAssetBuilder:
  """Builds and exports the standalone sculptural `coastal_bicycle` MuJoCo asset."""

  def __init__(
      self,
      out_dir: str,
      *,
      blend_out_path: str | None = None,
      geom: BicycleGeometry | None = None,
      names: EntityNames | None = None,
      params: BicycleParameters | None = None,
  ) -> None:
    self._out_dir = os.path.abspath(out_dir)
    self._meshes_dir = os.path.join(self._out_dir, "meshes")
    self._textures_dir = os.path.join(self._out_dir, "textures")
    self._blend_out_path = (
        os.path.abspath(blend_out_path) if blend_out_path else None
    )
    self._geom = geom or BicycleGeometry()
    self._names = names or EntityNames()
    self._p = params or BicycleParameters()
    self._tex_synth = HeroPbrTextureSynthesizer()
    self._xml_writer = BicycleMjcfWriter(self._geom, self._names, self._p)
    self._objs: dict[str, bpy.types.Object] = {}
    self._body_origins: dict[str, tuple[float, float, float]] = {}

  def _create_mesh_object(
      self,
      name: str,
      bm: bmesh.types.BMesh,
      body_pos: tuple[float, float, float],
  ) -> bpy.types.Object:
    """Finalizes normals on `bm`, registers a scene Object, and tracks its body origin."""
    bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=1e-6)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    mesh_data = bpy.data.meshes.new(name)
    bm.to_mesh(mesh_data)
    bm.free()
    mesh_data.update()
    obj = bpy.data.objects.new(name, mesh_data)
    bpy.context.scene.collection.objects.link(obj)
    self._objs[name] = obj
    self._body_origins[name] = body_pos
    return obj

  def _build_frame_parts(self) -> None:
    """Constructs seafoam cantilever frame, chrome trim, sprung saddle, rack, chain, reflector."""
    g = self._geom
    p = self._p
    sx, sy, sz = g.steering_axis
    hx, hy, hz = g.head_tube_pos
    rx, ry, rz = g.rear_axle_pos
    bx, by, bz = g.bottom_bracket_pos
    stx, sty, stz = g.seat_tube_top_pos

    # 1. Seafoam-turquoise enamel frame tubes + hockey-stick chain guard
    bm_enamel = bmesh.new()
    # Head tube
    ht_bot = (hx + p.head_tube_s_min * sx, 0.0, hz + p.head_tube_s_min * sz)
    ht_top = (hx + p.head_tube_s_max * sx, 0.0, hz + p.head_tube_s_max * sz)
    MeshPrimitiveFactory.add_cylinder_between(
        bm_enamel, ht_bot, ht_top, p.head_tube_r, n_sides=24
    )

    # Curved beach-cruiser top tube
    MeshPrimitiveFactory.add_swept_tube(
        bm_enamel,
        [
            (0.422, 0.0, 0.828, 0.0165),
            (0.260, 0.0, 0.830, 0.0165),
            (0.055, 0.0, 0.794, 0.0160),
            (-0.158, 0.0, 0.746, 0.0160),
        ],
        n_sides=16,
        samples_per_seg=8,
    )

    # Iconic twin sweeping cantilever cruiser bars (sweeping from head tube past seat tube to dropouts)
    for side in (-1.0, 1.0):
      MeshPrimitiveFactory.add_swept_tube(
          bm_enamel,
          [
              (0.440, side * 0.004, 0.774, 0.0105),
              (0.255, side * 0.011, 0.742, 0.0105),
              (0.048, side * 0.019, 0.678, 0.0102),
              (-0.116, side * 0.025, 0.618, 0.0100),
              (-0.295, side * 0.050, 0.502, 0.0098),
              (rx, side * p.rear_dropout_half_y, rz, 0.0095),
          ],
          n_sides=12,
          samples_per_seg=7,
      )

    # Curved cruiser down tube (generous 40+ mm clearance from front fender!)
    MeshPrimitiveFactory.add_swept_tube(
        bm_enamel,
        [
            (0.460, 0.0, 0.724, 0.0195),
            (0.310, 0.0, 0.562, 0.0195),
            (0.155, 0.0, 0.412, 0.0195),
            (bx, by, bz, 0.0195),
        ],
        n_sides=18,
        samples_per_seg=8,
    )

    # Seat tube + bottom bracket shell
    MeshPrimitiveFactory.add_cylinder_between(
        bm_enamel, (bx, by, bz), (stx, sty, stz), 0.0165, n_sides=20
    )
    MeshPrimitiveFactory.add_cylinder_between(
        bm_enamel,
        (bx, -p.bb_shell_half_y, bz),
        (bx, p.bb_shell_half_y, bz),
        p.bb_shell_r,
        n_sides=24,
    )

    # Upper seatstays + brake bridge + twin chainstays + rear dropouts
    for side in (-1.0, 1.0):
      MeshPrimitiveFactory.add_swept_tube(
          bm_enamel,
          [
              (-0.158, side * 0.015, 0.748, 0.0095),
              (-0.295, side * 0.049, 0.592, 0.0095),
              (rx, side * p.rear_dropout_half_y, rz, 0.0090),
          ],
          n_sides=12,
          samples_per_seg=7,
      )
      MeshPrimitiveFactory.add_swept_tube(
          bm_enamel,
          [
              (bx, side * 0.022, bz, 0.0115),
              (-0.125, side * 0.052, 0.314, 0.0110),
              (-0.305, side * 0.059, 0.326, 0.0105),
              (rx, side * p.rear_dropout_half_y, rz, 0.0095),
          ],
          n_sides=12,
          samples_per_seg=6,
      )
      # Rear dropout plate
      MeshPrimitiveFactory.add_box(
          bm_enamel,
          (rx, side * p.rear_dropout_half_y, rz),
          (0.024, 0.0045, 0.018),
          bevel_m=0.003,
      )
    MeshPrimitiveFactory.add_cylinder_between(
        bm_enamel,
        (-0.275, -0.046, 0.625),
        (-0.275, 0.046, 0.625),
        0.0065,
        n_sides=12,
    )
    MeshPrimitiveFactory.add_cylinder_between(
        bm_enamel,
        (-0.095, -0.045, 0.312),
        (-0.095, 0.045, 0.312),
        0.0065,
        n_sides=12,
    )

    # Classic Vintage Seafoam Hockey-Stick Chain Guard (on -Y drivetrain side, clearing right crank!)
    self._add_chain_guard_geometry(bm_enamel)
    self._create_mesh_object("frame_enamel_vis", bm_enamel, (0.0, 0.0, 0.0))

    # 2. Polished chrome frame components: headset, seatpost, springs, rear fender, cargo rack
    bm_chrome = bmesh.new()
    # Upper & lower stepped headset cups
    MeshPrimitiveFactory.add_lathe(
        bm_chrome,
        ht_top,
        (sx, sy, sz),
        [
            (-0.004, p.head_tube_r * 1.18),
            (0.004, p.head_tube_r * 1.25),
            (0.011, p.head_tube_r * 1.08),
            (0.018, p.head_tube_r * 0.96),
        ],
        n_sides=24,
    )
    MeshPrimitiveFactory.add_lathe(
        bm_chrome,
        ht_bot,
        (sx, sy, sz),
        [
            (-0.014, p.head_tube_r * 1.12),
            (-0.005, p.head_tube_r * 1.24),
            (0.004, p.head_tube_r * 1.16),
        ],
        n_sides=24,
    )
    # Chrome seatpost clamp collar + seatpost
    st_dir = mathutils.Vector((stx - bx, 0.0, stz - bz)).normalized()
    MeshPrimitiveFactory.add_lathe(
        bm_chrome,
        (stx, sty, stz),
        tuple(st_dir),
        [(-0.012, 0.0205), (0.000, 0.0215), (0.010, 0.0205)],
        n_sides=22,
    )
    sp_top = mathutils.Vector((stx, sty, stz)) + st_dir * 0.052
    MeshPrimitiveFactory.add_cylinder_between(
        bm_chrome, (stx, sty, stz), tuple(sp_top), 0.0128, n_sides=18
    )
    # Saddle undercarriage rails & twin 3D helical chrome coil springs
    MeshPrimitiveFactory.add_box(
        bm_chrome, (-0.188, 0.0, 0.822), (0.020, 0.024, 0.012), bevel_m=0.003
    )
    for side in (-1.0, 1.0):
      MeshPrimitiveFactory.add_swept_tube(
          bm_chrome,
          [
              (-0.095, side * 0.012, 0.826, 0.0042),
              (-0.188, side * 0.024, 0.816, 0.0042),
              (-0.275, side * 0.062, 0.774, 0.0042),
          ],
          n_sides=10,
          samples_per_seg=6,
      )
      MeshPrimitiveFactory.add_helical_spring(
          bm_chrome,
          (-0.275, side * 0.062, 0.774),
          height=0.058,
          r_bottom=0.0175,
          r_top=0.0145,
          wire_r=0.0032,
          turns=5.5,
          pts_per_turn=14,
      )
      # Bottom and top spring cup washers seating cleanly against rails and saddle pan
      MeshPrimitiveFactory.add_cylinder_between(
          bm_chrome,
          (-0.275, side * 0.062, 0.768),
          (-0.275, side * 0.062, 0.775),
          0.019,
          n_sides=16,
      )
      MeshPrimitiveFactory.add_cylinder_between(
          bm_chrome,
          (-0.275, side * 0.062, 0.830),
          (-0.275, side * 0.062, 0.838),
          0.016,
          n_sides=16,
      )
    MeshPrimitiveFactory.add_cylinder_between(
        bm_chrome,
        (-0.275, -0.062, 0.774),
        (-0.275, 0.062, 0.774),
        0.0045,
        n_sides=10,
    )
    MeshPrimitiveFactory.add_cylinder_between(
        bm_chrome,
        (-0.275, -0.062, 0.834),
        (-0.275, 0.062, 0.834),
        0.0045,
        n_sides=10,
    )

    # Sweeping curved chrome rear mudguard fender (18 mm clearance over 0.340 m tire)
    fender_r_in = p.wheel_r + p.fender_clearance_m  # 0.358 m
    MeshPrimitiveFactory.add_arched_fender(
        bm_chrome,
        g.rear_axle_pos,
        r_inner=fender_r_in,
        thick=p.fender_thick_m,
        half_w=p.fender_half_w,
        skirt_drop=p.fender_skirt_m,
        angle_start_deg=-6.0,
        angle_end_deg=196.0,
        n_arc=48,
        n_arch=10,
        flare_rear_tip=True,
    )
    # Rear fender V-stays
    for side in (-1.0, 1.0):
      for stay_deg in (152.0, 188.0):
        a = math.radians(stay_deg)
        tip = (
            rx + (fender_r_in + 0.002) * math.cos(a),
            side * (p.fender_half_w - 0.002),
            rz + (fender_r_in + 0.002) * math.sin(a),
        )
        MeshPrimitiveFactory.add_cylinder_between(
            bm_chrome,
            (rx, side * p.rear_dropout_half_y, rz),
            tip,
            0.0032,
            n_sides=8,
        )

    # Chrome rear cargo rack floating cleanly over rear fender (z = 0.736 m)
    z_rack = 0.736
    x_r0, x_r1 = -0.805, -0.355
    y_rh = 0.075
    rack_loop = [
        (x_r0, -y_rh, z_rack, 0.0058),
        (x_r1, -y_rh, z_rack, 0.0058),
        (x_r1, y_rh, z_rack, 0.0058),
        (x_r0, y_rh, z_rack, 0.0058),
    ]
    for k in range(4):
      a_pt = rack_loop[k]
      b_pt = rack_loop[(k + 1) % 4]
      MeshPrimitiveFactory.add_cylinder_between(
          bm_chrome, a_pt[:3], b_pt[:3], 0.0058, n_sides=10
      )
    # Upturned front cargo stop rail
    MeshPrimitiveFactory.add_swept_tube(
        bm_chrome,
        [
            (x_r1, -y_rh, z_rack, 0.0052),
            (x_r1, -y_rh * 0.92, z_rack + 0.028, 0.0052),
            (x_r1, y_rh * 0.92, z_rack + 0.028, 0.0052),
            (x_r1, y_rh, z_rack, 0.0052),
        ],
        n_sides=10,
        samples_per_seg=4,
    )
    # Longitudinal & transverse rack bars
    for frac in (0.20, 0.40, 0.60, 0.80):
      xb = x_r0 + frac * (x_r1 - x_r0)
      MeshPrimitiveFactory.add_cylinder_between(
          bm_chrome, (xb, -y_rh, z_rack), (xb, y_rh, z_rack), 0.0042, n_sides=8
      )
    for y_in in (-0.032, 0.032):
      MeshPrimitiveFactory.add_cylinder_between(
          bm_chrome,
          (x_r0, y_in, z_rack),
          (x_r1, y_in, z_rack),
          0.0042,
          n_sides=8,
      )
    # Support legs from rack to rear dropouts and seatstays
    for side in (-1.0, 1.0):
      MeshPrimitiveFactory.add_cylinder_between(
          bm_chrome,
          (-0.735, side * y_rh, z_rack),
          (rx, side * (p.rear_dropout_half_y + 0.004), rz),
          0.0052,
          n_sides=10,
      )
      MeshPrimitiveFactory.add_cylinder_between(
          bm_chrome,
          (-0.560, side * y_rh, z_rack),
          (rx, side * (p.rear_dropout_half_y + 0.004), rz),
          0.0046,
          n_sides=10,
      )
      MeshPrimitiveFactory.add_cylinder_between(
          bm_chrome,
          (x_r1, side * (y_rh * 0.68), z_rack),
          (-0.232, side * 0.036, 0.675),
          0.0045,
          n_sides=8,
      )

    # Rear reflector chrome bezel housing at rear fender tail (166 deg)
    ref_ang = math.radians(166.0)
    ref_base = (
        rx + (fender_r_in + 0.006) * math.cos(ref_ang),
        0.0,
        rz + (fender_r_in + 0.006) * math.sin(ref_ang),
    )
    MeshPrimitiveFactory.add_lathe(
        bm_chrome,
        ref_base,
        (-1.0, 0.0, 0.14),
        [(0.000, 0.016), (0.012, 0.025), (0.021, 0.025), (0.022, 0.022)],
        n_sides=20,
    )
    # Chrome accent spear strip centered cleanly along seafoam hockey-stick chain guard
    MeshPrimitiveFactory.add_swept_tube(
        bm_chrome,
        [
            (0.088, -0.0745, 0.346, 0.0032),
            (-0.145, -0.0745, 0.366, 0.0028),
            (-0.428, -0.0745, 0.368, 0.0020),
        ],
        n_sides=8,
        samples_per_seg=4,
    )
    self._create_mesh_object("frame_chrome_vis", bm_chrome, (0.0, 0.0, 0.0))

    # 3. Stitched warm-tan leather sprung cruiser saddle
    bm_saddle = bmesh.new()
    MeshPrimitiveFactory.add_cruiser_saddle(bm_saddle, p.saddle_center)
    self._create_mesh_object(
        "frame_saddle_leather_vis", bm_saddle, (0.0, 0.0, 0.0)
    )

    # 4. Brass saddle rivets + vintage brass headbadge
    bm_brass = bmesh.new()
    scx, _, scz = p.saddle_center
    for k in range(7):
      a = math.radians(-78.0 + 26.0 * float(k))
      rx_riv = scx - 0.114 - 0.020 * math.cos(a)
      ry_riv = 0.096 * math.sin(a)
      rz_riv = scz + 0.011
      MeshPrimitiveFactory.add_lathe(
          bm_brass,
          (rx_riv, ry_riv, rz_riv),
          (-math.cos(a), math.sin(a), 0.45),
          [(0.000, 0.0055), (0.0035, 0.0064), (0.0060, 0.0022)],
          n_sides=12,
      )
    # Vintage headbadge shield on front (+X) of head tube
    hb_pos = (hx + 0.0195 * sz, 0.0, hz - 0.0195 * sx)
    MeshPrimitiveFactory.add_box(
        bm_brass,
        hb_pos,
        (0.003, 0.011, 0.024),
        bevel_m=0.0015,
        rot_euler=(0.0, math.radians(-20.0), 0.0),
    )
    self._create_mesh_object("frame_brass_vis", bm_brass, (0.0, 0.0, 0.0))

    # 5. Tensioned roller chain run between chainring and rear cassette
    bm_chain = bmesh.new()
    MeshPrimitiveFactory.add_roller_chain(
        bm_chain,
        front_center=(bx, p.chainring_y, bz),
        front_r=p.chainring_r,
        rear_center=(rx, -0.048, rz),
        rear_r=0.036,
        n_links=64,
    )
    self._create_mesh_object("frame_chain_vis", bm_chain, (0.0, 0.0, 0.0))

    # 6. Red ruby rear reflector lens
    bm_ref = bmesh.new()
    MeshPrimitiveFactory.add_lathe(
        bm_ref,
        (ref_base[0] - 0.019, 0.0, ref_base[2] + 0.003),
        (-1.0, 0.0, 0.14),
        [(0.000, 0.0215), (0.004, 0.0210), (0.008, 0.0140), (0.009, 0.0030)],
        n_sides=20,
    )
    self._create_mesh_object("frame_reflector_vis", bm_ref, (0.0, 0.0, 0.0))

  def _add_chain_guard_geometry(self, bm: bmesh.types.BMesh) -> None:
    """Adds a watertight convex-quad-strip seafoam vintage hockey-stick chain guard."""
    # Paired upper/lower stations along X from rear cog (-0.452) forward to chainring nose (+0.106),
    # revealing the gleaming lower toothed half of the 40-tooth chrome chainring.
    y_out = -0.072
    y_in = -0.047
    t = 0.0034
    stations = [
        (-0.452, 0.382, 0.356),
        (-0.390, 0.388, 0.354),
        (-0.315, 0.394, 0.352),
        (-0.235, 0.400, 0.350),
        (-0.155, 0.406, 0.346),
        (-0.088, 0.412, 0.336),
        (-0.045, 0.416, 0.324),
        (0.000, 0.418, 0.316),
        (0.042, 0.412, 0.314),
        (0.076, 0.396, 0.314),
        (0.098, 0.372, 0.316),
        (0.107, 0.346, 0.318),
        (0.105, 0.326, 0.319),
    ]

    # Build clean closed quad-strip outer side plate (zero concave fan artifacts!)
    n_s = len(stations)
    v_top_o = [bm.verts.new((sx_p, y_out, zt)) for sx_p, zt, _ in stations]
    v_bot_o = [bm.verts.new((sx_p, y_out, zb)) for sx_p, _, zb in stations]
    v_top_i = [bm.verts.new((sx_p, y_out + t, zt)) for sx_p, zt, _ in stations]
    v_bot_i = [bm.verts.new((sx_p, y_out + t, zb)) for sx_p, _, zb in stations]

    for i in range(n_s - 1):
      bm.faces.new((v_bot_o[i], v_bot_o[i + 1], v_top_o[i + 1], v_top_o[i]))
      bm.faces.new((v_top_i[i], v_top_i[i + 1], v_bot_i[i + 1], v_bot_i[i]))
      bm.faces.new((v_top_o[i], v_top_o[i + 1], v_top_i[i + 1], v_top_i[i]))
      bm.faces.new((v_bot_i[i], v_bot_i[i + 1], v_bot_o[i + 1], v_bot_o[i]))
    # Watertight end caps at rear tail & front nose
    bm.faces.new((v_bot_i[0], v_bot_o[0], v_top_o[0], v_top_i[0]))
    bm.faces.new((v_bot_o[-1], v_bot_i[-1], v_top_i[-1], v_top_o[-1]))

    # Top curved shroud lip shielding the upper chain from y_out to y_in
    v_sh_o_t = [bm.verts.new((sx_p, y_out, zt)) for sx_p, zt, _ in stations]
    v_sh_i_t = [bm.verts.new((sx_p, y_in, zt)) for sx_p, zt, _ in stations]
    v_sh_o_b = [bm.verts.new((sx_p, y_out, zt - t)) for sx_p, zt, _ in stations]
    v_sh_i_b = [bm.verts.new((sx_p, y_in, zt - t)) for sx_p, zt, _ in stations]
    for i in range(n_s - 1):
      bm.faces.new((v_sh_o_t[i], v_sh_o_t[i + 1], v_sh_i_t[i + 1], v_sh_i_t[i]))
      bm.faces.new((v_sh_i_b[i], v_sh_i_b[i + 1], v_sh_o_b[i + 1], v_sh_o_b[i]))
      bm.faces.new((v_sh_i_t[i], v_sh_i_t[i + 1], v_sh_i_b[i + 1], v_sh_i_b[i]))
      bm.faces.new((v_sh_o_b[i], v_sh_o_b[i + 1], v_sh_o_t[i + 1], v_sh_o_t[i]))
    bm.faces.new((v_sh_o_b[0], v_sh_o_t[0], v_sh_i_t[0], v_sh_i_b[0]))
    bm.faces.new((v_sh_i_b[-1], v_sh_i_t[-1], v_sh_o_t[-1], v_sh_o_b[-1]))

  def _build_wheel_assembly(
      self,
      prefix: str,
      axle_world: tuple[float, float, float],
      hub_half_w: float,
      *,
      include_cassette: bool = False,
  ) -> None:
    """Constructs whitewall tire, chrome rim, 24 crossed spokes, hub, brass nipples & cassette."""
    p = self._p
    ax, ay, az = axle_world

    # 1. Whitewall rubber tire with exact torus UVs
    bm_tire = bmesh.new()
    MeshPrimitiveFactory.add_whitewall_tire(
        bm_tire,
        axle_world,
        r_major=p.rim_r,
        r_tube=p.tire_tube_r,
        n_theta=64,
        n_phi=24,
    )
    self._create_mesh_object(f"{prefix}_tire_vis", bm_tire, axle_world)

    # 2. Chrome rim, 24 2-cross spokes, lathed hub barrel & axle nuts
    bm_chrome = bmesh.new()
    MeshPrimitiveFactory.add_chrome_rim(
        bm_chrome,
        axle_world,
        r_outer=p.rim_r,
        r_inner=p.rim_r - 0.017,
        half_w=0.019,
        n_theta=64,
    )
    flange_y = 0.028
    flange_r = 0.028
    # Lathed hub shell + spoke flanges + axle nuts
    MeshPrimitiveFactory.add_lathe(
        bm_chrome,
        axle_world,
        (0.0, 1.0, 0.0),
        [
            (-hub_half_w - 0.008, 0.009),
            (-hub_half_w + 0.002, 0.011),
            (-flange_y - 0.004, 0.015),
            (-flange_y, flange_r + 0.002),
            (-flange_y + 0.004, 0.016),
            (0.0, 0.0145),
            (flange_y - 0.004, 0.016),
            (flange_y, flange_r + 0.002),
            (flange_y + 0.004, 0.015),
            (hub_half_w - 0.002, 0.011),
            (hub_half_w + 0.008, 0.009),
        ],
        n_sides=20,
    )

    # 24 crossed thin metallic spokes + 24 brass nipples + brass valve stem
    bm_brass = bmesh.new()
    n_spokes = p.spoke_count_per_wheel
    r_spoke_rim = p.rim_r - 0.015
    for k in range(n_spokes):
      side = 1.0 if (k % 2 == 0) else -1.0
      ang_rim = 2.0 * math.pi * float(k) / float(n_spokes)
      # 2-cross alternating leading/trailing tangent lacing
      cross_sign = 1.0 if ((k // 2) % 2 == 0) else -1.0
      ang_hub = ang_rim + cross_sign * math.radians(52.0)
      p_hub = (
          ax + flange_r * math.cos(ang_hub),
          ay + side * flange_y,
          az + flange_r * math.sin(ang_hub),
      )
      p_rim = (
          ax + r_spoke_rim * math.cos(ang_rim),
          ay + side * 0.0025,
          az + r_spoke_rim * math.sin(ang_rim),
      )
      MeshPrimitiveFactory.add_cylinder_between(
          bm_chrome, p_hub, p_rim, p.spoke_radius_m, n_sides=8
      )
      # Tiny brass spoke nipple at rim seat
      p_nip_in = (
          ax + (r_spoke_rim - 0.010) * math.cos(ang_rim),
          ay + side * 0.0025,
          az + (r_spoke_rim - 0.010) * math.sin(ang_rim),
      )
      MeshPrimitiveFactory.add_cylinder_between(
          bm_brass, p_nip_in, p_rim, 0.0027, n_sides=8
      )

    # Brass valve stem at bottom (-90 deg) pointing toward hub
    MeshPrimitiveFactory.add_cylinder_between(
        bm_brass,
        (ax, ay, az - (p.rim_r - 0.016)),
        (ax, ay, az - (p.rim_r - 0.044)),
        0.0038,
        n_sides=10,
    )
    self._create_mesh_object(
        f"{prefix}_wheel_chrome_vis", bm_chrome, axle_world
    )
    self._create_mesh_object(f"{prefix}_wheel_brass_vis", bm_brass, axle_world)

    if include_cassette:
      bm_cass = bmesh.new()
      cog_specs = (
          (-0.038, 0.042, 20),
          (-0.0425, 0.036, 18),
          (-0.047, 0.031, 16),
          (-0.0515, 0.026, 14),
          (-0.056, 0.021, 12),
      )
      for y_off, c_rad, n_t in cog_specs:
        MeshPrimitiveFactory.add_toothed_gear(
            bm_cass,
            (ax, ay + y_off, az),
            pitch_r=c_rad,
            tooth_h=0.0042,
            n_teeth=n_t,
            thickness=0.0028,
            bore_r=0.014,
            with_spokes=False,
        )
      MeshPrimitiveFactory.add_cylinder_between(
          bm_cass, (ax, ay - 0.034, az), (ax, ay - 0.058, az), 0.016, n_sides=16
      )
      self._create_mesh_object("rear_cassette_vis", bm_cass, axle_world)

  def _build_crankset_and_pedals(self) -> None:
    """Constructs toothed chrome chainring, opposed crank arms, and flat cruiser pedals."""
    g = self._geom
    p = self._p
    bx, by, bz = g.bottom_bracket_pos
    cl = g.crank_length_m

    bm_crank = bmesh.new()
    # Bottom bracket spindle
    MeshPrimitiveFactory.add_cylinder_between(
        bm_crank, (bx, -0.084, bz), (bx, 0.078, bz), 0.011, n_sides=16
    )
    # Iconic 5-arm toothed chrome chainring at y = -0.055 m
    MeshPrimitiveFactory.add_toothed_gear(
        bm_crank,
        (bx, p.chainring_y, bz),
        pitch_r=p.chainring_r,
        tooth_h=0.0065,
        n_teeth=40,
        thickness=0.0045,
        bore_r=0.018,
        with_spokes=True,
    )
    # Left crank arm: sweeps from (0, +0.072, 0.310) -> (+0.145, +0.095, 0.310) + pedal spindle
    MeshPrimitiveFactory.add_swept_tube(
        bm_crank,
        [
            (bx, 0.072, bz, 0.0145),
            (bx + 0.055, 0.084, bz, 0.0125),
            (bx + cl, 0.095, bz, 0.0110),
        ],
        n_sides=14,
        samples_per_seg=5,
        oval_ratio=0.65,
    )
    MeshPrimitiveFactory.add_cylinder_between(
        bm_crank,
        (bx + cl, 0.095, bz),
        (bx + cl, g.pedal_half_track_y_m + 0.036, bz),
        0.0065,
        n_sides=12,
    )

    # Right crank arm: 180 deg opposed, clears seafoam chain guard (y=-0.072) at y=-0.084 -> -0.095
    MeshPrimitiveFactory.add_swept_tube(
        bm_crank,
        [
            (bx, -0.082, bz, 0.0145),
            (bx - 0.055, -0.089, bz, 0.0125),
            (bx - cl, -0.095, bz, 0.0110),
        ],
        n_sides=14,
        samples_per_seg=5,
        oval_ratio=0.65,
    )
    MeshPrimitiveFactory.add_cylinder_between(
        bm_crank,
        (bx - cl, -0.095, bz),
        (bx - cl, -g.pedal_half_track_y_m - 0.036, bz),
        0.0065,
        n_sides=12,
    )
    self._create_mesh_object(
        "crankset_chrome_vis", bm_crank, g.bottom_bracket_pos
    )

    # Sculpted rubber-and-chrome flat cruiser platform pedals (left & right)
    for pref, p_world in (
        ("left_pedal", (bx + cl, g.pedal_half_track_y_m, bz)),
        ("right_pedal", (bx - cl, -g.pedal_half_track_y_m, bz)),
    ):
      px, py, pz = p_world
      bm_pc = bmesh.new()
      # Central chrome barrel + stamped inner/outer end-caps
      MeshPrimitiveFactory.add_cylinder_between(
          bm_pc, (px, py - 0.042, pz), (px, py + 0.042, pz), 0.0095, n_sides=14
      )
      for sy_end in (-0.040, 0.040):
        MeshPrimitiveFactory.add_box(
            bm_pc,
            (px, py + sy_end, pz),
            (0.051, 0.0028, 0.0105),
            bevel_m=0.0015,
        )
      self._create_mesh_object(f"{pref}_chrome_vis", bm_pc, p_world)

      # Twin chunky ribbed rubber cruiser pedal tread blocks
      bm_pr = bmesh.new()
      for sx_blk in (-0.031, 0.031):
        MeshPrimitiveFactory.add_box(
            bm_pr,
            (px + sx_blk, py, pz),
            (0.0205, 0.0375, 0.0118),
            bevel_m=0.0028,
        )
        # Raised rubber traction ribs on top & bottom
        for ry_rib in (-0.024, -0.008, 0.008, 0.024):
          MeshPrimitiveFactory.add_box(
              bm_pr,
              (px + sx_blk, py + ry_rib, pz),
              (0.0175, 0.0038, 0.0124),
              bevel_m=0.0008,
          )
      self._create_mesh_object(f"{pref}_rubber_vis", bm_pr, p_world)

      # Amber safety side reflectors on front & rear edges of pedal
      bm_pref = bmesh.new()
      for sx_ref in (-0.0525, 0.0525):
        MeshPrimitiveFactory.add_box(
            bm_pref,
            (px + sx_ref, py, pz),
            (0.0022, 0.024, 0.0055),
            bevel_m=0.0008,
        )
      self._create_mesh_object(f"{pref}_reflector_vis", bm_pref, p_world)

  def _build_fork_handlebar_and_bell(self) -> None:
    """Constructs curved fork, swept cruiser handlebars, grips, basket, headlamp, bell."""
    g = self._geom
    p = self._p
    sx, sy, sz = g.steering_axis
    hx, hy, hz = g.head_tube_pos
    fx, fy, fz = g.front_axle_pos

    def _to_w(lpt: Sequence[float]) -> tuple[float, float, float]:
      return (hx + float(lpt[0]), hy + float(lpt[1]), hz + float(lpt[2]))

    crown_l = (p.fork_crown_s * sx, 0.0, p.fork_crown_s * sz)
    crown_w = _to_w(crown_l)

    # 1. Seafoam enamel twin curved front fork blades (with graceful J-bend rake)
    bm_fe = bmesh.new()
    for side in (-1.0, 1.0):
      MeshPrimitiveFactory.add_swept_tube(
          bm_fe,
          [
              _to_w((crown_l[0], side * p.fork_half_width_m, crown_l[2]))
              + (0.0140,),
              _to_w((0.074, side * 0.054, -0.205)) + (0.0132,),
              _to_w((0.112, side * 0.054, -0.308)) + (0.0118,),
              _to_w((0.152, side * 0.053, -0.392)) + (0.0102,),
              (fx, side * p.fork_half_width_m, fz, 0.0092),
          ],
          n_sides=16,
          samples_per_seg=7,
          oval_ratio=1.22,
      )
      # Front dropout lug
      MeshPrimitiveFactory.add_box(
          bm_fe,
          (fx, side * p.fork_half_width_m, fz),
          (0.018, 0.0042, 0.015),
          bevel_m=0.0025,
      )
    self._create_mesh_object("fork_enamel_vis", bm_fe, g.head_tube_pos)

    # 2. Polished chrome fork crown, quill stem, swept handlebars, front fender, bullet lamp, struts
    bm_fc = bmesh.new()
    # Twin-shoulder chrome fork crown spanning ±fork_half_width_m
    MeshPrimitiveFactory.add_swept_tube(
        bm_fc,
        [
            _to_w((crown_l[0], -p.fork_half_width_m - 0.004, crown_l[2]))
            + (0.0155,),
            crown_w + (0.0185,),
            _to_w((crown_l[0], p.fork_half_width_m + 0.004, crown_l[2]))
            + (0.0155,),
        ],
        n_sides=16,
        samples_per_seg=4,
    )
    # Steerer neck & chrome quill stem rising cleanly out of upper headset
    s_stem_bot = p.fork_crown_s
    s_stem_top = 0.210
    MeshPrimitiveFactory.add_cylinder_between(
        bm_fc,
        _to_w((s_stem_bot * sx, 0.0, s_stem_bot * sz)),
        _to_w((s_stem_top * sx, 0.0, s_stem_top * sz)),
        0.0128,
        n_sides=18,
    )
    # Classic goose-neck stem forward reach to handlebar clamp at local (-0.048, 0.0, 0.215)
    stem_top_w = _to_w((s_stem_top * sx, 0.0, s_stem_top * sz))
    clamp_w = _to_w((-0.048, 0.0, 0.215))
    MeshPrimitiveFactory.add_swept_tube(
        bm_fc,
        [
            stem_top_w + (0.0130,),
            _to_w((-0.062, 0.0, 0.218)) + (0.0135,),
            clamp_w + (0.0165,),
        ],
        n_sides=16,
        samples_per_seg=5,
    )
    MeshPrimitiveFactory.add_cylinder_between(
        bm_fc,
        (clamp_w[0], -0.022, clamp_w[2]),
        (clamp_w[0], 0.022, clamp_w[2]),
        0.0175,
        n_sides=18,
    )

    # Swept-back wide chrome cruiser handlebars passing EXACTLY through left & right grip sites
    hb_ctrl_local = [
        (-0.295, -0.328, 0.236, 0.0115),
        (-0.240, -0.300, 0.240, 0.0115),  # right_grip_site exact!
        (-0.190, -0.252, 0.242, 0.0115),
        (
            -0.140,
            -0.165,
            0.232,
            0.0115,
        ),  # directly beneath bell_site (-0.140, -0.165, 0.245)
        (-0.068, -0.068, 0.218, 0.0118),
        (-0.048, 0.000, 0.215, 0.0122),  # center stem clamp
        (-0.068, 0.068, 0.218, 0.0118),
        (-0.140, 0.165, 0.232, 0.0115),
        (-0.190, 0.252, 0.242, 0.0115),
        (-0.240, 0.300, 0.240, 0.0115),  # left_grip_site exact!
        (-0.295, 0.328, 0.236, 0.0115),
    ]
    hb_ctrl_world = [_to_w(pt[:3]) + (pt[3],) for pt in hb_ctrl_local]
    MeshPrimitiveFactory.add_swept_tube(
        bm_fc, hb_ctrl_world, n_sides=16, samples_per_seg=7, cap_ends=True
    )

    # Chrome grip end-caps & inner trim ferrules
    for side in (-1.0, 1.0):
      MeshPrimitiveFactory.add_cylinder_between(
          bm_fc,
          _to_w((-0.294, side * 0.327, 0.236)),
          _to_w((-0.302, side * 0.331, 0.235)),
          0.0178,
          n_sides=16,
      )
      MeshPrimitiveFactory.add_cylinder_between(
          bm_fc,
          _to_w((-0.184, side * 0.244, 0.241)),
          _to_w((-0.192, side * 0.254, 0.242)),
          0.0165,
          n_sides=16,
      )

    # Bell lower chrome clamp & cup under bell_site
    bell_w = _to_w(p.bell_local_pos)
    MeshPrimitiveFactory.add_cylinder_between(
        bm_fc,
        (bell_w[0], bell_w[1], bell_w[2] - 0.018),
        (bell_w[0], bell_w[1], bell_w[2] - 0.004),
        0.015,
        n_sides=16,
    )

    # Curved chrome front mudguard fender (18 mm clearance over front tire)
    fender_r_in = p.wheel_r + p.fender_clearance_m  # 0.358 m
    MeshPrimitiveFactory.add_arched_fender(
        bm_fc,
        g.front_axle_pos,
        r_inner=fender_r_in,
        thick=p.fender_thick_m,
        half_w=p.fender_half_w,
        skirt_drop=p.fender_skirt_m,
        angle_start_deg=60.0,
        angle_end_deg=198.0,
        n_arc=44,
        n_arch=10,
        flare_rear_tip=True,
    )
    # Front fender V-stays
    for side in (-1.0, 1.0):
      for stay_deg in (146.0, 190.0):
        a = math.radians(stay_deg)
        tip = (
            fx + (fender_r_in + 0.002) * math.cos(a),
            side * (p.fender_half_w - 0.002),
            fz + (fender_r_in + 0.002) * math.sin(a),
        )
        MeshPrimitiveFactory.add_cylinder_between(
            bm_fc, (fx, side * p.fork_half_width_m, fz), tip, 0.0032, n_sides=8
        )

    # Vintage chrome bullet torpedo headlamp mounted proudly atop the front fender crown
    lamp_w = _to_w(p.headlamp_visual_local)
    # Sculpted chrome fender pedestal + fork-crown stay bar
    MeshPrimitiveFactory.add_lathe(
        bm_fc,
        (lamp_w[0], 0.0, fz + fender_r_in + p.fender_thick_m - 0.002),
        (0.0, 0.0, 1.0),
        [(0.000, 0.014), (0.008, 0.010), (0.022, 0.0085), (0.036, 0.011)],
        n_sides=16,
    )
    MeshPrimitiveFactory.add_swept_tube(
        bm_fc,
        [
            crown_w + (0.0046,),
            _to_w((0.100, 0.0, -0.072)) + (0.0044,),
            (lamp_w[0] - 0.025, 0.0, lamp_w[2] - 0.016, 0.0044),
        ],
        n_sides=10,
        samples_per_seg=4,
    )
    MeshPrimitiveFactory.add_lathe(
        bm_fc,
        lamp_w,
        (1.0, 0.0, 0.0),
        [
            (-0.062, 0.002),
            (-0.055, 0.013),
            (-0.038, 0.023),
            (-0.014, 0.0285),
            (0.018, 0.0295),
            (0.048, 0.0295),
            (0.058, 0.0312),  # sleek protruding chrome bullet visor bezel
            (0.058, 0.0258),
            (0.046, 0.0258),
        ],
        n_sides=24,
    )

    # Wicker basket chrome support struts + under-basket cradle bars
    bc_w = g.basket_center_pos
    z_basket_bot_w = bc_w[2] - 0.0965
    for side in (-1.0, 1.0):
      MeshPrimitiveFactory.add_swept_tube(
          bm_fc,
          [
              (fx, side * (p.fork_half_width_m + 0.004), fz, 0.0046),
              (0.595, side * 0.074, 0.560, 0.0046),
              (bc_w[0], side * 0.090, z_basket_bot_w - 0.004, 0.0046),
          ],
          n_sides=10,
          samples_per_seg=5,
      )
      MeshPrimitiveFactory.add_cylinder_between(
          bm_fc,
          (bc_w[0] - 0.085, side * 0.090, z_basket_bot_w - 0.004),
          (bc_w[0] + 0.085, side * 0.090, z_basket_bot_w - 0.004),
          0.0044,
          n_sides=8,
      )
    MeshPrimitiveFactory.add_cylinder_between(
        bm_fc,
        (bc_w[0], -0.095, z_basket_bot_w - 0.004),
        (bc_w[0], 0.095, z_basket_bot_w - 0.004),
        0.0044,
        n_sides=8,
    )
    self._create_mesh_object("fork_chrome_vis", bm_fc, g.head_tube_pos)

    # 3. Ribbed stitched warm-tan leather handlebar grips + basket mounting straps
    bm_grips = bmesh.new()
    for side in (-1.0, 1.0):
      grip_pts = [
          _to_w((-0.294, side * 0.327, 0.236)) + (0.0170,),
          _to_w((-0.268, side * 0.315, 0.238)) + (0.0182,),
          _to_w((-0.240, side * 0.300, 0.240))
          + (0.0185,),  # ergonomic bulge at grip_site!
          _to_w((-0.214, side * 0.278, 0.241)) + (0.0176,),
          _to_w((-0.192, side * 0.254, 0.242)) + (0.0165,),
      ]
      MeshPrimitiveFactory.add_swept_tube(
          bm_grips,
          grip_pts,
          n_sides=18,
          samples_per_seg=5,
          cap_ends=True,
          write_uv=True,
      )
      # Twin stitched tan leather straps tying wicker basket back wall to handlebar crossbar
      strap_pts = [
          _to_w((0.006, side * 0.082, 0.148)) + (0.0072,),
          _to_w((-0.032, side * 0.082, 0.194)) + (0.0072,),
          _to_w((-0.072, side * 0.082, 0.220)) + (0.0072,),
          _to_w((-0.078, side * 0.082, 0.210)) + (0.0068,),
          _to_w((0.006, side * 0.082, 0.132)) + (0.0068,),
      ]
      MeshPrimitiveFactory.add_swept_tube(
          bm_grips,
          strap_pts,
          n_sides=10,
          samples_per_seg=4,
          oval_ratio=0.45,
          write_uv=True,
      )
    self._create_mesh_object(
        "fork_grips_leather_vis", bm_grips, g.head_tube_pos
    )

    # 4. Woven honey-wicker hollow front basket centered at basket_center_site
    bm_basket = bmesh.new()
    MeshPrimitiveFactory.add_hollow_wicker_basket(
        bm_basket,
        g.basket_center_pos,
        inner_x=g.basket_inner_size[0],
        inner_y=g.basket_inner_size[1],
        wall_t=p.basket_wall_t,
        floor_t=p.basket_floor_t,
        outer_h=p.basket_outer_h,
        corner_r=p.basket_corner_r,
    )
    self._create_mesh_object(
        "fork_wicker_basket_vis", bm_basket, g.head_tube_pos
    )

    # 5. Gleaming domed brass bicycle bell + brass basket strap buckles
    bm_fb = bmesh.new()
    MeshPrimitiveFactory.add_lathe(
        bm_fb,
        (bell_w[0], bell_w[1], bell_w[2] - 0.004),
        (0.0, 0.0, 1.0),
        [
            (0.000, 0.0258),
            (0.006, 0.0260),
            (0.013, 0.0235),
            (0.019, 0.0175),
            (0.023, 0.0085),
            (0.0245, 0.0040),
            (0.0275, 0.0045),  # top brass finial cap nut
            (0.0285, 0.0015),
        ],
        n_sides=24,
    )
    for side in (-1.0, 1.0):
      MeshPrimitiveFactory.add_box(
          bm_fb,
          _to_w((-0.024, side * 0.082, 0.184)),
          (0.006, 0.010, 0.008),
          bevel_m=0.0015,
          rot_euler=(0.0, math.radians(-38.0), 0.0),
      )
    self._create_mesh_object("fork_brass_vis", bm_fb, g.head_tube_pos)

    # 6. Warm-white glowing bullet headlamp glass lens
    bm_lens = bmesh.new()
    MeshPrimitiveFactory.add_lathe(
        bm_lens,
        (lamp_w[0] + 0.046, 0.0, lamp_w[2]),
        (1.0, 0.0, 0.0),
        [
            (0.000, 0.0255),
            (0.005, 0.0242),
            (0.009, 0.0182),
            (0.012, 0.0078),
            (0.013, 0.0015),
        ],
        n_sides=24,
    )
    self._create_mesh_object("fork_headlamp_lens_vis", bm_lens, g.head_tube_pos)

    # 7. Articulated brass bell thumb-striker hammer (`bell_hammer` child body)
    bh_w = _to_w(p.bell_hammer_local_pos)
    bm_bh = bmesh.new()
    MeshPrimitiveFactory.add_cylinder_between(
        bm_bh,
        (bh_w[0], bh_w[1], bh_w[2] - 0.007),
        (bh_w[0], bh_w[1], bh_w[2] + 0.007),
        0.0045,
        n_sides=12,
    )
    MeshPrimitiveFactory.add_swept_tube(
        bm_bh,
        [
            bh_w + (0.0038,),
            (bh_w[0] - 0.012, bh_w[1] + 0.006, bh_w[2], 0.0036),
            (bh_w[0] - 0.024, bh_w[1] + 0.012, bh_w[2] + 0.002, 0.0065),
        ],
        n_sides=10,
        samples_per_seg=4,
    )
    self._create_mesh_object("bell_hammer_brass_vis", bm_bh, bh_w)

  @staticmethod
  def _tile_group_uvs(
      objs: Sequence[bpy.types.Object], margin: float = 0.012
  ) -> None:
    """Smart-unwraps each object and packs them cleanly onto non-overlapping `[0, 1]^2` tiles."""
    bmu.smart_uv_project(list(objs), angle_limit_deg=66.0, island_margin=0.015)
    n_objs = len(objs)
    if n_objs <= 1:
      return
    n_cols = max(1, int(math.ceil(math.sqrt(n_objs))))
    n_rows = max(1, int(math.ceil(n_objs / n_cols)))
    cell_w = 1.0 / float(n_cols)
    cell_h = 1.0 / float(n_rows)
    for idx, obj in enumerate(objs):
      uv_layer = obj.data.uv_layers.active
      if uv_layer is None or len(uv_layer.data) == 0:
        continue
      col = idx % n_cols
      row = idx // n_cols
      u0 = col * cell_w + margin * cell_w
      v0 = row * cell_h + margin * cell_h
      u_span = cell_w * (1.0 - 2.0 * margin)
      v_span = cell_h * (1.0 - 2.0 * margin)
      for lp in uv_layer.data:
        lp.uv.x = u0 + float(lp.uv.x) * u_span
        lp.uv.y = v0 + float(lp.uv.y) * v_span
      obj.data.update()

  @staticmethod
  def _assign_textured_preview_material(
      objs: Sequence[bpy.types.Object],
      mat_name: str,
      tex_paths: dict[str, str],
      *,
      metallic: float = 0.0,
  ) -> None:
    """Binds pre-synthesized PBR PNGs to Blender materials for `.blend` inspection."""
    mat = bpy.data.materials.new(mat_name)
    if mat.node_tree is None:
      mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out_node = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Metallic"].default_value = float(metallic)
    nt.links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])

    if "basecolor" in tex_paths:
      n_bc = nt.nodes.new("ShaderNodeTexImage")
      img = bpy.data.images.load(tex_paths["basecolor"], check_existing=True)
      img.colorspace_settings.name = "sRGB"
      n_bc.image = img
      nt.links.new(n_bc.outputs["Color"], bsdf.inputs["Base Color"])
    if "roughness" in tex_paths:
      n_rg = nt.nodes.new("ShaderNodeTexImage")
      img = bpy.data.images.load(tex_paths["roughness"], check_existing=True)
      img.colorspace_settings.name = "Non-Color"
      n_rg.image = img
      nt.links.new(n_rg.outputs["Color"], bsdf.inputs["Roughness"])
    if "normal" in tex_paths:
      n_nm = nt.nodes.new("ShaderNodeTexImage")
      img = bpy.data.images.load(tex_paths["normal"], check_existing=True)
      img.colorspace_settings.name = "Non-Color"
      n_nm.image = img
      nm_map = nt.nodes.new("ShaderNodeNormalMap")
      nt.links.new(n_nm.outputs["Color"], nm_map.inputs["Color"])
      nt.links.new(nm_map.outputs["Normal"], bsdf.inputs["Normal"])

    for obj in objs:
      obj.data.materials.clear()
      obj.data.materials.append(mat)

  def _setup_materials_and_bake(self) -> None:
    """Assigns procedural PBR shaders, bakes Cycles PBR maps, and generates hero maps."""
    os.makedirs(self._textures_dir, exist_ok=True)

    # 1. Analytical hero PBR textures (crisp whitewall, woven honey wicker, stitched leather)
    tire_maps = self._tex_synth.write_whitewall_tire_maps(
        self._textures_dir, size=1024
    )
    wicker_maps = self._tex_synth.write_honey_wicker_maps(
        self._textures_dir, size=1024
    )
    saddle_maps = self._tex_synth.write_saddle_leather_maps(
        self._textures_dir, size=1024
    )
    grip_maps = self._tex_synth.write_grip_leather_maps(
        self._textures_dir, size=512
    )

    self._assign_textured_preview_material(
        [self._objs["rear_tire_vis"], self._objs["front_tire_vis"]],
        "whitewall_tire_mat",
        tire_maps,
    )
    self._assign_textured_preview_material(
        [self._objs["fork_wicker_basket_vis"]],
        "honey_wicker_mat",
        wicker_maps,
    )
    self._assign_textured_preview_material(
        [self._objs["frame_saddle_leather_vis"]],
        "saddle_leather_mat",
        saddle_maps,
    )
    self._assign_textured_preview_material(
        [self._objs["fork_grips_leather_vis"]],
        "grip_leather_mat",
        grip_maps,
    )

    # 2. Cycles-baked procedural PBR material groups via `bmu.assign_pbr_material` + `bmu.bake_pbr_maps`
    baked_groups: dict[
        str, tuple[list[bpy.types.Object], dict[str, object]]
    ] = {
        "seafoam_enamel": (
            [self._objs["frame_enamel_vis"], self._objs["fork_enamel_vis"]],
            {
                "base_color_srgb": (
                    28,
                    139,
                    143,
                ),  # Iconic coastal #1c8b8f metallic enamel
                "roughness": 0.21,
                "metallic": 0.36,
                "bump_height_mm": 0.03,
                "bump_scale": 340.0,
            },
        ),
        "polished_chrome": (
            [
                self._objs["frame_chrome_vis"],
                self._objs["rear_wheel_chrome_vis"],
                self._objs["crankset_chrome_vis"],
                self._objs["left_pedal_chrome_vis"],
                self._objs["right_pedal_chrome_vis"],
                self._objs["fork_chrome_vis"],
                self._objs["front_wheel_chrome_vis"],
            ],
            {
                "base_color_srgb": (212, 220, 230),
                "roughness": 0.09,
                "metallic": 0.96,
                "bump_height_mm": 0.015,
                "bump_scale": 480.0,
            },
        ),
        "polished_brass": (
            [
                self._objs["frame_brass_vis"],
                self._objs["rear_wheel_brass_vis"],
                self._objs["fork_brass_vis"],
                self._objs["bell_hammer_brass_vis"],
                self._objs["front_wheel_brass_vis"],
            ],
            {
                "base_color_srgb": (232, 186, 66),
                "roughness": 0.14,
                "metallic": 0.94,
                "bump_height_mm": 0.025,
                "bump_scale": 420.0,
            },
        ),
        "drivetrain_steel": (
            [self._objs["frame_chain_vis"], self._objs["rear_cassette_vis"]],
            {
                "base_color_srgb": (88, 92, 98),
                "roughness": 0.30,
                "metallic": 0.88,
                "bump_height_mm": 0.05,
                "bump_scale": 360.0,
            },
        ),
        "dark_rubber": (
            [
                self._objs["left_pedal_rubber_vis"],
                self._objs["right_pedal_rubber_vis"],
            ],
            {
                "base_color_srgb": (34, 36, 40),
                "roughness": 0.85,
                "metallic": 0.0,
                "bump_height_mm": 0.14,
                "bump_scale": 280.0,
            },
        ),
        "ruby_reflector": (
            [self._objs["frame_reflector_vis"]],
            {
                "base_color_srgb": (216, 20, 26),
                "roughness": 0.11,
                "metallic": 0.06,
                "bump_height_mm": 0.18,
                "bump_scale": 520.0,
            },
        ),
        "amber_reflector": (
            [
                self._objs["left_pedal_reflector_vis"],
                self._objs["right_pedal_reflector_vis"],
            ],
            {
                "base_color_srgb": (238, 146, 20),
                "roughness": 0.13,
                "metallic": 0.05,
                "bump_height_mm": 0.16,
                "bump_scale": 480.0,
            },
        ),
    }

    mat_group_map: dict[str, list[bpy.types.Object]] = {}
    for mat_key, (grp_objs, mat_kwargs) in baked_groups.items():
      self._tile_group_uvs(grp_objs)
      bmu.assign_pbr_material(grp_objs, name=f"{mat_key}_mat", **mat_kwargs)
      mat_group_map[mat_key] = grp_objs

    # Headlamp glowing glass lens preview material
    bmu.assign_pbr_material(
        [self._objs["fork_headlamp_lens_vis"]],
        name="headlamp_lens_mat",
        base_color_srgb=(255, 245, 214),
        roughness=0.10,
        metallic=0.0,
    )
    bmu.smart_uv_project(
        [self._objs["fork_headlamp_lens_vis"]], angle_limit_deg=66.0
    )

    baked = bmu.bake_pbr_maps(
        self._textures_dir,
        material_groups=mat_group_map,
        resolution=512,
        samples=4,
    )
    self._fill_baked_gutters(baked)

  @staticmethod
  def _fill_baked_gutters(baked_paths: dict[str, dict[str, str]]) -> None:
    """Fills unbaked black UV gutter pixels with valid medians to prevent mipmap bleed."""
    for ch_paths in baked_paths.values():
      # Detect baked UV islands from basecolor (Cycles leaves unbaked gutters at exact 0,0,0).
      bc_img = bpy.data.images.load(ch_paths["basecolor"], check_existing=False)
      bc_img.colorspace_settings.name = "Non-Color"
      w, h = int(bc_img.size[0]), int(bc_img.size[1])
      bc_px = np.empty(w * h * 4, dtype=np.float32)
      bc_img.pixels.foreach_get(bc_px)
      bpy.data.images.remove(bc_img)
      bc_u8 = np.clip(
          np.round(bc_px.reshape(h, w, 4)[::-1, :, :3] * 255.0), 0, 255
      ).astype(np.uint8)
      valid = np.max(bc_u8, axis=-1) > 0
      if not np.any(valid):
        continue

      bc_u8[~valid] = np.median(bc_u8[valid], axis=0).astype(np.uint8)
      PngImageWriter.save_rgb(ch_paths["basecolor"], bc_u8)

      nm_img = bpy.data.images.load(ch_paths["normal"], check_existing=False)
      nm_img.colorspace_settings.name = "Non-Color"
      nm_px = np.empty(w * h * 4, dtype=np.float32)
      nm_img.pixels.foreach_get(nm_px)
      bpy.data.images.remove(nm_img)
      nm_u8 = np.clip(
          np.round(nm_px.reshape(h, w, 4)[::-1, :, :3] * 255.0), 0, 255
      ).astype(np.uint8)
      nm_u8[~valid] = np.array([128, 128, 255], dtype=np.uint8)
      PngImageWriter.save_rgb(ch_paths["normal"], nm_u8)

      for ch in ("roughness", "metallic"):
        img = bpy.data.images.load(ch_paths[ch], check_existing=False)
        img.colorspace_settings.name = "Non-Color"
        px = np.empty(w * h * 4, dtype=np.float32)
        img.pixels.foreach_get(px)
        bpy.data.images.remove(img)
        u8 = np.clip(
            np.round(px.reshape(h, w, 4)[::-1, :, :3] * 255.0), 0, 255
        ).astype(np.uint8)
        u8[~valid] = np.median(u8[valid], axis=0).astype(np.uint8)
        PngImageWriter.save_rgb(ch_paths[ch], u8)

  def _export_all_meshes(self) -> dict[str, dict[str, int]]:
    """Exports all body-local visual `.obj` meshes and hand-authored convex hulls."""
    os.makedirs(self._meshes_dir, exist_ok=True)
    stats: dict[str, dict[str, int]] = {}
    for name, obj in self._objs.items():
      out_p = os.path.join(self._meshes_dir, f"{name}.obj")
      # Preserve smooth curvature on tires/tubes/fenders while keeping crisp bevel creases
      crease = (
          42.0
          if ("tire" in name or "saddle" in name or "basket" in name)
          else 36.0
      )
      stats[name] = bmu.finalize_and_export_obj(
          obj,
          out_p,
          crease_deg=crease,
          body_pos=self._body_origins[name],
          ensure_uvs=True,
      )

    # Hand-authored convex hulls for contoured saddle and upper rear fender arc
    bmu.export_convex_hull_col(
        self._objs["frame_saddle_leather_vis"],
        os.path.join(self._meshes_dir, "frame_saddle_col.obj"),
        max_verts=64,
        name="frame_saddle_col",
        body_pos=(0.0, 0.0, 0.0),
    )
    bmu.export_convex_hull_col(
        self._objs["frame_chrome_vis"],
        os.path.join(self._meshes_dir, "frame_rear_fender_col.obj"),
        clip_bounds_world_m=((-0.825, -0.042, 0.500), (-0.420, 0.042, 0.706)),
        max_verts=64,
        name="frame_rear_fender_col",
        body_pos=(0.0, 0.0, 0.0),
    )
    return stats

  def build(self) -> dict[str, object]:
    """Executes the full Blender build, PBR bake, mesh export, and MJCF emission."""
    bmu.clear_scene()
    self._objs.clear()
    self._body_origins.clear()

    self._build_frame_parts()
    self._build_wheel_assembly(
        "rear",
        self._geom.rear_axle_pos,
        self._p.rear_dropout_half_y,
        include_cassette=True,
    )
    self._build_crankset_and_pedals()
    self._build_fork_handlebar_and_bell()
    self._build_wheel_assembly(
        "front",
        self._geom.front_axle_pos,
        self._p.fork_half_width_m,
        include_cassette=False,
    )

    self._setup_materials_and_bake()
    mesh_stats = self._export_all_meshes()
    xml_path = self._xml_writer.write_model_xml(
        os.path.join(self._out_dir, "model.xml")
    )

    if self._blend_out_path:
      os.makedirs(os.path.dirname(self._blend_out_path), exist_ok=True)
      bpy.ops.wm.save_as_mainfile(filepath=self._blend_out_path)

    total_tris = sum(s["tris"] + 2 * s["quads"] for s in mesh_stats.values())
    print(f"[BicycleAssetBuilder] Built coastal_bicycle at: {self._out_dir}")
    print(f"[BicycleAssetBuilder] XML: {xml_path}")
    print(
        f"[BicycleAssetBuilder] Meshes: {len(mesh_stats)}, est tris:"
        f" {total_tris}"
    )
    return {
        "out_dir": self._out_dir,
        "xml_path": xml_path,
        "blend_path": self._blend_out_path,
        "mesh_stats": mesh_stats,
        "total_tris": total_tris,
    }


def _parse_args() -> argparse.Namespace:
  """Parses optional arguments passed after Blender's `--` separator."""
  argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
  default_out = os.path.join(_PKG_DIR, "assets", "coastal_bicycle")
  parser = argparse.ArgumentParser(
      description="Build standalone coastal_bicycle MuJoCo asset."
  )
  parser.add_argument(
      "--out_dir", default=default_out, help="Target asset directory."
  )
  parser.add_argument(
      "--blend_out", default=None, help="Optional scratch .blend save path."
  )
  return parser.parse_args(argv)


if __name__ == "__main__":
  args = _parse_args()
  builder = BicycleAssetBuilder(
      out_dir=args.out_dir,
      blend_out_path=args.blend_out,
  )
  builder.build()
