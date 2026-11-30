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
"""Procedural sunlit coastal skybox, outdoor IBL cubemap, and ground PBR textures."""

from __future__ import annotations

import math
from typing import Any

import mujoco
import numpy as np


class CoastalTextureGenerator:
  """Synthesizes California coastal afternoon PBR maps, skybox, and 6-face IBL."""

  @staticmethod
  def _add_texture_2d(
      spec: mujoco.MjSpec,
      name: str,
      rgb: np.ndarray,
      *,
      colorspace: Any = None,
  ) -> None:
    if colorspace is None:
      colorspace = mujoco.mjtColorSpace.mjCOLORSPACE_SRGB
    tex = spec.add_texture()
    tex.name = name
    tex.type = mujoco.mjtTexture.mjTEXTURE_2D
    tex.builtin = mujoco.mjtBuiltin.mjBUILTIN_NONE
    tex.colorspace = colorspace
    tex.width = int(rgb.shape[1])
    tex.height = int(rgb.shape[0])
    tex.nchannel = 3
    tex.data = np.ascontiguousarray(rgb, dtype=np.uint8).tobytes()

  @staticmethod
  def _build_coastal_ibl_bytes(face_size: int = 128) -> bytes:
    """Builds a sunlit 6-face linear-RGB coastal sky + ocean bounce IBL cubemap."""
    w = int(face_size)
    coords = (2.0 * (np.arange(w, dtype=np.float32) + 0.5) / float(w)) - 1.0
    sc, tc_flip = np.meshgrid(coords, -coords, indexing="xy")
    ones = np.ones_like(sc)
    gl_faces = (
        (ones, tc_flip, -sc),
        (-ones, tc_flip, sc),
        (sc, ones, -tc_flip),
        (sc, -ones, tc_flip),
        (sc, tc_flip, ones),
        (-sc, tc_flip, -ones),
    )

    def _lobe(
        mx: np.ndarray,
        my: np.ndarray,
        mz: np.ndarray,
        direction: tuple[float, float, float],
        c_in: float,
        c_out: float,
    ) -> np.ndarray:
      dx, dy, dz = direction
      inv = 1.0 / math.sqrt(dx * dx + dy * dy + dz * dz)
      dot = mx * dx * inv + my * dy * inv + mz * dz * inv
      t = np.clip((dot - c_out) / max(c_in - c_out, 1e-4), 0.0, 1.0)
      return t * t * (3.0 - 2.0 * t)

    bufs: list[np.ndarray] = []
    for gx, gy, gz in gl_faces:
      inv_len = 1.0 / np.sqrt(gx * gx + gy * gy + gz * gz)
      mx, my, mz = gx * inv_len, -gz * inv_len, gy * inv_len
      sky_t = np.clip(mz, 0.0, 1.0)
      ground_t = np.clip(-mz, 0.0, 1.0)
      horiz = np.exp(-((mz / 0.24) ** 2))

      # Crisp sunny azure sky dome + warm horizon mist + sandy/turquoise ground bounce
      r = 0.24 + 0.14 * (1.0 - sky_t) + 0.22 * horiz + 0.14 * ground_t
      g = 0.36 + 0.12 * (1.0 - sky_t) + 0.20 * horiz + 0.13 * ground_t
      b = 0.54 + 0.10 * sky_t + 0.14 * horiz + 0.10 * ground_t

      # Warm afternoon sun lobe (south-east high) + cool sky fill + ocean specular bounce
      sun = _lobe(mx, my, mz, (0.48, -0.56, 0.68), 0.985, 0.90)
      sun_halo = _lobe(mx, my, mz, (0.48, -0.56, 0.68), 0.92, 0.62)
      ocean_fill = _lobe(mx, my, mz, (-0.30, 0.85, 0.25), 0.90, 0.45)

      r += 0.95 * sun + 0.24 * sun_halo + 0.05 * ocean_fill
      g += 0.88 * sun + 0.21 * sun_halo + 0.11 * ocean_fill
      b += 0.72 * sun + 0.16 * sun_halo + 0.14 * ocean_fill

      rgb = np.round(
          np.clip(np.stack([r, g, b], axis=-1), 0.0, 1.0) * 255.0
      ).astype(np.uint8)
      bufs.append(rgb)
    return np.concatenate(bufs, axis=0).tobytes()

  def populate_assets(self, spec: mujoco.MjSpec) -> None:
    """Adds coastal skybox, IBL, boardwalk timber, bike asphalt, sand, grass, and ocean."""
    # 1. Sunlit Coastal Skybox & 6-Face Outdoor IBL
    sky = spec.add_texture()
    sky.name = "coastal_skybox"
    sky.type = mujoco.mjtTexture.mjTEXTURE_SKYBOX
    sky.builtin = mujoco.mjtBuiltin.mjBUILTIN_GRADIENT
    sky.rgb1 = [0.16, 0.50, 0.90]  # Vibrant sunlit California azure zenith
    sky.rgb2 = [0.76, 0.90, 0.99]  # Bright coastal marine horizon
    sky.width = 128
    sky.height = 768

    ibl = spec.add_texture()
    ibl.name = "coastal_ibl_tex"
    ibl.type = mujoco.mjtTexture.mjTEXTURE_CUBE
    ibl.builtin = mujoco.mjtBuiltin.mjBUILTIN_NONE
    ibl.colorspace = mujoco.mjtColorSpace.mjCOLORSPACE_LINEAR
    ibl.width = 128
    ibl.height = 768
    ibl.nchannel = 3
    ibl.data = self._build_coastal_ibl_bytes(128)

    # 2. Sunlit Coastal Bike Path Asphalt (warm slate grey with subtle aggregate)
    rng = np.random.default_rng(404)
    n = 512
    grain = rng.normal(0.0, 5.5, (n, n, 1)).astype(np.float32)
    yy, xx = np.mgrid[0:n, 0:n]
    subtle_wave = 3.0 * np.sin(xx * 0.04) * np.cos(yy * 0.03)
    asphalt = np.zeros((n, n, 3), dtype=np.float32)
    asphalt[:, :, 0] = 84.0 + subtle_wave
    asphalt[:, :, 1] = 89.0 + subtle_wave
    asphalt[:, :, 2] = 95.0 + subtle_wave
    asphalt = np.clip(asphalt + grain, 0, 255).astype(np.uint8)
    self._add_texture_2d(spec, "bike_asphalt_rgb", asphalt)
    mat_asphalt = spec.add_material()
    mat_asphalt.name = "coastal_asphalt_mat"
    mat_asphalt.textures[int(mujoco.mjtTextureRole.mjTEXROLE_RGB)] = (
        "bike_asphalt_rgb"
    )
    mat_asphalt.texuniform = True
    mat_asphalt.texrepeat = [0.45, 0.45]
    mat_asphalt.roughness = 0.78
    mat_asphalt.metallic = 0.0
    mat_asphalt.specular = 0.18

    # 3. Warm Weathered Coastal Boardwalk Planks (with plank seams & wood grain)
    pw = 512
    py, px = np.mgrid[0:pw, 0:pw]
    plank_id = py // 32
    plank_offset = (plank_id * 173) % pw
    plank_seam_y = (py % 32) < 3
    plank_seam_x = ((px + plank_offset) % 256) < 3
    grain_x = 8.0 * np.sin((px + plank_offset) * 0.05 + 1.5 * np.sin(py * 0.25))
    tone_shift = ((plank_id * 37) % 19) - 9.0
    wood_r = 176.0 + tone_shift + grain_x
    wood_g = 136.0 + 0.8 * tone_shift + 0.8 * grain_x
    wood_b = 96.0 + 0.6 * tone_shift + 0.6 * grain_x
    seam_mask = plank_seam_y | plank_seam_x
    wood = np.stack([wood_r, wood_g, wood_b], axis=-1)
    wood[seam_mask] *= 0.42
    wood = np.clip(wood + rng.normal(0.0, 3.0, (pw, pw, 1)), 0, 255).astype(
        np.uint8
    )
    self._add_texture_2d(spec, "boardwalk_wood_rgb", wood)
    mat_wood = spec.add_material()
    mat_wood.name = "coastal_boardwalk_mat"
    mat_wood.textures[int(mujoco.mjtTextureRole.mjTEXROLE_RGB)] = (
        "boardwalk_wood_rgb"
    )
    mat_wood.texuniform = True
    mat_wood.texrepeat = [0.42, 0.42]
    mat_wood.roughness = 0.72
    mat_wood.metallic = 0.0

    # 4. Warm Golden Beach Sand
    sw = 512
    sy, sx = np.mgrid[0:sw, 0:sw]
    ripple = 7.5 * np.sin(sy * 0.09 + 0.45 * np.sin(sx * 0.03))
    sand = np.stack(
        [232.0 + ripple, 208.0 + 0.9 * ripple, 164.0 + 0.7 * ripple], axis=-1
    )
    sand = np.clip(sand + rng.normal(0.0, 4.0, (sw, sw, 1)), 0, 255).astype(
        np.uint8
    )
    self._add_texture_2d(spec, "coastal_sand_rgb", sand)
    mat_sand = spec.add_material()
    mat_sand.name = "coastal_sand_mat"
    mat_sand.textures[int(mujoco.mjtTextureRole.mjTEXROLE_RGB)] = (
        "coastal_sand_rgb"
    )
    mat_sand.texuniform = True
    mat_sand.texrepeat = [0.22, 0.22]
    mat_sand.roughness = 0.88
    mat_sand.metallic = 0.0

    # 5. Sparkling Turquoise Pacific Ocean Water (albedo + ripple normal)
    ow = 512
    oy, ox = np.mgrid[0:ow, 0:ow]
    w1 = np.sin(ox * 0.06 + oy * 0.04)
    w2 = np.cos(ox * 0.11 - oy * 0.08)
    w3 = np.sin(ox * 0.21 + oy * 0.17)
    crest = np.clip(0.5 + 0.25 * w1 + 0.15 * w2 + 0.10 * w3, 0.0, 1.0)
    foam = np.clip((crest - 0.82) * 5.0, 0.0, 1.0)
    ocean_r = 22.0 + 36.0 * crest + 165.0 * foam
    ocean_g = 124.0 + 52.0 * crest + 100.0 * foam
    ocean_b = 166.0 + 48.0 * crest + 65.0 * foam
    ocean_rgb = np.clip(
        np.stack([ocean_r, ocean_g, ocean_b], axis=-1), 0, 255
    ).astype(np.uint8)
    self._add_texture_2d(spec, "ocean_water_rgb", ocean_rgb)

    dh_dx = 0.06 * np.cos(ox * 0.06 + oy * 0.04) - 0.11 * np.sin(
        ox * 0.11 - oy * 0.08
    )
    dh_dy = 0.04 * np.cos(ox * 0.06 + oy * 0.04) + 0.08 * np.sin(
        ox * 0.11 - oy * 0.08
    )
    nx = -1.6 * dh_dx
    ny = -1.6 * dh_dy
    nz = np.ones_like(nx)
    nlen = np.sqrt(nx * nx + ny * ny + nz * nz)
    ocean_nrm = np.clip(
        (0.5 * (np.stack([nx / nlen, ny / nlen, nz / nlen], axis=-1) + 1.0))
        * 255.0,
        0,
        255,
    ).astype(np.uint8)
    self._add_texture_2d(
        spec,
        "ocean_water_nrm",
        ocean_nrm,
        colorspace=mujoco.mjtColorSpace.mjCOLORSPACE_LINEAR,
    )
    mat_ocean = spec.add_material()
    mat_ocean.name = "coastal_ocean_mat"
    mat_ocean.textures[int(mujoco.mjtTextureRole.mjTEXROLE_RGB)] = (
        "ocean_water_rgb"
    )
    mat_ocean.textures[int(mujoco.mjtTextureRole.mjTEXROLE_NORMAL)] = (
        "ocean_water_nrm"
    )
    mat_ocean.texuniform = True
    mat_ocean.texrepeat = [0.10, 0.10]
    mat_ocean.roughness = 0.14
    mat_ocean.metallic = 0.05
    mat_ocean.specular = 0.85
    mat_ocean.reflectance = 0.25

    # 6. Sunlit Coastal Park Lawn Grass (infield oasis inside the boardwalk loop)
    gw = 512
    gy, gx = np.mgrid[0:gw, 0:gw]
    mow_stripe = 8.0 * np.sin(gx * 0.025)
    grass_r = 78.0 + mow_stripe
    grass_g = 148.0 + 1.2 * mow_stripe
    grass_b = 64.0 + 0.5 * mow_stripe
    grass = np.stack([grass_r, grass_g, grass_b], axis=-1)
    grass = np.clip(grass + rng.normal(0.0, 6.0, (gw, gw, 1)), 0, 255).astype(
        np.uint8
    )
    self._add_texture_2d(spec, "coastal_grass_rgb", grass)
    mat_grass = spec.add_material()
    mat_grass.name = "coastal_grass_mat"
    mat_grass.textures[int(mujoco.mjtTextureRole.mjTEXROLE_RGB)] = (
        "coastal_grass_rgb"
    )
    mat_grass.texuniform = True
    mat_grass.texrepeat = [0.25, 0.25]
    mat_grass.roughness = 0.90
    mat_grass.metallic = 0.0

    # 7. Crisp Painted Lane Markings, Concrete Curb, Pier Railings, Rocky Headland, Beach Towel
    for name, rgba, rough, metal in (
        ("lane_white_paint", [0.95, 0.96, 0.94, 1.0], 0.55, 0.0),
        ("lane_yellow_paint", [0.96, 0.78, 0.18, 1.0], 0.52, 0.0),
        ("coastal_curb_stone", [0.84, 0.81, 0.74, 1.0], 0.78, 0.0),
        ("pier_timber_post", [0.46, 0.34, 0.24, 1.0], 0.82, 0.0),
        ("pier_rope_mat", [0.76, 0.67, 0.50, 1.0], 0.92, 0.0),
        ("headland_rock_mat", [0.48, 0.46, 0.42, 1.0], 0.88, 0.0),
        ("terracotta_path_mat", [0.76, 0.44, 0.32, 1.0], 0.75, 0.0),
        ("basket_towel_coral_mat", [0.92, 0.38, 0.30, 1.0], 0.92, 0.0),
        ("basket_towel_cream_mat", [0.97, 0.94, 0.86, 1.0], 0.92, 0.0),
    ):
      mat = spec.add_material()
      mat.name = name
      mat.rgba = rgba
      mat.roughness = rough
      mat.metallic = metal
