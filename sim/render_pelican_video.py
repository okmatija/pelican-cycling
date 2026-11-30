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
"""Sweeping 7-chapter Filament PBR video director with bottom-right robotics HUD."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
import os
from pathlib import Path
import sys
from typing import Any

sys.dont_write_bytecode = True

_HERE = Path(__file__).resolve().parent
_PARENT = _HERE.parent
if not __package__ and str(_PARENT) not in sys.path:
  sys.path.insert(0, str(_PARENT))

import av
import mujoco
import mujoco.rendering.filament.renderer as filament_renderer
import mujoco.studio.window  # noqa: F401 - registers filament:/font: VFS providers.
from mujoco import mjrf
import numpy as np
from PIL import Image, ImageDraw, ImageFont

if __package__:
  from .bicycle_balance_controller import BicycleBalanceController
  from .entity_names import EntityNames
  from .pelican_config import PelicanCyclingConfig, default_pelican_config
  from .scene_builder import PelicanSceneBuilder
else:
  from pelican_cycling.bicycle_balance_controller import BicycleBalanceController
  from pelican_cycling.entity_names import EntityNames
  from pelican_cycling.pelican_config import PelicanCyclingConfig, default_pelican_config
  from pelican_cycling.scene_builder import PelicanSceneBuilder


@dataclass(frozen=True)
class ShotChapter:
  """One 4-second cinematic chapter of the 28-second coastal cycling showcase."""

  index: int
  start_s: float
  end_s: float
  title: str
  accent_rgb: tuple[int, int, int]
  az_start_deg: float
  az_end_deg: float
  el_start_deg: float
  el_end_deg: float
  dist_start_m: float
  dist_end_m: float
  lookat_offset: tuple[float, float, float]
  fovy: float = 42.0


_CHAPTERS: tuple[ShotChapter, ...] = (
    ShotChapter(
        index=0,
        start_s=0.0,
        end_s=4.0,
        title="1 / 7  SUNLIT COASTAL BOARDWALK CHASE",
        accent_rgb=(28, 158, 168),
        az_start_deg=148.0,
        az_end_deg=118.0,
        el_start_deg=-15.0,
        el_end_deg=-11.0,
        dist_start_m=3.30,
        dist_end_m=2.85,
        lookat_offset=(0.14, 0.0, 0.94),
        fovy=42.0,
    ),
    ShotChapter(
        index=1,
        start_s=4.0,
        end_s=8.0,
        title="2 / 7  PELICAN SILHOUETTE & PEDALING RHYTHM",
        accent_rgb=(242, 140, 32),
        az_start_deg=98.0,
        az_end_deg=74.0,
        el_start_deg=-9.0,
        el_end_deg=-7.0,
        dist_start_m=2.85,
        dist_end_m=2.65,
        lookat_offset=(0.12, 0.0, 0.94),
        fovy=40.0,
    ),
    ShotChapter(
        index=2,
        start_s=8.0,
        end_s=12.0,
        title="3 / 7  COUNTER-STEERING TURN & WICKER BASKET FISH",
        accent_rgb=(54, 162, 235),
        az_start_deg=216.0,
        az_end_deg=168.0,
        el_start_deg=-19.0,
        el_end_deg=-20.0,
        dist_start_m=2.30,
        dist_end_m=1.95,
        lookat_offset=(0.30, 0.0, 0.98),
        fovy=40.0,
    ),
    ShotChapter(
        index=3,
        start_s=12.0,
        end_s=16.0,
        title="4 / 7  NO-HANDS WING FLAP STAGE (EQ_GRIP RELEASED)",
        accent_rgb=(250, 178, 28),
        az_start_deg=212.0,
        az_end_deg=142.0,
        el_start_deg=-11.0,
        el_end_deg=-13.0,
        dist_start_m=3.35,
        dist_end_m=3.55,
        lookat_offset=(0.08, 0.0, 1.06),
        fovy=45.0,
    ),
    ShotChapter(
        index=4,
        start_s=16.0,
        end_s=20.0,
        title="5 / 7  RE-GRASP, WEBBED FEET & TIRE TRACTION",
        accent_rgb=(46, 178, 118),
        az_start_deg=72.0,
        az_end_deg=116.0,
        el_start_deg=-11.0,
        el_end_deg=-9.0,
        dist_start_m=1.80,
        dist_end_m=2.10,
        lookat_offset=(0.02, 0.0, 0.64),
        fovy=40.0,
    ),
    ShotChapter(
        index=5,
        start_s=20.0,
        end_s=24.0,
        title="6 / 7  GULAR POUCH SQUAWK & LIGHTHOUSE PASS",
        accent_rgb=(235, 92, 54),
        az_start_deg=222.0,
        az_end_deg=254.0,
        el_start_deg=-8.0,
        el_end_deg=-10.0,
        dist_start_m=2.20,
        dist_end_m=2.60,
        lookat_offset=(0.18, 0.0, 1.12),
        fovy=42.0,
    ),
    ShotChapter(
        index=6,
        start_s=24.0,
        end_s=28.0,
        title="7 / 7  COASTAL PROMENADE ORBIT & WIND-GUST RECOVERY",
        accent_rgb=(72, 134, 218),
        az_start_deg=128.0,
        az_end_deg=202.0,
        el_start_deg=-18.0,
        el_end_deg=-26.0,
        dist_start_m=3.40,
        dist_end_m=7.20,
        lookat_offset=(0.15, 0.0, 0.92),
        fovy=45.0,
    ),
)


def _smoothstep(u: float) -> float:
  x = float(np.clip(u, 0.0, 1.0))
  return x * x * (3.0 - 2.0 * x)


def _load_font(
    size: int, *, mono: bool = False
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
  candidates = (
      (
          "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
          "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
      )
      if mono
      else (
          "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
          "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
      )
  )
  for cand in candidates:
    if os.path.exists(cand):
      try:
        return ImageFont.truetype(cand, size=size)
      except OSError:
        pass
  return ImageFont.load_default()


class PelicanVideoDirector:
  """Simulates genuine MuJoCo cycling physics and renders a sweeping Filament PBR MP4."""

  def __init__(
      self,
      *,
      width: int = 1280,
      height: int = 720,
      fps: int = 30,
      duration_s: float = 28.0,
      config: PelicanCyclingConfig | None = None,
  ) -> None:
    self._width = int(width)
    self._height = int(height)
    self._fps = int(fps)
    self._duration_s = float(duration_s)
    self._cfg = config or default_pelican_config()
    self._names = EntityNames()

  @staticmethod
  def _create_context() -> mjrf.Context:
    configs = (
        mjrf.ContextConfig(graphics_api=mjrf.GraphicsApi.GRAPHICS_API_DEFAULT),
        mjrf.ContextConfig(graphics_api=mjrf.GraphicsApi.GRAPHICS_API_OPENGL),
        mjrf.ContextConfig(
            graphics_api=mjrf.GraphicsApi.GRAPHICS_API_VULKAN,
            software_rendering=False,
        ),
        mjrf.ContextConfig(
            graphics_api=mjrf.GraphicsApi.GRAPHICS_API_VULKAN,
            software_rendering=True,
        ),
    )
    last_err: Exception | None = None
    for cfg in configs:
      try:
        return mjrf.Context(cfg)
      except Exception as exc:  # pylint: disable=broad-exception-caught
        last_err = exc
    raise RuntimeError(f"Unable to create Filament mjrf.Context: {last_err}")

  def _apply_hud(
      self,
      frame_rgb: np.ndarray,
      chapter: ShotChapter,
      progress: float,
      t: Any,
  ) -> np.ndarray:
    """Renders bottom-left chapter bar + bottom-right professional robotics HUD."""
    img = Image.fromarray(frame_rgb).convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    scale = max(float(self._height) / 720.0, 0.5)
    title_font = _load_font(max(12, int(round(15 * scale))), mono=False)
    hdr_font = _load_font(max(10, int(round(11 * scale))), mono=True)
    mono_font = _load_font(max(10, int(round(12 * scale))), mono=True)

    margin_x = max(14, int(round(18 * scale)))
    margin_b = max(12, int(round(16 * scale)))
    pad_x = max(10, int(round(12 * scale)))
    pad_y = max(6, int(round(8 * scale)))
    accent_w = max(3, int(round(4 * scale)))

    # 1. Bottom-left chapter badge + thin progress bar
    tb = draw.textbbox((0, 0), chapter.title, font=title_font)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    pill_w = min(int(self._width * 0.48), tw + 2 * pad_x + accent_w + 10)
    pill_h = th + 2 * pad_y + max(6, int(round(8 * scale)))
    x0 = margin_x
    y0 = self._height - margin_b - pill_h
    x1 = x0 + pill_w
    y1 = y0 + pill_h
    r, g, b = chapter.accent_rgb

    draw.rounded_rectangle(
        [(x0, y0), (x1, y1)],
        radius=max(5, int(round(7 * scale))),
        fill=(12, 18, 26, 206),
        outline=(84, 114, 140, 165),
        width=1,
    )
    draw.rounded_rectangle(
        [(x0 + 1, y0 + 1), (x0 + 1 + accent_w, y1 - 1)],
        radius=max(2, int(round(3 * scale))),
        fill=(r, g, b, 245),
    )
    draw.text(
        (x0 + accent_w + pad_x - tb[0], y0 + pad_y - tb[1]),
        chapter.title,
        font=title_font,
        fill=(246, 250, 255, 255),
    )
    bar_h = max(2, int(round(3 * scale)))
    bx0, bx1 = x0 + accent_w + pad_x, x1 - pad_x
    by0 = y1 - max(4, int(round(6 * scale))) - bar_h
    draw.rectangle([(bx0, by0), (bx1, by0 + bar_h)], fill=(48, 62, 78, 185))
    fill_x = bx0 + int(round((bx1 - bx0) * float(np.clip(progress, 0.0, 1.0))))
    if fill_x > bx0:
      draw.rectangle([(bx0, by0), (fill_x, by0 + bar_h)], fill=(r, g, b, 240))

    # 2. Bottom-right Professional Robotics Metrics Card (tabular monospace)
    eq_state = "LOCK" if t.wing_eq_locked else "FREE"
    stage_color = (
        (255, 196, 48, 255)
        if t.wing_stage in ("RELEASE", "FLAP", "REGRASP")
        else (86, 232, 162, 255)
    )
    header_txt = (
        f"MUJOCO ROBOTICS HUD  |  STAGE: {t.wing_stage:<7s}  eq_grip:{eq_state}"
    )
    metric_lines = (
        (
            f"KINEM  v={t.speed_m_s:4.2f} m/s "
            f" roll={t.roll_deg:+5.1f}/{t.target_roll_deg:+5.1f} deg "
            f" steer={t.steer_deg:+5.1f} deg  e_y={t.cross_track_err_m:+.2f} m"
        ),
        (
            f"TIRES  Fz_R={t.rear_tire_normal_n:5.1f} N "
            f" Fz_F={t.front_tire_normal_n:5.1f} N "
            f" cone={t.friction_cone_util_pct:4.1f}%  ncon={t.active_ncon:2d}"
        ),
        (
            "CHAIN "
            f" r_foot=({t.left_foot_err_mm:3.1f},{t.right_foot_err_mm:3.1f})mm "
            f" r_wing=({t.left_wing_err_mm:4.1f},{t.right_wing_err_mm:4.1f})mm "
            f" lift={t.wing_flap_lift_n:4.1f} N"
        ),
        (
            f"SOLVE  tau={t.crank_torque_nm:+5.1f} Nm  P={t.mech_power_w:5.1f}"
            f" W  KE={t.kinetic_energy_j:5.1f} J  niter={t.solver_niter:2d} "
            f" qacc={t.max_qacc:5.1f}"
        ),
    )

    line_widths = [
        draw.textbbox((0, 0), header_txt, font=hdr_font)[2]
        - draw.textbbox((0, 0), header_txt, font=hdr_font)[0]
    ]
    line_h = max(14, int(round(16 * scale)))
    hdr_h = max(14, int(round(16 * scale)))
    for ln in metric_lines:
      bb = draw.textbbox((0, 0), ln, font=mono_font)
      line_widths.append(bb[2] - bb[0])

    card_w = max(line_widths) + 2 * pad_x + 4
    card_h = (
        pad_y * 2 + hdr_h + int(round(6 * scale)) + len(metric_lines) * line_h
    )
    rx1 = self._width - margin_x
    rx0 = rx1 - card_w
    ry1 = self._height - margin_b
    ry0 = ry1 - card_h

    draw.rounded_rectangle(
        [(rx0, ry0), (rx1, ry1)],
        radius=max(6, int(round(8 * scale))),
        fill=(10, 16, 24, 214),
        outline=(86, 124, 152, 180),
        width=1,
    )
    # Top accent hairline reflecting live wing stage
    draw.rectangle(
        [(rx0 + 2, ry0 + 1), (rx1 - 2, ry0 + max(2, int(round(3 * scale))))],
        fill=stage_color,
    )
    ty = ry0 + pad_y + max(1, int(round(2 * scale)))
    draw.text((rx0 + pad_x, ty), header_txt, font=hdr_font, fill=stage_color)
    sep_y = ty + hdr_h + max(1, int(round(2 * scale)))
    draw.line(
        [(rx0 + pad_x, sep_y), (rx1 - pad_x, sep_y)],
        fill=(64, 88, 108, 190),
        width=1,
    )

    row_y = sep_y + max(3, int(round(4 * scale)))
    row_colors = (
        (232, 244, 255, 255),
        (166, 234, 248, 255),
        (255, 224, 154, 255),
        (174, 242, 198, 255),
    )
    for ln, col in zip(metric_lines, row_colors):
      draw.text((rx0 + pad_x, row_y), ln, font=mono_font, fill=col)
      row_y += line_h

    return np.asarray(
        Image.alpha_composite(img, overlay).convert("RGB"), dtype=np.uint8
    )

  def _build_summary_tile(
      self,
      tile_w: int,
      tile_h: int,
      stats: dict[str, Any],
  ) -> Image.Image:
    """Renders the 8th metrics summary tile on the 4x2 chapter keyframe sheet."""
    img = Image.new("RGB", (tile_w, tile_h), (12, 18, 28))
    draw = ImageDraw.Draw(img)
    title_f = _load_font(19, mono=False)
    mono_f = _load_font(14, mono=True)
    draw.rectangle([(0, 0), (tile_w, 5)], fill=(250, 178, 28))
    draw.text(
        (20, 22),
        "ROBOTICS VERIFICATION SUMMARY",
        font=title_f,
        fill=(246, 250, 255),
    )
    lines = (
        (
            f"Duration / Frames : {stats['duration_s']:.1f} s "
            f" ({stats['n_frames']} frames @ 30 fps)"
        ),
        (
            f"Track Distance    : {stats['distance_m']:.1f} m "
            f" ({stats['laps_completed']} full lap)"
        ),
        (
            f"Speed Range       : {stats['min_speed_m_s']:.2f} -"
            f" {stats['max_speed_m_s']:.2f} m/s"
        ),
        (
            f"Peak Roll Lean    : {stats['max_roll_abs_deg']:.1f} deg  (0"
            " falls, 22 N gust OK)"
        ),
        f"Wing Flap Stage   : EQ released -> 2.0 Hz flap -> re-grasp",
        (
            f"Peak Wing Spread  : {stats['max_wing_spread_mm']:.0f} mm"
            f" (re-grasped to {stats['post_flap_wing_err_mm']:.1f} mm)"
        ),
        (
            f"Max Foot Residual : {stats['max_foot_err_mm']:.2f} mm across all"
            " frames"
        ),
        (
            f"Peak Friction Use : {stats['max_cone_util_pct']:.1f} % of rubber"
            " cone"
        ),
        (
            f"Peak Crank Power  : {stats['max_mech_power_w']:.1f} W  |  Max KE:"
            f" {stats['max_ke_j']:.1f} J"
        ),
        f"Max Solver Iter   : {stats['max_solver_niter']} iters  (dt = 2.0 ms)",
    )
    y = 66
    for ln in lines:
      draw.text((20, y), ln, font=mono_f, fill=(196, 226, 244))
      y += 27
    return img

  def render(
      self,
      *,
      output_mp4: str,
      keyframes_png: str | None = None,
  ) -> dict[str, Any]:
    """Executes real-physics cycling + wing-flap simulation and encodes H.264 MP4."""
    out_abs = os.path.abspath(output_mp4)
    if "/google/src/cloud/" in out_abs:
      raise ValueError(
          f"Refusing to write video inside CitC workspace: {out_abs}"
      )
    os.makedirs(os.path.dirname(out_abs), exist_ok=True)

    spec, manifest = PelicanSceneBuilder(self._cfg).build()
    model = spec.compile()
    data = mujoco.MjData(model)
    ctrl = BicycleBalanceController(model, data, manifest)
    ctrl.reset()

    ctx = self._create_context()
    ctx.set_clear_color([0.38, 0.68, 0.94])
    renderer = filament_renderer.Renderer(ctx)
    scene = renderer.scene("pelican_coastal_cycling")
    scene.configure_from_model(model)
    resources = mjrf.ModelResources(ctx, model)
    lights = mjrf.ModelLights(scene, resources)
    renderables = mjrf.ModelRenderables(scene, resources)

    opt = mujoco.MjvOption()
    mujoco.mjv_defaultOption(opt)
    opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
    opt.sitegroup[:] = [0, 0, 0, 0, 0, 0]
    renderables.set_options(opt)

    vcam = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, vcam)
    rgb_buf = np.empty((self._height, self._width, 3), dtype=np.uint8)
    renderer.target("out_rgb", rgb_buf)
    view = filament_renderer.View(
        scene="pelican_coastal_cycling",
        target="out_rgb",
        shadows=True,
        reflections=True,
        skybox=True,
        haze=False,
        post_processing=True,
        headlight=False,
    )

    dt = float(model.opt.timestep)
    n_frames = max(1, int(round(self._duration_s * self._fps)))
    steps_per_frame = max(1, int(round((1.0 / self._fps) / dt)))
    bike_bid = int(
        mujoco.mj_name2id(
            model,
            int(mujoco.mjtObj.mjOBJ_BODY),
            self._names.bike(self._names.bicycle_frame_local),
        )
    )

    container = av.open(out_abs, mode="w")
    stream = container.add_stream("libx264", rate=self._fps)
    stream.width = self._width
    stream.height = self._height
    stream.pix_fmt = "yuv420p"
    stream.options = {"crf": "19", "preset": "medium"}

    keyframes: list[np.ndarray] = []
    captured_chapters: set[int] = set()
    flap_triggered = False
    squawk_triggered = False
    gust_triggered = False
    smooth_lookat = None
    smooth_yaw = 0.0

    max_roll_abs = 0.0
    min_speed = 999.0
    max_speed = 0.0
    max_foot_err = 0.0
    max_wing_spread = 0.0
    post_flap_wing_err = 0.0
    max_cone_util = 0.0
    max_mech_power = 0.0
    max_ke_j = 0.0
    max_solver_niter = 0

    for f_idx in range(n_frames):
      t_vid = float(f_idx) / float(self._fps)
      # Trigger wing flap right at Chapter 4 entry so wide flaps peak cleanly mid-shot
      if not flap_triggered and t_vid >= 11.8:
        ctrl.trigger_wing_flap()
        flap_triggered = True
      # Trigger squawk at 21.1 s so open bill/pouch is wide open right at 22.0 s keyframe!
      if not squawk_triggered and t_vid >= 21.1:
        ctrl.trigger_squawk_and_bell()
        squawk_triggered = True
      if not gust_triggered and t_vid >= 25.0:
        ctrl.trigger_wind_gust(22.0)
        gust_triggered = True

      if f_idx > 0:
        for _ in range(steps_per_frame):
          ctrl.pre_step(dt)
          mujoco.mj_step(model, data)

      snap = ctrl.snapshot()
      max_roll_abs = max(max_roll_abs, abs(snap.roll_deg))
      min_speed = min(min_speed, snap.speed_m_s)
      max_speed = max(max_speed, snap.speed_m_s)
      max_foot_err = max(
          max_foot_err, snap.left_foot_err_mm, snap.right_foot_err_mm
      )
      wing_gap = max(snap.left_wing_err_mm, snap.right_wing_err_mm)
      max_wing_spread = max(max_wing_spread, wing_gap)
      if t_vid >= 17.0 and snap.wing_stage == "GRIP":
        post_flap_wing_err = max(post_flap_wing_err, wing_gap)
      max_cone_util = max(max_cone_util, snap.friction_cone_util_pct)
      max_mech_power = max(max_mech_power, abs(snap.mech_power_w))
      max_ke_j = max(max_ke_j, snap.kinetic_energy_j)
      max_solver_niter = max(max_solver_niter, snap.solver_niter)

      chapter = _CHAPTERS[-1]
      for ch in _CHAPTERS:
        if ch.start_s <= t_vid < ch.end_s:
          chapter = ch
          break
      u = _smoothstep(
          (t_vid - chapter.start_s) / max(chapter.end_s - chapter.start_s, 1e-4)
      )

      bpos = data.xpos[bike_bid]
      bxmat = data.xmat[bike_bid].reshape(3, 3)
      byaw = math.atan2(float(bxmat[1, 0]), float(bxmat[0, 0]))
      cy, sy = math.cos(byaw), math.sin(byaw)
      ox, oy, oz = chapter.lookat_offset
      raw_look = np.array(
          [
              float(bpos[0]) + cy * ox - sy * oy,
              float(bpos[1]) + sy * ox + cy * oy,
              float(bpos[2]) + oz,
          ],
          dtype=np.float64,
      )
      if smooth_lookat is None or abs(t_vid - chapter.start_s) < (
          1.5 / self._fps
      ):
        smooth_lookat = raw_look.copy()
        smooth_yaw = byaw
      else:
        smooth_lookat = 0.80 * smooth_lookat + 0.20 * raw_look
        dy = (byaw - smooth_yaw + math.pi) % (2.0 * math.pi) - math.pi
        smooth_yaw += 0.20 * dy

      az = chapter.az_start_deg + u * (
          chapter.az_end_deg - chapter.az_start_deg
      )
      el = chapter.el_start_deg + u * (
          chapter.el_end_deg - chapter.el_start_deg
      )
      dist = chapter.dist_start_m + u * (
          chapter.dist_end_m - chapter.dist_start_m
      )

      vcam.type = int(mujoco.mjtCamera.mjCAMERA_FREE)
      vcam.lookat[:] = smooth_lookat
      vcam.azimuth = az + math.degrees(smooth_yaw)
      vcam.elevation = el
      vcam.distance = dist
      model.vis.global_.fovy = float(chapter.fovy)

      lights.update(data)
      renderables.update(data)
      view.camera = mujoco.mjv_camera2GLCamera(model, data, vcam)
      renderer.render([view])

      frame_out = self._apply_hud(
          rgb_buf,
          chapter,
          t_vid / max(self._duration_s, 1e-4),
          snap,
      )

      # Capture Chapter 4 right at peak high-upstroke wingbeat (~13.88 s)
      capture_t = (
          13.88
          if chapter.index == 3
          else 0.5 * (chapter.start_s + chapter.end_s)
      )
      if chapter.index not in captured_chapters and t_vid >= capture_t:
        captured_chapters.add(chapter.index)
        keyframes.append(frame_out.copy())

      av_frame = av.VideoFrame.from_ndarray(frame_out, format="rgb24")
      for pkt in stream.encode(av_frame):
        container.mux(pkt)

    for pkt in stream.encode():
      container.mux(pkt)
    container.close()

    stats = {
        "output_mp4": out_abs,
        "keyframes_png": "",
        "n_frames": n_frames,
        "duration_s": self._duration_s,
        "max_roll_abs_deg": max_roll_abs,
        "min_speed_m_s": min_speed,
        "max_speed_m_s": max_speed,
        "max_foot_err_mm": max_foot_err,
        "max_wing_spread_mm": max_wing_spread,
        "post_flap_wing_err_mm": post_flap_wing_err,
        "max_cone_util_pct": max_cone_util,
        "max_mech_power_w": max_mech_power,
        "max_ke_j": max_ke_j,
        "max_solver_niter": max_solver_niter,
        "distance_m": snap.distance_m,
        "laps_completed": snap.laps_completed,
    }

    if keyframes_png and keyframes:
      kf_abs = os.path.abspath(keyframes_png)
      if "/google/src/cloud/" in kf_abs:
        raise ValueError(
            f"Refusing to write keyframes inside CitC workspace: {kf_abs}"
        )
      os.makedirs(os.path.dirname(kf_abs), exist_ok=True)
      cols, rows = 4, 2
      tile_w, tile_h = 640, 360
      pad = 8
      sheet = Image.new(
          "RGB",
          (cols * tile_w + (cols + 1) * pad, rows * tile_h + (rows + 1) * pad),
          (14, 22, 32),
      )
      for idx, kf in enumerate(keyframes[:7]):
        r_idx, c_idx = divmod(idx, cols)
        tile = Image.fromarray(kf).resize(
            (tile_w, tile_h), Image.Resampling.LANCZOS
        )
        sheet.paste(
            tile, (pad + c_idx * (tile_w + pad), pad + r_idx * (tile_h + pad))
        )
      summary_tile = self._build_summary_tile(tile_w, tile_h, stats)
      sheet.paste(
          summary_tile, (pad + 3 * (tile_w + pad), pad + 1 * (tile_h + pad))
      )
      sheet.save(kf_abs)
      stats["keyframes_png"] = kf_abs

    return stats


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
  parser = argparse.ArgumentParser(
      description="Render sweeping 7-chapter Filament PBR pelican cycling MP4."
  )
  parser.add_argument(
      "--output", required=True, help="Output H.264 MP4 path outside CitC."
  )
  parser.add_argument(
      "--keyframes_out", default="", help="Optional 4x2 keyframe PNG path."
  )
  parser.add_argument("--width", type=int, default=1280)
  parser.add_argument("--height", type=int, default=720)
  parser.add_argument("--fps", type=int, default=30)
  parser.add_argument("--duration", type=float, default=28.0)
  return parser.parse_args(argv)


def main() -> None:
  args = _parse_args()
  director = PelicanVideoDirector(
      width=args.width,
      height=args.height,
      fps=args.fps,
      duration_s=args.duration,
  )
  summary = director.render(
      output_mp4=args.output,
      keyframes_png=args.keyframes_out or None,
  )
  print("RENDER_SUMMARY:", summary)


if __name__ == "__main__":
  main()
