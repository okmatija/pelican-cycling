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
"""Viewer-side MuJoCo Studio Dear ImGui control panel and bottom-right robotics HUD."""

from __future__ import annotations

import math
import os
import sys

import mujoco
from mujoco.studio import messages
from mujoco.studio import plugin
from mujoco.studio.dear_imgui import dear_imgui as imgui
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if __package__ and __package__ != "studio_plugins":
  from . import messages as ride_messages
  from .entity_names import EntityNames
  from .pelican_config import PELICAN_CAMERAS
else:
  if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
  _PARENT = os.path.dirname(_HERE)
  if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)
  import messages as ride_messages
  from pelican_cycling.entity_names import EntityNames
  from pelican_cycling.pelican_config import PELICAN_CAMERAS


class PelicanCyclingViewerPlugin(plugin.ViewerPlugin):
  """Dear ImGui panel for speed, wing flap, wind gusts, cameras, and robotics HUD."""

  _target_speed_m_s: float = 4.4
  _enable_road_bumps: bool = False
  _follow_camera: bool = True
  _active_camera_name: str = "hero_chase"
  _show_collision_hulls: bool = False
  _show_contact_arrows: bool = True
  _show_sites: bool = False
  _show_robotics_hud: bool = True
  _camera_initialized: bool = False

  def __init__(self) -> None:
    self._names = EntityNames()
    self._telemetry = ride_messages.RideTelemetrySnapshot()
    self._camera_keys: tuple[str, ...] = tuple(PELICAN_CAMERAS.keys())
    self._camera_labels: list[str] = [
        PELICAN_CAMERAS[k].label for k in self._camera_keys
    ]
    self._smooth_lookat = np.array([0.0, -9.5, 0.92], dtype=np.float64)
    self._smooth_yaw: float = 0.0

  @messages.handler
  def on_hot_reload(self, event: messages.HotReloadEvent) -> None:
    """Rebuilds cached telemetry dataclass after hot reload adds new fields."""
    if self in event.plugins:
      self._telemetry = ride_messages.RideTelemetrySnapshot()

  @messages.handler
  def on_telemetry(self, snapshot: ride_messages.RideTelemetrySnapshot) -> None:
    """Caches latest simulation telemetry snapshot for ImGui readouts."""
    self._telemetry = snapshot

  @messages.handler
  def on_select_camera(self, event: ride_messages.SelectCameraEvent) -> None:
    """Switches active camera preset and snaps orbital view."""
    if event.camera_name in PELICAN_CAMERAS:
      self._active_camera_name = event.camera_name
      self._camera_initialized = False

  @messages.handler
  def on_update(self, event: messages.UpdateEvent) -> None:
    """Updates smooth chase camera tracking, group toggles, and contact force arrows."""
    del event
    viewer = self.viewer
    if viewer is None or viewer.model is None or viewer.data is None:
      return

    opt = viewer.vis_options
    opt.geomgroup[2] = 1
    opt.geomgroup[3] = 1 if self._show_collision_hulls else 0
    opt.sitegroup[4] = 1 if self._show_sites else 0

    preset = PELICAN_CAMERAS.get(self._active_camera_name)
    if preset is not None and (
        self._follow_camera or not self._camera_initialized
    ):
      self._update_camera(viewer, preset)
      self._camera_initialized = True

    extra: list[mujoco.MjvGeom] = []
    if self._show_contact_arrows:
      extra.extend(self._build_tire_contact_arrows(viewer.model, viewer.data))
    viewer.extra_geoms = extra

  def _update_camera(self, viewer: object, preset: object) -> None:
    cam = viewer.camera
    if preset.mode == "world":
      cam.type = int(mujoco.mjtCamera.mjCAMERA_FREE)
      cam.lookat[:] = preset.lookat_offset
      cam.azimuth = float(preset.azimuth)
      cam.elevation = float(preset.elevation)
      cam.distance = float(preset.distance)
      return

    model = viewer.model
    data = viewer.data
    bid = int(
        mujoco.mj_name2id(
            model,
            int(mujoco.mjtObj.mjOBJ_BODY),
            self._names.bike(self._names.bicycle_frame_local),
        )
    )
    if bid < 0:
      return
    pos = data.xpos[bid]
    xmat = data.xmat[bid].reshape(3, 3)
    yaw = math.atan2(float(xmat[1, 0]), float(xmat[0, 0]))
    cy, sy = math.cos(yaw), math.sin(yaw)
    ox, oy, oz = preset.lookat_offset
    target_lookat = np.array(
        [
            float(pos[0]) + cy * ox - sy * oy,
            float(pos[1]) + sy * ox + cy * oy,
            float(pos[2]) + oz,
        ],
        dtype=np.float64,
    )
    if not self._camera_initialized:
      self._smooth_lookat = target_lookat.copy()
      self._smooth_yaw = yaw
    else:
      alpha = 0.12
      self._smooth_lookat = (
          1.0 - alpha
      ) * self._smooth_lookat + alpha * target_lookat
      dyaw = (yaw - self._smooth_yaw + math.pi) % (2.0 * math.pi) - math.pi
      self._smooth_yaw += alpha * dyaw

    cam.type = int(mujoco.mjtCamera.mjCAMERA_FREE)
    cam.lookat[:] = self._smooth_lookat
    cam.azimuth = float(preset.azimuth) + math.degrees(self._smooth_yaw)
    cam.elevation = float(preset.elevation)
    cam.distance = float(preset.distance)

  def _build_tire_contact_arrows(
      self, model: mujoco.MjModel, data: mujoco.MjData
  ) -> list[mujoco.MjvGeom]:
    rear_gid = int(
        mujoco.mj_name2id(
            model,
            int(mujoco.mjtObj.mjOBJ_GEOM),
            self._names.bike("rear_tire_col"),
        )
    )
    front_gid = int(
        mujoco.mj_name2id(
            model,
            int(mujoco.mjtObj.mjOBJ_GEOM),
            self._names.bike("front_tire_col"),
        )
    )
    arrows: list[mujoco.MjvGeom] = []
    fbuf = np.zeros(6, dtype=np.float64)
    for i in range(int(data.ncon)):
      con = data.contact[i]
      g1, g2 = int(con.geom1), int(con.geom2)
      if g1 not in (rear_gid, front_gid) and g2 not in (rear_gid, front_gid):
        continue
      mujoco.mj_contactForce(model, data, i, fbuf)
      fn = max(0.0, float(fbuf[0]))
      if fn < 5.0:
        continue
      frame = np.asarray(con.frame, dtype=np.float64).reshape(3, 3)
      normal = frame[0]
      if normal[2] < 0.0:
        normal = -normal
      length = float(np.clip(fn / 240.0, 0.08, 0.55))
      p0 = np.asarray(con.pos, dtype=np.float64)
      p1 = p0 + length * normal
      geom = mujoco.MjvGeom()
      rgba = (
          np.array([0.12, 0.88, 0.92, 0.90], dtype=np.float32)
          if (g1 == rear_gid or g2 == rear_gid)
          else np.array([0.98, 0.72, 0.16, 0.90], dtype=np.float32)
      )
      mujoco.mjv_connector(
          geom,
          int(mujoco.mjtGeom.mjGEOM_ARROW),
          0.012,
          p0,
          p1,
      )
      geom.rgba[:] = rgba
      geom.emission = 0.65
      arrows.append(geom)
    return arrows

  @messages.handler
  def on_build_gui(self, event: messages.BuildGuiEvent) -> bool:
    """Builds the main control panel and bottom-right robotics telemetry HUD."""
    del event
    imgui.SetNextWindowSize(imgui.Vec2(335.0, 390.0), imgui.Cond.FirstUseEver)
    expanded, _ = imgui.Begin("Pelican Cycling###PelicanCyclingWindow")
    try:
      if expanded:
        self._build_controls_gui()
    finally:
      imgui.End()

    if self._show_robotics_hud:
      self._build_bottom_right_robotics_hud_gui()
    return False

  def _build_controls_gui(self) -> None:
    tbl_flags = int(imgui.TableFlags.SizingStretchProp) | int(
        imgui.TableFlags.NoPadOuterX
    )
    if imgui.BeginTable("##pelican_controls", 2, tbl_flags):
      imgui.TableSetupColumn("Label", int(imgui.TableColumnFlags.WidthFixed))
      imgui.TableSetupColumn(
          "Control", int(imgui.TableColumnFlags.WidthStretch)
      )

      imgui.TableNextRow()
      imgui.TableNextColumn()
      imgui.AlignTextToFramePadding()
      imgui.TextUnformatted("Speed (m/s):")
      imgui.TableNextColumn()
      imgui.SetNextItemWidth(-1)
      changed, new_speed = imgui.SliderFloat(
          "##target_speed", float(self._target_speed_m_s), 2.4, 7.0, "%.1f"
      )
      if changed:
        self._target_speed_m_s = float(new_speed)
        self._send_control_snapshot()

      imgui.TableNextRow()
      imgui.TableNextColumn()
      imgui.AlignTextToFramePadding()
      imgui.TextUnformatted("Camera:")
      imgui.TableNextColumn()
      imgui.SetNextItemWidth(-1)
      cur_idx = (
          self._camera_keys.index(self._active_camera_name)
          if self._active_camera_name in self._camera_keys
          else 0
      )
      cam_changed, next_idx = imgui.Combo(
          "##camera_preset", cur_idx, self._camera_labels
      )
      if cam_changed and 0 <= next_idx < len(self._camera_keys):
        self._active_camera_name = self._camera_keys[next_idx]
        self._camera_initialized = False

      imgui.EndTable()

    if imgui.Button("Wing Flap (No-Hands)###WingFlapBtn"):
      self.viewer.send_to_sim(
          ride_messages.RideCommandEvent(trigger_wing_flap=True)
      )
    imgui.SameLine()
    if imgui.Button("Squawk & Bell###SquawkBellBtn"):
      self.viewer.send_to_sim(
          ride_messages.RideCommandEvent(trigger_squawk_bell=True)
      )

    if imgui.Button("Wind Gust (22 N)###WindGustBtn"):
      self.viewer.send_to_sim(ride_messages.RideCommandEvent(wind_gust_n=22.0))
    imgui.SameLine()
    if imgui.Button("Reset###ResetRideBtn"):
      self.viewer.send_to_sim(ride_messages.RideCommandEvent(reset_ride=True))
      self._camera_initialized = False

    imgui.Separator()
    _, self._follow_camera = imgui.Checkbox(
        "Follow Bike Camera", self._follow_camera
    )
    _, self._show_robotics_hud = imgui.Checkbox(
        "Bottom-Right Robotics HUD", self._show_robotics_hud
    )
    bumps_changed, new_bumps = imgui.Checkbox(
        "Boardwalk Road Bumps", self._enable_road_bumps
    )
    if bumps_changed:
      self._enable_road_bumps = bool(new_bumps)
      self.viewer.send_to_sim(
          ride_messages.RideCommandEvent(
              enable_road_bumps=self._enable_road_bumps
          )
      )
    _, self._show_contact_arrows = imgui.Checkbox(
        "Tire Contact Force Arrows", self._show_contact_arrows
    )
    _, self._show_collision_hulls = imgui.Checkbox(
        "Show Collision Hulls (Group 3)", self._show_collision_hulls
    )
    _, self._show_sites = imgui.Checkbox(
        "Show Coupling Sites (Group 4)", self._show_sites
    )

  def _build_bottom_right_robotics_hud_gui(self) -> None:
    """Pins a dense robotics & MuJoCo solver telemetry HUD to bottom-right."""
    t = self._telemetry
    ds = imgui.GetIO().DisplaySize
    if ds.x > 64.0 and ds.y > 64.0:
      imgui.SetNextWindowPos(
          imgui.Vec2(float(ds.x) - 16.0, float(ds.y) - 16.0),
          imgui.Cond.Always,
          imgui.Vec2(1.0, 1.0),
      )
    imgui.SetNextWindowBgAlpha(0.84)
    hud_flags = (
        int(imgui.WindowFlags.NoDecoration)
        | int(imgui.WindowFlags.AlwaysAutoResize)
        | int(imgui.WindowFlags.NoSavedSettings)
        | int(imgui.WindowFlags.NoFocusOnAppearing)
        | int(imgui.WindowFlags.NoNav)
        | int(imgui.WindowFlags.NoMove)
        | int(imgui.WindowFlags.NoInputs)
    )
    expanded, _ = imgui.Begin("##RoboticsMetricsHUD", None, hud_flags)
    try:
      if expanded:
        eq_txt = "LOCK" if t.wing_eq_locked else "FREE"
        imgui.TextUnformatted(
            f"ROBOTICS TELEMETRY  |  STAGE: {t.wing_stage} (eq_grip: {eq_txt})"
        )
        imgui.Separator()
        tbl_flags = int(imgui.TableFlags.SizingStretchProp) | int(
            imgui.TableFlags.NoPadOuterX
        )
        if imgui.BeginTable("##robotics_hud_tbl", 2, tbl_flags):
          imgui.TableSetupColumn(
              "Metric", int(imgui.TableColumnFlags.WidthFixed)
          )
          imgui.TableSetupColumn(
              "Value", int(imgui.TableColumnFlags.WidthStretch)
          )
          rows = (
              (
                  "Speed / Cadence:",
                  (
                      f"{t.speed_m_s:.2f} / {t.target_speed_m_s:.1f} m/s "
                      f" ({t.crank_rpm:.0f} RPM)"
                  ),
              ),
              (
                  "Roll / Steer / e_y:",
                  (
                      f"{t.roll_deg:+.1f}/{t.target_roll_deg:+.1f} deg |"
                      f" {t.steer_deg:+.1f} deg | {t.cross_track_err_m:+.2f} m"
                  ),
              ),
              (
                  "Tire F_z (R / F):",
                  (
                      f"{t.rear_tire_normal_n:5.1f} N /"
                      f" {t.front_tire_normal_n:5.1f} N"
                  ),
              ),
              (
                  "Friction Cone Util:",
                  f"{t.friction_cone_util_pct:4.1f} %  (ncon={t.active_ncon})",
              ),
              (
                  "Closed-Chain Foot:",
                  (
                      f"L {t.left_foot_err_mm:4.1f} mm  |  R"
                      f" {t.right_foot_err_mm:4.1f} mm"
                  ),
              ),
              (
                  "Wing Grip Residual:",
                  (
                      f"L {t.left_wing_err_mm:5.1f} mm | R"
                      f" {t.right_wing_err_mm:5.1f} mm"
                  ),
              ),
              (
                  "Torque / Power / KE:",
                  (
                      f"{t.crank_torque_nm:+5.1f} Nm | {t.mech_power_w:5.1f} W"
                      f" | {t.kinetic_energy_j:5.1f} J"
                  ),
              ),
              (
                  "Solver / Cond:",
                  (
                      f"dt={t.timestep_ms:.1f} ms | niter={t.solver_niter:2d} |"
                      f" max|qacc|={t.max_qacc:5.1f}"
                  ),
              ),
          )
          for label, val in rows:
            imgui.TableNextRow()
            imgui.TableNextColumn()
            imgui.TextUnformatted(label)
            imgui.TableNextColumn()
            imgui.TextUnformatted(val)
          imgui.EndTable()
    finally:
      imgui.End()

  def _send_control_snapshot(self) -> None:
    if self.viewer is None:
      return
    self.viewer.send_to_sim(
        ride_messages.RideControlSnapshot(
            target_speed_m_s=self._target_speed_m_s,
            enable_road_bumps=self._enable_road_bumps,
            show_collision_hulls=self._show_collision_hulls,
            show_contact_arrows=self._show_contact_arrows,
            show_sites=self._show_sites,
            show_robotics_hud=self._show_robotics_hud,
            follow_camera=self._follow_camera,
        )
    )
