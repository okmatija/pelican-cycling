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
"""Simulation-side MuJoCo Studio plugin for the coastal pelican cycling scene."""

from __future__ import annotations

import dataclasses
import os
import sys
import time

from mujoco.studio import messages, plugin

_HERE = os.path.dirname(os.path.abspath(__file__))
if __package__ and __package__ != "studio_plugins":
  from . import messages as ride_messages
  from .bicycle_balance_controller import BicycleBalanceController
  from .pelican_config import PelicanCyclingConfig, default_pelican_config
  from .scene_builder import PelicanSceneBuilder
  from .scene_manifest import SceneManifest
else:
  if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
  _PARENT = os.path.dirname(_HERE)
  if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)
  import messages as ride_messages
  from pelican_cycling.bicycle_balance_controller import BicycleBalanceController
  from pelican_cycling.pelican_config import PelicanCyclingConfig, default_pelican_config
  from pelican_cycling.scene_builder import PelicanSceneBuilder
  from pelican_cycling.scene_manifest import SceneManifest


_WATCH_FILES: tuple[str, ...] = (
    os.path.join(_HERE, "__init__.py"),
    os.path.join(_HERE, "entity_names.py"),
    os.path.join(_HERE, "pelican_config.py"),
    os.path.join(_HERE, "scene_manifest.py"),
    os.path.join(_HERE, "track_curve.py"),
    os.path.join(_HERE, "coastal_texture_generator.py"),
    os.path.join(_HERE, "kinematics_solver.py"),
    os.path.join(_HERE, "bicycle_balance_controller.py"),
    os.path.join(_HERE, "scene_builder.py"),
    os.path.join(_HERE, "messages.py"),
    os.path.join(_HERE, "sim_plugin.py"),
    os.path.join(_HERE, "assets", "coastal_bicycle", "model.xml"),
    os.path.join(_HERE, "assets", "coastal_pelican", "model.xml"),
)
_TELEMETRY_HZ: float = 20.0


class PelicanCyclingSimPlugin(plugin.SimPlugin):
  """Builds the procedural pelican cycling MjSpec and runs Whipple balance control."""

  _enable_road_bumps: bool = False
  _target_speed_m_s: float = 4.4

  def __init__(self) -> None:
    self._cfg: PelicanCyclingConfig = default_pelican_config()
    self._manifest: SceneManifest | None = None
    self._controller: BicycleBalanceController | None = None
    self._last_sim_time: float = 0.0
    self._last_telemetry_wall_s: float = 0.0

  @messages.handler
  def on_load_model(self, event: messages.LoadModelEvent) -> bool:
    """Builds the procedural coastal pelican cycling scene and watches local files."""
    if event.path:
      return False
    cfg = dataclasses.replace(
        default_pelican_config(),
        enable_road_bumps=bool(self._enable_road_bumps),
    )
    self._cfg = cfg
    spec, manifest = PelicanSceneBuilder(cfg).build()
    self._manifest = manifest
    self._controller = None
    self._last_sim_time = 0.0
    watch_paths = tuple(p for p in _WATCH_FILES if os.path.exists(p))
    self.handle.set_model(spec, watch=watch_paths)
    return True

  @messages.handler
  def on_hot_reload(self, event: messages.HotReloadEvent) -> None:
    """Rebuilds the live simulation in place when watched Python modules change."""
    if self in event.plugins:
      self.handle.reload()

  @messages.handler
  def on_post_model(self, event: messages.PostModelEvent) -> None:
    """Binds compiled model IDs and resets pelican + bicycle to rolling steady state."""
    if self._manifest is None:
      return
    self._controller = BicycleBalanceController(
        event.model, event.data, self._manifest
    )
    self._controller.set_target_speed(self._target_speed_m_s)
    self._controller.reset()
    self._last_sim_time = float(event.data.time)
    self._last_telemetry_wall_s = 0.0
    self._emit_telemetry(force=True)

  @messages.handler(priority=messages.Priority.INTERNAL - 1)
  def on_reset(self, event: messages.ResetEvent) -> None:
    """Restores rolling start velocity and IK-aligned pose on Studio Reset."""
    if event.key is not None or self._controller is None:
      return
    self._controller.reset()
    if hasattr(self.handle, "data") and self.handle.data is not None:
      self._last_sim_time = float(self.handle.data.time)
    else:
      self._last_sim_time = 0.0
    self._emit_telemetry(force=True)

  @messages.handler
  def on_pre_step(self, event: messages.PreStepEvent) -> None:
    """Computes real-physics balance steering, crank torque, and pelican IK."""
    if self._controller is None:
      return
    now_t = float(event.data.time)
    dt = max(float(event.model.opt.timestep), now_t - self._last_sim_time)
    self._last_sim_time = now_t
    self._controller.pre_step(dt)

  @messages.handler
  def on_post_step(self, event: messages.PostStepEvent) -> None:
    """Streams throttled ~20 Hz physics telemetry to the Studio viewer panel."""
    del event
    self._emit_telemetry(force=False)

  @messages.handler
  def on_ride_command(self, event: ride_messages.RideCommandEvent) -> None:
    """Applies discrete UI actions: speed update, squawk/bell, wind gust, bumps, reset."""
    if event.target_speed_m_s is not None:
      self._target_speed_m_s = float(event.target_speed_m_s)
      if self._controller is not None:
        self._controller.set_target_speed(self._target_speed_m_s)
    if event.trigger_squawk_bell and self._controller is not None:
      self._controller.trigger_squawk_and_bell()
    if event.trigger_wing_flap and self._controller is not None:
      self._controller.trigger_wing_flap()
    if abs(float(event.wind_gust_n)) > 1e-3 and self._controller is not None:
      self._controller.trigger_wind_gust(float(event.wind_gust_n))
    if (
        event.enable_road_bumps is not None
        and bool(event.enable_road_bumps) != self._enable_road_bumps
    ):
      self._enable_road_bumps = bool(event.enable_road_bumps)
      self.handle.reload()
      return
    if event.reset_ride and self._controller is not None:
      self._controller.reset()
      if hasattr(self.handle, "data") and self.handle.data is not None:
        self._last_sim_time = float(self.handle.data.time)
      self._emit_telemetry(force=True)

  @messages.handler
  def on_control_snapshot(
      self, event: ride_messages.RideControlSnapshot
  ) -> None:
    """Synchronizes continuous UI speed slider updates."""
    self._target_speed_m_s = float(event.target_speed_m_s)
    if self._controller is not None:
      self._controller.set_target_speed(self._target_speed_m_s)

  def _emit_telemetry(self, *, force: bool = False) -> None:
    if self._controller is None:
      return
    now_wall = time.monotonic()
    if not force and (now_wall - self._last_telemetry_wall_s) < (
        1.0 / _TELEMETRY_HZ
    ):
      return
    self._last_telemetry_wall_s = now_wall
    self.handle.send_to_viewer(self._controller.snapshot())
