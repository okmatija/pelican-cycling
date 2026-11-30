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
"""Typed Studio Event and Snapshot messages for pelican_cycling UI <-> Sim sync."""

from __future__ import annotations

import dataclasses

from mujoco.studio import messages


@dataclasses.dataclass(frozen=True)
class RideCommandEvent(messages.Event):
  """UI -> sim: speed change, squawk/bell, wing flap, wind gust, bumps, or reset."""

  target_speed_m_s: float | None = None
  trigger_squawk_bell: bool = False
  trigger_wing_flap: bool = False
  wind_gust_n: float = 0.0
  reset_ride: bool = False
  enable_road_bumps: bool | None = None


@dataclasses.dataclass(frozen=True)
class SelectCameraEvent(messages.Event):
  """UI -> viewer: switch active camera preset and follow mode."""

  camera_name: str


@dataclasses.dataclass(frozen=True)
class RideControlSnapshot(messages.Snapshot):
  """UI -> sim: latest-wins live cycling and visualization parameters."""

  target_speed_m_s: float = 4.4
  enable_road_bumps: bool = False
  show_collision_hulls: bool = False
  show_contact_arrows: bool = True
  show_sites: bool = False
  show_robotics_hud: bool = True
  follow_camera: bool = True


@dataclasses.dataclass(frozen=True)
class RideTelemetrySnapshot(messages.Snapshot):
  """Sim -> UI: latest-wins real-physics robotics and solver telemetry."""

  sim_time_s: float = 0.0
  timestep_ms: float = 2.0
  speed_m_s: float = 0.0
  target_speed_m_s: float = 4.4
  roll_deg: float = 0.0
  target_roll_deg: float = 0.0
  steer_deg: float = 0.0
  crank_rpm: float = 0.0
  crank_torque_nm: float = 0.0
  mech_power_w: float = 0.0
  kinetic_energy_j: float = 0.0
  cross_track_err_m: float = 0.0
  rear_tire_normal_n: float = 0.0
  front_tire_normal_n: float = 0.0
  friction_cone_util_pct: float = 0.0
  left_foot_err_mm: float = 0.0
  right_foot_err_mm: float = 0.0
  left_wing_err_mm: float = 0.0
  right_wing_err_mm: float = 0.0
  active_ncon: int = 0
  solver_niter: int = 0
  max_qacc: float = 0.0
  wing_stage: str = "GRIP"
  wing_eq_locked: bool = True
  wing_flap_lift_n: float = 0.0
  distance_m: float = 0.0
  laps_completed: int = 0
  squawk_active: bool = False
  wind_gust_active_n: float = 0.0
  bike_x: float = 0.0
  bike_y: float = -9.5
  bike_z: float = 0.0
  bike_yaw_rad: float = 0.0
