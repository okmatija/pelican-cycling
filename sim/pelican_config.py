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
"""Metric geometry, coastal track layout, controller gains, and camera presets."""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class BicycleGeometry:
  """Metric cruiser bicycle coordinates in `bicycle_frame` (meters, +X fwd, +Z up)."""

  wheel_radius_m: float = 0.340
  tire_tube_radius_m: float = 0.028
  rim_radius_m: float = 0.312
  bottom_bracket_pos: tuple[float, float, float] = (0.000, 0.000, 0.310)
  rear_axle_pos: tuple[float, float, float] = (-0.470, 0.000, 0.340)
  front_axle_pos: tuple[float, float, float] = (0.640, 0.000, 0.340)
  head_tube_pos: tuple[float, float, float] = (0.440, 0.000, 0.780)
  head_tube_rake_deg: float = 20.0
  seat_tube_top_pos: tuple[float, float, float] = (-0.170, 0.000, 0.780)
  saddle_top_pos: tuple[float, float, float] = (-0.195, 0.000, 0.855)
  crank_length_m: float = 0.145
  pedal_half_track_y_m: float = 0.135
  grip_pos_left: tuple[float, float, float] = (0.200, 0.300, 1.020)
  grip_pos_right: tuple[float, float, float] = (0.200, -0.300, 1.020)
  basket_center_pos: tuple[float, float, float] = (0.555, 0.000, 0.865)
  basket_inner_size: tuple[float, float, float] = (0.190, 0.270, 0.165)
  gear_ratio: float = 2.0
  bike_total_mass_kg: float = 15.2

  @property
  def steering_axis(self) -> tuple[float, float, float]:
    """Unit head-tube steering axis tilted back by `head_tube_rake_deg`."""
    rad = math.radians(self.head_tube_rake_deg)
    return (-math.sin(rad), 0.0, math.cos(rad))

  @property
  def mechanical_trail_m(self) -> float:
    """Positive caster trail distance on the ground plane in meters."""
    ax, _, az = self.steering_axis
    hx, _, hz = self.head_tube_pos
    x_ground = hx - (hz / az) * ax
    return x_ground - self.front_axle_pos[0]

  @property
  def wheelbase_m(self) -> float:
    """Distance between rear and front wheel axles in meters."""
    return self.front_axle_pos[0] - self.rear_axle_pos[0]


@dataclass(frozen=True)
class PelicanGeometry:
  """Metric American White Pelican anatomy anchored at saddle mount (0, 0, 0)."""

  # Pelvis origin sits at saddle_top_pos (-0.195, 0.0, 0.855) in bicycle_frame
  hip_offset_left: tuple[float, float, float] = (0.040, 0.132, 0.015)
  hip_offset_right: tuple[float, float, float] = (0.040, -0.132, 0.015)
  upper_leg_length_m: float = 0.380
  lower_leg_length_m: float = 0.385
  foot_sole_offset: tuple[float, float, float] = (0.025, 0.000, -0.024)

  shoulder_offset_left: tuple[float, float, float] = (0.085, 0.165, 0.295)
  shoulder_offset_right: tuple[float, float, float] = (0.085, -0.165, 0.295)
  upper_wing_length_m: float = 0.290
  fore_wing_length_m: float = 0.285

  neck_base_offset: tuple[float, float, float] = (0.125, 0.000, 0.385)
  neck_lower_to_upper: tuple[float, float, float] = (-0.015, 0.000, 0.205)
  neck_upper_to_head: tuple[float, float, float] = (0.075, 0.000, 0.175)
  head_to_jaw_pivot: tuple[float, float, float] = (0.055, 0.000, -0.028)
  tail_base_offset: tuple[float, float, float] = (-0.225, 0.000, 0.045)
  bill_length_m: float = 0.360
  pelican_total_mass_kg: float = 7.8


@dataclass(frozen=True)
class TrackGeometry:
  """Sunlit coastal boardwalk stadium loop geometry (meters)."""

  straight_length_m: float = 24.0
  turn_radius_m: float = 9.5
  path_width_m: float = 3.8
  boardwalk_width_m: float = 5.4
  ocean_edge_offset_m: float = 4.2
  bump_height_m: float = 0.018
  bump_wavelength_m: float = 1.6

  @property
  def half_straight_m(self) -> float:
    return 0.5 * self.straight_length_m

  @property
  def perimeter_m(self) -> float:
    return 2.0 * self.straight_length_m + 2.0 * math.pi * self.turn_radius_m


@dataclass(frozen=True)
class ControllerGains:
  """Closed-loop Whipple counter-steering balance, path, and speed gains."""

  target_speed_m_s: float = 4.4
  min_speed_m_s: float = 2.4
  max_speed_m_s: float = 7.0
  # Roll balance PD: positive roll leans toward -Y (right); steer right is negative
  kp_roll_to_steer: float = 2.35
  kd_roll_to_steer: float = 0.42
  max_lean_rad: float = 0.36
  max_steer_rad: float = 0.52
  # Outer-loop path tracking -> desired roll angle
  kp_cross_track_to_lean: float = 0.16
  kp_heading_to_lean: float = 0.42
  kd_heading_to_lean: float = 0.08
  lookahead_distance_m: float = 2.8
  # Crankset speed PI drive torque (Nm)
  kp_speed_torque: float = 18.0
  ki_speed_torque: float = 5.5
  max_crank_torque_nm: float = 48.0


@dataclass(frozen=True)
class CameraPreset:
  """Named orbital camera preset relative to bicycle pose or world origin."""

  name: str
  label: str
  mode: (
      str  # "chase" (relative to bike heading) | "world" (fixed coastal vista)
  )
  azimuth: float
  elevation: float
  distance: float
  lookat_offset: tuple[float, float, float]
  fovy: float = 44.0


PELICAN_CAMERAS: dict[str, CameraPreset] = {
    "hero_chase": CameraPreset(
        name="hero_chase",
        label="Hero 3/4 Chase",
        mode="chase",
        azimuth=146.0,
        elevation=-14.0,
        distance=3.15,
        lookat_offset=(0.15, 0.0, 0.92),
        fovy=42.0,
    ),
    "side_profile": CameraPreset(
        name="side_profile",
        label="Classic Side Profile",
        mode="chase",
        azimuth=90.0,
        elevation=-8.0,
        distance=2.85,
        lookat_offset=(0.12, 0.0, 0.94),
        fovy=40.0,
    ),
    "front_three_quarter": CameraPreset(
        name="front_three_quarter",
        label="Front 3/4 Bill & Basket",
        mode="chase",
        azimuth=214.0,
        elevation=-12.0,
        distance=2.60,
        lookat_offset=(0.24, 0.0, 0.98),
        fovy=40.0,
    ),
    "pedal_closeup": CameraPreset(
        name="pedal_closeup",
        label="Webbed Feet & Crank",
        mode="chase",
        azimuth=72.0,
        elevation=-10.0,
        distance=1.55,
        lookat_offset=(-0.04, 0.0, 0.52),
        fovy=38.0,
    ),
    "head_bill_closeup": CameraPreset(
        name="head_bill_closeup",
        label="Pelican Bill & Pouch",
        mode="chase",
        azimuth=124.0,
        elevation=-5.0,
        distance=1.45,
        lookat_offset=(0.18, 0.0, 1.38),
        fovy=38.0,
    ),
    "rear_follow": CameraPreset(
        name="rear_follow",
        label="Rear Lean Chase",
        mode="chase",
        azimuth=18.0,
        elevation=-16.0,
        distance=3.20,
        lookat_offset=(0.10, 0.0, 0.95),
        fovy=44.0,
    ),
    "coastal_lighthouse": CameraPreset(
        name="coastal_lighthouse",
        label="Lighthouse Promenade",
        mode="world",
        azimuth=135.0,
        elevation=-18.0,
        distance=19.5,
        lookat_offset=(4.0, 3.0, 1.2),
        fovy=46.0,
    ),
    "top_overview": CameraPreset(
        name="top_overview",
        label="Boardwalk Loop Aerial",
        mode="world",
        azimuth=90.0,
        elevation=-62.0,
        distance=34.0,
        lookat_offset=(0.0, 0.0, 0.5),
        fovy=48.0,
    ),
}


@dataclass(frozen=True)
class PelicanCyclingConfig:
  """Top-level configuration bundle for the pelican cycling MuJoCo simulation."""

  timestep_s: float = 0.002
  bicycle: BicycleGeometry = BicycleGeometry()
  pelican: PelicanGeometry = PelicanGeometry()
  track: TrackGeometry = TrackGeometry()
  gains: ControllerGains = ControllerGains()
  enable_road_bumps: bool = False
  enable_basket_fish: bool = True


def default_pelican_config() -> PelicanCyclingConfig:
  """Returns the canonical default PelicanCyclingConfig."""
  return PelicanCyclingConfig()
