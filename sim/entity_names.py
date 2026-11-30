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
"""Canonical entity names shared across asset builders, scene, controller, and UI."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EntityNames:
  """Single source of truth for MuJoCo body, joint, actuator, site, and equality names."""

  # Prefixes used when attaching standalone assets into the assembled scene
  bicycle_prefix: str = "bike_"
  pelican_prefix: str = "pelican_"

  # Bicycle local names (inside assets/coastal_bicycle/model.xml)
  bicycle_frame_local: str = "bicycle_frame"
  rear_wheel_local: str = "rear_wheel"
  crankset_local: str = "crankset"
  left_pedal_local: str = "left_pedal"
  right_pedal_local: str = "right_pedal"
  fork_handlebar_local: str = "fork_handlebar"
  front_wheel_local: str = "front_wheel"
  bell_hammer_local: str = "bell_hammer"

  # Bicycle local joint names
  rear_wheel_hinge_local: str = "rear_wheel_hinge"
  crankset_hinge_local: str = "crankset_hinge"
  left_pedal_hinge_local: str = "left_pedal_hinge"
  right_pedal_hinge_local: str = "right_pedal_hinge"
  steering_hinge_local: str = "steering_hinge"
  front_wheel_hinge_local: str = "front_wheel_hinge"
  bell_hammer_hinge_local: str = "bell_hammer_hinge"

  # Bicycle local sites
  saddle_mount_site_local: str = "saddle_mount_site"
  left_grip_site_local: str = "left_grip_site"
  right_grip_site_local: str = "right_grip_site"
  left_pedal_site_local: str = "left_pedal_top_site"
  right_pedal_site_local: str = "right_pedal_top_site"
  basket_center_site_local: str = "basket_center_site"
  bell_site_local: str = "bell_site"
  headlamp_site_local: str = "headlamp_site"

  # Pelican local body names (inside assets/coastal_pelican/model.xml)
  pelican_torso_local: str = "pelican_torso"
  pelican_tail_local: str = "pelican_tail"
  pelican_neck_lower_local: str = "pelican_neck_lower"
  pelican_neck_upper_local: str = "pelican_neck_upper"
  pelican_head_local: str = "pelican_head"
  pelican_jaw_local: str = "pelican_jaw"
  left_upper_leg_local: str = "left_upper_leg"
  left_lower_leg_local: str = "left_lower_leg"
  left_foot_local: str = "left_foot"
  right_upper_leg_local: str = "right_upper_leg"
  right_lower_leg_local: str = "right_lower_leg"
  right_foot_local: str = "right_foot"
  left_upper_wing_local: str = "left_upper_wing"
  left_fore_wing_local: str = "left_fore_wing"
  right_upper_wing_local: str = "right_upper_wing"
  right_fore_wing_local: str = "right_fore_wing"

  # Pelican local joint names
  tail_pitch_local: str = "tail_pitch"
  neck_lower_pitch_local: str = "neck_lower_pitch"
  neck_lower_yaw_local: str = "neck_lower_yaw"
  neck_upper_pitch_local: str = "neck_upper_pitch"
  head_yaw_local: str = "head_yaw"
  head_pitch_local: str = "head_pitch"
  jaw_pitch_local: str = "jaw_pitch"
  left_hip_pitch_local: str = "left_hip_pitch"
  left_knee_pitch_local: str = "left_knee_pitch"
  left_ankle_pitch_local: str = "left_ankle_pitch"
  right_hip_pitch_local: str = "right_hip_pitch"
  right_knee_pitch_local: str = "right_knee_pitch"
  right_ankle_pitch_local: str = "right_ankle_pitch"
  left_wing_yaw_local: str = "left_wing_yaw"
  left_wing_roll_local: str = "left_wing_roll"
  left_wing_pitch_local: str = "left_wing_pitch"
  left_wing_elbow_local: str = "left_wing_elbow"
  right_wing_yaw_local: str = "right_wing_yaw"
  right_wing_roll_local: str = "right_wing_roll"
  right_wing_pitch_local: str = "right_wing_pitch"
  right_wing_elbow_local: str = "right_wing_elbow"

  # Pelican local sites
  left_foot_sole_site_local: str = "left_foot_sole_site"
  right_foot_sole_site_local: str = "right_foot_sole_site"
  left_wing_grip_site_local: str = "left_wing_grip_site"
  right_wing_grip_site_local: str = "right_wing_grip_site"
  bill_tip_site_local: str = "bill_tip_site"

  # Scene-level joints added during assembly
  bicycle_freejoint: str = "bike_root_freejoint"
  pelican_saddle_z: str = "pelican_saddle_z"
  pelican_saddle_roll: str = "pelican_saddle_roll"
  pelican_saddle_pitch: str = "pelican_saddle_pitch"

  # Scene-level equality constraints
  eq_drivetrain: str = "eq_crank_to_rear_wheel"
  eq_left_foot_pedal: str = "eq_left_foot_to_pedal"
  eq_right_foot_pedal: str = "eq_right_foot_to_pedal"
  eq_left_wing_grip: str = "eq_left_wing_to_grip"
  eq_right_wing_grip: str = "eq_right_wing_to_grip"

  # Basket fish props
  fish_left_body: str = "basket_fish_left"
  fish_right_body: str = "basket_fish_right"

  # Scene-level actuator names
  act_crank_drive: str = "act_crank_drive"
  act_steering: str = "act_steering"
  act_bell_hammer: str = "act_bell_hammer"
  act_saddle_roll: str = "act_saddle_roll"
  act_saddle_pitch: str = "act_saddle_pitch"
  act_tail_pitch: str = "act_tail_pitch"
  act_neck_lower_pitch: str = "act_neck_lower_pitch"
  act_neck_lower_yaw: str = "act_neck_lower_yaw"
  act_neck_upper_pitch: str = "act_neck_upper_pitch"
  act_head_yaw: str = "act_head_yaw"
  act_head_pitch: str = "act_head_pitch"
  act_jaw_pitch: str = "act_jaw_pitch"
  act_left_hip: str = "act_left_hip_pitch"
  act_left_knee: str = "act_left_knee_pitch"
  act_left_ankle: str = "act_left_ankle_pitch"
  act_right_hip: str = "act_right_hip_pitch"
  act_right_knee: str = "act_right_knee_pitch"
  act_right_ankle: str = "act_right_ankle_pitch"
  act_left_wing_yaw: str = "act_left_wing_yaw"
  act_left_wing_roll: str = "act_left_wing_roll"
  act_left_wing_pitch: str = "act_left_wing_pitch"
  act_left_wing_elbow: str = "act_left_wing_elbow"
  act_right_wing_yaw: str = "act_right_wing_yaw"
  act_right_wing_roll: str = "act_right_wing_roll"
  act_right_wing_pitch: str = "act_right_wing_pitch"
  act_right_wing_elbow: str = "act_right_wing_elbow"

  def bike(self, local_name: str) -> str:
    """Returns scene-prefixed bicycle entity name."""
    return f"{self.bicycle_prefix}{local_name}"

  def pelican(self, local_name: str) -> str:
    """Returns scene-prefixed pelican entity name."""
    return f"{self.pelican_prefix}{local_name}"
