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
"""Closed-form analytical IK for pelican pedaling legs and steering wings."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .pelican_config import PelicanGeometry


@dataclass(frozen=True)
class LegJointTargets:
  """Sagittal 3-DoF leg joint targets in radians."""

  hip_pitch_rad: float
  knee_pitch_rad: float
  ankle_pitch_rad: float


@dataclass(frozen=True)
class WingJointTargets:
  """4-DoF wing shoulder (Z-X-Y) + elbow (Z) joint targets in radians."""

  wing_yaw_rad: float
  wing_roll_rad: float
  wing_pitch_rad: float
  wing_elbow_rad: float


class PelicanKinematicsSolver:
  """Computes exact analytical IK for pelican legs on pedals and wings on grips."""

  def __init__(self, geom: PelicanGeometry) -> None:
    self._geom = geom

  def solve_leg_ik(
      self,
      *,
      side: int,
      pedal_top_in_torso: np.ndarray,
      foot_pitch_des_rad: float = 0.06,
  ) -> LegJointTargets:
    """Solves sagittal 2-link forward-knee IK from hip socket to pedal top.

    Args:
      side: `+1` for left (`+Y`), `-1` for right (`-Y`).
      pedal_top_in_torso: 3D position of bicycle `*_pedal_top_site` expressed in
        `pelican_torso` local coordinates.
      foot_pitch_des_rad: Desired foot pitch in `pelican_torso` frame (slight
        positive angle dips toes gently down onto the pedal).

    Returns:
      Exact `(hip_pitch_rad, knee_pitch_rad, ankle_pitch_rad)` targets.
    """
    hip = np.asarray(
        self._geom.hip_offset_left if side > 0 else self._geom.hip_offset_right,
        dtype=np.float64,
    )
    sole = np.asarray(self._geom.foot_sole_offset, dtype=np.float64)
    c_f = math.cos(foot_pitch_des_rad)
    s_f = math.sin(foot_pitch_des_rad)
    # Rotate foot_sole_offset by R_y(foot_pitch_des_rad)
    sole_rot_x = c_f * sole[0] + s_f * sole[2]
    sole_rot_z = -s_f * sole[0] + c_f * sole[2]

    ankle_x = float(pedal_top_in_torso[0]) - sole_rot_x
    ankle_z = float(pedal_top_in_torso[2]) - sole_rot_z
    dx = ankle_x - float(hip[0])
    dz = ankle_z - float(hip[2])

    l1 = float(self._geom.upper_leg_length_m)
    l2 = float(self._geom.lower_leg_length_m)
    min_d = abs(l1 - l2) + 0.02
    max_d = (l1 + l2) - 0.008
    d = float(np.clip(math.hypot(dx, dz), min_d, max_d))

    # Forward-pointing knee: hip_pitch < 0 swings upper leg forward (+X),
    # knee_pitch > 0 bends lower leg back (-X) down to the pedal.
    cos_knee = float(
        np.clip((d * d - l1 * l1 - l2 * l2) / (2.0 * l1 * l2), -1.0, 1.0)
    )
    knee_pitch = math.acos(cos_knee)

    cos_beta = float(
        np.clip((l1 * l1 + d * d - l2 * l2) / (2.0 * l1 * d), -1.0, 1.0)
    )
    beta = math.acos(cos_beta)
    phi_target = math.atan2(dx, -dz)
    hip_pitch = -(phi_target + beta)
    ankle_pitch = foot_pitch_des_rad - (hip_pitch + knee_pitch)

    return LegJointTargets(
        hip_pitch_rad=float(np.clip(hip_pitch, -1.75, 1.15)),
        knee_pitch_rad=float(np.clip(knee_pitch, -0.05, 2.35)),
        ankle_pitch_rad=float(np.clip(ankle_pitch, -1.35, 1.35)),
    )

  def solve_wing_ik(
      self,
      *,
      side: int,
      grip_in_torso: np.ndarray,
  ) -> WingJointTargets:
    """Solves closed-form 4-DoF wing IK placing wing wrist on handlebar grip.

    Args:
      side: `+1` for left (`+Y`), `-1` for right (`-Y`).
      grip_in_torso: 3D position of handlebar `*_grip_site` expressed in
        `pelican_torso` local coordinates.

    Returns:
      Exact `(wing_yaw, wing_roll, wing_pitch, wing_elbow)` joint targets.
    """
    shoulder = np.asarray(
        self._geom.shoulder_offset_left
        if side > 0
        else self._geom.shoulder_offset_right,
        dtype=np.float64,
    )
    target = np.asarray(grip_in_torso, dtype=np.float64) - shoulder
    w1 = float(self._geom.upper_wing_length_m)
    w2 = float(self._geom.fore_wing_length_m)

    raw_d = float(np.linalg.norm(target))
    if raw_d < 1e-6:
      return WingJointTargets(0.0, 0.0, 0.0, -0.5 * float(side))
    u = target / raw_d
    d = float(np.clip(raw_d, abs(w1 - w2) + 0.02, (w1 + w2) - 0.008))

    # Left wing (side=+1) elbows flare outward (+Y) -> forearm bends inward (-Z rot)
    cos_e = float(
        np.clip((d * d - w1 * w1 - w2 * w2) / (2.0 * w1 * w2), -1.0, 1.0)
    )
    gamma = math.acos(cos_e)
    wing_elbow = -float(side) * gamma

    # Desired outward, slightly aft-and-downward elbow pole so primary feathers sweep back cleanly
    pole = np.array([-0.24, float(side) * 0.84, -0.49], dtype=np.float64)
    e_out = pole - float(np.dot(pole, u)) * u
    out_norm = float(np.linalg.norm(e_out))
    if out_norm < 1e-6:
      e_out = np.array([0.0, float(side), 0.0], dtype=np.float64)
    else:
      e_out /= out_norm

    # Orthonormal chord frame (e1=u, e2=+Y_wing, e3=+Z_wing pointing up)
    e1 = u
    e2 = float(side) * e_out
    e3 = np.cross(e1, e2)
    e3_norm = float(np.linalg.norm(e3))
    if e3_norm < 1e-6:
      e3 = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    else:
      e3 /= e3_norm
    e2 = np.cross(e3, e1)

    alpha_v = math.atan2(
        w2 * math.sin(wing_elbow), w1 + w2 * math.cos(wing_elbow)
    )
    ca = math.cos(-alpha_v)
    sa = math.sin(-alpha_v)
    rz_neg = np.array(
        [[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
    )
    frame = np.column_stack([e1, e2, e3])
    rot = frame @ rz_neg

    # Extract intrinsic Z-X-Y Euler angles: R = R_z(yaw) @ R_x(roll) @ R_y(pitch)
    sin_roll = float(np.clip(rot[2, 1], -0.9995, 0.9995))
    wing_roll = math.asin(sin_roll)
    wing_yaw = math.atan2(-float(rot[0, 1]), float(rot[1, 1]))
    wing_pitch = math.atan2(-float(rot[2, 0]), float(rot[2, 2]))

    return WingJointTargets(
        wing_yaw_rad=float(np.clip(wing_yaw, -1.55, 1.55)),
        wing_roll_rad=float(np.clip(wing_roll, -1.55, 1.55)),
        wing_pitch_rad=float(np.clip(wing_pitch, -1.55, 1.55)),
        wing_elbow_rad=float(np.clip(wing_elbow, -2.25, 2.25)),
    )

  @staticmethod
  def solve_wing_flap_pose(
      *,
      side: int,
      flap_phase_rad: float,
      amplitude: float = 1.0,
  ) -> WingJointTargets:
    """Computes wide-spread aerodynamic wingbeat angles for the no-hands stage.

    After yawing each wing outward by `+-1.42 rad` onto `+-Y`, `wing_pitch`
    sweeps the wing up (`< 0`) and down (`> 0`), `wing_roll` drives 90-deg
    feather pronation/supination, and `wing_elbow` extends on downstrokes.

    Args:
      side: `+1` for left (`+Y`), `-1` for right (`-Y`).
      flap_phase_rad: Continuous flapping phase angle in radians.
      amplitude: Smooth envelope scale in `[0, 1]`.

    Returns:
      Aerodynamic flapping `WingJointTargets` within joint limits.
    """
    amp = float(np.clip(amplitude, 0.0, 1.0))
    s = float(side)
    # Full spread yaw (+1.42 left, -1.42 right) with slight forward-aft sweep
    wing_yaw = s * (1.42 + 0.09 * amp * math.cos(flap_phase_rad))
    # Bold vertical stroke: negative pitch = high upstroke (+57 deg), positive = downstroke (-32 deg)
    wing_pitch = -0.22 + 0.78 * amp * math.sin(flap_phase_rad)
    # 90-deg phase-shifted feather twist (pronation on downstroke, supination on upstroke)
    wing_roll = s * 0.28 * amp * math.cos(flap_phase_rad)
    # Elbow folds gracefully on recovery upstroke and extends wide on power downstroke
    wing_elbow = -s * (0.14 + 0.34 * amp * math.cos(flap_phase_rad))
    return WingJointTargets(
        wing_yaw_rad=float(np.clip(wing_yaw, -1.55, 1.55)),
        wing_roll_rad=float(np.clip(wing_roll, -1.55, 1.55)),
        wing_pitch_rad=float(np.clip(wing_pitch, -1.55, 1.55)),
        wing_elbow_rad=float(np.clip(wing_elbow, -2.25, 2.25)),
    )

  @staticmethod
  def blend_wing_targets(
      a: WingJointTargets, b: WingJointTargets, alpha: float
  ) -> WingJointTargets:
    """Linearly interpolates two `WingJointTargets` with `alpha in [0, 1]`."""
    u = float(np.clip(alpha, 0.0, 1.0))
    om = 1.0 - u
    return WingJointTargets(
        wing_yaw_rad=om * a.wing_yaw_rad + u * b.wing_yaw_rad,
        wing_roll_rad=om * a.wing_roll_rad + u * b.wing_roll_rad,
        wing_pitch_rad=om * a.wing_pitch_rad + u * b.wing_pitch_rad,
        wing_elbow_rad=om * a.wing_elbow_rad + u * b.wing_elbow_rad,
    )
