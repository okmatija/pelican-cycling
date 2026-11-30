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
"""Closed-loop Whipple bicycle balance, wing-flap stage, and robotics telemetry."""

from __future__ import annotations

import math

import mujoco
import numpy as np

from .kinematics_solver import PelicanKinematicsSolver
from .messages import RideTelemetrySnapshot
from .scene_manifest import BoundHandles
from .scene_manifest import SceneManifest
from .track_curve import CoastalTrackCurve

_WING_RELEASE_S = 0.55
_WING_FLAP_S = 3.10
_WING_REGRASP_S = 0.75
_WING_TOTAL_S = _WING_RELEASE_S + _WING_FLAP_S + _WING_REGRASP_S
_WING_FLAP_HZ = 2.0
_WING_DOWNSTROKE_LIFT_N = 11.0


def _wrap_angle(rad: float) -> float:
  """Wraps angle in radians into `[-pi, pi]`."""
  return (rad + math.pi) % (2.0 * math.pi) - math.pi


def _smoothstep(u: float) -> float:
  x = float(np.clip(u, 0.0, 1.0))
  return x * x * (3.0 - 2.0 * x)


class BicycleBalanceController:
  """Real-physics two-wheel Whipple balance, crank drive, wing flap, and IK."""

  def __init__(
      self,
      model: mujoco.MjModel,
      data: mujoco.MjData,
      manifest: SceneManifest,
  ) -> None:
    self._model = model
    self._data = data
    self._manifest = manifest
    self._cfg = manifest.config
    self._names = manifest.names
    self._handles: BoundHandles = manifest.bind(model)
    self._track = CoastalTrackCurve(self._cfg.track)
    self._ik = PelicanKinematicsSolver(self._cfg.pelican)

    self._target_speed_m_s: float = float(self._cfg.gains.target_speed_m_s)
    self._speed_integral: float = 0.0
    self._total_distance_m: float = 0.0
    self._prev_track_s: float = 0.0
    self._laps_completed: int = 0
    self._squawk_timer_s: float = 0.0
    self._next_auto_squawk_s: float = 5.0
    self._wing_flap_elapsed_s: float | None = None
    self._next_auto_flap_s: float = 11.6
    self._wing_stage: str = "GRIP"
    self._wing_flap_lift_n: float = 0.0
    self._wind_gust_timer_s: float = 0.0
    self._wind_gust_peak_n: float = 0.0
    self._last_target_roll_rad: float = 0.0
    self._last_steer_cmd_rad: float = 0.0
    self._last_crank_torque_nm: float = 0.0
    self._last_cross_track_m: float = 0.0

  @property
  def target_speed_m_s(self) -> float:
    return self._target_speed_m_s

  def set_target_speed(self, speed_m_s: float) -> None:
    """Clamps and updates desired forward cruising speed in m/s."""
    g = self._cfg.gains
    self._target_speed_m_s = float(
        np.clip(speed_m_s, g.min_speed_m_s, g.max_speed_m_s)
    )

  def trigger_squawk_and_bell(self) -> None:
    """Triggers a 1.6-second joyful pelican squawk + brass bicycle bell chime."""
    self._squawk_timer_s = 1.6

  def trigger_wing_flap(self) -> None:
    """Starts the 4.4-second no-hands wing release, flap, and re-grasp stage."""
    self._wing_flap_elapsed_s = 0.0
    self._wing_stage = "RELEASE"
    self._set_wing_grip_equalities(False)

  def trigger_wind_gust(self, peak_force_n: float) -> None:
    """Applies a smooth 0.65-second lateral coastal wind gust impulse."""
    self._wind_gust_peak_n = float(np.clip(peak_force_n, -45.0, 45.0))
    self._wind_gust_timer_s = 0.65

  def _set_wing_grip_equalities(self, active: bool) -> None:
    h = self._handles
    n = self._names
    val = 1 if active else 0
    for eq_name in (n.eq_left_wing_grip, n.eq_right_wing_grip):
      eid = h.equality_ids.get(eq_name, -1)
      if eid >= 0:
        self._data.eq_active[eid] = val

  def _wing_equalities_locked(self) -> bool:
    h = self._handles
    n = self._names
    left_id = h.equality_ids.get(n.eq_left_wing_grip, -1)
    right_id = h.equality_ids.get(n.eq_right_wing_grip, -1)
    if left_id < 0 or right_id < 0:
      return False
    return bool(
        self._data.eq_active[left_id] and self._data.eq_active[right_id]
    )

  def reset(self) -> None:
    """Resets bike & pelican to steady rolling speed along the boardwalk straight."""
    mujoco.mj_resetData(self._model, self._data)
    h = self._handles
    n = self._names
    v0 = float(self._target_speed_m_s)
    rw = float(self._cfg.bicycle.wheel_radius_m)
    gr = float(self._cfg.bicycle.gear_ratio)

    fj_q = h.qpos_addrs[n.bicycle_freejoint]
    fj_v = h.dof_addrs[n.bicycle_freejoint]
    x0, y0, z0 = self._manifest.initial_bike_pos
    yaw0 = float(self._manifest.initial_bike_yaw_rad)
    cy = math.cos(0.5 * yaw0)
    sy = math.sin(0.5 * yaw0)
    self._data.qpos[fj_q : fj_q + 3] = [x0, y0, z0]
    self._data.qpos[fj_q + 3 : fj_q + 7] = [cy, 0.0, 0.0, sy]
    self._data.qvel[fj_v : fj_v + 3] = [
        v0 * math.cos(yaw0),
        v0 * math.sin(yaw0),
        0.0,
    ]
    self._data.qvel[fj_v + 3 : fj_v + 6] = [0.0, 0.0, 0.0]

    omega_wheel = v0 / rw
    omega_crank = omega_wheel / gr
    self._data.qvel[h.dof_addrs[n.bike(n.rear_wheel_hinge_local)]] = omega_wheel
    self._data.qvel[h.dof_addrs[n.bike(n.front_wheel_hinge_local)]] = (
        omega_wheel
    )
    self._data.qvel[h.dof_addrs[n.bike(n.crankset_hinge_local)]] = omega_crank
    self._data.qvel[h.dof_addrs[n.bike(n.left_pedal_hinge_local)]] = (
        -omega_crank
    )
    self._data.qvel[h.dof_addrs[n.bike(n.right_pedal_hinge_local)]] = (
        -omega_crank
    )

    self._set_wing_grip_equalities(True)
    self._wing_flap_elapsed_s = None
    self._wing_stage = "GRIP"
    self._wing_flap_lift_n = 0.0

    # Pre-pose saddle posture before solving exact leg/wing IK at t=0
    self._data.qpos[h.qpos_addrs[n.pelican_saddle_pitch]] = 0.085
    self._data.qpos[h.qpos_addrs[n.pelican_saddle_roll]] = 0.0
    mujoco.mj_forward(self._model, self._data)

    self._solve_and_apply_pelican_pose(snap_qpos=True)
    mujoco.mj_forward(self._model, self._data)

    smp, err = self._track.project(x0, y0)
    self._prev_track_s = smp.s_m
    self._last_cross_track_m = err
    self._total_distance_m = 0.0
    self._laps_completed = 0
    self._speed_integral = 0.0
    self._squawk_timer_s = 0.0
    self._next_auto_squawk_s = 4.5
    self._next_auto_flap_s = 11.6
    self._wind_gust_timer_s = 0.0
    self._wind_gust_peak_n = 0.0
    self._last_target_roll_rad = 0.0
    self._last_steer_cmd_rad = 0.0
    self._last_crank_torque_nm = 0.0

  def _bicycle_kinematics(
      self,
  ) -> tuple[np.ndarray, float, float, float, float, np.ndarray]:
    """Extracts `(pos, yaw, roll, roll_rate, forward_speed, horiz_left)` of bike."""
    h = self._handles
    bid = h.body_ids[self._names.bike(self._names.bicycle_frame_local)]
    pos = self._data.xpos[bid].copy()
    xmat = self._data.xmat[bid].reshape(3, 3)
    fwd = xmat[:, 0]
    up = xmat[:, 2]

    yaw = math.atan2(float(fwd[1]), float(fwd[0]))
    h_fwd = np.array([math.cos(yaw), math.sin(yaw), 0.0], dtype=np.float64)
    h_left = np.array([-math.sin(yaw), math.cos(yaw), 0.0], dtype=np.float64)
    roll = math.atan2(-float(np.dot(up, h_left)), float(up[2]))

    cvel = np.zeros(6, dtype=np.float64)
    mujoco.mj_objectVelocity(
        self._model,
        self._data,
        int(mujoco.mjtObj.mjOBJ_BODY),
        bid,
        cvel,
        0,
    )
    roll_rate = float(np.dot(cvel[0:3], h_fwd))
    fwd_speed = float(np.dot(cvel[3:6], h_fwd))
    return pos, yaw, roll, roll_rate, fwd_speed, h_left

  def _site_in_torso(self, site_name: str) -> np.ndarray:
    """Transforms a named world site position into `pelican_torso` local frame."""
    h = self._handles
    torso_bid = h.body_ids[self._names.pelican(self._names.pelican_torso_local)]
    sid = h.site_ids[site_name]
    torso_pos = self._data.xpos[torso_bid]
    torso_rot = self._data.xmat[torso_bid].reshape(3, 3)
    return torso_rot.T @ (self._data.site_xpos[sid] - torso_pos)

  def _solve_and_apply_pelican_pose(
      self,
      *,
      snap_qpos: bool = False,
      gaze_yaw_rad: float = 0.0,
      target_roll_rad: float = 0.0,
  ) -> None:
    """Computes leg/wing IK, wing-flap choreography, and expressive head/bill servos."""
    h = self._handles
    n = self._names
    t = float(self._data.time)
    crank_q = float(
        self._data.qpos[h.qpos_addrs[n.bike(n.crankset_hinge_local)]]
    )

    left_pedal_local = self._site_in_torso(n.bike(n.left_pedal_site_local))
    right_pedal_local = self._site_in_torso(n.bike(n.right_pedal_site_local))
    left_grip_local = self._site_in_torso(n.bike(n.left_grip_site_local))
    right_grip_local = self._site_in_torso(n.bike(n.right_grip_site_local))

    left_leg = self._ik.solve_leg_ik(
        side=+1,
        pedal_top_in_torso=left_pedal_local,
        foot_pitch_des_rad=0.06 + 0.08 * math.sin(crank_q),
    )
    right_leg = self._ik.solve_leg_ik(
        side=-1,
        pedal_top_in_torso=right_pedal_local,
        foot_pitch_des_rad=0.06 - 0.08 * math.sin(crank_q),
    )
    left_wing_grip = self._ik.solve_wing_ik(
        side=+1, grip_in_torso=left_grip_local
    )
    right_wing_grip = self._ik.solve_wing_ik(
        side=-1, grip_in_torso=right_grip_local
    )

    # Evaluate wing-flap state machine: GRIP -> RELEASE -> FLAP -> REGRASP -> GRIP
    flap_env = 0.0
    self._wing_flap_lift_n = 0.0
    if self._wing_flap_elapsed_s is None:
      self._wing_stage = "GRIP"
      left_wing = left_wing_grip
      right_wing = right_wing_grip
    else:
      el = float(self._wing_flap_elapsed_s)
      if el < _WING_RELEASE_S:
        self._wing_stage = "RELEASE"
        self._set_wing_grip_equalities(False)
        u = _smoothstep(el / _WING_RELEASE_S)
        l_open = self._ik.solve_wing_flap_pose(
            side=+1, flap_phase_rad=0.0, amplitude=0.0
        )
        r_open = self._ik.solve_wing_flap_pose(
            side=-1, flap_phase_rad=0.0, amplitude=0.0
        )
        left_wing = self._ik.blend_wing_targets(left_wing_grip, l_open, u)
        right_wing = self._ik.blend_wing_targets(right_wing_grip, r_open, u)
        flap_env = 0.45 * u
      elif el < (_WING_RELEASE_S + _WING_FLAP_S):
        self._wing_stage = "FLAP"
        self._set_wing_grip_equalities(False)
        t_flap = el - _WING_RELEASE_S
        u_in = _smoothstep(t_flap / 0.35)
        u_out = _smoothstep((_WING_FLAP_S - t_flap) / 0.35)
        amp = min(u_in, u_out)
        phase = 2.0 * math.pi * _WING_FLAP_HZ * t_flap
        left_wing = self._ik.solve_wing_flap_pose(
            side=+1, flap_phase_rad=phase, amplitude=amp
        )
        right_wing = self._ik.solve_wing_flap_pose(
            side=-1, flap_phase_rad=phase, amplitude=amp
        )
        flap_env = amp
        # Downstroke velocity peaks when cos(phase) > 0 (d/dt sin(phase) > 0)
        downstroke = max(0.0, math.cos(phase))
        self._wing_flap_lift_n = _WING_DOWNSTROKE_LIFT_N * amp * downstroke
      elif el < _WING_TOTAL_S:
        self._wing_stage = "REGRASP"
        t_rg = el - (_WING_RELEASE_S + _WING_FLAP_S)
        u = _smoothstep(t_rg / _WING_REGRASP_S)
        l_open = self._ik.solve_wing_flap_pose(
            side=+1, flap_phase_rad=0.0, amplitude=0.0
        )
        r_open = self._ik.solve_wing_flap_pose(
            side=-1, flap_phase_rad=0.0, amplitude=0.0
        )
        left_wing = self._ik.blend_wing_targets(l_open, left_wing_grip, u)
        right_wing = self._ik.blend_wing_targets(r_open, right_wing_grip, u)
        flap_env = 0.35 * (1.0 - u)
        if u >= 0.88:
          lgap = self._site_gap_mm(
              n.pelican(n.left_wing_grip_site_local),
              n.bike(n.left_grip_site_local),
          )
          rgap = self._site_gap_mm(
              n.pelican(n.right_wing_grip_site_local),
              n.bike(n.right_grip_site_local),
          )
          if lgap < 38.0 and rgap < 38.0:
            self._set_wing_grip_equalities(True)
      else:
        self._wing_flap_elapsed_s = None
        self._wing_stage = "GRIP"
        self._set_wing_grip_equalities(True)
        left_wing = left_wing_grip
        right_wing = right_wing_grip

    # Expressive pelican posture: look into curves, cadence bob, squawk, wing-flap joy
    squawk_env = 0.0
    bell_cmd = 0.0
    if self._squawk_timer_s > 0.0:
      phase = (1.6 - self._squawk_timer_s) / 1.6
      squawk_env = math.sin(math.pi * phase) * (
          0.65 + 0.35 * math.sin(6.0 * math.pi * phase)
      )
      bell_cmd = (
          0.42 * math.sin(10.0 * math.pi * phase) * math.exp(-2.2 * phase)
      )

    joy_env = max(squawk_env, 0.72 * flap_env)
    cadence_bob = 0.035 * math.sin(2.0 * crank_q)
    torso_roll_cmd = float(np.clip(0.22 * target_roll_rad, -0.14, 0.14))
    torso_pitch_cmd = 0.06 + 0.025 * math.cos(2.0 * crank_q) - 0.05 * flap_env
    tail_pitch_cmd = 0.08 * math.sin(2.0 * crank_q) + 0.18 * joy_env
    neck_lower_pitch_cmd = -0.04 + 0.04 * cadence_bob - 0.08 * joy_env
    neck_lower_yaw_cmd = float(np.clip(0.45 * gaze_yaw_rad, -0.35, 0.35))
    neck_upper_pitch_cmd = 0.06 - 0.06 * cadence_bob - 0.09 * joy_env
    head_yaw_cmd = float(np.clip(0.55 * gaze_yaw_rad, -0.45, 0.45))
    head_pitch_cmd = (
        -0.02 + 0.04 * math.sin(2.0 * crank_q + 0.5) - 0.13 * joy_env
    )
    jaw_pitch_cmd = float(
        np.clip(0.03 + 0.34 * joy_env + 0.02 * math.sin(2.5 * t), 0.0, 0.42)
    )

    joint_to_act_val = (
        (n.pelican_saddle_roll, n.act_saddle_roll, torso_roll_cmd),
        (n.pelican_saddle_pitch, n.act_saddle_pitch, torso_pitch_cmd),
        (n.pelican(n.tail_pitch_local), n.act_tail_pitch, tail_pitch_cmd),
        (
            n.pelican(n.neck_lower_pitch_local),
            n.act_neck_lower_pitch,
            neck_lower_pitch_cmd,
        ),
        (
            n.pelican(n.neck_lower_yaw_local),
            n.act_neck_lower_yaw,
            neck_lower_yaw_cmd,
        ),
        (
            n.pelican(n.neck_upper_pitch_local),
            n.act_neck_upper_pitch,
            neck_upper_pitch_cmd,
        ),
        (n.pelican(n.head_yaw_local), n.act_head_yaw, head_yaw_cmd),
        (n.pelican(n.head_pitch_local), n.act_head_pitch, head_pitch_cmd),
        (n.pelican(n.jaw_pitch_local), n.act_jaw_pitch, jaw_pitch_cmd),
        (
            n.pelican(n.left_hip_pitch_local),
            n.act_left_hip,
            left_leg.hip_pitch_rad,
        ),
        (
            n.pelican(n.left_knee_pitch_local),
            n.act_left_knee,
            left_leg.knee_pitch_rad,
        ),
        (
            n.pelican(n.left_ankle_pitch_local),
            n.act_left_ankle,
            left_leg.ankle_pitch_rad,
        ),
        (
            n.pelican(n.right_hip_pitch_local),
            n.act_right_hip,
            right_leg.hip_pitch_rad,
        ),
        (
            n.pelican(n.right_knee_pitch_local),
            n.act_right_knee,
            right_leg.knee_pitch_rad,
        ),
        (
            n.pelican(n.right_ankle_pitch_local),
            n.act_right_ankle,
            right_leg.ankle_pitch_rad,
        ),
        (
            n.pelican(n.left_wing_yaw_local),
            n.act_left_wing_yaw,
            left_wing.wing_yaw_rad,
        ),
        (
            n.pelican(n.left_wing_roll_local),
            n.act_left_wing_roll,
            left_wing.wing_roll_rad,
        ),
        (
            n.pelican(n.left_wing_pitch_local),
            n.act_left_wing_pitch,
            left_wing.wing_pitch_rad,
        ),
        (
            n.pelican(n.left_wing_elbow_local),
            n.act_left_wing_elbow,
            left_wing.wing_elbow_rad,
        ),
        (
            n.pelican(n.right_wing_yaw_local),
            n.act_right_wing_yaw,
            right_wing.wing_yaw_rad,
        ),
        (
            n.pelican(n.right_wing_roll_local),
            n.act_right_wing_roll,
            right_wing.wing_roll_rad,
        ),
        (
            n.pelican(n.right_wing_pitch_local),
            n.act_right_wing_pitch,
            right_wing.wing_pitch_rad,
        ),
        (
            n.pelican(n.right_wing_elbow_local),
            n.act_right_wing_elbow,
            right_wing.wing_elbow_rad,
        ),
    )

    for jname, aname, val in joint_to_act_val:
      aid = h.actuator_ids.get(aname, -1)
      if aid >= 0:
        self._data.ctrl[aid] = val
      if snap_qpos and jname in h.qpos_addrs:
        self._data.qpos[h.qpos_addrs[jname]] = val

    bell_aid = h.actuator_ids.get(n.act_bell_hammer, -1)
    if bell_aid >= 0:
      self._data.ctrl[bell_aid] = bell_cmd

  def pre_step(self, dt: float) -> None:
    """Computes Whipple balance steer, crank torque, wing flap, wind gusts, and IK."""
    h = self._handles
    n = self._names
    g = self._cfg.gains
    bike_g = self._cfg.bicycle

    pos, yaw, roll, roll_rate, fwd_speed, h_left = self._bicycle_kinematics()
    smp, cross_err = self._track.project(float(pos[0]), float(pos[1]))
    la_smp = self._track.lookahead_sample(smp.s_m, g.lookahead_distance_m)
    self._last_cross_track_m = cross_err

    ds = smp.s_m - self._prev_track_s
    if ds < -0.5 * self._track.perimeter_m:
      ds += self._track.perimeter_m
      self._laps_completed += 1
    elif ds > 0.5 * self._track.perimeter_m:
      ds -= self._track.perimeter_m
    if ds > 0.0:
      self._total_distance_m += ds
    self._prev_track_s = smp.s_m

    # Advance periodic squawk and periodic no-hands wing flap stage
    if self._squawk_timer_s > 0.0:
      self._squawk_timer_s = max(0.0, self._squawk_timer_s - dt)
    elif float(self._data.time) >= self._next_auto_squawk_s:
      self._squawk_timer_s = 1.6
      self._next_auto_squawk_s = float(self._data.time) + 9.5

    if self._wing_flap_elapsed_s is not None:
      self._wing_flap_elapsed_s += dt
    elif float(self._data.time) >= self._next_auto_flap_s and smp.is_boardwalk:
      self.trigger_wing_flap()
      self._next_auto_flap_s = float(self._data.time) + 24.0

    # Outer loop: track centerline + curvature feedforward -> target roll lean
    kappa_eff = 0.55 * smp.curvature_inv_m + 0.45 * la_smp.curvature_inv_m
    v_eff = max(fwd_speed, 1.5)
    phi_ff = -math.atan((v_eff * v_eff * kappa_eff) / 9.81)
    heading_err = _wrap_angle(smp.heading_rad - yaw)
    phi_des = float(
        np.clip(
            phi_ff
            - g.kp_heading_to_lean * heading_err
            + g.kp_cross_track_to_lean * cross_err,
            -g.max_lean_rad,
            g.max_lean_rad,
        )
    )
    self._last_target_roll_rad = phi_des

    # Inner loop: Whipple counter-steering balance PD + Ackermann feedforward
    cos_rake = math.cos(math.radians(bike_g.head_tube_rake_deg))
    steer_ff = math.atan((bike_g.wheelbase_m * kappa_eff) / max(cos_rake, 0.5))
    roll_err = roll - phi_des
    speed_scale = 4.4 / max(abs(fwd_speed), 2.2)
    steer_cmd = float(
        np.clip(
            steer_ff
            - speed_scale
            * (g.kp_roll_to_steer * roll_err + g.kd_roll_to_steer * roll_rate),
            -g.max_steer_rad,
            g.max_steer_rad,
        )
    )
    self._last_steer_cmd_rad = steer_cmd
    self._data.ctrl[h.actuator_ids[n.act_steering]] = steer_cmd

    # Speed PI control driving real crankset torque -> rear tire ground traction
    speed_err = self._target_speed_m_s - fwd_speed
    self._speed_integral = float(
        np.clip(self._speed_integral + speed_err * dt, -3.5, 3.5)
    )
    crank_torque = float(
        np.clip(
            g.kp_speed_torque * speed_err
            + g.ki_speed_torque * self._speed_integral,
            -0.5 * g.max_crank_torque_nm,
            g.max_crank_torque_nm,
        )
    )
    self._last_crank_torque_nm = crank_torque
    self._data.ctrl[h.actuator_ids[n.act_crank_drive]] = crank_torque

    # Pelican IK + wing-flap state machine (updates _wing_flap_lift_n)
    gaze_yaw = _wrap_angle(la_smp.heading_rad - yaw) + 0.35 * steer_cmd
    self._solve_and_apply_pelican_pose(
        snap_qpos=False,
        gaze_yaw_rad=gaze_yaw,
        target_roll_rad=phi_des,
    )

    # Combine external torso wrenches: coastal wind gust + wing downstroke lift
    torso_bid = h.body_ids[n.pelican(n.pelican_torso_local)]
    ext_force = np.array([0.0, 0.0, self._wing_flap_lift_n], dtype=np.float64)
    if self._wind_gust_timer_s > 0.0:
      u_gust = (0.65 - self._wind_gust_timer_s) / 0.65
      gust_f = self._wind_gust_peak_n * math.sin(math.pi * u_gust)
      ext_force += gust_f * h_left
      self._wind_gust_timer_s = max(0.0, self._wind_gust_timer_s - dt)
      if self._wind_gust_timer_s <= 0.0:
        self._wind_gust_peak_n = 0.0
    self._data.xfrc_applied[torso_bid, 0:3] = ext_force
    self._data.xfrc_applied[torso_bid, 3:6] = 0.0

  def _tire_contact_metrics(self) -> tuple[float, float, float]:
    """Returns `(rear_normal_n, front_normal_n, max_friction_cone_util_pct)`."""
    h = self._handles
    rear_n = 0.0
    front_n = 0.0
    max_cone_util = 0.0
    force_buf = np.zeros(6, dtype=np.float64)
    for i in range(int(self._data.ncon)):
      con = self._data.contact[i]
      g1 = int(con.geom1)
      g2 = int(con.geom2)
      is_rear = g1 == h.rear_tire_geom_id or g2 == h.rear_tire_geom_id
      is_front = g1 == h.front_tire_geom_id or g2 == h.front_tire_geom_id
      if not (is_rear or is_front):
        continue
      mujoco.mj_contactForce(self._model, self._data, i, force_buf)
      fn = max(0.0, float(force_buf[0]))
      if is_rear:
        rear_n += fn
      if is_front:
        front_n += fn
      if fn > 1.0:
        ft = math.hypot(float(force_buf[1]), float(force_buf[2]))
        mu = max(float(con.friction[0]), 1e-4)
        max_cone_util = max(max_cone_util, (ft / (mu * fn)) * 100.0)
    return rear_n, front_n, float(min(max_cone_util, 150.0))

  def _site_gap_mm(self, site_a: str, site_b: str) -> float:
    """Computes Euclidean separation in millimeters between two named world sites."""
    sa = self._handles.site_ids[site_a]
    sb = self._handles.site_ids[site_b]
    return (
        float(
            np.linalg.norm(self._data.site_xpos[sa] - self._data.site_xpos[sb])
        )
        * 1000.0
    )

  def snapshot(self) -> RideTelemetrySnapshot:
    """Collects latest professional robotics telemetry snapshot for Studio & HUD."""
    h = self._handles
    n = self._names
    pos, yaw, roll, _, fwd_speed, _ = self._bicycle_kinematics()
    steer_rad = float(
        self._data.qpos[h.qpos_addrs[n.bike(n.steering_hinge_local)]]
    )
    crank_vel = float(
        self._data.qvel[h.dof_addrs[n.bike(n.crankset_hinge_local)]]
    )
    crank_rpm = crank_vel * 60.0 / (2.0 * math.pi)
    mech_power_w = self._last_crank_torque_nm * crank_vel
    rear_n, front_n, cone_util = self._tire_contact_metrics()
    solver_niter = (
        int(self._data.solver_niter[0])
        if hasattr(self._data, "solver_niter")
        and len(self._data.solver_niter) > 0
        else 0
    )
    max_qacc = (
        float(np.max(np.abs(self._data.qacc)))
        if self._data.qacc.size > 0
        else 0.0
    )
    return RideTelemetrySnapshot(
        sim_time_s=float(self._data.time),
        timestep_ms=float(self._model.opt.timestep) * 1000.0,
        speed_m_s=fwd_speed,
        target_speed_m_s=self._target_speed_m_s,
        roll_deg=math.degrees(roll),
        target_roll_deg=math.degrees(self._last_target_roll_rad),
        steer_deg=math.degrees(steer_rad),
        crank_rpm=crank_rpm,
        crank_torque_nm=self._last_crank_torque_nm,
        mech_power_w=mech_power_w,
        kinetic_energy_j=float(self._data.energy[1]),
        cross_track_err_m=self._last_cross_track_m,
        rear_tire_normal_n=rear_n,
        front_tire_normal_n=front_n,
        friction_cone_util_pct=cone_util,
        left_foot_err_mm=self._site_gap_mm(
            n.pelican(n.left_foot_sole_site_local),
            n.bike(n.left_pedal_site_local),
        ),
        right_foot_err_mm=self._site_gap_mm(
            n.pelican(n.right_foot_sole_site_local),
            n.bike(n.right_pedal_site_local),
        ),
        left_wing_err_mm=self._site_gap_mm(
            n.pelican(n.left_wing_grip_site_local),
            n.bike(n.left_grip_site_local),
        ),
        right_wing_err_mm=self._site_gap_mm(
            n.pelican(n.right_wing_grip_site_local),
            n.bike(n.right_grip_site_local),
        ),
        active_ncon=int(self._data.ncon),
        solver_niter=solver_niter,
        max_qacc=max_qacc,
        wing_stage=self._wing_stage,
        wing_eq_locked=self._wing_equalities_locked(),
        wing_flap_lift_n=self._wing_flap_lift_n,
        distance_m=self._total_distance_m,
        laps_completed=self._laps_completed,
        squawk_active=self._squawk_timer_s > 0.0,
        wind_gust_active_n=(
            self._wind_gust_peak_n if self._wind_gust_timer_s > 0.0 else 0.0
        ),
        bike_x=float(pos[0]),
        bike_y=float(pos[1]),
        bike_z=float(pos[2]),
        bike_yaw_rad=yaw,
    )
