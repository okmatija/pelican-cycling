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
"""Scene manifest and compiled MuJoCo ID bindings for pelican_cycling."""

from __future__ import annotations

from dataclasses import dataclass, field

import mujoco

from .entity_names import EntityNames
from .pelican_config import PelicanCyclingConfig


@dataclass(frozen=True)
class BoundHandles:
  """Compiled MuJoCo numeric IDs looked up once on `PostModelEvent`."""

  body_ids: dict[str, int]
  joint_ids: dict[str, int]
  qpos_addrs: dict[str, int]
  dof_addrs: dict[str, int]
  actuator_ids: dict[str, int]
  site_ids: dict[str, int]
  equality_ids: dict[str, int]
  rear_tire_geom_id: int
  front_tire_geom_id: int


@dataclass(frozen=True)
class SceneManifest:
  """Structured catalog produced by `PelicanSceneBuilder` and consumed by controller/UI."""

  config: PelicanCyclingConfig
  names: EntityNames = field(default_factory=EntityNames)
  initial_bike_pos: tuple[float, float, float] = (0.0, -9.5, 0.0)
  initial_bike_yaw_rad: float = 0.0
  camera_names: tuple[str, ...] = ()

  def bind(self, model: mujoco.MjModel) -> BoundHandles:
    """Resolves every named body, joint, actuator, site, and equality into fast IDs."""
    n = self.names
    body_names = (
        n.bike(n.bicycle_frame_local),
        n.bike(n.rear_wheel_local),
        n.bike(n.crankset_local),
        n.bike(n.left_pedal_local),
        n.bike(n.right_pedal_local),
        n.bike(n.fork_handlebar_local),
        n.bike(n.front_wheel_local),
        n.pelican(n.pelican_torso_local),
        n.pelican(n.pelican_head_local),
        n.pelican(n.pelican_jaw_local),
        n.pelican(n.left_foot_local),
        n.pelican(n.right_foot_local),
        n.pelican(n.left_fore_wing_local),
        n.pelican(n.right_fore_wing_local),
        n.fish_left_body,
        n.fish_right_body,
    )
    joint_names = (
        n.bicycle_freejoint,
        n.bike(n.rear_wheel_hinge_local),
        n.bike(n.crankset_hinge_local),
        n.bike(n.left_pedal_hinge_local),
        n.bike(n.right_pedal_hinge_local),
        n.bike(n.steering_hinge_local),
        n.bike(n.front_wheel_hinge_local),
        n.bike(n.bell_hammer_hinge_local),
        n.pelican_saddle_z,
        n.pelican_saddle_roll,
        n.pelican_saddle_pitch,
        n.pelican(n.tail_pitch_local),
        n.pelican(n.neck_lower_pitch_local),
        n.pelican(n.neck_lower_yaw_local),
        n.pelican(n.neck_upper_pitch_local),
        n.pelican(n.head_yaw_local),
        n.pelican(n.head_pitch_local),
        n.pelican(n.jaw_pitch_local),
        n.pelican(n.left_hip_pitch_local),
        n.pelican(n.left_knee_pitch_local),
        n.pelican(n.left_ankle_pitch_local),
        n.pelican(n.right_hip_pitch_local),
        n.pelican(n.right_knee_pitch_local),
        n.pelican(n.right_ankle_pitch_local),
        n.pelican(n.left_wing_yaw_local),
        n.pelican(n.left_wing_roll_local),
        n.pelican(n.left_wing_pitch_local),
        n.pelican(n.left_wing_elbow_local),
        n.pelican(n.right_wing_yaw_local),
        n.pelican(n.right_wing_roll_local),
        n.pelican(n.right_wing_pitch_local),
        n.pelican(n.right_wing_elbow_local),
    )
    actuator_names = (
        n.act_crank_drive,
        n.act_steering,
        n.act_bell_hammer,
        n.act_saddle_roll,
        n.act_saddle_pitch,
        n.act_tail_pitch,
        n.act_neck_lower_pitch,
        n.act_neck_lower_yaw,
        n.act_neck_upper_pitch,
        n.act_head_yaw,
        n.act_head_pitch,
        n.act_jaw_pitch,
        n.act_left_hip,
        n.act_left_knee,
        n.act_left_ankle,
        n.act_right_hip,
        n.act_right_knee,
        n.act_right_ankle,
        n.act_left_wing_yaw,
        n.act_left_wing_roll,
        n.act_left_wing_pitch,
        n.act_left_wing_elbow,
        n.act_right_wing_yaw,
        n.act_right_wing_roll,
        n.act_right_wing_pitch,
        n.act_right_wing_elbow,
    )
    site_names = (
        n.bike(n.saddle_mount_site_local),
        n.bike(n.left_grip_site_local),
        n.bike(n.right_grip_site_local),
        n.bike(n.left_pedal_site_local),
        n.bike(n.right_pedal_site_local),
        n.bike(n.basket_center_site_local),
        n.bike(n.bell_site_local),
        n.pelican(n.left_foot_sole_site_local),
        n.pelican(n.right_foot_sole_site_local),
        n.pelican(n.left_wing_grip_site_local),
        n.pelican(n.right_wing_grip_site_local),
        n.pelican(n.bill_tip_site_local),
    )
    equality_names = (
        n.eq_drivetrain,
        n.eq_left_foot_pedal,
        n.eq_right_foot_pedal,
        n.eq_left_wing_grip,
        n.eq_right_wing_grip,
    )

    body_ids = {
        name: int(mujoco.mj_name2id(model, int(mujoco.mjtObj.mjOBJ_BODY), name))
        for name in body_names
    }
    joint_ids = {
        name: int(
            mujoco.mj_name2id(model, int(mujoco.mjtObj.mjOBJ_JOINT), name)
        )
        for name in joint_names
    }
    qpos_addrs = {
        name: int(model.jnt_qposadr[jid])
        for name, jid in joint_ids.items()
        if jid >= 0
    }
    dof_addrs = {
        name: int(model.jnt_dofadr[jid])
        for name, jid in joint_ids.items()
        if jid >= 0
    }
    actuator_ids = {
        name: int(
            mujoco.mj_name2id(model, int(mujoco.mjtObj.mjOBJ_ACTUATOR), name)
        )
        for name in actuator_names
    }
    site_ids = {
        name: int(mujoco.mj_name2id(model, int(mujoco.mjtObj.mjOBJ_SITE), name))
        for name in site_names
    }
    equality_ids = {
        name: int(
            mujoco.mj_name2id(model, int(mujoco.mjtObj.mjOBJ_EQUALITY), name)
        )
        for name in equality_names
    }
    rear_tire_geom_id = int(
        mujoco.mj_name2id(
            model, int(mujoco.mjtObj.mjOBJ_GEOM), n.bike("rear_tire_col")
        )
    )
    front_tire_geom_id = int(
        mujoco.mj_name2id(
            model, int(mujoco.mjtObj.mjOBJ_GEOM), n.bike("front_tire_col")
        )
    )
    return BoundHandles(
        body_ids=body_ids,
        joint_ids=joint_ids,
        qpos_addrs=qpos_addrs,
        dof_addrs=dof_addrs,
        actuator_ids=actuator_ids,
        site_ids=site_ids,
        equality_ids=equality_ids,
        rear_tire_geom_id=rear_tire_geom_id,
        front_tire_geom_id=front_tire_geom_id,
    )
