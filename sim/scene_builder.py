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
"""Programmatic MuJoCo MjSpec assembler for the coastal pelican cycling scene."""

from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np

from .coastal_texture_generator import CoastalTextureGenerator
from .entity_names import EntityNames
from .pelican_config import PELICAN_CAMERAS, PelicanCyclingConfig, default_pelican_config
from .scene_manifest import SceneManifest
from .track_curve import CoastalTrackCurve

_ASSETS_DIR = Path(__file__).resolve().parent / "assets"
_VISUAL_GROUP = 2
_COLLISION_GROUP = 3


def _quat_from_z(yaw_rad: float) -> list[float]:
  """Returns `[w, x, y, z]` quaternion rotating around +Z by `yaw_rad`."""
  half = 0.5 * float(yaw_rad)
  return [math.cos(half), 0.0, 0.0, math.sin(half)]


def _quat_from_euler_xyz(rx: float, ry: float, rz: float) -> list[float]:
  """Returns `[w, x, y, z]` quaternion from extrinsic XYZ Euler angles (rad)."""
  cx, sx = math.cos(0.5 * rx), math.sin(0.5 * rx)
  cy, sy = math.cos(0.5 * ry), math.sin(0.5 * ry)
  cz, sz = math.cos(0.5 * rz), math.sin(0.5 * rz)
  return [
      cz * cy * cx + sz * sy * sx,
      cz * cy * sx - sz * sy * cx,
      cz * sy * cx + sz * cy * sx,
      sz * cy * cx - cz * sy * sx,
  ]


def _camera_pose(
    lookat: tuple[float, float, float],
    azimuth_deg: float,
    elevation_deg: float,
    distance: float,
) -> tuple[list[float], list[float]]:
  """Converts spherical orbit `(lookat, az, el, dist)` into `(pos, xyaxes)`."""
  az = math.radians(azimuth_deg)
  el = math.radians(elevation_deg)
  fwd = np.array(
      [
          math.cos(el) * math.cos(az),
          math.cos(el) * math.sin(az),
          math.sin(el),
      ],
      dtype=np.float64,
  )
  fwd /= max(float(np.linalg.norm(fwd)), 1e-8)
  pos = np.asarray(lookat, dtype=np.float64) - float(distance) * fwd
  world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
  right = np.cross(fwd, world_up)
  if float(np.linalg.norm(right)) < 1e-6:
    right = np.array([0.0, 1.0, 0.0], dtype=np.float64)
  right /= float(np.linalg.norm(right))
  up = np.cross(right, fwd)
  up /= float(np.linalg.norm(up))
  return pos.tolist(), np.concatenate([right, up]).tolist()


class PelicanSceneBuilder:
  """Assembles the sunlit coastal boardwalk world, bicycle, pelican, and props."""

  def __init__(self, config: PelicanCyclingConfig | None = None) -> None:
    self._cfg = config or default_pelican_config()
    self._names = EntityNames()
    self._track = CoastalTrackCurve(self._cfg.track)

  def build(self) -> tuple[mujoco.MjSpec, SceneManifest]:
    """Builds the complete compiled-ready `MjSpec` and `SceneManifest`."""
    spec = mujoco.MjSpec()
    spec.modelname = "pelican_coastal_cycling"

    self._configure_physics_and_filament(spec)
    CoastalTextureGenerator().populate_assets(spec)
    self._add_lighting(spec)
    self._build_coastal_world(spec)

    # Initial bike pose: centered on south boardwalk straight heading +X
    start_sample = self._track.sample(0.35 * self._cfg.track.straight_length_m)
    init_pos = (start_sample.x_m, start_sample.y_m, 0.000)
    init_yaw = start_sample.heading_rad

    self._attach_bicycle_and_pelican(spec, init_pos, init_yaw)
    if self._cfg.enable_basket_fish:
      self._attach_basket_fish(spec, init_pos, init_yaw)
    self._attach_coastal_props(spec)
    self._add_cameras(spec, init_pos, init_yaw)

    spec.dedup_assets()

    manifest = SceneManifest(
        config=self._cfg,
        names=self._names,
        initial_bike_pos=init_pos,
        initial_bike_yaw_rad=init_yaw,
        camera_names=tuple(PELICAN_CAMERAS.keys()),
    )
    return spec, manifest

  @staticmethod
  def _add_text(spec: mujoco.MjSpec, name: str, data: str) -> None:
    txt = spec.add_text()
    txt.name = name
    txt.data = data

  @staticmethod
  def _add_numeric(spec: mujoco.MjSpec, name: str, data: list[float]) -> None:
    num = spec.add_numeric()
    num.name = name
    num.size = len(data)
    num.data = data

  def _configure_physics_and_filament(self, spec: mujoco.MjSpec) -> None:
    spec.compiler.degree = False
    spec.compiler.autolimits = True

    spec.option.timestep = float(self._cfg.timestep_s)
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10.0
    spec.option.gravity = [0.0, 0.0, -9.81]
    spec.option.iterations = 60
    spec.option.ls_iterations = 40
    spec.option.noslip_iterations = 4
    spec.option.enableflags |= int(mujoco.mjtEnableBit.mjENBL_ENERGY)

    spec.default.geom.solref = [0.004, 1.0]
    spec.default.geom.solimp = [0.95, 0.99, 0.001, 0.5, 2.0]
    spec.default.geom.friction = [1.0, 0.02, 0.002]

    spec.stat.extent = 24.0
    spec.stat.meansize = 0.35
    spec.visual.global_.offwidth = 1920
    spec.visual.global_.offheight = 1080
    spec.visual.global_.fovy = 44.0
    spec.visual.headlight.active = False
    spec.visual.quality.shadowsize = 4096
    spec.visual.quality.numslices = 64
    spec.visual.quality.numstacks = 24
    spec.visual.map.znear = 0.003
    spec.visual.map.zfar = 18.0

    # Keep filament.fog omitted because translucent glass & collision hulls exist.
    self._add_text(spec, "filament.shadows.type", "pcf")
    self._add_numeric(spec, "filament.shadows.map_size", [4096.0])
    self._add_numeric(spec, "filament.ao.enabled", [1.0])
    self._add_text(spec, "filament.ao.quality", "high")
    self._add_numeric(spec, "filament.ao.ssct", [0.0])
    self._add_numeric(spec, "filament.bloom.enabled", [1.0])
    self._add_numeric(spec, "filament.bloom.strength", [0.018])
    self._add_text(spec, "filament.cg.tone_mapping", "aces")
    self._add_numeric(spec, "filament.cg.exposure", [-0.10])
    self._add_numeric(spec, "filament.cg.contrast", [1.06])
    self._add_numeric(spec, "filament.cg.vibrance", [1.12])

  def _add_lighting(self, spec: mujoco.MjSpec) -> None:
    wb = spec.worldbody
    ibl = wb.add_light()
    ibl.name = "coastal_ibl_light"
    ibl.type = mujoco.mjtLightType.mjLIGHT_IMAGE
    ibl.texture = "coastal_ibl_tex"
    ibl.intensity = 26000.0

    # Primary warm afternoon coastal sun casting crisp bicycle & pelican shadows
    sun = wb.add_light()
    sun.name = "coastal_sun_key"
    sun.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    sun.dir = [-0.46, 0.52, -0.72]
    sun.diffuse = [1.00, 0.96, 0.88]
    sun.castshadow = True
    sun.intensity = 62000.0

    # Cool azure sky hemisphere fill + warm ocean/sand bounce
    for lname, ldir, ldiff, lint in (
        ("coastal_sky_fill", [0.42, -0.58, -0.70], [0.76, 0.88, 1.00], 11000.0),
        ("coastal_sand_bounce", [0.05, 0.15, 0.98], [0.96, 0.91, 0.80], 5500.0),
    ):
      dl = wb.add_light()
      dl.name = lname
      dl.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
      dl.dir = ldir
      dl.diffuse = ldiff
      dl.castshadow = False
      dl.intensity = lint

  def _build_coastal_world(self, spec: mujoco.MjSpec) -> None:
    """Builds smooth physical road plane, visual coastal boardwalk, beach, and ocean."""
    wb = spec.worldbody
    tr = self._cfg.track

    # 1. Analytic physical riding plane at z=0 (invisible collision surface)
    wb.add_geom(
        name="riding_ground_col",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        pos=[0.0, 0.0, 0.0],
        size=[120.0, 120.0, 1.0],
        group=_COLLISION_GROUP,
        contype=1,
        conaffinity=1,
        condim=6,
        friction=[1.15, 0.025, 0.0015],
        rgba=[0.30, 0.65, 0.40, 0.35],
    )

    # 2. Vast sparkling Pacific Ocean surrounding the coastal boardwalk peninsula
    wb.add_geom(
        name="pacific_ocean_vis",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, -0.42],
        size=[220.0, 220.0, 0.12],
        material="coastal_ocean_mat",
        group=_VISUAL_GROUP,
        contype=0,
        conaffinity=0,
        mass=0.0,
    )

    # 3. Sunlit sandy California beach peninsula island surrounded by turquoise surf
    wb.add_geom(
        name="coastal_beach_sand_vis",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, -0.5, -0.06],
        size=[34.0, 20.5, 0.055],
        material="coastal_sand_mat",
        group=_VISUAL_GROUP,
        contype=0,
        conaffinity=0,
        mass=0.0,
    )
    for end_tag, sx_pos in (("east", 34.0), ("west", -34.0)):
      wb.add_geom(
          name=f"coastal_beach_cap_{end_tag}_vis",
          type=mujoco.mjtGeom.mjGEOM_CYLINDER,
          pos=[sx_pos, -0.5, -0.06],
          size=[20.5, 0.055],
          material="coastal_sand_mat",
          group=_VISUAL_GROUP,
          contype=0,
          conaffinity=0,
          mass=0.0,
      )
    # Gentle sloped golden shoreline apron dipping cleanly into the ocean on north & south
    wb.add_geom(
        name="coastal_beach_shore_north_vis",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 22.8, -0.22],
        size=[36.0, 4.8, 0.08],
        quat=_quat_from_euler_xyz(-0.065, 0.0, 0.0),
        material="coastal_sand_mat",
        group=_VISUAL_GROUP,
        contype=0,
        conaffinity=0,
        mass=0.0,
    )
    wb.add_geom(
        name="coastal_beach_shore_south_vis",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, -23.8, -0.22],
        size=[36.0, 4.8, 0.08],
        quat=_quat_from_euler_xyz(0.065, 0.0, 0.0),
        material="coastal_sand_mat",
        group=_VISUAL_GROUP,
        contype=0,
        conaffinity=0,
        mass=0.0,
    )

    # 4. Lush green coastal park infield oasis inside the boardwalk stadium loop
    infield_r = tr.turn_radius_m - 0.5 * tr.path_width_m - 0.35
    wb.add_geom(
        name="infield_lawn_rect_vis",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, -0.008],
        size=[tr.half_straight_m, infield_r, 0.007],
        material="coastal_grass_mat",
        group=_VISUAL_GROUP,
        contype=0,
        conaffinity=0,
        mass=0.0,
    )
    for side_tag, cx in (
        ("east", tr.half_straight_m),
        ("west", -tr.half_straight_m),
    ):
      wb.add_geom(
          name=f"infield_lawn_{side_tag}_vis",
          type=mujoco.mjtGeom.mjGEOM_CYLINDER,
          pos=[cx, 0.0, -0.008],
          size=[infield_r, 0.007],
          material="coastal_grass_mat",
          group=_VISUAL_GROUP,
          contype=0,
          conaffinity=0,
          mass=0.0,
      )

    # 5. Paved coastal bike path + boardwalk timber deck segments around closed loop
    samples = self._track.sample_ring(120)
    seg_len = self._track.perimeter_m / float(len(samples))
    for idx, smp in enumerate(samples):
      mat_name = (
          "coastal_boardwalk_mat" if smp.is_boardwalk else "coastal_asphalt_mat"
      )
      half_w = 0.5 * (
          tr.boardwalk_width_m if smp.is_boardwalk else tr.path_width_m
      )
      q = _quat_from_z(smp.heading_rad)
      z_surf = -0.0032 if smp.is_boardwalk else -0.0038
      wb.add_geom(
          name=f"track_surface_{idx:03d}_vis",
          type=mujoco.mjtGeom.mjGEOM_BOX,
          pos=[smp.x_m, smp.y_m, z_surf],
          quat=q,
          size=[0.66 * seg_len, half_w, 0.0030],
          material=mat_name,
          group=_VISUAL_GROUP,
          contype=0,
          conaffinity=0,
          mass=0.0,
      )

      # Crisp white outer/inner bike-lane edge lines
      lane_half = 0.5 * tr.path_width_m - 0.18
      for edge_tag, sign in (("in", 1.0), ("out", -1.0)):
        ex = smp.x_m + sign * lane_half * smp.normal_x
        ey = smp.y_m + sign * lane_half * smp.normal_y
        wb.add_geom(
            name=f"lane_edge_{edge_tag}_{idx:03d}_vis",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[ex, ey, 0.0004],
            quat=q,
            size=[0.54 * seg_len, 0.045, 0.0005],
            material="lane_white_paint",
            group=_VISUAL_GROUP,
            contype=0,
            conaffinity=0,
            mass=0.0,
        )

      # Dashed warm yellow centerline every other segment
      if idx % 2 == 0:
        wb.add_geom(
            name=f"lane_center_{idx:03d}_vis",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[smp.x_m, smp.y_m, 0.0006],
            quat=q,
            size=[0.32 * seg_len, 0.042, 0.0006],
            material="lane_yellow_paint",
            group=_VISUAL_GROUP,
            contype=0,
            conaffinity=0,
            mass=0.0,
        )

    # 6. Oceanfront wooden pier bollards & maritime rope railing along north boardwalk
    n_posts = 16
    x_posts = np.linspace(
        -tr.half_straight_m - 2.0, tr.half_straight_m + 2.0, n_posts
    )
    rail_y = tr.turn_radius_m + 0.5 * tr.boardwalk_width_m + 0.20
    for i, px in enumerate(x_posts):
      wb.add_geom(
          name=f"pier_bollard_{i:02d}_vis",
          type=mujoco.mjtGeom.mjGEOM_CYLINDER,
          pos=[float(px), rail_y, 0.48],
          size=[0.085, 0.50],
          material="pier_timber_post",
          group=_VISUAL_GROUP,
          contype=0,
          conaffinity=0,
          mass=0.0,
      )
      if i + 1 < n_posts:
        px_next = float(x_posts[i + 1])
        wb.add_geom(
            name=f"pier_rope_hi_{i:02d}_vis",
            type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            fromto=[float(px), rail_y, 0.84, px_next, rail_y, 0.84],
            size=[0.022],
            material="pier_rope_mat",
            group=_VISUAL_GROUP,
            contype=0,
            conaffinity=0,
            mass=0.0,
        )
        wb.add_geom(
            name=f"pier_rope_lo_{i:02d}_vis",
            type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            fromto=[float(px), rail_y, 0.46, px_next, rail_y, 0.46],
            size=[0.018],
            material="pier_rope_mat",
            group=_VISUAL_GROUP,
            contype=0,
            conaffinity=0,
            mass=0.0,
        )

    # 7. Rocky coastal headland mound under the western lighthouse
    for r_idx, (rx, ry, rz, sx, sy, sz) in enumerate((
        (-25.0, 9.5, 0.35, 4.8, 4.4, 0.90),
        (-22.8, 12.2, 0.15, 3.2, 2.8, 0.70),
        (-27.2, 7.6, 0.10, 3.0, 2.6, 0.65),
    )):
      wb.add_geom(
          name=f"headland_rock_{r_idx}_vis",
          type=mujoco.mjtGeom.mjGEOM_ELLIPSOID,
          pos=[rx, ry, rz],
          size=[sx, sy, sz],
          material="headland_rock_mat",
          group=_VISUAL_GROUP,
          contype=0,
          conaffinity=0,
          mass=0.0,
      )

    # 8. Optional smooth boardwalk rumble bumps along the south straight
    if self._cfg.enable_road_bumps:
      bump_h = float(self._cfg.track.bump_height_m)
      for b_idx, bx in enumerate((2.0, 5.5, 9.0)):
        # Large-radius submerged cylinder whose crown rises `bump_h` above z=0
        r_cyl = 0.65
        zc = bump_h - r_cyl
        wb.add_geom(
            name=f"road_bump_{b_idx}_col",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=[bx, -tr.turn_radius_m, zc],
            quat=_quat_from_euler_xyz(0.5 * math.pi, 0.0, 0.0),
            size=[r_cyl, 1.85],
            group=_COLLISION_GROUP,
            contype=1,
            conaffinity=1,
            condim=6,
            friction=[1.15, 0.025, 0.0015],
            rgba=[0.90, 0.65, 0.20, 0.50],
        )
        wb.add_geom(
            name=f"road_bump_{b_idx}_vis",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=[bx, -tr.turn_radius_m, zc],
            quat=_quat_from_euler_xyz(0.5 * math.pi, 0.0, 0.0),
            size=[r_cyl, 1.85],
            material="coastal_boardwalk_mat",
            group=_VISUAL_GROUP,
            contype=0,
            conaffinity=0,
            mass=0.0,
        )

  def _attach_bicycle_and_pelican(
      self,
      spec: mujoco.MjSpec,
      init_pos: tuple[float, float, float],
      init_yaw: float,
  ) -> None:
    """Attaches `coastal_bicycle`, `coastal_pelican`, constraints, and actuators."""
    n = self._names
    bike_xml = _ASSETS_DIR / "coastal_bicycle" / "model.xml"
    pelican_xml = _ASSETS_DIR / "coastal_pelican" / "model.xml"

    bike_spec = mujoco.MjSpec.from_file(str(bike_xml))
    bike_root = bike_spec.worldbody.first_body()
    fj = bike_root.add_freejoint()
    fj.name = (  # Becomes bike_root_freejoint after prefix="bike_"
        "root_freejoint"
    )

    bike_frame = spec.worldbody.add_frame(
        name="bicycle_spawn_frame",
        pos=list(init_pos),
        quat=_quat_from_z(init_yaw),
    )
    spec.attach(bike_spec, frame=bike_frame, prefix=n.bicycle_prefix)

    # Pneumatic rubber tire compliance (priority=1 overrides ground default solref)
    for tire_name in (n.bike("rear_tire_col"), n.bike("front_tire_col")):
      tire_geom = spec.geom(tire_name)
      tire_geom.priority = 1
      tire_geom.condim = 4
      tire_geom.solref = [0.024, 1.0]
      tire_geom.solimp = [0.65, 0.92, 0.008, 0.5, 2.0]

    # Folded coral-and-cream beach towel cushion in bottom of wicker basket so fresh
    # mackerel peek playfully above the honey-wicker rim while remaining cradled inside
    fork_body = spec.body(n.bike(n.fork_handlebar_local))
    # Basket center in fork_handlebar frame is (0.115, 0.0, 0.085); floor top ~ 0.003
    fork_body.add_geom(
        name="basket_towel_pad_col",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.115, 0.0, 0.044],
        size=[0.090, 0.130, 0.040],
        group=_COLLISION_GROUP,
        contype=1,
        conaffinity=1,
        friction=[1.1, 0.03, 0.002],
        mass=0.18,
        rgba=[0.90, 0.45, 0.35, 0.45],
    )
    fork_body.add_geom(
        name="basket_towel_base_vis",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.115, 0.0, 0.044],
        size=[0.090, 0.130, 0.040],
        material="basket_towel_cream_mat",
        group=_VISUAL_GROUP,
        contype=0,
        conaffinity=0,
        mass=0.0,
    )
    for s_idx, sy_off in enumerate((-0.075, 0.0, 0.075)):
      fork_body.add_geom(
          name=f"basket_towel_stripe_{s_idx}_vis",
          type=mujoco.mjtGeom.mjGEOM_BOX,
          pos=[0.115, sy_off, 0.0845],
          size=[0.089, 0.022, 0.002],
          material="basket_towel_coral_mat",
          group=_VISUAL_GROUP,
          contype=0,
          conaffinity=0,
          mass=0.0,
      )

    # Attach articulated pelican to the bicycle's saddle_mount_site via sprung saddle joints
    pelican_spec = mujoco.MjSpec.from_file(str(pelican_xml))
    pelican_root = pelican_spec.worldbody.first_body()
    pelican_root.add_joint(
        name="saddle_z",
        type=mujoco.mjtJoint.mjJNT_SLIDE,
        axis=[0.0, 0.0, 1.0],
        limited=True,
        range=[-0.022, 0.022],
        stiffness=2400.0,
        damping=220.0,
        armature=0.04,
    )
    pelican_root.add_joint(
        name="saddle_roll",
        type=mujoco.mjtJoint.mjJNT_HINGE,
        axis=[1.0, 0.0, 0.0],
        limited=True,
        range=[-0.28, 0.28],
        stiffness=36.0,
        damping=7.0,
        armature=0.04,
    )
    pelican_root.add_joint(
        name="saddle_pitch",
        type=mujoco.mjtJoint.mjJNT_HINGE,
        axis=[0.0, 1.0, 0.0],
        limited=True,
        range=[-0.22, 0.22],
        stiffness=36.0,
        damping=7.0,
        armature=0.04,
    )
    saddle_site = spec.site(n.bike(n.saddle_mount_site_local))
    spec.attach(pelican_spec, site=saddle_site, prefix=n.pelican_prefix)

    # Exclude pelican <-> bicycle body collisions (interaction flows via saddle + equalities)
    bike_bodies = [
        b.name for b in spec.bodies if b.name.startswith(n.bicycle_prefix)
    ]
    pelican_bodies = [
        b.name for b in spec.bodies if b.name.startswith(n.pelican_prefix)
    ]
    for bb in bike_bodies:
      for pb in pelican_bodies:
        spec.add_exclude(bodyname1=bb, bodyname2=pb)

    # 1. Mechanical chain drivetrain coupling: rear_wheel = gear_ratio * crankset
    eq_drive = spec.add_equality(
        name=n.eq_drivetrain,
        type=mujoco.mjtEq.mjEQ_JOINT,
        name1=n.bike(n.rear_wheel_hinge_local),
        name2=n.bike(n.crankset_hinge_local),
    )
    eq_drive.data[0:5] = [
        0.0,
        float(self._cfg.bicycle.gear_ratio),
        0.0,
        0.0,
        0.0,
    ]
    eq_drive.solref = [0.004, 1.0]
    eq_drive.solimp = [0.95, 0.99, 0.001, 0.5, 2.0]

    # 2. Closed-chain feet-on-pedals site connects
    for eq_name, s1, s2 in (
        (
            n.eq_left_foot_pedal,
            n.pelican(n.left_foot_sole_site_local),
            n.bike(n.left_pedal_site_local),
        ),
        (
            n.eq_right_foot_pedal,
            n.pelican(n.right_foot_sole_site_local),
            n.bike(n.right_pedal_site_local),
        ),
    ):
      eq = spec.add_equality(
          name=eq_name,
          type=mujoco.mjtEq.mjEQ_CONNECT,
          objtype=mujoco.mjtObj.mjOBJ_SITE,
          name1=s1,
          name2=s2,
      )
      eq.solref = [0.012, 1.0]
      eq.solimp = [0.90, 0.96, 0.002, 0.5, 2.0]

    # 3. Closed-chain wingtips-on-handlebar-grips site connects
    for eq_name, s1, s2 in (
        (
            n.eq_left_wing_grip,
            n.pelican(n.left_wing_grip_site_local),
            n.bike(n.left_grip_site_local),
        ),
        (
            n.eq_right_wing_grip,
            n.pelican(n.right_wing_grip_site_local),
            n.bike(n.right_grip_site_local),
        ),
    ):
      eq = spec.add_equality(
          name=eq_name,
          type=mujoco.mjtEq.mjEQ_CONNECT,
          objtype=mujoco.mjtObj.mjOBJ_SITE,
          name1=s1,
          name2=s2,
      )
      eq.solref = [0.016, 1.0]
      eq.solimp = [0.85, 0.94, 0.003, 0.5, 2.0]

    # 4. Actuators: real torque crank drive + steering position servo + pelican servos
    crank_act = spec.add_actuator(
        name=n.act_crank_drive,
        target=n.bike(n.crankset_hinge_local),
        trntype=mujoco.mjtTrn.mjTRN_JOINT,
    )
    crank_act.set_to_motor()
    crank_act.forcelimited = True
    crank_act.forcerange = [
        -float(self._cfg.gains.max_crank_torque_nm),
        float(self._cfg.gains.max_crank_torque_nm),
    ]

    steer_act = spec.add_actuator(
        name=n.act_steering,
        target=n.bike(n.steering_hinge_local),
        trntype=mujoco.mjtTrn.mjTRN_JOINT,
    )
    steer_act.set_to_position(kp=90.0, dampratio=1.0)
    steer_act.forcelimited = True
    steer_act.forcerange = [-35.0, 35.0]
    steer_act.ctrllimited = True
    steer_act.ctrlrange = [-0.72, 0.72]

    bell_act = spec.add_actuator(
        name=n.act_bell_hammer,
        target=n.bike(n.bell_hammer_hinge_local),
        trntype=mujoco.mjtTrn.mjTRN_JOINT,
    )
    bell_act.set_to_position(kp=2.5, dampratio=0.6)

    # Pelican compliant posture, expressive head/bill/tail, leg IK, and wing IK servos
    pos_actuators = (
        (n.act_saddle_roll, n.pelican_saddle_roll, 48.0, 22.0, (-0.25, 0.25)),
        (n.act_saddle_pitch, n.pelican_saddle_pitch, 48.0, 22.0, (-0.20, 0.20)),
        (
            n.act_tail_pitch,
            n.pelican(n.tail_pitch_local),
            8.0,
            4.0,
            (-0.35, 0.35),
        ),
        (
            n.act_neck_lower_pitch,
            n.pelican(n.neck_lower_pitch_local),
            18.0,
            10.0,
            (-0.45, 0.45),
        ),
        (
            n.act_neck_lower_yaw,
            n.pelican(n.neck_lower_yaw_local),
            16.0,
            8.0,
            (-0.60, 0.60),
        ),
        (
            n.act_neck_upper_pitch,
            n.pelican(n.neck_upper_pitch_local),
            14.0,
            8.0,
            (-0.55, 0.55),
        ),
        (n.act_head_yaw, n.pelican(n.head_yaw_local), 12.0, 6.0, (-0.75, 0.75)),
        (
            n.act_head_pitch,
            n.pelican(n.head_pitch_local),
            12.0,
            6.0,
            (-0.50, 0.50),
        ),
        (
            n.act_jaw_pitch,
            n.pelican(n.jaw_pitch_local),
            8.0,
            3.0,
            (-0.05, 0.45),
        ),
        (
            n.act_left_hip,
            n.pelican(n.left_hip_pitch_local),
            35.0,
            18.0,
            (-1.80, 1.20),
        ),
        (
            n.act_left_knee,
            n.pelican(n.left_knee_pitch_local),
            30.0,
            15.0,
            (-0.10, 2.40),
        ),
        (
            n.act_left_ankle,
            n.pelican(n.left_ankle_pitch_local),
            12.0,
            6.0,
            (-1.40, 1.40),
        ),
        (
            n.act_right_hip,
            n.pelican(n.right_hip_pitch_local),
            35.0,
            18.0,
            (-1.80, 1.20),
        ),
        (
            n.act_right_knee,
            n.pelican(n.right_knee_pitch_local),
            30.0,
            15.0,
            (-0.10, 2.40),
        ),
        (
            n.act_right_ankle,
            n.pelican(n.right_ankle_pitch_local),
            12.0,
            6.0,
            (-1.40, 1.40),
        ),
        (
            n.act_left_wing_yaw,
            n.pelican(n.left_wing_yaw_local),
            28.0,
            18.0,
            (-1.60, 1.60),
        ),
        (
            n.act_left_wing_roll,
            n.pelican(n.left_wing_roll_local),
            28.0,
            18.0,
            (-1.60, 1.60),
        ),
        (
            n.act_left_wing_pitch,
            n.pelican(n.left_wing_pitch_local),
            32.0,
            20.0,
            (-1.60, 1.60),
        ),
        (
            n.act_left_wing_elbow,
            n.pelican(n.left_wing_elbow_local),
            22.0,
            14.0,
            (-2.30, 2.30),
        ),
        (
            n.act_right_wing_yaw,
            n.pelican(n.right_wing_yaw_local),
            28.0,
            18.0,
            (-1.60, 1.60),
        ),
        (
            n.act_right_wing_roll,
            n.pelican(n.right_wing_roll_local),
            28.0,
            18.0,
            (-1.60, 1.60),
        ),
        (
            n.act_right_wing_pitch,
            n.pelican(n.right_wing_pitch_local),
            32.0,
            20.0,
            (-1.60, 1.60),
        ),
        (
            n.act_right_wing_elbow,
            n.pelican(n.right_wing_elbow_local),
            22.0,
            14.0,
            (-2.30, 2.30),
        ),
    )
    for act_name, j_target, kp, fmax, crange in pos_actuators:
      act = spec.add_actuator(
          name=act_name,
          target=j_target,
          trntype=mujoco.mjtTrn.mjTRN_JOINT,
      )
      act.set_to_position(kp=kp, dampratio=1.0)
      act.forcelimited = True
      act.forcerange = [-fmax, fmax]
      act.ctrllimited = True
      act.ctrlrange = [crange[0], crange[1]]

  def _attach_basket_fish(
      self,
      spec: mujoco.MjSpec,
      init_pos: tuple[float, float, float],
      init_yaw: float,
  ) -> None:
    """Nestles 2 swaying physical mackerel inside the wicker basket towel pocket."""
    del init_pos, init_yaw
    fish_xml = _ASSETS_DIR / "coastal_props" / "fresh_mackerel" / "model.xml"
    if not fish_xml.exists():
      return
    fork_body = spec.body(self._names.bike(self._names.fork_handlebar_local))
    # Basket center in fork_handlebar frame is (0.115, 0.0, 0.085); rim top is ~+0.173.
    # Orient mackerel diagonally upright (nose down in towel, gleaming striped bodies &
    # forked tails peeking ~8 cm proudly above the honey-wicker rim!) with compliant
    # 2-DoF spring-damper wobble hinges so they sway realistically with inertial lag.
    placements = (
        (self._names.fish_left_body, (0.128, 0.052, 0.145), (0.18, 0.92, 0.25)),
        (
            self._names.fish_right_body,
            (0.122, -0.052, 0.150),
            (-0.18, 0.84, -0.30),
        ),
    )
    bike_bodies = [
        b.name
        for b in spec.bodies
        if b.name.startswith(self._names.bicycle_prefix)
    ]
    pelican_bodies = [
        b.name
        for b in spec.bodies
        if b.name.startswith(self._names.pelican_prefix)
    ]
    for prefix_name, lpos, (rx, ry, rz) in placements:
      f_spec = mujoco.MjSpec.from_file(str(fish_xml))
      f_root = f_spec.worldbody.first_body()
      f_root.name = prefix_name
      # Compliant inertial sway inside folded towel pocket (pitch + roll spring-dampers)
      f_root.add_joint(
          name="sway_pitch",
          type=mujoco.mjtJoint.mjJNT_HINGE,
          axis=[0.0, 1.0, 0.0],
          limited=True,
          range=[-0.28, 0.28],
          stiffness=1.8,
          damping=0.06,
          armature=0.002,
      )
      f_root.add_joint(
          name="sway_roll",
          type=mujoco.mjtJoint.mjJNT_HINGE,
          axis=[1.0, 0.0, 0.0],
          limited=True,
          range=[-0.28, 0.28],
          stiffness=1.8,
          damping=0.06,
          armature=0.002,
      )
      frame = fork_body.add_frame(
          name=f"{prefix_name}_pocket_frame",
          pos=list(lpos),
          quat=_quat_from_euler_xyz(rx, ry, rz),
      )
      spec.attach(f_spec, frame=frame, prefix=f"{prefix_name}_")
      attached_body = spec.body(f"{prefix_name}_{prefix_name}")
      attached_body.name = prefix_name
      for other in (*bike_bodies, *pelican_bodies):
        spec.add_exclude(bodyname1=prefix_name, bodyname2=other)

  def _attach_coastal_props(self, spec: mujoco.MjSpec) -> None:
    """Places scenic coastal lighthouse, palm trees, lifeguard tower, lamps, benches, umbrellas."""
    props_dir = _ASSETS_DIR / "coastal_props"

    def _place(
        prop_folder: str, tag: str, pos: tuple[float, float, float], yaw: float
    ) -> None:
      xml_path = props_dir / prop_folder / "model.xml"
      if not xml_path.exists():
        return
      p_spec = mujoco.MjSpec.from_file(str(xml_path))
      frame = spec.worldbody.add_frame(
          name=f"prop_{tag}_frame",
          pos=list(pos),
          quat=_quat_from_z(yaw),
      )
      spec.attach(p_spec, frame=frame, prefix=f"{tag}_")

    # Iconic red-and-white coastal lighthouse on western headland
    _place("coastal_lighthouse", "lighthouse_west", (-24.8, 9.6, 0.95), -0.45)

    # Classic California lifeguard tower overlooking the eastern sandy beach
    _place("lifeguard_tower", "lifeguard_east", (21.5, 16.5, -0.05), -2.35)

    # Graceful coastal palm grove framing the infield park and outer promenade
    palm_spots = (
        ("palm_in_01", (-7.0, 2.8, 0.0), 0.4),
        ("palm_in_02", (-1.5, -2.6, 0.0), 1.9),
        ("palm_in_03", (6.5, 2.2, 0.0), 3.2),
        ("palm_in_04", (10.5, -2.5, 0.0), 4.8),
        ("palm_s_01", (-11.0, -15.2, 0.0), 0.9),
        ("palm_s_02", (0.5, -15.8, 0.0), 2.5),
        ("palm_s_03", (11.5, -15.0, 0.0), 4.1),
        ("palm_w_01", (-22.0, -7.5, 0.0), 1.2),
        ("palm_e_01", (25.0, -5.5, 0.0), 3.6),
    )
    for tag, pos, yaw in palm_spots:
      _place("palm_tree", tag, pos, yaw)

    # Striped beach umbrellas along the sandy beach & coastal promenade
    umbrella_spots = (
        ("umb_01", (5.0, 17.2, -0.06), 0.5),
        ("umb_02", (11.5, 18.0, -0.08), 1.8),
        ("umb_03", (-8.5, 17.4, -0.06), 2.9),
        ("umb_04", (-4.0, -16.8, -0.02), 0.8),
        ("umb_05", (6.8, -16.6, -0.02), 2.2),
    )
    for tag, pos, yaw in umbrella_spots:
      _place("beach_umbrella", tag, pos, yaw)

    # Coastal promenade cedar benches facing the ocean and bike lane
    bench_spots = (
        ("bench_n_01", (-6.0, 12.6, 0.0), -0.5 * math.pi),
        ("bench_n_02", (6.0, 12.6, 0.0), -0.5 * math.pi),
        ("bench_s_01", (-5.5, -13.0, 0.0), 0.5 * math.pi),
        ("bench_s_02", (6.5, -13.0, 0.0), 0.5 * math.pi),
    )
    for tag, pos, yaw in bench_spots:
      _place("coastal_bench", tag, pos, yaw)

    # Vintage coastal boardwalk streetlamps lining the promenade
    lamp_spots = (
        ("lamp_n_01", (-12.0, 12.3, 0.0), -0.5 * math.pi),
        ("lamp_n_02", (0.0, 12.3, 0.0), -0.5 * math.pi),
        ("lamp_n_03", (12.0, 12.3, 0.0), -0.5 * math.pi),
        ("lamp_s_01", (-12.0, -12.6, 0.0), 0.5 * math.pi),
        ("lamp_s_02", (0.0, -12.6, 0.0), 0.5 * math.pi),
        ("lamp_s_03", (12.0, -12.6, 0.0), 0.5 * math.pi),
    )
    for tag, pos, yaw in lamp_spots:
      _place("pier_lamp", tag, pos, yaw)

  def _add_cameras(
      self,
      spec: mujoco.MjSpec,
      init_pos: tuple[float, float, float],
      init_yaw: float,
  ) -> None:
    """Registers fixed world and bike-relative named cameras in the compiled model."""
    cy = math.cos(init_yaw)
    sy = math.sin(init_yaw)
    for name, preset in PELICAN_CAMERAS.items():
      if preset.mode == "chase":
        ox, oy, oz = preset.lookat_offset
        lookat = (
            init_pos[0] + cy * ox - sy * oy,
            init_pos[1] + sy * ox + cy * oy,
            init_pos[2] + oz,
        )
        az = preset.azimuth + math.degrees(init_yaw)
      else:
        lookat = preset.lookat_offset
        az = preset.azimuth
      pos, xyaxes = _camera_pose(lookat, az, preset.elevation, preset.distance)
      spec.worldbody.add_camera(
          name=name,
          pos=pos,
          xyaxes=xyaxes,
          fovy=float(preset.fovy),
      )
