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
"""Arc-length parameterized closed stadium coastal boardwalk track curve."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .pelican_config import TrackGeometry


@dataclass(frozen=True)
class TrackSample:
  """Evaluated track centerline pose, curvature, and local Frenet frame."""

  s_m: float
  x_m: float
  y_m: float
  tangent_x: float
  tangent_y: float
  normal_x: float
  normal_y: float
  heading_rad: float
  curvature_inv_m: float
  is_boardwalk: bool


class CoastalTrackCurve:
  """Counter-clockwise stadium oval track with exact arc-length lookup."""

  def __init__(self, track: TrackGeometry) -> None:
    self._track = track
    self._l = float(track.straight_length_m)
    self._half_l = 0.5 * self._l
    self._r = float(track.turn_radius_m)
    self._arc_len = math.pi * self._r
    self._s1 = self._l
    self._s2 = self._s1 + self._arc_len
    self._s3 = self._s2 + self._l
    self._perimeter = self._s3 + self._arc_len

  @property
  def perimeter_m(self) -> float:
    """Total closed-loop centerline perimeter in meters."""
    return self._perimeter

  def sample(self, s_m: float) -> TrackSample:
    """Evaluates exact position, tangent, left-normal, and curvature at arc length `s_m`."""
    s = float(s_m) % self._perimeter
    r = self._r
    hl = self._half_l

    if s < self._s1:
      # South boardwalk straight: (-hl, -r) -> (+hl, -r), heading = 0 (+X)
      x = -hl + s
      y = -r
      tx, ty = 1.0, 0.0
      kappa = 0.0
      is_boardwalk = True
    elif s < self._s2:
      # East semicircular coastal turn: center (+hl, 0), angle -pi/2 -> +pi/2
      theta = -0.5 * math.pi + (s - self._s1) / r
      x = hl + r * math.cos(theta)
      y = r * math.sin(theta)
      tx = -math.sin(theta)
      ty = math.cos(theta)
      kappa = 1.0 / r
      is_boardwalk = False
    elif s < self._s3:
      # North oceanfront promenade straight: (+hl, +r) -> (-hl, +r), heading = pi (-X)
      u = s - self._s2
      x = hl - u
      y = r
      tx, ty = -1.0, 0.0
      kappa = 0.0
      is_boardwalk = True
    else:
      # West semicircular lighthouse turn: center (-hl, 0), angle +pi/2 -> +3pi/2
      theta = 0.5 * math.pi + (s - self._s3) / r
      x = -hl + r * math.cos(theta)
      y = r * math.sin(theta)
      tx = -math.sin(theta)
      ty = math.cos(theta)
      kappa = 1.0 / r
      is_boardwalk = False

    nx, ny = -ty, tx
    heading = math.atan2(ty, tx)
    return TrackSample(
        s_m=s,
        x_m=x,
        y_m=y,
        tangent_x=tx,
        tangent_y=ty,
        normal_x=nx,
        normal_y=ny,
        heading_rad=heading,
        curvature_inv_m=kappa,
        is_boardwalk=is_boardwalk,
    )

  def project(self, x_m: float, y_m: float) -> tuple[TrackSample, float]:
    """Projects `(x_m, y_m)` onto the closest point on the stadium centerline.

    Returns `(closest_sample, signed_cross_track_error_m)` where positive error
    means the point lies to the LEFT (`+normal`, inside the CCW loop) of the
    track.
    """
    hl = self._half_l
    r = self._r
    candidates: list[float] = []

    # Candidate 1: South straight
    x_s = float(np.clip(x_m, -hl, hl))
    candidates.append(x_s + hl)

    # Candidate 2: East semicircle (center +hl, 0)
    ang_e = math.atan2(y_m, x_m - hl)
    ang_e = float(np.clip(ang_e, -0.5 * math.pi, 0.5 * math.pi))
    candidates.append(self._s1 + (ang_e + 0.5 * math.pi) * r)

    # Candidate 3: North straight
    x_n = float(np.clip(x_m, -hl, hl))
    candidates.append(self._s2 + (hl - x_n))

    # Candidate 4: West semicircle (center -hl, 0)
    ang_w = math.atan2(y_m, x_m + hl)
    if ang_w < 0.0:
      ang_w += 2.0 * math.pi
    ang_w = float(np.clip(ang_w, 0.5 * math.pi, 1.5 * math.pi))
    candidates.append(self._s3 + (ang_w - 0.5 * math.pi) * r)

    best_sample = self.sample(candidates[0])
    best_dist2 = (x_m - best_sample.x_m) ** 2 + (y_m - best_sample.y_m) ** 2
    for s_cand in candidates[1:]:
      smp = self.sample(s_cand)
      d2 = (x_m - smp.x_m) ** 2 + (y_m - smp.y_m) ** 2
      if d2 < best_dist2:
        best_dist2 = d2
        best_sample = smp

    dx = x_m - best_sample.x_m
    dy = y_m - best_sample.y_m
    signed_err = dx * best_sample.normal_x + dy * best_sample.normal_y
    return best_sample, float(signed_err)

  def lookahead_sample(self, s_m: float, lookahead_m: float) -> TrackSample:
    """Samples the track centerline `lookahead_m` meters ahead of `s_m`."""
    return self.sample(s_m + lookahead_m)

  def sample_ring(self, n_points: int) -> list[TrackSample]:
    """Uniformly samples `n_points` points around the entire closed loop."""
    step = self._perimeter / float(max(n_points, 4))
    return [self.sample(i * step) for i in range(n_points)]
