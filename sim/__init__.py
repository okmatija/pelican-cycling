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
"""Physically simulated pelican riding a coastal cruiser bicycle in MuJoCo."""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

from .entity_names import EntityNames
from .pelican_config import (
    BicycleGeometry,
    CameraPreset,
    ControllerGains,
    PELICAN_CAMERAS,
    PelicanCyclingConfig,
    PelicanGeometry,
    TrackGeometry,
    default_pelican_config,
)
from .scene_manifest import BoundHandles, SceneManifest

__all__ = [
    "BicycleGeometry",
    "BoundHandles",
    "CameraPreset",
    "ControllerGains",
    "EntityNames",
    "PELICAN_CAMERAS",
    "PelicanCyclingConfig",
    "PelicanGeometry",
    "SceneManifest",
    "TrackGeometry",
    "default_pelican_config",
]
