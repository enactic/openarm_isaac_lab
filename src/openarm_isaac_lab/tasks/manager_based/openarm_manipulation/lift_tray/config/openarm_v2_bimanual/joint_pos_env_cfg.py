# Copyright 2025 Enactic, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tray lifting on the V2 pedestal robot in front of a table."""

from isaaclab.utils import configclass
from isaaclab.visualizers import VisualizerCfg

from openarm_isaac_lab.tasks.manager_based.openarm_manipulation.collision_failure import use_collision_failure
from openarm_isaac_lab.tasks.manager_based.openarm_manipulation.training_terms import use_finite_rewards

from ...lift_tray_env_cfg import TrayLiftEnvCfg


@configclass
class OpenArmV2TrayLiftEnvCfg(TrayLiftEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        # Touching the robot itself ends the episode as a failure.
        use_collision_failure(self)
        # Wrap the collision reward that was just added.
        use_finite_rewards(self)
        self.sim.default_visualizer_cfg = VisualizerCfg(eye=(1.6, 1.4, 1.3), lookat=(0.3, 0.0, 0.5))
