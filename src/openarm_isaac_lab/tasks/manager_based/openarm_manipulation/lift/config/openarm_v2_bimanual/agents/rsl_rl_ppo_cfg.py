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

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlSymmetryCfg

from openarm_isaac_lab.tasks.manager_based.openarm_manipulation.symmetry import mirror_left_right

from ...openarm_v1_unimanual.agents.rsl_rl_ppo_cfg import OpenArmLiftCubePPORunnerCfg


@configclass
class OpenArmV2LiftCubePPORunnerCfg(OpenArmLiftCubePPORunnerCfg):
    experiment_name = "openarm_v2_bi_lift"

    def __post_init__(self):
        super().__post_init__()
        # Every rollout also trains the policy on its left-right mirror, as in the Isaac Lab ANYmal and cartpole
        # tasks. Without it the policy picks one arm and reaches across the body for cubes on the other side.
        self.algorithm.symmetry_cfg = RslRlSymmetryCfg(
            use_data_augmentation=True, data_augmentation_func=mirror_left_right
        )
