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

from openarm_isaac_lab.tasks.manager_based.openarm_manipulation.lift.config.openarm_v1_unimanual.agents.rsl_rl_ppo_cfg import (
    OpenArmLiftCubePPORunnerCfg,
)
from openarm_isaac_lab.tasks.manager_based.openarm_manipulation.symmetry import mirror_left_right


@configclass
class OpenArmV2TrayLiftPPORunnerCfg(OpenArmLiftCubePPORunnerCfg):
    # The tray is placed after about 700 iterations, but the smoothness penalties of the trained policies settled
    # only after 1100 to 2400 of their 2500 iterations.
    max_iterations = 2200
    experiment_name = "openarm_v2_bi_tray_lift"

    def __post_init__(self):
        super().__post_init__()
        # The task is mirror-symmetric: every rollout also trains the policy on its left-right mirror, as in the
        # two-arm cube lift.
        self.algorithm.symmetry_cfg = RslRlSymmetryCfg(
            use_data_augmentation=True, data_augmentation_func=mirror_left_right
        )
