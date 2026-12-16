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

from openarm_isaac_lab.tasks.manager_based.openarm_manipulation.lift.config.openarm_v1_unimanual.agents.rsl_rl_ppo_cfg import (
    OpenArmLiftCubePPORunnerCfg,
)


@configclass
class OpenArmV2CellHandoverPPORunnerCfg(OpenArmLiftCubePPORunnerCfg):
    # On Newton the handover succeeded steadily only after about 1600 of 2000 iterations, and the smoothness
    # curriculum rose fully after about 1700.
    max_iterations = 2500
    experiment_name = "openarm_v2_cell_handover"

    def __post_init__(self):
        super().__post_init__()
        # The action noise is bounded at 1. The smoothness penalties only rise once episodes succeed, and until then
        # nothing holds the noise down. On Newton, where the handover is learned later than on PhysX, it grew past 4
        # and the handover was never finished; with a bound of 2, a hand braced on the table still earned more than
        # one that finished it.
        self.actor.distribution_cfg.std_range = (1e-6, 1.0)
