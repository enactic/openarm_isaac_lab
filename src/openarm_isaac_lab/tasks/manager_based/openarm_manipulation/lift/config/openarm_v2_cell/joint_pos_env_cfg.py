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

"""V2 cube lifting with either hand in the Cell."""

from isaaclab.utils import configclass

from openarm_isaac_lab.tasks.manager_based.openarm_manipulation.assets.openarm_v2_cell import (
    CELL_AGGREGATE_PAIRS_CAPACITY,
    OPEN_ARM_V2_CELL_CFG,
    configure_cell_view,
)
from openarm_isaac_lab.tasks.manager_based.openarm_manipulation.collision_failure import use_collision_failure
from openarm_isaac_lab.tasks.manager_based.openarm_manipulation.v2_tabletop import CELL_ARM_X, CELL_TABLE_TOP

from ..openarm_v1_unimanual.joint_pos_env_cfg import OpenArmCubeLiftEnvCfg
from ..openarm_v2_bimanual.joint_pos_env_cfg import use_either_hand, use_v2_left_arm


@configclass
class OpenArmV2CellCubeLiftEnvCfg(OpenArmCubeLiftEnvCfg):
    """The Cell with the cube on its own tabletop and the lifter held at its initial height, lifting with either
    hand."""

    def __post_init__(self):
        super().__post_init__()
        use_v2_left_arm(
            self, OPEN_ARM_V2_CELL_CFG, "openarm_cell_base_link", arm_x=CELL_ARM_X, table_top=CELL_TABLE_TOP
        )
        use_either_hand(self)
        self.scene.robot.spawn.workstation_collisions = True
        use_collision_failure(self, cell=True)
        self.scene.table = None
        self.scene.plane.init_state.pos = (0.0, 0.0, 0.0)
        self.scene.env_spacing = 3.0
        for physx in (self.sim.physics.isaacsim_physx, self.sim.physics.default):
            physx.gpu_total_aggregate_pairs_capacity = CELL_AGGREGATE_PAIRS_CAPACITY
        configure_cell_view(self)
