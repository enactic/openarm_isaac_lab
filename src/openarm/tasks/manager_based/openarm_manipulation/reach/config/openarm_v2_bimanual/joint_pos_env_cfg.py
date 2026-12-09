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

"""Bimanual V2 Reach: the V1 task on the V2 pedestal robot."""

from isaaclab.utils import configclass
from isaaclab_newton.sim.schemas import NewtonArticulationCfg

from openarm.tasks.manager_based.openarm_manipulation.assets.openarm_v2_bimanual import (
    ARM_BODY_NAMES,
    NON_ARM_BODIES,
    OPEN_ARM_V2_BIMANUAL_CFG,
    TCP_SITES,
)

from ..openarm_v1_bimanual.joint_pos_env_cfg import OpenArmReachEnvCfg, set_collision_failure, set_tcp_targets


@configclass
class OpenArmV2ReachEnvCfg(OpenArmReachEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        # The asset's default pose bends the elbows by 90 degrees, as in the V1 task.
        self.scene.robot = OPEN_ARM_V2_BIMANUAL_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        # The asset's Newton variant turns the robot's self-collision off, so on Newton the arms would pass through
        # each other and the torso. Turn it back on there; it costs about 30% of the Newton step time. PhysX
        # simulates self-collision already, and this setting does not change it.
        self.scene.robot.spawn.articulation_props = [NewtonArticulationCfg(self_collision_enabled=True)]
        # The V2 grasp sites follow the target convention already.
        set_tcp_targets(self, TCP_SITES, (0.0, 0.0, 0.0, 1.0), "openarm_body_link0", pos_x=(0.25, 0.45))
        # The targets are in the asset's arm origin frame.
        for side in ("left", "right"):
            getattr(self.commands, side + "_ee_pose").origin_frame = "openarm_body_link0/openarm_body_arm_origin"
        set_collision_failure(self, ARM_BODY_NAMES, NON_ARM_BODIES)
