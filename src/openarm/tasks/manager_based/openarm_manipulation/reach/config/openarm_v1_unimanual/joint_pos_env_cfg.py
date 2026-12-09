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

"""Single-arm V1 Reach: the TCP tracks pose targets in the frame of the arm's base."""

from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.utils import configclass
from isaaclab_physx.sim.schemas import PhysxArticulationCfg

from openarm.tasks.manager_based.openarm_manipulation.assets.openarm_v1_unimanual import OPEN_ARM_CFG, TCP_SITE
from openarm.tasks.manager_based.openarm_manipulation.joint_actions import (
    GravityCompensatedJointPositionActionCfg,
)
from openarm.tasks.manager_based.openarm_manipulation.reach.reach_setup import (
    V1_SINGLE_TCP_ROT,
    success_cfg,
    tcp_command_cfg,
    tcp_sensor_cfg,
    use_tcp_rewards,
)
from openarm.tasks.manager_based.openarm_manipulation.training_terms import use_joint_speed_limits

from ...reach_env_cfg import ReachEnvCfg


@configclass
class OpenArmReachEnvCfg(ReachEnvCfg):
    def __post_init__(self):
        # post init of parent
        super().__post_init__()

        # The elbow starts bent by 90 degrees, every other joint at zero and the gripper closed.
        self.scene.robot = OPEN_ARM_CFG.replace(
            prim_path="{ENV_REGEX_NS}/Robot",
            init_state=ArticulationCfg.InitialStateCfg(
                joint_pos={
                    **{f"openarm_joint{i}": 1.5707963267948966 if i == 4 else 0.0 for i in range(1, 8)},
                    "openarm_finger_joint.*": 0.0,
                },
            ),
        )
        self.scene.robot.spawn.articulation_props = [PhysxArticulationCfg(enabled_self_collisions=True)]

        # Targets in the frame of the arm's base, in front of the TCP's start position (0.41 m ahead, 0.34 m up),
        # as in the bimanual tasks.
        self.scene.ee_frame = tcp_sensor_cfg("openarm_link0", {"ee_tcp": TCP_SITE}, V1_SINGLE_TCP_ROT)
        self.commands.ee_pose = tcp_command_cfg(
            body_name="openarm_hand",
            tcp_index=0,
            origin_body="openarm_link0",
            origin_offset=(0.0, 0.0, 0.0),
            pos_x=(0.31, 0.51),
            pos_y=(-0.2, 0.2),
            pos_z=(0.29, 0.41),
        )
        use_tcp_rewards(self.rewards, "end_effector", "ee_pose")

        self.actions.arm_action = GravityCompensatedJointPositionActionCfg(
            asset_name="robot",
            joint_names=[f"openarm_joint{i}" for i in range(1, 8)],
            scale=0.5,
            use_default_offset=True,
        )

        self.rewards.success = success_cfg(["ee_pose"])
        use_joint_speed_limits(self, ["openarm_joint[1-7]"])
