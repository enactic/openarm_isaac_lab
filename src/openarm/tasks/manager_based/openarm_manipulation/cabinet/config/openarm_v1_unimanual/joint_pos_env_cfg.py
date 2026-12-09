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

from isaaclab.sensors import FrameTransformerCfg
from isaaclab.sensors.frame_transformer.frame_transformer_cfg import OffsetCfg
from isaaclab.utils import configclass
from isaaclab_physx.sim.schemas import PhysxArticulationCfg

from ... import mdp

from ...cabinet_env_cfg import (  # isort: skip
    FRAME_MARKER_SMALL_CFG,
    CabinetEnvCfg,
)


##
# Pre-defined configs
##
from openarm.tasks.manager_based.openarm_manipulation.assets.openarm_v1_unimanual import (
    OPEN_ARM_CFG,
    TCP_SITE,
)
from openarm.tasks.manager_based.openarm_manipulation.joint_actions import (
    GravityCompensatedJointPositionActionCfg,
)
from openarm.tasks.manager_based.openarm_manipulation.site_frames import SiteFrameTransformerCfg


@configclass
class OpenArmCabinetEnvCfg(CabinetEnvCfg):
    def __post_init__(self):
        # post init of parent
        super().__post_init__()

        # Set OpenArm as robot
        self.scene.robot = OPEN_ARM_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.robot.spawn.articulation_props = [PhysxArticulationCfg(enabled_self_collisions=True)]

        # Set Actions for the specific robot type (OpenArm)
        self.actions.arm_action = GravityCompensatedJointPositionActionCfg(
            asset_name="robot",
            joint_names=["openarm_joint[1-7]"],
            scale=1.0,
            use_default_offset=True,
            # Smoothed joint targets, as in the V2 drawer task.
            alpha=0.1,
        )
        self.actions.gripper_action = mdp.BinaryJointPositionActionCfg(
            asset_name="robot",
            joint_names=["openarm_finger_joint1"],
            open_command_expr={"openarm_finger_joint1": 0.044},
            close_command_expr={"openarm_finger_joint1": 0.0},
        )

        # Listens to the required transforms
        # IMPORTANT: The order of the frames in the list is important. The first frame is the tool center point (TCP)
        # the other frames are the fingers
        self.scene.ee_frame = SiteFrameTransformerCfg(
            prim_path="{ENV_REGEX_NS}/Robot/openarm_link0",
            visualizer_cfg=FRAME_MARKER_SMALL_CFG.replace(prim_path="/Visuals/EndEffectorFrameTransformer"),
            debug_vis=False,
            target_frames=[
                FrameTransformerCfg.FrameCfg(
                    prim_path="{ENV_REGEX_NS}/Robot/" + TCP_SITE,
                    name="ee_tcp",
                ),
                FrameTransformerCfg.FrameCfg(
                    prim_path="{ENV_REGEX_NS}/Robot/openarm_left_finger",
                    name="tool_leftfinger",
                    offset=OffsetCfg(
                        pos=(0.0, -0.005, 0.075),
                    ),
                ),
                FrameTransformerCfg.FrameCfg(
                    prim_path="{ENV_REGEX_NS}/Robot/openarm_right_finger",
                    name="tool_rightfinger",
                    offset=OffsetCfg(
                        pos=(0.0, 0.005, 0.075),
                    ),
                ),
            ],
        )

        # override rewards
        self.rewards.approach_gripper_handle.params["offset"] = 0.04
        self.rewards.grasp_handle.params["open_joint_pos"] = 0.044
        self.rewards.grasp_handle.params["asset_cfg"].joint_names = ["openarm_finger_joint.*"]

    def play_mode(self):
        super().play_mode()
        self.scene.env_spacing = 2.5
