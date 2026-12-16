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

"""V2 drawer opening with the left arm of the pedestal robot."""

from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import FrameTransformerCfg, OffsetCfg
from isaaclab.utils import configclass
from isaaclab_physx.sim.schemas import PhysxArticulationCfg

from openarm_isaac_lab.tasks.manager_based.openarm_manipulation.assets.openarm_v2_bimanual import (
    FINGER_OPEN,
    OPEN_ARM_V2_BIMANUAL_CFG,
    TCP_SITES,
)
from openarm_isaac_lab.tasks.manager_based.openarm_manipulation.joint_actions import (
    GravityCompensatedJointPositionActionCfg,
)
from openarm_isaac_lab.tasks.manager_based.openarm_manipulation.site_frames import SiteFrameTransformerCfg
from openarm_isaac_lab.tasks.manager_based.openarm_manipulation.training_terms import use_joint_speed_limits

from ... import mdp
from ...cabinet_env_cfg import FRAME_MARKER_SMALL_CFG
from ..openarm_v1_unimanual.joint_pos_env_cfg import OpenArmCabinetEnvCfg

# The left arm works; the right arm hangs beside the pedestal.
ARM_JOINTS = "openarm_left_joint[1-7]"
FINGER_JOINTS = "openarm_left_finger_joint.*"
FINGER_DRIVE_JOINT = "openarm_left_finger_joint1"
# Distance from the gripper centerline to an open fingertip.
OPEN_FINGERTIP_OFFSET = 0.08


@configclass
class OpenArmV2CabinetEnvCfg(OpenArmCabinetEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        self.scene.robot = OPEN_ARM_V2_BIMANUAL_CFG.copy()
        self.scene.robot.prim_path = "{ENV_REGEX_NS}/Robot"
        self.scene.robot.spawn.articulation_props = [PhysxArticulationCfg(enabled_self_collisions=True)]
        # Face the drawer with the gripper open and the fingers side by side, as in the V1 task.
        self.scene.robot.init_state.joint_pos.update(
            {
                FINGER_JOINTS: FINGER_OPEN["left"],
                "openarm_right_joint4": 0.0,
            }
        )
        # Put the handle in front of the left shoulder.
        self.scene.cabinet.init_state.pos = (0.7, 0.15, 0.3)

        self.actions.arm_action = GravityCompensatedJointPositionActionCfg(
            asset_name="robot",
            joint_names=[ARM_JOINTS],
            scale=1.0,
            use_default_offset=True,
            alpha=0.1,
        )
        self.actions.gripper_action = mdp.BinaryJointPositionActionCfg(
            asset_name="robot",
            joint_names=[FINGER_DRIVE_JOINT],
            open_command_expr={FINGER_DRIVE_JOINT: FINGER_OPEN["left"]},
            close_command_expr={FINGER_DRIVE_JOINT: 0.0},
        )

        for term in [self.observations.policy.joint_pos, self.observations.policy.joint_vel]:
            term.params["asset_cfg"] = SceneEntityCfg("robot", joint_names=[ARM_JOINTS, FINGER_JOINTS])
        self.events.reset_robot_joints.params["asset_cfg"] = SceneEntityCfg("robot", joint_names=[ARM_JOINTS])
        self.terminations.unstable_physics.params["asset_cfg"] = SceneEntityCfg("robot", joint_names=[ARM_JOINTS])
        self.rewards.joint_pos_limits.params["asset_cfg"] = SceneEntityCfg("robot", joint_names=[ARM_JOINTS])
        use_joint_speed_limits(self, [ARM_JOINTS])
        # No action drives the right arm, so reset also restores its position targets.
        self.events.reset_all.params = {"reset_joint_targets": True}

        # FrameTransformer lists targets in body order, so the first fingertip is on ee_link1. The rewards
        # want it above the handle and the second one, on ee_link2, below.
        self.scene.ee_frame = SiteFrameTransformerCfg(
            prim_path="{ENV_REGEX_NS}/Robot/openarm_body_link0",
            visualizer_cfg=FRAME_MARKER_SMALL_CFG.replace(prim_path="/Visuals/EndEffectorFrameTransformer"),
            debug_vis=False,
            target_frames=[
                FrameTransformerCfg.FrameCfg(
                    prim_path="{ENV_REGEX_NS}/Robot/" + TCP_SITES["left"],
                    name="ee_tcp",
                ),
                FrameTransformerCfg.FrameCfg(
                    prim_path="{ENV_REGEX_NS}/Robot/openarm_left_ee_link1",
                    name="tool_leftfinger",
                    offset=OffsetCfg(pos=(0.0, 0.018, -0.085)),
                ),
                FrameTransformerCfg.FrameCfg(
                    prim_path="{ENV_REGEX_NS}/Robot/openarm_left_ee_link2",
                    name="tool_rightfinger",
                    offset=OffsetCfg(pos=(0.0, -0.018, -0.085)),
                ),
            ],
        )

        # The grasp frame approaches along x, and its y axis points from the first fingertip to the second.
        self.rewards.align_ee_handle.params = {"approach_axis": 0, "up_axis_sign": -1.0}
        self.rewards.approach_gripper_handle.params["offset"] = OPEN_FINGERTIP_OFFSET
        self.rewards.grasp_handle.params["open_joint_pos"] = FINGER_OPEN["left"]
        self.rewards.grasp_handle.params["asset_cfg"].joint_names = [FINGER_JOINTS]
        # The finger joints are angles here, so scale the term back to the range it has with the V1 gripper.
        self.rewards.grasp_handle.weight *= 0.044 / FINGER_OPEN["left"]
