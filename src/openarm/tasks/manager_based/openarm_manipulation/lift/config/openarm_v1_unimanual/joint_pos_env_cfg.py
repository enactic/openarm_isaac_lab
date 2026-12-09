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


import math

from isaaclab.assets import RigidObjectCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import FrameTransformerCfg
from isaaclab.sim.spawners.from_files.from_files_cfg import UsdFileCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab_physx.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg

from ... import mdp
from ...lift_env_cfg import (
    LiftEnvCfg,
)

##
# Pre-defined configs
##
from isaaclab.markers.config import FRAME_MARKER_CFG  # isort: skip
from openarm.tasks.manager_based.openarm_manipulation.assets.openarm_v1_unimanual import (
    OPEN_ARM_CFG,
    TCP_SITE,
)
from openarm.tasks.manager_based.openarm_manipulation.joint_actions import (
    GravityCompensatedJointPositionActionCfg,
)
from openarm.tasks.manager_based.openarm_manipulation.site_frames import SiteFrameTransformerCfg

# Hover above the cube: the start pose of the Isaac Lab OpenArm lift task (joint1 and joint3 turn the upper arm so
# that joint2 pitches it, elbow at 90 degrees) with the upper arm pitched 0.4 rad forward, so the open gripper points
# forward and about 23 degrees down with its TCP about 11 cm above the cube, as on the V2 robot.
READY_POSE = {
    "openarm_joint1": 1.57,
    "openarm_joint2": -0.4,
    "openarm_joint3": -1.57,
    "openarm_joint4": 1.57,
    "openarm_joint5": 0.0,
    "openarm_joint6": 0.0,
    "openarm_joint7": 0.0,
}


@configclass
class OpenArmCubeLiftEnvCfg(LiftEnvCfg):
    def __post_init__(self):
        # post init of parent
        super().__post_init__()

        # Set OpenArm as robot
        self.scene.robot = OPEN_ARM_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.robot.spawn.articulation_props = [PhysxArticulationCfg(enabled_self_collisions=True)]
        self.scene.robot.init_state.joint_pos.update(READY_POSE)
        # The gripper hovers just above the table, so the shoulder pitch joint2 only raises the upper arm and the
        # elbow joint4 only straightens, which lifts the hand; joint1 turns the arm about the vertical by up to
        # 0.5 rad and the other arm joints move by up to 0.2 rad.
        self.events.reset_robot_joints.params["asset_cfg"] = SceneEntityCfg(
            "robot", joint_names=["openarm_joint[3567]"]
        )
        self.events.reset_shoulder_pitch = EventTerm(
            func=mdp.reset_joints_by_offset,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=["openarm_joint2"]),
                "position_range": (0.0, 0.4),
                "velocity_range": (0.0, 0.0),
            },
        )
        self.events.reset_elbow = EventTerm(
            func=mdp.reset_joints_by_offset,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=["openarm_joint4"]),
                "position_range": (-0.5, 0.0),
                "velocity_range": (0.0, 0.0),
            },
        )

        # Set actions for the specific robot type (OpenArm)
        self.actions.arm_action = GravityCompensatedJointPositionActionCfg(
            asset_name="robot",
            joint_names=["openarm_joint[1-7]"],
            scale=0.1,
            # Relative targets, as in the Isaac Lab 3.0 lift task: each action moves the arm from where it is, by
            # at most 0.1 rad per joint and step. Without gravity compensation the policy holds the arm up itself.
            incremental=True,
        )

        self.actions.gripper_action = mdp.BinaryJointPositionActionCfg(
            asset_name="robot",
            joint_names=["openarm_finger_joint1"],
            open_command_expr={"openarm_finger_joint1": 0.044},
            close_command_expr={"openarm_finger_joint1": 0.0},
        )

        # Set the body name for the end effector
        self.commands.object_pose.body_name = "openarm_hand"
        self.commands.object_pose.ranges.pitch = (math.pi / 2, math.pi / 2)

        # Set Cube as object
        self.scene.object = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Object",
            init_state=RigidObjectCfg.InitialStateCfg(pos=[0.4, 0, 0.055], rot=[0, 0, 0, 1]),
            spawn=UsdFileCfg(
                usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/Blocks/DexCube/dex_cube_instanceable.usd",
                scale=(0.8, 0.8, 0.8),
                rigid_props=PhysxRigidBodyCfg(
                    solver_position_iteration_count=16,
                    solver_velocity_iteration_count=1,
                    max_angular_velocity=1000.0,
                    max_linear_velocity=1000.0,
                    max_depenetration_velocity=5.0,
                    disable_gravity=False,
                ),
            ),
        )

        # Listens to the required transforms
        marker_cfg = FRAME_MARKER_CFG.copy()
        marker_cfg.markers["frame"].scale = (0.1, 0.1, 0.1)
        marker_cfg.prim_path = "/Visuals/FrameTransformer"
        self.scene.ee_frame = SiteFrameTransformerCfg(
            prim_path="{ENV_REGEX_NS}/Robot/openarm_link0",
            debug_vis=False,
            visualizer_cfg=marker_cfg,
            target_frames=[
                FrameTransformerCfg.FrameCfg(
                    prim_path="{ENV_REGEX_NS}/Robot/" + TCP_SITE,
                    name="end_effector",
                ),
            ],
        )
