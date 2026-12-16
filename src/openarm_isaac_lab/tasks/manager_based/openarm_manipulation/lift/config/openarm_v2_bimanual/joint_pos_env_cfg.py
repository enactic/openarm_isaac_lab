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

"""V2 cube lifting with either hand on the pedestal robot, and the V2 setup that the Cell task shares."""

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import FrameTransformerCfg
from isaaclab.utils import configclass
from isaaclab.visualizers import VisualizerCfg

from openarm_isaac_lab.tasks.manager_based.openarm_manipulation.assets.openarm_v2_bimanual import (
    FINGER_OPEN,
    OPEN_ARM_V2_BIMANUAL_CFG,
    TCP_SITES,
)
from openarm_isaac_lab.tasks.manager_based.openarm_manipulation.collision_failure import use_collision_failure
from openarm_isaac_lab.tasks.manager_based.openarm_manipulation.joint_actions import (
    GravityCompensatedJointPositionActionCfg,
)
from openarm_isaac_lab.tasks.manager_based.openarm_manipulation.site_frames import SiteFrameTransformerCfg
from openarm_isaac_lab.tasks.manager_based.openarm_manipulation.training_terms import (
    joint_band_penalty,
    use_joint_speed_limits,
)
from openarm_isaac_lab.tasks.manager_based.openarm_manipulation.v2_tabletop import (
    ARM_JOINTS as BOTH_ARMS,
)
from openarm_isaac_lab.tasks.manager_based.openarm_manipulation.v2_tabletop import (
    TABLE_CFG,
    TABLE_TOP,
    gripper_action_cfg,
)

from ... import mdp
from ..openarm_v1_unimanual.joint_pos_env_cfg import OpenArmCubeLiftEnvCfg

# The left arm, which use_v2_left_arm sets up; use_either_hand adds the right arm.
ARM_JOINTS = "openarm_left_joint[1-7]"
FINGER_JOINTS = "openarm_left_finger_joint.*"
EE_BODY = "openarm_left_ee_base_link"
# Hover above the cube with the gripper pointing forward and about 20 degrees down, clear of the wrist limit.
READY_POSE = {"openarm_left_joint1": -0.26, "openarm_left_joint6": -0.6}
CUBE_HALF_SIZE = 0.024


def use_v2_left_arm(cfg, robot_cfg, root_body, arm_x, table_top):
    """Replace the V1 arm of a lift configuration with the left arm of a V2 robot.

    ``arm_x`` is the X position of the arm bases and ``table_top`` the tabletop height,
    both in the robot root frame.
    """
    table_top_w = robot_cfg.init_state.pos[2] + table_top

    cfg.scene.robot = robot_cfg.copy()
    cfg.scene.robot.prim_path = "{ENV_REGEX_NS}/Robot"
    cfg.scene.robot.init_state.joint_pos.update(READY_POSE)
    cfg.scene.robot.init_state.joint_pos[FINGER_JOINTS] = FINGER_OPEN["left"]
    cfg.scene.ee_frame = SiteFrameTransformerCfg(
        prim_path="{ENV_REGEX_NS}/Robot/" + root_body,
        debug_vis=False,
        target_frames=[
            FrameTransformerCfg.FrameCfg(
                prim_path="{ENV_REGEX_NS}/Robot/" + TCP_SITES["left"],
                name="end_effector",
            ),
        ],
    )

    # No action drives the right arm or the lifter, so reset also restores their position targets.
    cfg.events.reset_all.params = {"reset_joint_targets": True}

    cfg.scene.object.init_state.pos = (arm_x + 0.36, 0.15, table_top_w + CUBE_HALF_SIZE + 0.006)
    cfg.events.reset_object_position.params["pose_range"] = {
        "x": (-0.06, 0.06),
        "y": (-0.10, 0.10),
        "z": (0.0, 0.0),
    }

    # Only the left arm starts with random joint offsets; the right arm and the lifter start at their default. The
    # gripper hovers just above the table, so the shoulder joint1 only lifts the hand and the elbow joint4 only bends,
    # by up to 0.5 rad each, as in Cell reach; the other arm joints move by up to 0.2 rad.
    cfg.events.reset_robot_joints.params["asset_cfg"] = SceneEntityCfg(
        "robot", joint_names=["openarm_left_joint[23567]"]
    )
    cfg.events.reset_shoulder.params["asset_cfg"] = SceneEntityCfg("robot", joint_names=["openarm_left_joint1"])
    cfg.events.reset_shoulder.params["position_range"] = (-0.5, 0.0)
    cfg.events.reset_shoulder_pitch = None
    cfg.events.reset_elbow = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=["openarm_left_joint4"]),
            "position_range": (0.0, 0.5),
            "velocity_range": (0.0, 0.0),
        },
    )
    cfg.terminations.abnormal_robot.params["asset_cfg"] = SceneEntityCfg("robot", joint_names=[ARM_JOINTS])

    cfg.actions.arm_action = GravityCompensatedJointPositionActionCfg(
        asset_name="robot",
        joint_names=[ARM_JOINTS],
        scale=0.1,
        # Relative targets, as in the Isaac Lab 3.0 lift task: each action moves the arm from where it is, by at
        # most 0.1 rad per joint and step. Without gravity compensation the policy holds the arm up itself.
        incremental=True,
    )
    cfg.actions.gripper_action = gripper_action_cfg("left")

    for term in [cfg.observations.policy.joint_pos, cfg.observations.policy.joint_vel, cfg.rewards.joint_vel]:
        term.params["asset_cfg"] = SceneEntityCfg("robot", joint_names=[ARM_JOINTS, FINGER_JOINTS])

    # Goals are sampled in the robot root frame, 0.12 m to 0.30 m above the table.
    cfg.commands.object_pose.body_name = EE_BODY
    cfg.commands.object_pose.ranges.pos_x = (arm_x + 0.28, arm_x + 0.42)
    cfg.commands.object_pose.ranges.pos_y = (0.0, 0.3)
    cfg.commands.object_pose.ranges.pos_z = (table_top + 0.12, table_top + 0.30)
    cfg.commands.object_pose.ranges.pitch = (0.0, 0.0)

    # The open V2 gripper can toss the cube, so the cube only counts as lifted while it is between the fingers.
    lifted = {"minimal_height": table_top_w + CUBE_HALF_SIZE + 0.016}
    rewards = cfg.rewards
    for term in [rewards.lifting_object, rewards.object_goal_tracking, rewards.object_goal_tracking_fine_grained]:
        term.params.update(lifted)
    cfg.rewards.success.params["params"].update(lifted)
    cfg.terminations.object_dropping.params["minimum_height"] = table_top_w - 0.05


def use_either_hand(cfg):
    """Let a V2 lift configuration set up by :func:`use_v2_left_arm` lift the cube with either hand.

    Both arms and grippers are driven. The cube starts on either side of the robot's midplane and its goal lies on
    the same side; the reaching and holding terms take the gripper closer to the cube, so the policy picks the hand.
    The right arm mirrors the left one: its hover pose, start offsets and gripper. The caller adds the collision
    failure with :func:`use_collision_failure`.
    """
    cfg.scene.robot.init_state.joint_pos.update({"openarm_right_joint1": 0.26, "openarm_right_joint6": 0.6})
    cfg.scene.robot.init_state.joint_pos["openarm_right_finger_joint.*"] = FINGER_OPEN["right"]
    cfg.scene.ee_frame.target_frames.append(
        FrameTransformerCfg.FrameCfg(prim_path="{ENV_REGEX_NS}/Robot/" + TCP_SITES["right"], name="right_end_effector")
    )
    cfg.actions.right_arm_action = cfg.actions.arm_action.replace(joint_names=["openarm_right_joint[1-7]"])
    cfg.actions.right_gripper_action = gripper_action_cfg("right")
    both = [BOTH_ARMS, "openarm_(left|right)_finger_joint.*"]
    for term in [cfg.observations.policy.joint_pos, cfg.observations.policy.joint_vel, cfg.rewards.joint_vel]:
        term.params["asset_cfg"] = SceneEntityCfg("robot", joint_names=both)
    cfg.terminations.abnormal_robot.params["asset_cfg"] = SceneEntityCfg("robot", joint_names=[BOTH_ARMS])
    # Joint 3 turning a hand inward by more than about 0.05 rad let the two hovering hands start touching in 0.5% of
    # resets; with at most 0.05 rad inward none of 32768 resets touched. Left joint 3 turns inward when positive.
    cfg.events.reset_robot_joints.params["asset_cfg"] = SceneEntityCfg(
        "robot", joint_names=["openarm_left_joint[2567]"]
    )
    for name, joints, low, high in [
        ("reset_left_joint3", "openarm_left_joint3", -0.2, 0.05),
        ("reset_right_joints", "openarm_right_joint[2567]", -0.2, 0.2),
        ("reset_right_joint3", "openarm_right_joint3", -0.05, 0.2),
        ("reset_right_shoulder", "openarm_right_joint1", 0.0, 0.5),
        ("reset_right_elbow", "openarm_right_joint4", 0.0, 0.5),
    ]:
        setattr(
            cfg.events,
            name,
            EventTerm(
                func=mdp.reset_joints_by_offset,
                mode="reset",
                params={
                    "asset_cfg": SceneEntityCfg("robot", joint_names=[joints]),
                    "position_range": (low, high),
                    "velocity_range": (0.0, 0.0),
                },
            ),
        )
    # The cube starts anywhere between the two hands' sides; the goal keeps the sampled distance from the midplane
    # on the cube's side.
    cfg.scene.object.init_state.pos = (cfg.scene.object.init_state.pos[0], 0.0, cfg.scene.object.init_state.pos[2])
    cfg.events.reset_object_position.params["pose_range"]["y"] = (-0.25, 0.25)
    command = cfg.commands.object_pose
    cfg.commands.object_pose = mdp.SameSideUniformPoseCommandCfg(
        **{k: getattr(command, k) for k in command.__dataclass_fields__ if k != "class_type"}
    )
    use_joint_speed_limits(cfg, [BOTH_ARMS])
    # As the Isaac Lab 3.0 Franka cabinet task: using the outer 10% of an arm joint's range costs 10 per rad and
    # second. The targets may still reach the actual limits.
    cfg.rewards.joint_pos_limits = joint_band_penalty([BOTH_ARMS])


@configclass
class OpenArmV2CubeLiftEnvCfg(OpenArmCubeLiftEnvCfg):
    """The pedestal robot in front of a table at the height of the Cell tabletop, lifting with either hand."""

    def __post_init__(self):
        super().__post_init__()
        use_v2_left_arm(self, OPEN_ARM_V2_BIMANUAL_CFG, "openarm_body_link0", arm_x=0.0, table_top=TABLE_TOP)
        use_either_hand(self)
        use_collision_failure(self)
        self.scene.plane.init_state.pos = (0.0, 0.0, 0.0)
        self.scene.table = TABLE_CFG.copy()
        self.sim.default_visualizer_cfg = VisualizerCfg(eye=(1.6, 1.4, 1.3), lookat=(0.3, 0.1, 0.45))
