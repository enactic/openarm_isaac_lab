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

"""Scene, actions and events shared by the V2 two-arm tabletop tasks."""

import math

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import mdp
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import FrameTransformerCfg
from isaaclab.utils import configclass
from isaaclab_physx.physics import PhysxCfg

from .assets.openarm_v2_bimanual import FINGER_OPEN, OPEN_ARM_V2_BIMANUAL_CFG, TCP_SITES
from .assets.openarm_v2_cell import CELL_AGGREGATE_PAIRS_CAPACITY, OPEN_ARM_V2_CELL_CFG, configure_cell_view
from .joint_actions import GravityCompensatedJointPositionActionCfg
from .physics import OpenArmPhysicsCfg, manipulation_newton_mjwarp_cfg
from .site_frames import SiteFrameTransformerCfg
from .training_terms import PenaltiesBySuccess

# Tabletop height above the pedestal origin, the same as in the Cell.
TABLE_TOP = 0.36
# The seven joints of each arm, without the finger joints.
ARM_JOINTS = "openarm_(left|right)_joint[1-7]"
SIDES = ("left", "right")

# Both hands are held close to the chest and well above the table, with open grippers pointing
# forward and nearly level. The elbows are fully bent, which leaves the space above the table free.
# The right arm mirrors the left one, so joints 1 and 6 change sign.
CHEST_POSE = {
    "openarm_left_joint1": 0.15,
    "openarm_right_joint1": -0.15,
    "openarm_left_joint4": 2.30,
    "openarm_right_joint4": 2.30,
    "openarm_left_joint6": -0.65,
    "openarm_right_joint6": 0.65,
    "openarm_left_finger_joint.*": FINGER_OPEN["left"],
    "openarm_right_finger_joint.*": FINGER_OPEN["right"],
}
ROBOT_CFG = OPEN_ARM_V2_BIMANUAL_CFG.copy()
ROBOT_CFG.prim_path = "{ENV_REGEX_NS}/Robot"
ROBOT_CFG.init_state.joint_pos.update(CHEST_POSE)

# In the Cell the arm bases are 0.185 m in front of the root and the tabletop is 0.0025 m above it.
CELL_ARM_X = 0.185
CELL_TABLE_TOP = 0.0025
# The table in front of the pedestal robot, with its top at TABLE_TOP.
TABLE_CFG = AssetBaseCfg(
    prim_path="{ENV_REGEX_NS}/Table",
    # Starts close to the pedestal so that a pushed object stays on the table.
    init_state=AssetBaseCfg.InitialStateCfg(pos=(0.55, 0.0, TABLE_TOP / 2)),
    spawn=sim_utils.CuboidCfg(
        size=(0.9, 1.2, TABLE_TOP),
        collision_props=sim_utils.CollisionPropertiesCfg(),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.55, 0.5, 0.45)),
    ),
)


@configclass
class TabletopSceneCfg(InteractiveSceneCfg):
    """The pedestal robot in front of a table. Tasks add the object."""

    robot: ArticulationCfg = ROBOT_CFG
    ee_frame = SiteFrameTransformerCfg(
        prim_path="{ENV_REGEX_NS}/Robot/openarm_body_link0",
        debug_vis=False,
        target_frames=[
            FrameTransformerCfg.FrameCfg(
                prim_path="{ENV_REGEX_NS}/Robot/" + TCP_SITES[side],
                name=f"{side}_tcp",
            )
            for side in SIDES
        ],
    )
    object: RigidObjectCfg = None
    table = TABLE_CFG.copy()
    plane = AssetBaseCfg(prim_path="/World/GroundPlane", spawn=sim_utils.GroundPlaneCfg())
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=1000.0),
    )


def _arm_action(side):
    return GravityCompensatedJointPositionActionCfg(
        asset_name="robot",
        joint_names=[f"openarm_{side}_joint[1-7]"],
        scale=0.5,
        use_default_offset=True,
        # Without smoothing the exploration noise moves every joint target by about half a radian
        # per step, and the arms hit the table and the Cell hard enough to destabilize the solver.
        alpha=0.1,
    )


def gripper_action_cfg(side, close_past_limit=0.0):
    """Open or close the gripper on the sign of the output, as in the single-arm lift.

    Closing drives the finger ``close_past_limit`` [rad] past its closed position: the joint limit stops the finger,
    and the drive keeps pressing. Zero, the default, targets the closed position itself.
    """
    joint = f"openarm_{side}_finger_joint1"
    return mdp.BinaryJointPositionActionCfg(
        asset_name="robot",
        joint_names=[joint],
        open_command_expr={joint: FINGER_OPEN[side]},
        # The closed position is zero; past it is away from the open position.
        close_command_expr={joint: 0.0 - math.copysign(close_past_limit, FINGER_OPEN[side])},
    )


@configclass
class ActionsCfg:
    """Seven joint targets per arm, then one open/close command per gripper."""

    left_arm_action = _arm_action("left")
    right_arm_action = _arm_action("right")
    left_gripper_action = gripper_action_cfg("left")
    right_gripper_action = gripper_action_cfg("right")


@configclass
class EventCfg:
    reset_all = EventTerm(func=mdp.reset_scene_to_default, mode="reset")
    reset_object_position = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={"pose_range": {}, "velocity_range": {}, "asset_cfg": SceneEntityCfg("object")},
    )


@configclass
class CurriculumCfg:
    # The smoothness penalties grow with the success rate and reach these finals at 50%. On a fixed step count they
    # arrived before the two-arm task was learned.
    penalties = CurrTerm(
        func=PenaltiesBySuccess,
        params={"final_weights": {"action_rate": -1e-2, "joint_vel": -1e-3}},
    )


def configure_simulation(cfg):
    """A 50 Hz policy on a physics step that is steady on both backends."""
    cfg.sim.dt = 0.004
    cfg.decimation = 5
    cfg.sim.render_interval = cfg.decimation
    physx = PhysxCfg(
        bounce_threshold_velocity=0.01,
        gpu_found_lost_aggregate_pairs_capacity=1024 * 1024 * 4,
        gpu_total_aggregate_pairs_capacity=16 * 1024,
        friction_correlation_distance=0.00625,
    )
    cfg.sim.physics = OpenArmPhysicsCfg(
        isaacsim_physx=physx, newton_mjwarp=manipulation_newton_mjwarp_cfg(), default=physx
    )


def _shift_heights(params, offset):
    """Copy of term parameters with every world height moved by ``offset``."""
    shifted = {}
    for name, value in params.items():
        if isinstance(value, dict):
            shifted[name] = _shift_heights(value, offset)
        elif name in ("minimal_height", "minimum_height", "rest_height"):
            shifted[name] = value + offset
        else:
            shifted[name] = value
    return shifted


def use_cell(cfg):
    """Move a tabletop task into the Cell.

    The Cell tabletop replaces the table and the lifter stays at its initial height. The arms
    sit at the same height above the tabletop as on the pedestal, so positions only shift.
    """
    robot = OPEN_ARM_V2_CELL_CFG.copy()
    robot.prim_path = "{ENV_REGEX_NS}/Robot"
    robot.init_state.joint_pos.update(CHEST_POSE)
    robot.spawn.workstation_collisions = True
    # Shift of the tabletop in the robot root frame and in the world.
    root_z = CELL_TABLE_TOP - TABLE_TOP
    world_z = robot.init_state.pos[2] + root_z

    cfg.scene.robot = robot
    cfg.scene.ee_frame.prim_path = "{ENV_REGEX_NS}/Robot/openarm_cell_base_link"
    cfg.scene.table = None
    cfg.scene.env_spacing = 3.0
    for physx in (cfg.sim.physics.isaacsim_physx, cfg.sim.physics.default):
        physx.gpu_total_aggregate_pairs_capacity = CELL_AGGREGATE_PAIRS_CAPACITY
    x, y, z = cfg.scene.object.init_state.pos
    cfg.scene.object.init_state.pos = (x + CELL_ARM_X, y, z + world_z)

    # The target pose of the lifted object, in the tasks that have one.
    command = getattr(cfg.commands, "object_pose", None)
    if command is not None:
        command.ranges.pos_x = tuple(value + CELL_ARM_X for value in command.ranges.pos_x)
        command.ranges.pos_z = tuple(value + root_z for value in command.ranges.pos_z)
    for group in (cfg.rewards, cfg.terminations):
        for term in vars(group).values():
            if term is not None:
                term.params = _shift_heights(term.params, world_z)

    # No action drives the lifter, so reset also restores its position target.
    cfg.events.reset_all.params = {"reset_joint_targets": True}
    configure_cell_view(cfg)
