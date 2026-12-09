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

from dataclasses import MISSING

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import FrameTransformerCfg
from isaaclab.sensors.frame_transformer import OffsetCfg
from isaaclab.sim.utils import clone
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.visualizers import VisualizerCfg
from isaaclab_physx.physics import PhysxCfg

from ..physics import OpenArmPhysicsCfg, newton_mjwarp_cfg

##
# Pre-defined configs
##
from isaaclab.markers.config import FRAME_MARKER_CFG  # isort: skip

# Newton's MuJoCo solver treats joint limits as soft constraints: with its default stop (a 0.02 s time constant) the
# yanked drawer ran about 1 cm past its 40 cm limit and sprang back to about 36 cm. The drawer tasks use a stiffer
# stop on Newton and a physics substep short enough for it; MuJoCo needs a time constant of at least two substeps.
DRAWER_STOP_TIMECONST = 0.005
DRAWER_NEWTON_SUBSTEPS = 4


@clone
def spawn_cabinet(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """Spawn the cabinet; on Newton, give its drawer joints the stiffer stop. Every instance is a copy of the first."""
    from pxr import Sdf, Usd, UsdPhysics

    from isaaclab.sim import SimulationContext
    from isaaclab.sim.spawners.from_files.from_files import spawn_from_usd_file
    from isaaclab_newton.physics import NewtonCfg

    prim = spawn_from_usd_file(prim_path, cfg.usd_path, cfg, translation, orientation)
    if isinstance(SimulationContext.instance().cfg.physics, NewtonCfg):
        for joint in Usd.PrimRange(prim):
            # The two drawer slides; the handles are fixed to the drawers by joints named drawer_handle_*.
            if joint.IsA(UsdPhysics.PrismaticJoint) and joint.GetName().startswith("drawer_"):
                joint.AddAppliedSchema("MjcJointAPI")
                limit = joint.CreateAttribute("mjc:solreflimit", Sdf.ValueTypeNames.DoubleArray)
                limit.Set([DRAWER_STOP_TIMECONST, 1.0])
    return prim


FRAME_MARKER_SMALL_CFG = FRAME_MARKER_CFG.copy()
FRAME_MARKER_SMALL_CFG.markers["frame"].scale = (0.10, 0.10, 0.10)

from ..training_terms import joint_band_penalty, use_joint_speed_limits
from . import mdp

##
# Scene definition
##


@configclass
class CabinetSceneCfg(InteractiveSceneCfg):
    """Configuration for the cabinet scene with a robot and a cabinet.

    This is the abstract base implementation, the exact scene is defined in the derived classes
    which need to set the robot and end-effector frames
    """

    # robots, Will be populated by agent env cfg
    robot: ArticulationCfg = MISSING
    # End-effector, Will be populated by agent env cfg
    ee_frame: FrameTransformerCfg = MISSING

    cabinet = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Cabinet",
        spawn=sim_utils.UsdFileCfg(
            func=spawn_cabinet,
            usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/Sektion_Cabinet/sektion_cabinet_instanceable.usd",
            activate_contact_sensors=False,
            scale=(0.75, 0.75, 0.75),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.7, 0, 0.3),
            rot=(0.0, 0.0, 1.0, 0.0),
            joint_pos={
                "door_left_joint": 0.0,
                "door_right_joint": 0.0,
                "drawer_bottom_joint": 0.0,
                "drawer_top_joint": 0.0,
            },
        ),
        actuators={
            "drawers": ImplicitActuatorCfg(
                joint_names_expr=["drawer_top_joint", "drawer_bottom_joint"],
                joint_effort_limit=87.0,
                joint_velocity_limit=100.0,
                stiffness=10.0,
                damping=1.0,
            ),
            "doors": ImplicitActuatorCfg(
                joint_names_expr=["door_left_joint", "door_right_joint"],
                joint_effort_limit=87.0,
                joint_velocity_limit=100.0,
                stiffness=10.0,
                damping=2.5,
            ),
        },
    )

    # Frame definitions for the cabinet.
    cabinet_frame = FrameTransformerCfg(
        prim_path="{ENV_REGEX_NS}/Cabinet/sektion",
        debug_vis=True,
        visualizer_cfg=FRAME_MARKER_SMALL_CFG.replace(prim_path="/Visuals/CabinetFrameTransformer"),
        target_frames=[
            FrameTransformerCfg.FrameCfg(
                prim_path="{ENV_REGEX_NS}/Cabinet/drawer_handle_bottom",
                name="drawer_handle_bottom",
                offset=OffsetCfg(
                    pos=(0.222, 0.0, 0.005),
                    rot=(0.5, -0.5, -0.5, 0.5),  # align with end-effector frame
                ),
            ),
        ],
    )

    # plane
    plane = AssetBaseCfg(
        prim_path="/World/GroundPlane",
        init_state=AssetBaseCfg.InitialStateCfg(),
        spawn=sim_utils.GroundPlaneCfg(),
        collision_group=-1,
    )

    # lights
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=1000.0),
    )


##
# MDP settings
##


@configclass
class ActionsCfg:
    """Action specifications for the MDP."""

    arm_action: mdp.JointPositionActionCfg = MISSING
    gripper_action: mdp.BinaryJointPositionActionCfg = MISSING


@configclass
class ObservationsCfg:
    """Observation specifications for the MDP."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Observations for policy group."""

        joint_pos = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel = ObsTerm(func=mdp.joint_vel_rel)
        cabinet_joint_pos = ObsTerm(
            func=mdp.joint_pos_rel,
            params={"asset_cfg": SceneEntityCfg("cabinet", joint_names=["drawer_bottom_joint"])},
        )
        cabinet_joint_vel = ObsTerm(
            func=mdp.joint_vel_rel,
            params={"asset_cfg": SceneEntityCfg("cabinet", joint_names=["drawer_bottom_joint"])},
        )
        rel_ee_drawer_distance = ObsTerm(func=mdp.rel_ee_drawer_distance)

        # As in the Isaac Lab 3.0 cabinet task: the raw action is unbounded, and fed back unclipped it lets the
        # policy and the critic inflate each other without limit.
        actions = ObsTerm(func=mdp.last_action, clip=(-5.0, 5.0))

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    # observation groups
    policy: PolicyCfg = PolicyCfg()


@configclass
class EventCfg:
    """Configuration for events."""

    robot_physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.8, 1.25),
            "dynamic_friction_range": (0.8, 1.25),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 16,
        },
    )

    cabinet_physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("cabinet", body_names="drawer_handle_bottom"),
            "static_friction_range": (1.0, 1.25),
            "dynamic_friction_range": (1.25, 1.5),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 16,
        },
    )

    reset_all = EventTerm(func=mdp.reset_scene_to_default, mode="reset")

    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={
            "position_range": (-0.1, 0.1),
            "velocity_range": (0.0, 0.0),
        },
    )


@configclass
class RewardsCfg:
    """Reward terms for the MDP."""

    # 1. Approach the handle
    approach_ee_handle = RewTerm(func=mdp.approach_ee_handle, weight=2.0, params={"threshold": 0.2})
    align_ee_handle = RewTerm(
        func=mdp.align_grasp_frame_handle, weight=0.5, params={"approach_axis": 2, "up_axis_sign": 1.0}
    )

    # 2. Grasp the handle
    approach_gripper_handle = RewTerm(func=mdp.approach_gripper_handle, weight=5.0, params={"offset": MISSING})
    align_grasp_around_handle = RewTerm(func=mdp.align_grasp_around_handle, weight=0.125)
    grasp_handle = RewTerm(
        func=mdp.grasp_handle,
        weight=0.5,
        params={
            "threshold": 0.03,
            "open_joint_pos": MISSING,
            "asset_cfg": SceneEntityCfg("robot", joint_names=MISSING),
        },
    )

    # 3. Open the drawer
    open_drawer_bonus = RewTerm(
        func=mdp.open_drawer_bonus,
        weight=7.5,
        params={
            "asset_cfg": SceneEntityCfg("cabinet", joint_names=["drawer_bottom_joint"]),
            "success_threshold": 0.30,
        },
    )
    multi_stage_open_drawer = RewTerm(
        func=mdp.multi_stage_open_drawer,
        weight=1.0,
        params={"asset_cfg": SceneEntityCfg("cabinet", joint_names=["drawer_bottom_joint"])},
    )

    # 4. Penalize actions for cosmetic reasons
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-1e-2)
    joint_vel = RewTerm(func=mdp.joint_vel_l2, weight=-0.0001)
    # As the Isaac Lab 3.0 Franka cabinet task: using the outer 10% of an arm joint's range costs 10 per rad and
    # second. The targets may still reach the actual limits.
    joint_pos_limits = joint_band_penalty(["openarm_joint[1-7]"])
    # An episode ended by unstable physics costs 10; the weight is set per second in __post_init__.
    early_termination = RewTerm(func=mdp.is_terminated_term, weight=-10.0, params={"term_keys": ["unstable_physics"]})


@configclass
class TerminationsCfg:
    """Termination terms for the MDP."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    # Unstable physics: an arm joint whose speed is not finite or above 100 rad/s ends the episode. Runaways of this
    # kind drove the value loss of a V1 drawer training to infinity.
    unstable_physics = DoneTerm(
        func=mdp.joint_vel_out_of_manual_limit,
        params={"max_velocity": 100.0, "asset_cfg": SceneEntityCfg("robot", joint_names=["openarm_joint[1-7]"])},
    )


##
# Environment configuration
##


@configclass
class CabinetEnvCfg(ManagerBasedRLEnvCfg):
    """Configuration for the cabinet environment."""

    # Scene settings
    scene: CabinetSceneCfg = CabinetSceneCfg(num_envs=4096, env_spacing=2.0)
    # Basic settings
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    # MDP settings
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()

    def __post_init__(self):
        """Post initialization."""
        # general settings
        # 60 Hz, as the Isaac Lab cabinet tasks, with the 1/120 s physics step of the other OpenArm tasks.
        self.decimation = 2
        self.episode_length_s = 8.0
        self.sim.default_visualizer_cfg = VisualizerCfg(eye=(-2.0, 2.0, 2.0), lookat=(0.8, 0.0, 0.5))
        # simulation settings
        physx = PhysxCfg(
            bounce_threshold_velocity=0.01,
            friction_correlation_distance=0.00625,
        )
        self.sim.physics = OpenArmPhysicsCfg(
            isaacsim_physx=physx, newton_mjwarp=newton_mjwarp_cfg(DRAWER_NEWTON_SUBSTEPS), default=physx
        )
        self.sim.dt = 1 / 120
        self.sim.render_interval = self.decimation
        self.rewards.early_termination.weight = -10.0 / (self.sim.dt * self.decimation)
        use_joint_speed_limits(self, ["openarm_joint[1-7]"])
