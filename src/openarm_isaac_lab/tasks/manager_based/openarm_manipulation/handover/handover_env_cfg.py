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

"""Hand a ball from the left gripper to the right one, then return both arms to their initial pose with the ball held
in the right gripper.

The ball starts on the left side of the tabletop, out of reach of the right arm. The left gripper picks it up; once
off the table, the ball may not touch it again, nor may the right gripper take it from the table. How the ball goes
from hand to hand is left to the policy: passed over or tossed across.
"""

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.envs import mdp as isaac_mdp
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sim.utils import clone
from isaaclab.utils import configclass
from isaaclab_physx.sim.schemas import PhysxRigidBodyCfg

from ..training_terms import (
    SuccessBonus,
    joint_band_penalty,
    nonfinite_state,
)
from ..v2_tabletop import (
    ARM_JOINTS,
    TABLE_TOP,
    ActionsCfg,
    CurriculumCfg,
    EventCfg,
    TabletopSceneCfg,
    configure_simulation,
    gripper_action_cfg,
)
from . import mdp

BALL_RADIUS = 0.025
# Height of the ball centre when it rests on the table. The heights here are for the pedestal table; use_cell
# moves them onto the Cell tabletop.
BALL_REST = TABLE_TOP + BALL_RADIUS


@clone
def spawn_ball(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """Spawn the ball; on Newton, give its contacts MuJoCo rolling and torsional friction.

    MuJoCo applies rolling friction only with condim 6, and its default condim is 3. PhysX has no rolling friction;
    there the ball's angular damping slows it down instead. As for the robots, every instance is a copy of the
    finished first one.
    """
    from pxr import Sdf, Usd, UsdPhysics, UsdShade

    from isaaclab.sim import SimulationContext
    from isaaclab.sim.spawners.shapes.shapes import spawn_geom_from_prim_type
    from isaaclab_newton.physics import NewtonCfg

    prim = spawn_geom_from_prim_type(prim_path, cfg, "Sphere", {"radius": cfg.radius}, translation, orientation)
    if isinstance(SimulationContext.instance().cfg.physics, NewtonCfg):
        for shape in Usd.PrimRange(prim):
            if not shape.HasAPI(UsdPhysics.CollisionAPI):
                continue
            shape.AddAppliedSchema("MjcCollisionAPI")
            shape.CreateAttribute("mjc:condim", Sdf.ValueTypeNames.Int).Set(6)
            material, _ = UsdShade.MaterialBindingAPI(shape).ComputeBoundMaterial("physics")
            if material:
                material = material.GetPrim()
                material.AddAppliedSchema("MjcMaterialAPI")
                material.CreateAttribute("mjc:rollingfriction", Sdf.ValueTypeNames.Double).Set(cfg.rolling_friction)
                material.CreateAttribute("mjc:torsionalfriction", Sdf.ValueTypeNames.Double).Set(cfg.torsional_friction)
    return prim


@configclass
class BallCfg(sim_utils.SphereCfg):
    func = spawn_ball
    rolling_friction: float = 0.0014
    """MuJoCo rolling friction [m] on Newton: the rolling resistance torque over the normal force."""
    torsional_friction: float = 0.005
    """MuJoCo torsional friction [m] on Newton (MuJoCo's default)."""


# How far past its closed limit [rad] a closing finger is driven: the control range of the finger position actuators in
# the OpenArm V2 MuJoCo model. With the target at the limit, a 5 cm ball held the finger 0.14 rad open and the drive
# (10 Nm/rad) squeezed it with 1.4 Nm; a quarter of the balls slipped out when the arm moved at full speed. 0.4 rad
# past it gives 5.4 Nm of the 7 Nm limit, and none did.
FINGER_CLOSE_PAST_LIMIT = 0.4
# A gripper holds the ball when its TCP is at the ball and the ball has stopped its fingers part of the way. A ball
# held in the right gripper stops it at about 0.83 of the way; a gripper closed on nothing reaches 1.
HELD = dict(grasp_distance=0.05, min_closure=0.3, max_closure=0.95)
# The seven joints of the left arm, then those of the right one: the arms whose return to the initial pose counts.
ARMS = SceneEntityCfg(
    "robot",
    joint_names=[f"openarm_{side}_joint{i}" for side in ("left", "right") for i in range(1, 8)],
    preserve_order=True,
)


@configclass
class HandoverSceneCfg(TabletopSceneCfg):
    object = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Object",
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.34, 0.30, BALL_REST + 0.002)),
        spawn=BallCfg(
            radius=BALL_RADIUS,
            # On PhysX, angular damping stands in for rolling resistance: a ball rolled at 0.6 m/s stops after about
            # 0.4 m, as it does on Newton with the rolling friction of BallCfg.
            rigid_props=PhysxRigidBodyCfg(
                solver_position_iteration_count=16,
                solver_velocity_iteration_count=1,
                angular_damping=5.0,
                max_depenetration_velocity=5.0,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.1),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0, restitution=0.0),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.85, 0.35, 0.1)),
        ),
    )


@configclass
class HandoverActionsCfg(ActionsCfg):
    """The tabletop actions, with grippers that close past their limit to hold the ball through a fast swing."""

    left_gripper_action = gripper_action_cfg("left", FINGER_CLOSE_PAST_LIMIT)
    right_gripper_action = gripper_action_cfg("right", FINGER_CLOSE_PAST_LIMIT)


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        # As in the Isaac Lab lift task.
        joint_pos = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel = ObsTerm(func=mdp.joint_vel_rel)
        object_position = ObsTerm(func=mdp.object_position_in_robot_root_frame)
        # Unbounded actions fed back as observations let the policy and its value estimate inflate each other.
        actions = ObsTerm(func=mdp.last_action, clip=(-5.0, 5.0))

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class RewardsCfg:
    """Rewards per second. The rules that keep the ball off the table end the episode (the robot configuration adds
    the ``ball_rules`` termination term); the rewards pay for progress within them."""

    # The left gripper approaches the ball, for less the later in the episode, until it first picks the ball up off the
    # table; then 5 once (the robot configuration sets the weight per second), and nothing more for holding it.
    giver_reaching = RewTerm(func=mdp.giver_reaching, params={"std": 0.1, "decay_time": 4.0}, weight=1.0)
    giver_pickup = RewTerm(func=mdp.giver_pickup, params=HELD, weight=5.0)
    # Once the ball has left the table, the ball and the right gripper come together, by either arm: to within a hand's
    # size while the left gripper holds it, for less the later in the episode as its approach, the rest only once the
    # left gripper has let go and thrown it. The right gripper earns it on its own side of the robot: less the farther
    # it reaches across the midline.
    ball_to_receiver = RewTerm(
        func=mdp.ball_to_receiver,
        params={"std": 0.3, "reach": 0.1, "hold_decay_time": 6.0, "midline_std": 0.1, **HELD},
        weight=4.0,
    )
    ball_to_receiver_fine_grained = RewTerm(
        func=mdp.ball_to_receiver, params={"std": 0.05, "released": True, "midline_std": 0.1, **HELD}, weight=4.0
    )
    # The ball off the table, whichever gripper holds it, the left one for less the later in the episode: steep near
    # the table and nearly full 10 cm above it. The Cell configuration pays it only while a gripper holds the ball or
    # the ball flies from one.
    ball_height = RewTerm(
        func=mdp.ball_height, params={"rest_height": BALL_REST, "std": 0.05, "hold_decay_time": 6.0, **HELD}, weight=5.0
    )
    # The handover is done while the right gripper holds the ball and the left one does not: in full within 10 cm of
    # the right hand's initial position, half at about 24 cm, down to a fifth far from it.
    received = RewTerm(
        func=mdp.ball_received_near_home, params={"reach": 0.1, "std": 0.2, "floor": 0.2, **HELD}, weight=15.0
    )
    # Each arm returns to its joint angles in the initial pose once its part is done: the left one after letting go of
    # the lifted ball, the right one while holding it. An arm that caught the ball high is 2 to 3 rad from that pose,
    # where a std of 1 rad paid almost nothing and the PhysX policies kept the right arm there.
    arms_home = RewTerm(func=mdp.arms_home_joint_distance, params={"std": 2.0, "asset_cfg": ARMS, **HELD}, weight=10.0)
    arms_home_fine_grained = RewTerm(
        func=mdp.arms_home_joint_distance, params={"std": 0.2, "asset_cfg": ARMS, **HELD}, weight=5.0
    )
    # Success: the ball is received and both TCPs are within 5 cm of their positions in the initial pose.
    success = RewTerm(
        func=SuccessBonus, params={"condition": mdp.received_at_home, "params": {"threshold": 0.05, **HELD}}, weight=2.0
    )
    # The arms' speed after the catch; its weight grows with the success rate (see the robot configuration).
    received_joint_vel = RewTerm(func=mdp.received_joint_speed, params=HELD, weight=-1e-4)
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-1e-4)
    joint_vel = RewTerm(func=mdp.joint_vel_l2, weight=-1e-4)
    # Keep the outputs small, as the Isaac Lab 3.0 reach task does.
    action_magnitude = RewTerm(func=mdp.action_l2, weight=-0.005)
    # As in the two-arm reach and cube lift tasks: using the outer 10% of an arm joint's range costs 10 per rad and
    # second. The targets may still reach the limits.
    joint_pos_limits = joint_band_penalty([ARM_JOINTS])
    # As for the arms in the Isaac Lab humanoid locomotion tasks: an arm raised sideways costs 0.5 per rad of its
    # shoulder roll away from the initial pose and second from the catch on, half that while the ball is in play, and a
    # quarter before it leaves the table, when the right arm term below holds the whole right arm. The handover needs no
    # such raise, but the PhysX policies raised the waiting right arm by about 2.5 rad, its elbow 30 cm above its
    # initial height. With no cost before the ball leaves the table, the left arm reached for it by rolling 0.9 rad.
    shoulder_roll = RewTerm(
        func=mdp.joint_deviation_by_phase,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=["openarm_(left|right)_joint2"]),
            "scales": (0.25, 0.5, 1.0),
            **HELD,
        },
        weight=-0.5,
    )
    # The right arm has no part until the ball leaves the table, and waits in its initial pose until then: the same
    # deviation for the whole arm, and nothing after.
    right_arm_waiting = RewTerm(
        func=mdp.joint_deviation_by_phase,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=["openarm_right_joint[1-7]"]),
            "scales": (1.0, 0.0, 0.0),
            **HELD,
        },
        weight=-0.5,
    )
    # An episode ended by unstable physics costs 10, as in the cabinet task; the robot configuration sets the weight
    # per second.
    early_termination = RewTerm(func=mdp.is_terminated_term, params={"term_keys": ["unstable_physics"]}, weight=-10.0)


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    # Unstable physics: an arm joint whose speed is not finite or above 100 rad/s ends the episode.
    unstable_physics = DoneTerm(
        func=isaac_mdp.joint_vel_out_of_manual_limit,
        params={"max_velocity": 100.0, "asset_cfg": SceneEntityCfg("robot", joint_names=[ARM_JOINTS])},
    )
    object_dropping = DoneTerm(
        func=mdp.root_height_below_minimum,
        params={"minimum_height": TABLE_TOP - 0.05, "asset_cfg": SceneEntityCfg("object")},
    )
    # As in the tray task: on Newton a single environment's solve can leave its state NaN. Such an episode ends like
    # a time-out, and it is not a failure.
    physics_error = DoneTerm(func=nonfinite_state, time_out=True)


@configclass
class HandoverEventCfg(EventCfg):
    def __post_init__(self):
        self.reset_object_position.params["pose_range"] = {"x": (-0.05, 0.05), "y": (-0.06, 0.06)}


@configclass
class HandoverEnvCfg(ManagerBasedRLEnvCfg):
    """The ball handover on the V2 tabletop scene; the robot configuration finishes it."""

    scene: HandoverSceneCfg = HandoverSceneCfg(num_envs=4096, env_spacing=2.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: HandoverActionsCfg = HandoverActionsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: HandoverEventCfg = HandoverEventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        self.episode_length_s = 8.0
        configure_simulation(self)
