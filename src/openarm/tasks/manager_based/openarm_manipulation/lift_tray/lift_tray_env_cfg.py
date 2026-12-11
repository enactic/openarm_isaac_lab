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

"""Lift a tray by its two handles with both V2 arms and keep it level.

The robot configurations are in ``config/``: the pedestal robot and the Cell.
"""

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass

from ..training_terms import (
    SuccessBonus,
    joint_band_penalty,
    nonfinite_state,
    use_finite_rewards,
    use_joint_speed_limits,
)
from ..v2_tabletop import (
    ARM_JOINTS,
    TABLE_TOP,
    ActionsCfg,
    CurriculumCfg,
    EventCfg,
    TabletopSceneCfg,
    configure_simulation,
)
from . import mdp
from .mdp.tray import TrayCfg

TRAY = TrayCfg(
    rigid_props=sim_utils.RigidBodyPropertiesCfg(),
    mass_props=sim_utils.MassPropertiesCfg(mass=0.4),
    collision_props=sim_utils.CollisionPropertiesCfg(),
    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.2, 0.45, 0.7)),
)
# Height of the tray origin when it rests on the table.
TRAY_REST = TABLE_TOP + TRAY.size[2] / 2
# Grasp point of each handle in the tray frame, 5 mm below the top edge of the wall. The fingers reach
# past the TCP, so they already hold the wall when the TCP is at its edge.
HANDLE_OFFSET = (0.0, TRAY.handle_y, TRAY.size[2] / 2 + TRAY.handle_size[2] - 0.005)
# The lift counts in full 4 cm above the table, and less the more the tray tilts, down to nothing at about six degrees.
LIFT = dict(rest_height=TRAY_REST, lift_height=0.04, max_tilt=0.1)
# The tray is made of several boxes. With both grippers at its handles, 4096 environments need more collider
# pairs than the other tabletop tasks provide, and PhysX then drops contacts.
TRAY_AGGREGATE_PAIRS_CAPACITY = 2**18


@configclass
class TrayLiftSceneCfg(TabletopSceneCfg):
    object = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Object",
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.38, 0.0, TRAY_REST + 0.005)),
        spawn=TRAY,
    )
    # Contacts of the four fingers and the two palms with the tray, for the rewards only: the policy does not
    # observe them.
    finger_contacts = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/openarm_.*_ee_link[12]", filter_prim_paths_expr=["{ENV_REGEX_NS}/Object"]
    )
    palm_contacts = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/openarm_.*_ee_base_link", filter_prim_paths_expr=["{ENV_REGEX_NS}/Object"]
    )


@configclass
class CommandsCfg:
    """Goal position of the tray in the robot root frame."""

    object_pose = mdp.UniformPoseCommandCfg(
        asset_name="robot",
        body_name="openarm_left_ee_base_link",
        resampling_time_range=(5.0, 5.0),
        debug_vis=True,
        ranges=mdp.UniformPoseCommandCfg.Ranges(
            pos_x=(0.32, 0.42),
            pos_y=(-0.08, 0.08),
            pos_z=(TABLE_TOP + 0.15, TABLE_TOP + 0.30),
            roll=(0.0, 0.0),
            pitch=(0.0, 0.0),
            yaw=(0.0, 0.0),
        ),
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        # As in the Isaac Lab lift task.
        joint_pos = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel = ObsTerm(func=mdp.joint_vel_rel)
        object_position = ObsTerm(func=mdp.object_position_in_robot_root_frame)
        # Unlike a cube, the tray has to be carried level, and its yaw (+-0.2 rad at reset) moves the handles by
        # about 3 cm. The robot root is not rotated in the world, so the world orientation is the root-frame one.
        object_orientation = ObsTerm(
            func=mdp.root_quat_w, params={"make_quat_unique": True, "asset_cfg": SceneEntityCfg("object")}
        )
        target_object_position = ObsTerm(func=mdp.generated_commands, params={"command_name": "object_pose"})
        # Unbounded actions fed back as observations let the policy and its value estimate inflate each other.
        actions = ObsTerm(func=mdp.last_action, clip=(-5.0, 5.0))

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class RewardsCfg:
    # The grippers start about 0.2 m from the handles. A narrower kernel is almost flat there.
    reaching_handles = RewTerm(
        func=mdp.handle_tcp_distance, params={"std": 0.3, "handle_offset": HANDLE_OFFSET}, weight=2.0
    )
    # Weight 5: higher weights made both hands pinch without the left-right symmetry, but turned the wrists to their
    # limits and placed the tray less accurately. With the symmetry augmentation, both hands pinch at 5.
    grasping_handles = RewTerm(
        func=mdp.grasping_handles, params={"handle_offset": HANDLE_OFFSET, "std": 0.04, "force_scale": 1.0}, weight=5.0
    )
    lifting_object = RewTerm(func=mdp.tray_lift, params=LIFT, weight=15.0)
    object_goal_tracking = RewTerm(
        func=mdp.tray_goal_distance, params={"std": 0.3, "command_name": "object_pose", **LIFT}, weight=16.0
    )
    object_goal_tracking_fine_grained = RewTerm(
        func=mdp.tray_goal_distance, params={"std": 0.05, "command_name": "object_pose", **LIFT}, weight=5.0
    )
    success = RewTerm(
        func=SuccessBonus,
        params={"condition": mdp.tray_at_goal, "params": {"threshold": 0.05, "command_name": "object_pose", **LIFT}},
        weight=2.0,
    )
    # A 0.4 kg tray needs a few newtons per finger. The baseline policy pressed with 30 N (median) and spikes of
    # up to 1.6 kN, so every finger and palm pays for its tray contact force above 10 N. At the baseline's forces
    # this costs about a tenth of what the task pays at the goal; the excess per body stops counting at 100 N.
    contact_force = RewTerm(
        func=mdp.tray_contact_force_excess, params={"max_force": 10.0, "max_excess": 100.0}, weight=-0.05
    )
    tray_tilt = RewTerm(func=mdp.tray_tilt, weight=-10.0)
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-1e-4)
    joint_vel = RewTerm(func=mdp.joint_vel_l2, weight=-1e-4)
    # Keep the outputs small.
    action_magnitude = RewTerm(func=mdp.action_l2, weight=-0.005)
    # Using the outer 10% of an arm joint's range costs up to 1.5 per second, at the limit, whatever the range of
    # the joint. Counted per rad as in the other tasks (10 per rad and second), the wrist joint6, with the smallest
    # range, paid only 0.79 per second at its limit, less than the pinch earned: a Cell policy trained that way
    # held both wrists at their limits and placed the tray 8 cm off. The targets may still reach the limits.
    joint_pos_limits = joint_band_penalty([ARM_JOINTS], weight=-1.5, relative=True)


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    object_dropping = DoneTerm(
        func=mdp.root_height_below_minimum,
        params={"minimum_height": TABLE_TOP - 0.05, "asset_cfg": SceneEntityCfg("object")},
    )
    # On Newton, about once in 3 million steps, one environment's solve broke down and left its state NaN. Such an
    # episode ends like a time-out: nothing the policy did was seen to cause it, so it is not a failure.
    physics_error = DoneTerm(func=nonfinite_state, time_out=True)


@configclass
class TrayLiftEventCfg(EventCfg):
    def __post_init__(self):
        self.reset_object_position.params["pose_range"] = {
            "x": (-0.04, 0.04),
            "y": (-0.04, 0.04),
            "yaw": (-0.2, 0.2),
        }
        # Each environment's tray weighs between 0.2 and 1.0 kg, drawn once at startup as Isaac Lab recommends for
        # mass randomization; its inertia scales with the mass.
        self.randomize_tray_mass = EventTerm(
            func=mdp.randomize_rigid_body_mass,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("object"),
                "mass_distribution_params": (0.2, 1.0),
                "operation": "abs",
            },
        )


@configclass
class TrayLiftEnvCfg(ManagerBasedRLEnvCfg):
    """The tray lift on the V2 tabletop scene, with its pedestal robot; the robot configurations finish it."""

    scene: TrayLiftSceneCfg = TrayLiftSceneCfg(num_envs=4096, env_spacing=2.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: TrayLiftEventCfg = TrayLiftEventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        self.episode_length_s = 5.0
        configure_simulation(self)
        for physx in (self.sim.physics.isaacsim_physx, self.sim.physics.default):
            physx.gpu_total_aggregate_pairs_capacity = TRAY_AGGREGATE_PAIRS_CAPACITY
        use_joint_speed_limits(self, [ARM_JOINTS])
        # physics_error ends the episodes with a non-finite state; they are not speed failures, and their rewards
        # in that step count as zero.
        self.terminations.joint_speed.params["count_nonfinite"] = False
        use_finite_rewards(self)
