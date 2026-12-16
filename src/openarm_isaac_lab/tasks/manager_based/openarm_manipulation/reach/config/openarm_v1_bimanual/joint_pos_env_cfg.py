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

"""Bimanual V1 Reach: both TCPs track pose targets in the frame of the arm mounts."""

from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass
from isaaclab_physx.sim.schemas import PhysxArticulationRootPropertiesCfg

from openarm_isaac_lab.tasks.manager_based.openarm_manipulation.assets.openarm_v1_bimanual import (
    ARM_BODY_NAMES,
    NON_ARM_BODIES,
    OPEN_ARM_CFG,
    TCP_SITES,
)
from openarm_isaac_lab.tasks.manager_based.openarm_manipulation.assets.openarm_v2_bimanual import (
    arm_contact_sensor_cfg,
    arms_partner_contact_sensor_cfg,
)
from openarm_isaac_lab.tasks.manager_based.openarm_manipulation.joint_actions import (
    GravityCompensatedJointPositionActionCfg,
)
from openarm_isaac_lab.tasks.manager_based.openarm_manipulation.reach.reach_setup import (
    V1_BIMANUAL_TCP_ROT,
    success_cfg,
    tcp_command_cfg,
    tcp_sensor_cfg,
    use_tcp_rewards,
)
from openarm_isaac_lab.tasks.manager_based.openarm_manipulation.training_terms import (
    joint_band_penalty,
    partner_contact,
    terminated_by,
    use_joint_speed_limits,
)

from ...reach_bi_env_cfg import ReachEnvCfg

SIDES = ("left", "right")


def set_tcp_targets(
    cfg, sites, rot, root_body, pos_x, origin_body="openarm_body_link0", origin_offset=(0.0, 0.0, 0.697)
):
    """Track TCP targets in the frame between the shoulders (the origin body plus ``origin_offset``).

    The targets lie 0.08-0.25 m to the side of the robot's midplane and 0.15-0.27 m below the shoulders, in front
    of the TCP's start position; ``pos_x`` sets how far in front.
    """
    cfg.scene.ee_frame = tcp_sensor_cfg(root_body, {side + "_ee_tcp": sites[side] for side in SIDES}, rot)
    for index, side in enumerate(SIDES):
        setattr(
            cfg.commands,
            side + "_ee_pose",
            tcp_command_cfg(
                body_name=sites[side].split("/")[0],
                tcp_index=index,
                origin_body=origin_body,
                origin_offset=origin_offset,
                pos_x=pos_x,
                pos_y=(0.08, 0.25) if side == "left" else (-0.25, -0.08),
                pos_z=(-0.27, -0.15),
                visual_prefix=side,
            ),
        )
        use_tcp_rewards(cfg.rewards, side + "_end_effector", side + "_ee_pose")


def set_collision_failure(cfg, arm_bodies, non_arm_bodies):
    """End the episode as a failure when the arms touch each other or one of ``non_arm_bodies``.

    The reach rewards are mostly negative early in training, so a bare termination would make a crash attractive;
    the penalty is -10 per crash, more than a crash can save then. A crash that ends both ways at once counts once.
    The robot needs self-collision for these contacts, so the caller turns it on where the asset leaves it off.
    """
    cfg.scene.robot.spawn.activate_contact_sensors = True
    cfg.scene.arm_contact = arm_contact_sensor_cfg(history_length=cfg.decimation, arm_bodies=arm_bodies)
    cfg.scene.body_contact = arms_partner_contact_sensor_cfg(non_arm_bodies, history_length=cfg.decimation)
    for name in ("arm_contact", "body_contact"):
        setattr(
            cfg.terminations,
            name,
            DoneTerm(func=partner_contact, params={"threshold": 1.0, "sensor_cfg": SceneEntityCfg(name)}),
        )
    cfg.rewards.collision = RewTerm(
        func=terminated_by,
        params={"term_keys": ["arm_contact", "body_contact"]},
        weight=-10.0 / (cfg.sim.dt * cfg.decimation),
    )


@configclass
class OpenArmReachEnvCfg(ReachEnvCfg):
    def __post_init__(self):
        # post init of parent
        super().__post_init__()

        # The elbows start bent by 90 degrees, every other joint at zero and the grippers closed. The links feel
        # gravity, as in the other reach tasks.
        self.scene.robot = OPEN_ARM_CFG.replace(
            prim_path="{ENV_REGEX_NS}/Robot",
            init_state=ArticulationCfg.InitialStateCfg(
                joint_pos={
                    **{
                        f"openarm_{side}_joint{i}": 1.5707963267948966 if i == 4 else 0.0
                        for side in SIDES
                        for i in range(1, 8)
                    },
                    "openarm_(left|right)_finger_joint.*": 0.0,
                },
            ),
        )
        # The V1 asset leaves self-collision off on both backends; the collision failure needs it. The PhysX
        # setting is written for Newton too.
        self.scene.robot.spawn.articulation_props = PhysxArticulationRootPropertiesCfg(enabled_self_collisions=True)

        # The TCP of the V1 hand sits about 6 cm further out than the V2 one, so the targets do too.
        set_tcp_targets(self, TCP_SITES, V1_BIMANUAL_TCP_ROT, "openarm_body_link0", pos_x=(0.31, 0.51))

        for side in SIDES:
            setattr(
                self.actions,
                side + "_arm_action",
                GravityCompensatedJointPositionActionCfg(
                    asset_name="robot",
                    joint_names=[f"openarm_{side}_joint{i}" for i in range(1, 8)],
                    scale=0.5,
                    use_default_offset=True,
                ),
            )

        self.rewards.success = success_cfg(["left_ee_pose", "right_ee_pose"])
        set_collision_failure(self, ARM_BODY_NAMES, NON_ARM_BODIES)
        # As the Isaac Lab 3.0 Franka cabinet task: using the outer 10% of an arm joint's range costs 10 per rad and
        # second, which keeps the elbows from folding in towards the body. The targets may still reach the limits.
        self.rewards.joint_pos_limits = joint_band_penalty(["openarm_(left|right)_joint[1-7]"])
        use_joint_speed_limits(self, ["openarm_(left|right)_joint[1-7]"])
