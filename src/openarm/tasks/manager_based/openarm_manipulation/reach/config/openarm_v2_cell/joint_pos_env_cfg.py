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

"""V2 Reach on the Cell carriage, with a held but movable lifter."""

from isaaclab.managers import EventTermCfg, SceneEntityCfg, TerminationTermCfg
from isaaclab.utils import configclass

from openarm.tasks.manager_based.openarm_manipulation.assets.openarm_v2_bimanual import TCP_SITES
from openarm.tasks.manager_based.openarm_manipulation.assets.openarm_v2_cell import (
    CELL_NON_ARM_BODIES,
    CELL_STRUCTURE_COLLIDERS,
    CELL_TABLETOP_COLLIDERS,
    LIFTER_BODY_NAME,
    LIFTER_JOINT_NAME,
    OPEN_ARM_V2_CELL_CFG,
    cell_contact_sensor_cfg,
    configure_cell_view,
)
from openarm.tasks.manager_based.openarm_manipulation.reach.mdp.events import reset_held_joints
from openarm.tasks.manager_based.openarm_manipulation.reach.reach_setup import reset_offset_cfg, tcp_sensor_cfg
from openarm.tasks.manager_based.openarm_manipulation.training_terms import partner_contact

from ..openarm_v2_bimanual.joint_pos_env_cfg import OpenArmV2ReachEnvCfg


@configclass
class OpenArmV2CellReachEnvCfg(OpenArmV2ReachEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = OPEN_ARM_V2_CELL_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.robot.spawn.workstation_collisions = True
        # For the contact sensors, as on the Bi robot.
        self.scene.robot.spawn.activate_contact_sensors = True
        # Self-collision on Newton too, as in V2 reach Bi: the asset's Newton variant turns it off. On PhysX this
        # writes the value the asset has already.
        self.scene.robot.spawn.articulation_props.enabled_self_collisions = True
        self.scene.env_spacing = 3.0
        self.scene.ee_frame = tcp_sensor_cfg(
            "openarm_cell_base_link", {side + "_ee_tcp": TCP_SITES[side] for side in ("left", "right")}
        )
        configure_cell_view(self)
        for side in ["left", "right"]:
            command = getattr(self.commands, side + "_ee_pose")
            command.origin_frame = LIFTER_BODY_NAME + "/openarm_cell_arm_origin"
            # Smooth the targets: unfiltered exploration noise drives the arms into the enclosure
            # hard enough to destabilize the solver.
            getattr(self.actions, side + "_arm_action").alpha = 0.1
        # With its smoothed targets the Cell keeps the smoothness penalties of the Isaac Lab reach task: five times
        # these slowed the arms until about 5% of the targets were missed.
        self.curriculum.action_rate.params["weight"] = -0.005
        self.curriculum.left_joint_vel.params["weight"] = -0.001
        self.curriculum.right_joint_vel.params["weight"] = -0.001
        # The hands start just above the table and close to the enclosure, so here the shoulder joint1 only lifts
        # the hand and the elbow joint4 only bends, by up to 0.5 rad each; the other arm joints move by up to
        # 0.2 rad. In a probe of 4096 resets no arm touched the other arm, the table or the enclosure.
        self.events.reset_robot_joints = reset_offset_cfg(["openarm_(left|right)_joint[23567]"], -0.2, 0.2)
        self.events.reset_shoulders = None
        self.events.reset_left_shoulder = reset_offset_cfg(["openarm_left_joint1"], -0.5, 0.0)
        self.events.reset_right_shoulder = reset_offset_cfg(["openarm_right_joint1"], 0.0, 0.5)
        self.events.reset_elbows = reset_offset_cfg(["openarm_(left|right)_joint4"], 0.0, 0.5)
        # The fingers and the lifter start at their default position, with their targets there.
        self.events.reset_fingers = None
        self.events.reset_held_joints = EventTermCfg(
            func=reset_held_joints,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot",
                    joint_names=["openarm_.*_finger_joint[12]", LIFTER_JOINT_NAME],
                )
            },
        )
        # Besides contact between the two arms, an arm that touches anything in the Cell other than the arms ends
        # the episode as a failure: the structure, the table with its sheet and ramps, and the robot's lifter and
        # head mount. It shares the -10 collision penalty, and a crash that ends both ways at once counts once.
        self.scene.cell_contact = cell_contact_sensor_cfg(
            CELL_STRUCTURE_COLLIDERS + CELL_TABLETOP_COLLIDERS + CELL_NON_ARM_BODIES, history_length=self.decimation
        )
        self.terminations.cell_contact = TerminationTermCfg(
            func=partner_contact, params={"threshold": 1.0, "sensor_cfg": SceneEntityCfg("cell_contact")}
        )
        # The Cell robot's own non-arm bodies, the lifter and the head mount, are in that list already.
        self.scene.body_contact = None
        self.terminations.body_contact = None
        self.rewards.collision.params["term_keys"] = ["cell_contact", "arm_contact"]
