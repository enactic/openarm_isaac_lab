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

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab_physx.sim.schemas import PhysxRigidBodyCfg

from ..asset_paths import asset_usd_path, spawn_openarm

# finger_joint1 is driven and finger_joint2 follows it. Zero is closed; the left
# fingers open towards +45 degrees and the right fingers towards -45 degrees.
FINGER_OPEN = {"left": math.pi / 4, "right": -math.pi / 4}
# Grasp sites of the grippers below the robot prim, the same on the pedestal robot and in the Cell.
# Their x axis points out of the gripper, their y axis from the first fingertip to the second, and z
# is normal to the finger plane.
TCP_SITES = {side: f"openarm_{side}_ee_base_link/openarm_{side}_grasp_frame" for side in ("left", "right")}


# The rigid bodies of each arm below the robot prim, as openarm_<side>_<name>, from the mount to the fingers.
ARM_BODY_NAMES = [
    "base_link",
    "link1",
    "link2",
    "link3",
    "link4",
    "link5",
    "link6",
    "ee_base_link",
    "ee_link1",
    "ee_link2",
]


# The bodies of the pedestal robot other than the arms that have colliders: the torso on the pedestal and the head
# mount. The arms can hit them where self-collision is simulated: always on PhysX, and on Newton where a task turns
# it on.
NON_ARM_BODIES = ["openarm_body_link0", "openarm_body_zed_support_base_link"]


def arms_partner_contact_sensor_cfg(partners, history_length, robot_path="{ENV_REGEX_NS}/Robot"):
    """Contact sensor on every body of both arms that reports only the contacts with ``partners``.

    ``partners`` are paths relative to the robot prim, each one body or one collider. The sensor keeps the forces of
    the last ``history_length`` physics steps. The robot needs ``spawn.activate_contact_sensors``.
    """
    return ContactSensorCfg(
        prim_path=robot_path + "/openarm_(left|right)_.*",
        filter_prim_paths_expr=[robot_path + "/" + partner for partner in partners],
        history_length=history_length,
    )


def arm_contact_sensor_cfg(history_length, robot_path="{ENV_REGEX_NS}/Robot", arm_bodies=ARM_BODY_NAMES):
    """Contact sensor on every body of the left arm that reports only the contacts with the right arm.

    Links, hands and fingers count on both sides; contact within one arm does not. Each filter partner has to be one
    body, so the right arm's bodies are listed one by one. ``arm_bodies`` names them as openarm_<side>_<name>; the
    default is the V2 arm. The sensor keeps the forces of the last ``history_length`` physics steps. The robot needs
    ``spawn.activate_contact_sensors``.
    """
    return ContactSensorCfg(
        prim_path=robot_path + "/openarm_left_(" + "|".join(arm_bodies) + ")",
        filter_prim_paths_expr=[f"{robot_path}/openarm_right_{name}" for name in arm_bodies],
        history_length=history_length,
    )


OPEN_ARM_V2_BIMANUAL_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=asset_usd_path("v2_bimanual"),
        func=spawn_openarm,
        # Bodies pushed into each other separate at a bounded speed instead of being thrown apart.
        rigid_props=PhysxRigidBodyCfg(max_depenetration_velocity=5.0),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        joint_pos={
            "openarm_left_joint1": 0.0,
            "openarm_left_joint2": 0.0,
            "openarm_left_joint3": 0.0,
            "openarm_left_joint4": 1.5707963267948966,
            "openarm_left_joint5": 0.0,
            "openarm_left_joint6": 0.0,
            "openarm_left_joint7": 0.0,
            "openarm_right_joint1": 0.0,
            "openarm_right_joint2": 0.0,
            "openarm_right_joint3": 0.0,
            "openarm_right_joint4": 1.5707963267948966,
            "openarm_right_joint5": 0.0,
            "openarm_right_joint6": 0.0,
            "openarm_right_joint7": 0.0,
            "openarm_left_finger_joint.*": 0.0,
            "openarm_right_finger_joint.*": 0.0,
        },
    ),
    actuators={
        "openarm_arm": ImplicitActuatorCfg(
            joint_names_expr=["openarm_(left|right)_joint[1-7]"],
            stiffness=None,
            damping=None,
        ),
        "openarm_gripper": ImplicitActuatorCfg(
            joint_names_expr=["openarm_.*_finger_joint1"],
            stiffness=None,
            damping=None,
        ),
    },
    soft_joint_pos_limit_factor=1.0,
)
