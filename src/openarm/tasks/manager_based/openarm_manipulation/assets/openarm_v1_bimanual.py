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

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab_physx.sim.schemas import PhysxRigidBodyCfg

from ..asset_paths import asset_usd_path, spawn_openarm

# Grasp sites of the grippers below the robot prim. Their z axis points out of the gripper and the fingers close
# along y.
TCP_SITES = {side: f"openarm_{side}_hand/openarm_{side}_hand_tcp" for side in ("left", "right")}
# The rigid bodies of each arm below the robot prim, as openarm_<side>_<name>, from the mount to the fingers.
ARM_BODY_NAMES = [f"link{i}" for i in range(8)] + ["hand", "left_finger", "right_finger"]
# The only other body with colliders: the torso on the pedestal, with its six-part collision.
NON_ARM_BODIES = ["openarm_body_link0"]

OPEN_ARM_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=asset_usd_path("v1_bimanual"),
        func=spawn_openarm,
        rigid_props=PhysxRigidBodyCfg(),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        joint_pos={
            "openarm_left_joint1": 0.0,
            "openarm_left_joint2": 0.0,
            "openarm_left_joint3": 0.0,
            "openarm_left_joint4": 0.0,
            "openarm_left_joint5": 0.0,
            "openarm_left_joint6": 0.0,
            "openarm_left_joint7": 0.0,
            "openarm_right_joint1": 0.0,
            "openarm_right_joint2": 0.0,
            "openarm_right_joint3": 0.0,
            "openarm_right_joint4": 0.0,
            "openarm_right_joint5": 0.0,
            "openarm_right_joint6": 0.0,
            "openarm_right_joint7": 0.0,
            "openarm_left_finger_joint.*": 0.044,
            "openarm_right_finger_joint.*": 0.044,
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

"""Configuration of OpenArm robot."""
