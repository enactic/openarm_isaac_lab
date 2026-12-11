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

"""Collision failure for the V2 two-arm manipulation tasks: lifting a cube with either hand, lifting a tray and
handing over a ball.

An episode fails, with a penalty of 10, as soon as an arm touches another part of the robot: the other arm, a part
of its own arm that it is not jointed to, the torso, the head mount or, in the Cell, the lifter. The robot asset
already excludes the pairs that touch by design, such as neighbouring links and the arm mounts, and those pairs never
report a contact. The two fingers of one gripper may touch each other. In the Cell, touching the enclosure fails
as well; the tabletop, which holds the object, may be touched.
"""

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sensors import ContactSensorCfg
from isaaclab_newton.sim.schemas import NewtonArticulationCfg
from isaaclab_physx.sim.schemas import PhysxArticulationCfg

from .assets.openarm_v2_bimanual import ARM_BODY_NAMES, NON_ARM_BODIES
from .assets.openarm_v2_cell import CELL_NON_ARM_BODIES, CELL_STRUCTURE_COLLIDERS, cell_contact_sensor_cfg
from .training_terms import partner_contacts, terminated_by

SIDES = ("left", "right")
FINGERS = ("ee_link1", "ee_link2")
# Any contact force counts. The sensors report only contacts with their filter partners, and the robot's excluded
# pairs report none, so a bare touch is enough.
CONTACT_THRESHOLD = 0.0


def self_contact_sensor_cfgs(history_length, other_bodies, robot_path="{ENV_REGEX_NS}/Robot"):
    """Contact sensors on the arms that report contacts with the other bodies of the robot, by sensor name.

    A contact sensor gives all its bodies the same filter partners, so the fingers get their own sensors: a finger
    reports every body of the robot except the two fingers of its own gripper; every other arm body reports every
    body of the robot. ``other_bodies`` are the robot's bodies besides the two arms, relative to the robot prim.
    """
    arm = {side: [f"openarm_{side}_{name}" for name in ARM_BODY_NAMES] for side in SIDES}
    robot_bodies = arm["left"] + arm["right"] + list(other_bodies)

    def sensor(bodies, partners):
        return ContactSensorCfg(
            prim_path=robot_path + "/(" + "|".join(bodies) + ")",
            filter_prim_paths_expr=[robot_path + "/" + partner for partner in partners],
            history_length=history_length,
        )

    links = [body for side in SIDES for body in arm[side] if not body.endswith(FINGERS)]
    sensors = {"arm_self_contact": sensor(links, robot_bodies)}
    for side in SIDES:
        fingers = [f"openarm_{side}_{name}" for name in FINGERS]
        sensors[f"{side}_finger_self_contact"] = sensor(fingers, [b for b in robot_bodies if b not in fingers])
    return sensors


def use_collision_failure(cfg, cell=False):
    """End an episode as a failure with a penalty of 10 when an arm touches the robot or, in the Cell, the enclosure.

    Call it after the robot, physics step and decimation are set. Both backends enable robot self-collision.
    """
    robot = cfg.scene.robot.spawn
    robot.activate_contact_sensors = True
    if cell:
        # Keep the solver settings the Cell asset states; this property also reaches Newton.
        robot.articulation_props.enabled_self_collisions = True
    else:
        robot.articulation_props = [
            PhysxArticulationCfg(enabled_self_collisions=True),
            NewtonArticulationCfg(self_collision_enabled=True),
        ]
    sensors = self_contact_sensor_cfgs(cfg.decimation, CELL_NON_ARM_BODIES if cell else NON_ARM_BODIES)
    for name, sensor in sensors.items():
        setattr(cfg.scene, name, sensor)
    cfg.terminations.self_contact = DoneTerm(
        func=partner_contacts, params={"threshold": CONTACT_THRESHOLD, "sensor_names": list(sensors)}
    )
    term_keys = ["self_contact"]
    if cell:
        cfg.scene.cell_contact = cell_contact_sensor_cfg(CELL_STRUCTURE_COLLIDERS, history_length=cfg.decimation)
        cfg.terminations.cell_contact = DoneTerm(
            func=partner_contacts, params={"threshold": CONTACT_THRESHOLD, "sensor_names": ["cell_contact"]}
        )
        term_keys.append("cell_contact")
    # A crash that ends the episode both ways counts once.
    cfg.rewards.collision = RewTerm(
        func=terminated_by, params={"term_keys": term_keys}, weight=-10.0 / (cfg.sim.dt * cfg.decimation)
    )
