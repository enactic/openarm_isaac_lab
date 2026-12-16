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

"""The ball handover in the Cell."""

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from openarm_isaac_lab.tasks.manager_based.openarm_manipulation.assets.openarm_v2_bimanual import ARM_BODY_NAMES
from openarm_isaac_lab.tasks.manager_based.openarm_manipulation.assets.openarm_v2_cell import (
    CELL_STRUCTURE_COLLIDERS,
    CELL_TABLETOP_COLLIDERS,
    cell_contact_sensor_cfg,
)
from openarm_isaac_lab.tasks.manager_based.openarm_manipulation.collision_failure import FINGERS, use_collision_failure
from openarm_isaac_lab.tasks.manager_based.openarm_manipulation.training_terms import (
    set_penalty_curriculum,
    use_finite_rewards,
    use_joint_speed_limits,
)
from openarm_isaac_lab.tasks.manager_based.openarm_manipulation.v2_tabletop import ARM_JOINTS, use_cell

from ... import mdp
from ...handover_env_cfg import BALL_REST, HELD, HandoverEnvCfg

# The arm bodies whose contact with the tabletop is penalised: all but the left fingers, which pick the ball up there.
# The right fingers count: a PhysX policy struck the tabletop with them at 2 to 5 kN.
TABLE_CONTACT_BODIES = [
    f"openarm_{side}_{name}"
    for side in ("left", "right")
    for name in ARM_BODY_NAMES
    if not (side == "left" and name in FINGERS)
]
# What the ball may never touch: the enclosure. Policies learnt to throw the ball against it and catch the rebound.
BALL_CONTACT_PARTNERS = CELL_STRUCTURE_COLLIDERS
# The table, its ramps included: the ball starts on it and may roll against a ramp, but once lifted it may not touch
# the table again (a ball bounced off a ramp is caught on the rebound). Ending the episode on any ramp contact ended
# half of the early PhysX episodes, where a knocked ball rolled into a ramp, and the policies learnt to leave the ball
# where it lay.
BALL_TABLE_PARTNERS = CELL_TABLETOP_COLLIDERS
# The ball-table contact force that counts as the ball resting on the table [N]; the ball weighs 1 to 2 N.
BALL_TABLE_FORCE = 0.2


@configclass
class OpenArmV2CellHandoverEnvCfg(HandoverEnvCfg):
    """The ball handover in the Cell, with the lifter held at its initial height."""

    def __post_init__(self):
        super().__post_init__()
        # The rules of the handover end the episode as a failure: the ball touches the enclosure; or, once lifted, it
        # presses on the table; or the right gripper holds it while it presses on the table.
        self.scene.object.spawn.activate_contact_sensors = True
        self.scene.ball_contact = cell_contact_sensor_cfg(
            BALL_CONTACT_PARTNERS, history_length=self.decimation, prim_path="{ENV_REGEX_NS}/Object"
        )
        self.scene.ball_table_contact = cell_contact_sensor_cfg(
            BALL_TABLE_PARTNERS, history_length=self.decimation, prim_path="{ENV_REGEX_NS}/Object"
        )
        self.terminations.ball_rules = DoneTerm(
            func=mdp.ball_rules,
            params={
                "rest_height": BALL_REST,
                "table_sensor_cfg": SceneEntityCfg("ball_table_contact"),
                "structure_sensor_cfg": SceneEntityCfg("ball_contact"),
                "table_force": BALL_TABLE_FORCE,
                **HELD,
            },
        )
        # The ball's height pays while a gripper holds it or it flies from one until it touches something: not while
        # it lies on something, nor while it bounces on a gripper.
        self.rewards.ball_height.params["air_sensor_cfg"] = SceneEntityCfg("ball_contact")
        # After the rules: it moves their resting height onto the Cell tabletop.
        use_cell(self)
        # Touching the robot itself or the Cell enclosure ends the episode as a failure; the tabletop may be touched.
        use_collision_failure(self, cell=True)
        use_joint_speed_limits(self, [ARM_JOINTS])
        # The arm joint targets move at most at the joint speed limits. Without it, PhysX exploration knocked the ball
        # into the ramps half the time before any lift, and the policy learned to leave it on the table.
        self.actions.left_arm_action.max_speed_ratio = 1.0
        self.actions.right_arm_action.max_speed_ratio = 1.0
        # Pressing an arm on the tabletop costs 0.1 per N and second, at most 100 N per body. Without it, a Newton
        # policy braced its hand on the table while holding the ball.
        self.scene.table_contact = cell_contact_sensor_cfg(CELL_TABLETOP_COLLIDERS, history_length=self.decimation)
        self.rewards.table_contact = RewTerm(
            func=mdp.body_contact_force,
            params={
                "body_names": TABLE_CONTACT_BODIES,
                "max_force": 100.0,
                "sensor_cfg": SceneEntityCfg("table_contact"),
            },
            weight=-0.1,
        )
        step_dt = self.sim.dt * self.decimation
        # The catch pays once for the time the ball flew to the right gripper, at first nothing (see the curriculum).
        self.rewards.catch_flight = RewTerm(
            func=mdp.catch_flight,
            params={"max_time": 0.2, "air_sensor_cfg": SceneEntityCfg("ball_contact"), **HELD},
            weight=0.0,
        )
        # The ball's way to the right from where the left gripper let go of it, in flight and then as caught, full at
        # 25 cm or more: a throw across, not a flick between grippers held side by side.
        self.rewards.throw_distance = RewTerm(
            func=mdp.throw_distance,
            params={"max_distance": 0.25, "air_sensor_cfg": SceneEntityCfg("ball_contact"), **HELD},
            weight=5.0,
        )
        self.rewards.giver_pickup.weight = 5.0 / step_dt
        self.rewards.early_termination.weight = -10.0 / step_dt
        # The smoothness penalties grow with the task's success as in the Isaac Lab 3.0 lift task, to the finals of
        # the OpenArm lift tasks. The joint speed counts only after the catch, so the throw stays free.
        # The catch reward for the flight grows with the success too, to 10 for 0.2 s of flight or more: the throw
        # gets longer once the handover and the return home work, and shorter again if the catch fails. Paid from the
        # start, it taught long throws before the right arm learned to return home, and it never did.
        self.curriculum.penalties = None
        set_penalty_curriculum(
            self, {"action_rate": -1e-1, "received_joint_vel": -1e-1, "catch_flight": 10.0 / step_dt}
        )
        # physics_error ends the episodes with a non-finite state; they are not speed failures, and their rewards
        # in that step count as zero.
        self.terminations.joint_speed.params["count_nonfinite"] = False
        use_finite_rewards(self)
