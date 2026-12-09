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

"""Rewards of the ball handover: the left gripper picks the ball up from the table, the right gripper takes it from
the left one off the table, and both arms return to their initial pose with the ball held in the right gripper.

The rules that keep the ball off the table are a termination term (see ``terminations.py``); the rewards only pay for
progress within them.
"""

import weakref

import torch

from isaaclab.envs.mdp import joint_deviation_l1, reset_scene_to_default
from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from isaaclab.utils.math import quat_apply, subtract_frame_transforms

from ...assets.openarm_v2_bimanual import FINGER_OPEN
from ...lift_tray.mdp.observations import tcp_positions_w
from ...training_terms import sensor_body_indices

SIDE_INDEX = {"left_tcp": 0, "right_tcp": 1}
# Net contact force on the ball [N] below which it touches nothing; it weighs about 1 N.
AIR_FORCE = 0.01


def gripper_closure(env, robot_cfg=SceneEntityCfg("robot")):
    """How far the left and right gripper are closed, from zero (open) to one, shaped (num_envs, 2)."""
    robot = env.scene[robot_cfg.name]
    joints = [robot.joint_names.index(f"openarm_{side}_finger_joint1") for side in ("left", "right")]
    opened = torch.tensor([FINGER_OPEN["left"], FINGER_OPEN["right"]], device=env.device)
    return (1.0 - robot.data.joint_pos.torch[:, joints] / opened).clamp(0.0, 1.0)


def _tcp_object_distance(env, tcp_name, object_cfg):
    tcp = tcp_positions_w(env, names=(tcp_name,))[:, 0]
    return torch.norm(env.scene[object_cfg.name].data.root_pos_w.torch - tcp, dim=1)


def _holds(env, tcp_name, grasp_distance, min_closure, max_closure, object_cfg):
    """Whether the named gripper is closed on the ball: at it, and stopped by it part of the way.

    A gripper that closed completely holds nothing, even next to the ball.
    """
    near = _tcp_object_distance(env, tcp_name, object_cfg) < grasp_distance
    closure = gripper_closure(env)[:, SIDE_INDEX[tcp_name]]
    return near & (closure > min_closure) & (closure < max_closure)


def _decay(env, decay_time):
    """A factor that falls linearly from one at the start of the episode to zero at ``decay_time`` [s]."""
    return (1 - env.episode_length_buf * env.step_dt / decay_time).clamp(0.0, 1.0)


def _while_left_holds_decay(env, decay_time, grasp_distance, min_closure, max_closure, object_cfg):
    """:func:`_decay` while the left gripper holds the ball, one otherwise."""
    holds = _holds(env, "left_tcp", grasp_distance, min_closure, max_closure, object_cfg)
    return torch.where(holds, _decay(env, decay_time), 1.0)


class giver_pickup(ManagerTermBase):
    """One in the first step of an episode in which the left gripper holds the ball off the table, zero otherwise:
    the gripper holds it (see :func:`_holds`) and the ball has left the table (see :func:`ball_lifted`). Holding the
    ball longer earns nothing more.

    Whether the left gripper has picked the ball up in this episode stays in :attr:`picked`, which
    :func:`giver_reaching` reads; it works whichever of the two terms the reward manager calls first in a step. Paid
    for closing the gripper at the ball instead, PhysX policies closed it once, let go and left the ball on the table.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.picked = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self._first = torch.zeros_like(self.picked)
        self._updated_at = -1

    def reset(self, env_ids=None):
        env_ids = slice(None) if env_ids is None else env_ids
        self.picked[env_ids] = False
        self._first[env_ids] = False

    def update(self, env):
        """Advance by the current step, once per step whichever term asks first."""
        if self._updated_at == env.common_step_counter:
            return
        self._updated_at = env.common_step_counter
        p = {"term_name": "ball_rules", "object_cfg": SceneEntityCfg("object"), **self.cfg.params}
        holds = _holds(env, "left_tcp", p["grasp_distance"], p["min_closure"], p["max_closure"], p["object_cfg"])
        self._first = holds & ball_lifted(env, p["term_name"]) & ~self.picked
        self.picked |= self._first

    def __call__(
        self, env, grasp_distance, min_closure, max_closure, term_name="ball_rules", object_cfg=SceneEntityCfg("object")
    ):
        self.update(env)
        return self._first.float()


def giver_reaching(env, std, decay_time, pickup_term="giver_pickup", object_cfg=SceneEntityCfg("object")):
    """Reward the left gripper for approaching the ball until it first picks it up: ``1 - tanh(distance / std)``,
    scaled by a factor that falls linearly from one at the start of the episode to zero at ``decay_time`` [s].

    Zero once the left gripper has picked the ball up, as judged by the :class:`giver_pickup` reward term
    ``pickup_term``, which pays once for it instead. A reward for staying at the ball kept a Newton policy holding it
    with the left gripper instead of passing it on; the decay keeps a policy from hovering at the ball without taking
    it.
    """
    term = env.reward_manager.get_term_cfg(pickup_term).func
    term.update(env)
    closeness = 1 - torch.tanh(_tcp_object_distance(env, "left_tcp", object_cfg) / std)
    return ~term.picked * _decay(env, decay_time) * closeness


# TCP positions of both grippers in the robot root frame in the robot's initial pose, by environment.
_HOME_TCP = weakref.WeakKeyDictionary()


def _root_frame(env, positions_w, robot_cfg):
    """World positions shaped (num_envs, n, 3) in the robot root frame."""
    robot = env.scene[robot_cfg.name]
    n = positions_w.shape[1]
    position, _ = subtract_frame_transforms(
        robot.data.root_pos_w.torch.repeat_interleave(n, dim=0),
        robot.data.root_quat_w.torch.repeat_interleave(n, dim=0),
        positions_w.reshape(-1, 3),
    )
    return position.reshape(-1, n, 3)


def home_tcp_positions(env, robot_cfg=SceneEntityCfg("robot"), ee_frame_cfg=SceneEntityCfg("ee_frame")):
    """Positions of the left and right TCPs in the robot root frame in the robot's initial pose, (num_envs, 2, 3).

    Computed by forward kinematics on the first call, which :class:`ball_received_near_home` makes when the reward
    terms are built, before the first reset: the scene is put into its default state and its kinematics are updated
    without a physics step, as a reset does, and each TCP is placed on its hand body with the offset that the frame
    transformer ``ee_frame_cfg`` uses for it. (The frame transformer itself reports new poses on Newton only after a
    physics step.)
    """
    if env not in _HOME_TCP:
        reset_scene_to_default(env, torch.arange(env.num_envs, device=env.device), reset_joint_targets=True)
        env.scene.write_data_to_sim()
        env.sim.forward()
        robot = env.scene[robot_cfg.name]
        frames = {frame.name: frame for frame in env.scene[ee_frame_cfg.name].cfg.target_frames}
        tcps = []
        for name in ("left_tcp", "right_tcp"):
            frame = frames[name]
            pose = robot.data.body_link_pose_w.torch[:, robot.body_names.index(frame.prim_path.split("/")[-1])]
            offset = torch.tensor(frame.offset.pos, device=env.device).expand(env.num_envs, 3)
            tcps.append(pose[:, :3] + quat_apply(pose[:, 3:7], offset))
        _HOME_TCP[env] = _root_frame(env, torch.stack(tcps, dim=1), robot_cfg).clone()
    return _HOME_TCP[env]


def hands_home_distances(env, robot_cfg=SceneEntityCfg("robot")):
    """Distance of each TCP from its position in the robot's initial pose [m], shaped (num_envs, 2)."""
    tcp = _root_frame(env, tcp_positions_w(env, names=("left_tcp", "right_tcp")), robot_cfg)
    return torch.norm(tcp - home_tcp_positions(env, robot_cfg), dim=-1)


def ball_lifted(env, term_name="ball_rules"):
    """Whether the ball has left the table in this episode, as tracked by the :class:`ball_rules` termination term
    ``term_name``; it works whichever term asks first in a step."""
    term = env.termination_manager.get_term_cfg(term_name).func
    term.update(env)
    return term.lifted


def joint_deviation_by_phase(
    env,
    asset_cfg,
    scales,
    grasp_distance,
    min_closure,
    max_closure,
    term_name="ball_rules",
    object_cfg=SceneEntityCfg("object"),
):
    """Isaac Lab's ``joint_deviation_l1`` of the joints in ``asset_cfg``, times the factor of the handover's phase in
    ``scales``: before the ball has left the table (see :func:`ball_lifted`), from then until it is received, and while
    it is received (see :func:`ball_received`).

    An arm with no part in a phase can wait in its initial pose, and one with a part can be left free. The waiting right
    arm, free before the catch, parked wherever early training put it: in three of four runs 35-40 cm above its initial
    position, swinging down only for the catch, and the left arm learned to time its pickup on that swing. A penalty
    for the whole wait, until the catch, kept a Newton policy from reaching for the ball at all.
    """
    before_lift, in_play, received = scales
    lifted = ball_lifted(env, term_name)
    held = ball_received(env, grasp_distance, min_closure, max_closure, object_cfg).bool()
    scale = torch.where(held, received, torch.where(lifted, in_play, before_lift))
    return scale * joint_deviation_l1(env, asset_cfg)


def ball_to_receiver(
    env,
    std,
    grasp_distance,
    min_closure,
    max_closure,
    reach=0.0,
    released=False,
    hold_decay_time=None,
    midline_std=None,
    term_name="ball_rules",
    object_cfg=SceneEntityCfg("object"),
    robot_cfg=SceneEntityCfg("robot"),
):
    """Once the ball has left the table (see :func:`ball_lifted`), reward the ball and the right gripper for coming
    together: ``1 - tanh(max(distance - reach, 0) / std)``, full within ``reach`` [m] of the right TCP. Either arm
    earns it: the left one by bringing or throwing the ball over, the right one by reaching for it.

    With ``midline_std`` [m], the right TCP may reach for the ball on its own side of the robot only: the reward falls
    as ``1 - tanh(crossing / midline_std)`` with the distance the right TCP has crossed the robot's midline (the
    vertical plane between the arms) to the left. Paid on either side, a PhysX policy brought its right gripper to the
    held ball on the left and took it in a flick of two steps, 13 cm above the table.

    With ``released``, only while the left gripper does not hold the ball: the ball covers that distance on its own or
    in the right gripper. The grippers may not touch each other (the episode ends), so a ball held by the left gripper
    in the right one cannot be taken, even if the left gripper lets go first; PhysX policies rewarded for bringing it
    there kept it there with the right gripper open. A ``reach`` of about a hand's size leaves that last part to a
    throw.

    With ``hold_decay_time`` [s], the reward while the left gripper holds the ball falls linearly over the episode to
    zero at that time (see :func:`_decay`), as the left gripper's approach does.
    """
    distance = (_tcp_object_distance(env, "right_tcp", object_cfg) - reach).clamp(min=0.0)
    reward = ball_lifted(env, term_name) * (1 - torch.tanh(distance / std))
    if released:
        reward = reward * ~_holds(env, "left_tcp", grasp_distance, min_closure, max_closure, object_cfg)
    if hold_decay_time is not None:
        reward = reward * _while_left_holds_decay(
            env, hold_decay_time, grasp_distance, min_closure, max_closure, object_cfg
        )
    if midline_std is not None:
        # The robot's y axis points to its left; the midline is y = 0 in the root frame.
        right_y = _root_frame(env, tcp_positions_w(env, names=("right_tcp",)), robot_cfg)[:, 0, 1]
        reward = reward * (1 - torch.tanh(right_y.clamp(min=0.0) / midline_std))
    return reward


class ball_height(ManagerTermBase):
    """The ball's height above its resting height ``rest_height`` as ``tanh(height / std)``, whichever gripper holds it.

    Steep near the table: the first centimetre of a lift earns a fifth of the reward. With a linear reward that was full
    at 15 cm, a policy held the ball pressed on the table and never lifted it.

    With ``hold_decay_time`` [s], the reward while the left gripper holds the ball falls linearly over the episode to
    zero at that time (see :func:`_decay`).

    With ``air_sensor_cfg``, a contact sensor on the ball, only while a gripper holds the ball (see :func:`_holds`) or
    the ball flies from it: from the first environment step after the last hold in which the ball touches nothing in
    any physics step, until it touches something. Paid for any ball's height, a PhysX policy let the ball lie on the
    open right gripper instead of closing the gripper on it; paid only for a held ball, PhysX policies stopped throwing
    it; paid for every flight, a PhysX policy kept bouncing the ball on the back of a gripper.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        # Since the last hold: whether the ball has flown, and whether it has touched something after that. The ball
        # starts on the table, as if it had landed: it flies for the reward only once a gripper has held it.
        self._flown = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self._landed = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)

    def reset(self, env_ids=None):
        env_ids = slice(None) if env_ids is None else env_ids
        self._flown[env_ids] = False
        self._landed[env_ids] = True

    def __call__(
        self,
        env,
        rest_height,
        std,
        grasp_distance,
        min_closure,
        max_closure,
        hold_decay_time=None,
        air_sensor_cfg=None,
        object_cfg=SceneEntityCfg("object"),
    ):
        height = env.scene[object_cfg.name].data.root_pos_w.torch[:, 2] - rest_height
        reward = torch.tanh(height.clamp(min=0.0) / std)
        if air_sensor_cfg is not None:
            forces = env.scene.sensors[air_sensor_cfg.name].data.net_forces_w_history.torch
            in_air = (forces.norm(dim=-1) < AIR_FORCE).flatten(1).all(dim=1)
            left = _holds(env, "left_tcp", grasp_distance, min_closure, max_closure, object_cfg)
            right = _holds(env, "right_tcp", grasp_distance, min_closure, max_closure, object_cfg)
            held = left | right
            self._landed = torch.where(held, False, self._landed | (self._flown & ~in_air))
            self._flown = torch.where(held, False, self._flown | in_air)
            reward = reward * (held | (in_air & ~self._landed))
        if hold_decay_time is not None:
            reward = reward * _while_left_holds_decay(
                env, hold_decay_time, grasp_distance, min_closure, max_closure, object_cfg
            )
        return reward


def ball_received(env, grasp_distance, min_closure, max_closure, object_cfg=SceneEntityCfg("object")):
    """One while the right gripper holds the ball and the left one does not: the handover is done.

    Not latched: letting go of the ball, or taking it back with the left gripper, stops it. The ball is off the table:
    the :class:`ball_rules` termination ends an episode in which the right gripper holds the ball on the tabletop.
    """
    right = _holds(env, "right_tcp", grasp_distance, min_closure, max_closure, object_cfg)
    left = _holds(env, "left_tcp", grasp_distance, min_closure, max_closure, object_cfg)
    return (right & ~left).float()


class ball_received_near_home(ManagerTermBase):
    """:func:`ball_received`, the more the closer the right TCP is to its position in the robot's initial pose (see
    :func:`hands_home_distances`): in full within ``reach`` [m] of it, so that the right hand may move about there to
    catch the ball, then falling as ``1 - tanh(excess / std)`` to ``floor`` far from it.

    A catch anywhere earns something, and every step of the way home with the ball earns more. Paid in full anywhere,
    a Newton policy caught the ball high, 35 cm from the right hand's initial position, and kept it there: the
    joint-space return home (:func:`arms_home_joint_distance`) pulled the arm back by about 1 per second and rad there,
    too little against the risk of dropping the ball on an untried way back.

    Measures the TCP positions of the initial pose when the reward terms are built (see :func:`home_tcp_positions`).
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        home_tcp_positions(env)

    def __call__(
        self, env, reach, std, floor, grasp_distance, min_closure, max_closure, object_cfg=SceneEntityCfg("object")
    ):
        distance = hands_home_distances(env)[:, SIDE_INDEX["right_tcp"]]
        closeness = 1 - torch.tanh((distance - reach).clamp(min=0.0) / std)
        received = ball_received(env, grasp_distance, min_closure, max_closure, object_cfg)
        # Not wrapped in FiniteReward, which takes plain functions only.
        return torch.nan_to_num(received * (floor + (1 - floor) * closeness), nan=0.0, posinf=0.0, neginf=0.0)


def arm_joint_errors(env, asset_cfg):
    """The norm of each arm's joint angle errors from the robot's initial pose [rad], shaped (num_envs, 2):
    ``asset_cfg`` selects the seven joints of the left arm, then those of the right one."""
    robot = env.scene[asset_cfg.name]
    joints = asset_cfg.joint_ids
    error = robot.data.joint_pos.torch[:, joints] - robot.data.default_joint_pos.torch[:, joints]
    return error.reshape(-1, 2, 7).norm(dim=-1)


def arms_home_joint_distance(
    env,
    std,
    asset_cfg,
    grasp_distance,
    min_closure,
    max_closure,
    term_name="ball_rules",
    object_cfg=SceneEntityCfg("object"),
):
    """Reward each arm for returning to its initial pose once its part of the handover is done: the left arm once it
    has let go of the lifted ball, the right arm while the ball is received (see :func:`ball_received`). The mean over
    the two arms of ``1 - tanh(error / std)`` for the arms that are done, the error being the norm of an arm's joint
    angle errors (see :func:`arm_joint_errors`).

    The earlier the left gripper lets go of the ball, the longer its arm earns this; a ball that falls on the table ends
    the episode (see :class:`ball_rules`). The TCP positions alone leave each seven-joint arm free to turn its elbow
    about the line from shoulder to wrist; a Newton policy returned both TCPs to within 3 mm of their initial positions
    with the right elbow raised 2.1 rad.
    """
    left_holds = _holds(env, "left_tcp", grasp_distance, min_closure, max_closure, object_cfg)
    right_holds = _holds(env, "right_tcp", grasp_distance, min_closure, max_closure, object_cfg)
    done = torch.stack([ball_lifted(env, term_name) & ~left_holds, right_holds & ~left_holds], dim=1)
    return (done * (1 - torch.tanh(arm_joint_errors(env, asset_cfg) / std))).mean(dim=1)


class received_joint_speed(ManagerTermBase):
    """While the ball is received (see :func:`ball_received`), the sum of the squared arm joint speeds [rad²/s²].

    A penalty for the arms' motion after the catch only, so that it does not slow down the throw.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        names = env.scene["robot"].joint_names
        self._joints = [names.index(f"openarm_{side}_joint{i}") for side in ("left", "right") for i in range(1, 8)]

    def __call__(self, env, grasp_distance, min_closure, max_closure, object_cfg=SceneEntityCfg("object")):
        received = ball_received(env, grasp_distance, min_closure, max_closure, object_cfg)
        speed = env.scene["robot"].data.joint_vel.torch[:, self._joints].square().sum(dim=1)
        return torch.nan_to_num(received * speed, nan=0.0, posinf=0.0, neginf=0.0)


class catch_flight(ManagerTermBase):
    """In the first step of an episode in which the ball is received (see :func:`ball_received`), the time the ball
    flew since the left gripper last held it, over ``max_time`` [s] and at most one; zero in every other step. The ball
    flies in an environment step in which it touches nothing in any physics step: the net contact force of the sensor
    ``air_sensor_cfg`` on the ball stays below :data:`AIR_FORCE`, as for :func:`ball_height`. A ball passed from hand to
    hand earns nothing.

    The other rewards leave the length of the throw free, and the shortest is the safest: the PhysX policies flicked
    the ball between nearly touching grippers, in one or two steps of flight.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._flight = torch.zeros(env.num_envs, device=env.device)
        self._paid = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def reset(self, env_ids=None):
        env_ids = slice(None) if env_ids is None else env_ids
        self._flight[env_ids] = 0.0
        self._paid[env_ids] = False

    def __call__(
        self,
        env,
        max_time,
        air_sensor_cfg,
        grasp_distance,
        min_closure,
        max_closure,
        object_cfg=SceneEntityCfg("object"),
    ):
        forces = env.scene.sensors[air_sensor_cfg.name].data.net_forces_w_history.torch
        in_air = (forces.norm(dim=-1) < AIR_FORCE).flatten(1).all(dim=1)
        left = _holds(env, "left_tcp", grasp_distance, min_closure, max_closure, object_cfg)
        right = _holds(env, "right_tcp", grasp_distance, min_closure, max_closure, object_cfg)
        self._flight = torch.where(left, 0.0, self._flight + in_air * env.step_dt)
        first = right & ~left & ~self._paid
        self._paid |= first
        return first * (self._flight / max_time).clamp(max=1.0)


class throw_distance(ManagerTermBase):
    """How far the ball has moved to the right since the left gripper last held it, over ``max_distance`` [m] and at
    most one: the distance along the robot's y axis, from the ball's position in the last step the left gripper held
    it. Paid while the ball flies from the left gripper, as for :func:`ball_height` (from that step until it first
    touches something), and while the right gripper holds it after the throw (see :func:`ball_received`), at the
    distance it had in the first step of that hold: the throw counts, not the carry home.

    The catch reward for the flight time (:class:`catch_flight`) leaves where the ball goes free: a PhysX policy
    flicked it 10 cm into a right gripper waiting next to the left one.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        n = env.num_envs
        self._release_y = torch.zeros(n, device=env.device)
        self._thrown = torch.zeros(n, dtype=torch.bool, device=env.device)
        self._flown = torch.zeros(n, dtype=torch.bool, device=env.device)
        self._landed = torch.zeros(n, dtype=torch.bool, device=env.device)
        self._caught = torch.full((n,), float("nan"), device=env.device)

    def reset(self, env_ids=None):
        env_ids = slice(None) if env_ids is None else env_ids
        self._thrown[env_ids] = False
        self._flown[env_ids] = False
        self._landed[env_ids] = False
        self._caught[env_ids] = float("nan")

    def __call__(
        self,
        env,
        max_distance,
        air_sensor_cfg,
        grasp_distance,
        min_closure,
        max_closure,
        object_cfg=SceneEntityCfg("object"),
        robot_cfg=SceneEntityCfg("robot"),
    ):
        ball_w = env.scene[object_cfg.name].data.root_pos_w.torch
        ball_y = _root_frame(env, ball_w[:, None], robot_cfg)[:, 0, 1]
        forces = env.scene.sensors[air_sensor_cfg.name].data.net_forces_w_history.torch
        in_air = (forces.norm(dim=-1) < AIR_FORCE).flatten(1).all(dim=1)
        left = _holds(env, "left_tcp", grasp_distance, min_closure, max_closure, object_cfg)
        right = _holds(env, "right_tcp", grasp_distance, min_closure, max_closure, object_cfg) & ~left
        # A hold by the left gripper starts a new throw from where it holds the ball.
        self._release_y = torch.where(left, ball_y, self._release_y)
        self._thrown = self._thrown | left
        self._caught = torch.where(left, float("nan"), self._caught)
        # The flight from the left gripper, as in ball_height: from the first step in the air until a touch.
        self._landed = torch.where(left | right, False, self._landed | (self._flown & ~in_air))
        self._flown = torch.where(left | right, False, self._flown | in_air)
        distance = ((self._release_y - ball_y) / max_distance).clamp(0.0, 1.0)
        self._caught = torch.where(right & self._caught.isnan(), distance, self._caught)
        flying = ~left & ~right & in_air & ~self._landed
        reward = torch.where(right, self._caught, torch.where(flying, distance, 0.0))
        return torch.nan_to_num(self._thrown * reward, nan=0.0, posinf=0.0, neginf=0.0)


def received_at_home(
    env,
    threshold,
    grasp_distance,
    min_closure,
    max_closure,
    robot_cfg=SceneEntityCfg("robot"),
    object_cfg=SceneEntityCfg("object"),
):
    """One while the ball is received (see :func:`ball_received`) and both TCPs are within ``threshold`` of their
    positions in the robot's initial pose."""
    received = ball_received(env, grasp_distance, min_closure, max_closure, object_cfg)
    return received * (hands_home_distances(env, robot_cfg) < threshold).all(dim=1)


def body_contact_force(env, body_names, max_force, sensor_cfg):
    """Sum over the listed bodies of their contact force with the sensor's filter partners [N], each at most
    ``max_force``.

    A body's force is the sum over its partners, averaged over the physics steps of the environment step.
    """
    sensor = env.scene.sensors[sensor_cfg.name]
    indices = sensor_body_indices(sensor, body_names)
    forces = sensor.data.force_matrix_w_history.torch[:, :, indices].sum(dim=3).norm(dim=-1).mean(dim=1)
    return forces.clamp(max=max_force).sum(dim=1)
