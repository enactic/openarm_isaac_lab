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

"""Terms shared by the OpenArm tasks: the joint range band, contact with filter partners, success tracking, penalty
curricula, the joint speed limits that Newton does not enforce, and guards against a non-finite physics state."""

import copy
import inspect
import weakref

import torch

from isaaclab.managers import ManagerTermBase, SceneEntityCfg


def joint_pos_outside_band(env, ratio=0.9, relative=False, asset_cfg=SceneEntityCfg("robot")):
    """How far the joints lie outside the central ``ratio`` of their range, summed over the joints.

    Isaac Lab's ``joint_pos_limits`` penalizes positions past the soft limits, and the Franka cabinet task shrinks
    those to 90% of the range. Soft limits also bound the resets and some joint actions, so here the band is taken
    from the actual limits instead: the policy may still command targets up to the limits, and using the outer part
    of the range is what costs.

    The distance is in radians, as in Isaac Lab, or with ``relative`` as a share of the outer part of the range:
    zero at the edge of the band and one at the limit, whatever the range of the joint.
    """
    asset = env.scene[asset_cfg.name]
    limits = asset.data.joint_pos_limits.torch[:, asset_cfg.joint_ids]
    center = limits.mean(dim=-1)
    half_range = 0.5 * (limits[..., 1] - limits[..., 0])
    position = asset.data.joint_pos.torch[:, asset_cfg.joint_ids]
    outside = ((position - center).abs() - ratio * half_range).clamp(min=0.0)
    if relative:
        outside = outside / ((1.0 - ratio) * half_range)
    return outside.sum(dim=1)


def joint_band_penalty(joint_names, weight=-10.0, ratio=0.9, relative=False):
    """Penalty for using the outer part of the given joints' range: :func:`joint_pos_outside_band` costs ``weight``
    per second and rad or, with ``relative``, per second for a joint at its limit."""
    from isaaclab.managers import RewardTermCfg

    return RewardTermCfg(
        func=joint_pos_outside_band,
        weight=weight,
        params={
            "ratio": ratio,
            "relative": relative,
            "asset_cfg": SceneEntityCfg("robot", joint_names=list(joint_names)),
        },
    )


# Body indices of each contact sensor, by body names. On PhysX, ContactSensor.body_names reads the prim paths of every
# body in every environment on each call, so they are looked up once per sensor.
_BODY_INDICES = weakref.WeakKeyDictionary()


def sensor_body_indices(sensor, bodies):
    """Indices of the named bodies in the contact sensor's data."""
    indices = _BODY_INDICES.setdefault(sensor, {})
    key = tuple(bodies)
    if key not in indices:
        names = sensor.body_names
        indices[key] = [names.index(name) for name in bodies]
    return indices[key]


def partner_contact(env, threshold, sensor_cfg):
    """Whether a body of the contact sensor pushed on one of its filter partners harder than ``threshold`` [N].

    It checks every physics step in the sensor history, as Isaac Lab's ``illegal_contact`` does with net forces,
    but counts only the partners the sensor filters for.
    """
    forces = env.scene.sensors[sensor_cfg.name].data.normal_force_matrix_w_history.torch
    return (forces.norm(dim=-1) > threshold).flatten(1).any(dim=1)


def partner_contacts(env, threshold, sensor_names):
    """Whether any of the contact sensors ``sensor_names`` reports a filter-partner contact above ``threshold`` [N].

    As :func:`partner_contact`, for a check that needs several sensors because their bodies filter different partners.
    """
    hit = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    for name in sensor_names:
        hit |= partner_contact(env, threshold, SceneEntityCfg(name))
    return hit


def terminated_by(env, term_keys):
    """One for an environment that any of the termination terms ``term_keys`` ended in this step, not by time-out.

    Unlike Isaac Lab's ``is_terminated_term``, which adds the terms up, a step that several of them end counts once.
    """
    done = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    for name in term_keys:
        done |= env.termination_manager.get_term(name)
    return (done & ~env.termination_manager.time_outs).float()


class SuccessTracker(ManagerTermBase):
    """Base for reward terms that track success: logs the share of finished episodes that succeeded.

    Subclasses set ``succeeded`` for the environments that reach the goal. On reset the share of the finished
    episodes that succeeded goes to ``Metrics/success_rate``, and ``success_rate`` keeps a running average of it.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.succeeded = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self.success_rate = 0.0

    def reset(self, env_ids=None):
        if env_ids is None:
            env_ids = slice(None)
        finished = self.succeeded[env_ids]
        if finished.numel() > 0:
            rate = finished.float().mean()
            self._env.extras.setdefault("log", {})["Metrics/success_rate"] = rate
            # Running average over finished episodes, weighted by how many finished in this call.
            self.success_rate += (1.0 - 0.999 ** finished.numel()) * (float(rate) - self.success_rate)
        self.succeeded[env_ids] = False


class SuccessBonus(SuccessTracker):
    """One while ``condition`` holds. Logs the share of finished episodes in which it held at least once."""

    def __call__(self, env, condition, params):
        reached = condition(env, **params) > 0.5
        self.succeeded |= reached
        return reached.float()


class PenaltiesBySuccess(ManagerTermBase):
    """Move reward weights from their initial to their final values as the success rate grows."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._initial = {name: env.reward_manager.get_term_cfg(name).weight for name in cfg.params["final_weights"]}

    def __call__(self, env, env_ids, final_weights, success_term="success", full_at=0.5):
        rate = env.reward_manager.get_term_cfg(success_term).func.success_rate
        progress = min(rate / full_at, 1.0)
        for name, final in final_weights.items():
            term = env.reward_manager.get_term_cfg(name)
            term.weight = self._initial[name] + progress * (final - self._initial[name])
            env.reward_manager.set_term_cfg(name, term)
        return progress


def on_newton(env):
    """Whether the environment runs on Newton."""
    from isaaclab_newton.physics import NewtonCfg

    return isinstance(env.sim.cfg.physics, NewtonCfg)


def newton_joint_vel_limits(env, soft_ratio, asset_cfg=SceneEntityCfg("robot")):
    """Isaac Lab's ``joint_vel_limits`` on Newton, zero on PhysX."""
    from isaaclab.envs import mdp

    if not on_newton(env):
        return torch.zeros(env.num_envs, device=env.device)
    return mdp.joint_vel_limits(env, soft_ratio, asset_cfg)


def newton_joint_velocity_exceeded(env, factor, asset_cfg=SceneEntityCfg("robot"), count_nonfinite=True):
    """On Newton, whether a joint moves faster than ``factor`` times its velocity limit; never on PhysX.

    A speed that is not finite counts as well, unless ``count_nonfinite`` is off: a task that ends such episodes
    with :func:`nonfinite_state` leaves them to that term.
    """
    if not on_newton(env):
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    robot = env.scene[asset_cfg.name]
    velocity = robot.data.joint_vel.torch[:, asset_cfg.joint_ids]
    limit = robot.data.joint_vel_limits.torch[:, asset_cfg.joint_ids]
    finite = torch.isfinite(velocity)
    exceeded = (finite & (velocity.abs() > factor * limit)).any(dim=1)
    return exceeded | (~finite).any(dim=1) if count_nonfinite else exceeded


def nonfinite_state(env, asset_cfg=SceneEntityCfg("robot"), object_cfg=SceneEntityCfg("object")):
    """Whether the robot's joint state or the object's root state is not finite.

    On Newton the solve of a single environment can break down within one step and leave its whole state NaN, from
    a calm state and without warning; the reset clears it. Used as a time-out, this ends such an episode without
    counting it as the policy's failure.

    In the tray task the cause was a resting tray-table contact with an almost zero tangential residual: with
    elliptic friction cones, the Newton solver of MuJoCo Warp 3.12 then builds an indefinite Hessian, and its
    Cholesky factorization returns NaN.
    """
    robot, obj = env.scene[asset_cfg.name].data, env.scene[object_cfg.name].data
    bad = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    for values in (
        robot.joint_pos.torch,
        robot.joint_vel.torch,
        obj.root_pos_w.torch,
        obj.root_quat_w.torch,
        obj.root_lin_vel_w.torch,
        obj.root_ang_vel_w.torch,
    ):
        bad |= ~torch.isfinite(values).all(dim=1)
    return bad


class FiniteReward(ManagerTermBase):
    """The reward ``func(env, **params)`` with its non-finite values replaced by zero.

    In the step in which an environment's physics state goes non-finite (see :func:`nonfinite_state`), its rewards
    are computed before its reset. A single NaN reward stops the training.
    """

    def __call__(self, env, func, params):
        return torch.nan_to_num(func(env, **params), nan=0.0, posinf=0.0, neginf=0.0)


def use_finite_rewards(cfg):
    """Wrap every reward of ``cfg`` that is a plain function in :class:`FiniteReward`. Call it last: the wrapped
    term keeps its own parameters under ``params["params"]``."""
    for term in vars(cfg.rewards).values():
        if term is not None and inspect.isfunction(term.func):
            params = dict(term.params)
            # The manager fills in and resolves omitted scene entities only for the term's own function.
            for name, parameter in inspect.signature(term.func).parameters.items():
                if isinstance(parameter.default, SceneEntityCfg) and name not in params:
                    params[name] = copy.deepcopy(parameter.default)
            term.params = {"func": term.func, "params": params}
            term.func = FiniteReward


def joint_speed_penalty(joint_names, weight=-10.0):
    """On Newton, Isaac Lab's ``joint_vel_limits`` penalty on the given joints: the speed above each joint's limit,
    at most 1 rad/s per joint, costs ``weight`` per second.

    Newton does not enforce the joint velocity limits: a Newton-trained drawer policy swung its arm at up to 29 rad/s,
    against limits of 5.45 to 20.94 rad/s. PhysX does, and there the term is zero.
    """
    from isaaclab.managers import RewardTermCfg

    return RewardTermCfg(
        func=newton_joint_vel_limits,
        weight=weight,
        params={"soft_ratio": 1.0, "asset_cfg": SceneEntityCfg("robot", joint_names=list(joint_names))},
    )


# On Newton, a joint faster than this many times its velocity limit ends the episode as a failure.
JOINT_SPEED_FAILURE_FACTOR = 1.5


def use_joint_speed_limits(cfg, joint_names, failure_factor=JOINT_SPEED_FAILURE_FACTOR):
    """Hold the given joints to their velocity limits on Newton, which does not enforce them.

    Speed above a joint's limit costs as in :func:`joint_speed_penalty`. That penalty stops growing 1 rad/s above
    the limit, and Newton-trained policies went on to twice the limits of joints 3 and 4; so a joint faster than
    ``failure_factor`` times its limit also ends the episode, at a cost of 10.

    Neither applies on PhysX, which enforces the limits itself. The policies trained on PhysX before these terms
    existed stay valid, and PhysX does not end episodes for the brief excursions past the limits it allows: in a
    PhysX cube lift, about 0.4% of episodes went past 1.5 times a limit.

    Call it after the physics step and the decimation are set; a later call replaces the joints.
    """
    from isaaclab.managers import RewardTermCfg, TerminationTermCfg

    asset_cfg = SceneEntityCfg("robot", joint_names=list(joint_names))
    cfg.rewards.joint_vel_limits = joint_speed_penalty(joint_names)
    cfg.terminations.joint_speed = TerminationTermCfg(
        func=newton_joint_velocity_exceeded, params={"factor": failure_factor, "asset_cfg": asset_cfg}
    )
    cfg.rewards.joint_speed_failure = RewardTermCfg(
        func=terminated_by, params={"term_keys": ["joint_speed"]}, weight=-10.0 / (cfg.sim.dt * cfg.decimation)
    )


def set_penalty_curriculum(cfg, final_weights, success_term="success"):
    """Move the reward weights ``final_weights`` (reward term name to final weight) from their configured values to
    these as the task gets solved: penalties, and rewards a task should only seek once it is solved.

    This is the Isaac Lab 3.0 lift curriculum: each environment's difficulty rises by one after a successful episode
    and falls by one after a failed one, and the weights follow the mean difficulty from their initial to their final
    values; nothing changes below 10%. The episode outcome comes from the ``success_term`` reward. Replaces any
    curriculum terms of these rewards.
    """
    from isaaclab.envs import mdp
    from isaaclab.managers import CurriculumTermCfg as CurrTerm

    for name in final_weights:
        setattr(cfg.curriculum, name, None)
    cfg.curriculum.difficulty = CurrTerm(
        func=mdp.DifficultyScheduler,
        params={
            "init_difficulty": 0,
            "min_difficulty": 0,
            "max_difficulty": 10,
            "promotion_only": False,
            "success_term_name": success_term,
        },
    )
    for name, final in final_weights.items():
        setattr(
            cfg.curriculum,
            name + "_weight",
            CurrTerm(
                func=mdp.modify_term_cfg,
                params={
                    "address": f"rewards.{name}.weight",
                    "modify_fn": mdp.initial_final_interpolate_fn,
                    "modify_params": {
                        "initial_value": getattr(cfg.rewards, name).weight,
                        "final_value": final,
                        "difficulty_term_str": "difficulty",
                    },
                },
            ),
        )
