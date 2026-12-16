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

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import RewardTermCfg, SceneEntityCfg
from isaaclab.utils.math import matrix_from_quat

from openarm_isaac_lab.tasks.manager_based.openarm_manipulation.training_terms import SuccessTracker

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def approach_ee_handle(env: ManagerBasedRLEnv, threshold: float) -> torch.Tensor:
    r"""Reward the robot for reaching the drawer handle using inverse-square law.

    It uses a piecewise function to reward the robot for reaching the handle.

    .. math::

        reward = \begin{cases}
            2 * (1 / (1 + distance^2))^2 & \text{if } distance \leq threshold \\
            (1 / (1 + distance^2))^2 & \text{otherwise}
        \end{cases}

    """
    ee_tcp_pos = env.scene["ee_frame"].data.target_pos_w.torch[..., 0, :]
    handle_pos = env.scene["cabinet_frame"].data.target_pos_w.torch[..., 0, :]

    # Compute the distance of the end-effector to the handle
    distance = torch.norm(handle_pos - ee_tcp_pos, dim=-1, p=2)

    # Reward the robot for reaching the handle
    reward = 1.0 / (1.0 + distance**2)
    reward = torch.pow(reward, 2)
    return torch.where(distance <= threshold, 2 * reward, reward)


def align_grasp_frame_handle(env: ManagerBasedRLEnv, approach_axis: int, up_axis_sign: float) -> torch.Tensor:
    r"""Reward for facing the drawer with the gripper straddling the handle, the first fingertip above it.

    The handle frame of the scene is rotated by the offset of ``cabinet_frame``: its x axis runs along the
    handle bar, its y axis points up and its z axis into the drawer. That is the pose of a gripper that
    straddles the handle. The alignment term of Isaac Lab compares the gripper z axis with the handle -x axis
    and the gripper x axis with the handle -y axis, which only fits the handle body without that rotation:
    with this frame it scores the straddling pose zero and peaks for a gripper turned sideways with its fingers
    in front of and behind the bar. The Franka task and the OpenArm task in Isaac Lab contrib have had this
    since Isaac Lab PR #44. Here the axes are compared with the handle frame as it is:

    .. math::

        reward = 0.5 * (\operatorname{sign}(a) a^2 + \operatorname{sign}(b) b^2)

    where :math:`a` is the dot product of the gripper axis ``approach_axis`` with the handle z axis, and
    :math:`b` is ``up_axis_sign`` times the dot product of the gripper y axis with the handle y axis.
    For the V1 TCP frame the gripper approaches along z and its y axis points from the right finger to the left
    one (``approach_axis=2``, ``up_axis_sign=1``), so with the left finger above the handle the TCP frame equals
    the handle frame. The grasp frame of the V2 assets approaches along x and its y axis points from the first
    fingertip to the second (``approach_axis=0``, ``up_axis_sign=-1``).
    """
    ee_tcp_rot_mat = matrix_from_quat(env.scene["ee_frame"].data.target_quat_w.torch[..., 0, :])
    handle_mat = matrix_from_quat(env.scene["cabinet_frame"].data.target_quat_w.torch[..., 0, :])

    a = torch.sum(ee_tcp_rot_mat[..., approach_axis] * handle_mat[..., 2], dim=-1)
    b = up_axis_sign * torch.sum(ee_tcp_rot_mat[..., 1] * handle_mat[..., 1], dim=-1)
    return 0.5 * (torch.sign(a) * a**2 + torch.sign(b) * b**2)


def align_grasp_around_handle(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Bonus for correct hand orientation around the handle.

    The correct hand orientation is when the left finger is above the handle and the right finger is below the handle.
    """
    # Target object position: (num_envs, 3)
    handle_pos = env.scene["cabinet_frame"].data.target_pos_w.torch[..., 0, :]
    # Fingertips position: (num_envs, n_fingertips, 3)
    ee_fingertips_w = env.scene["ee_frame"].data.target_pos_w.torch[..., 1:, :]
    lfinger_pos = ee_fingertips_w[..., 0, :]
    rfinger_pos = ee_fingertips_w[..., 1, :]

    # bonus if left finger is above the drawer handle and right below
    return ((rfinger_pos[:, 2] < handle_pos[:, 2]) & (lfinger_pos[:, 2] > handle_pos[:, 2])).float()


def approach_gripper_handle(env: ManagerBasedRLEnv, offset: float = 0.04) -> torch.Tensor:
    """Reward the robot's gripper reaching the drawer handle with the right pose.

    This function returns the distance of fingertips to the handle when the fingers are in a grasping orientation
    (i.e., the left finger is above the handle and the right finger is below the handle). Otherwise, it returns zero.
    """
    # Target object position: (num_envs, 3)
    handle_pos = env.scene["cabinet_frame"].data.target_pos_w.torch[..., 0, :]
    # Fingertips position: (num_envs, n_fingertips, 3)
    ee_fingertips_w = env.scene["ee_frame"].data.target_pos_w.torch[..., 1:, :]
    lfinger_pos = ee_fingertips_w[..., 0, :]
    rfinger_pos = ee_fingertips_w[..., 1, :]

    # Compute the distance of each finger from the handle
    lfinger_dist = torch.abs(lfinger_pos[:, 2] - handle_pos[:, 2])
    rfinger_dist = torch.abs(rfinger_pos[:, 2] - handle_pos[:, 2])

    # Check if hand is in a graspable pose
    is_graspable = (rfinger_pos[:, 2] < handle_pos[:, 2]) & (lfinger_pos[:, 2] > handle_pos[:, 2])

    return is_graspable * ((offset - lfinger_dist) + (offset - rfinger_dist))


def grasp_handle(
    env: ManagerBasedRLEnv, threshold: float, open_joint_pos: float, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
    """Reward for closing the fingers when being close to the handle.

    The :attr:`threshold` is the distance from the handle at which the fingers should be closed.
    The :attr:`open_joint_pos` is the joint position when the fingers are open.

    Note:
        It is assumed that zero joint position corresponds to the fingers being closed.
    """
    ee_tcp_pos = env.scene["ee_frame"].data.target_pos_w.torch[..., 0, :]
    handle_pos = env.scene["cabinet_frame"].data.target_pos_w.torch[..., 0, :]
    gripper_joint_pos = env.scene[asset_cfg.name].data.joint_pos.torch[:, asset_cfg.joint_ids]

    distance = torch.norm(handle_pos - ee_tcp_pos, dim=-1, p=2)
    is_close = distance <= threshold

    return is_close * torch.sum(open_joint_pos - gripper_joint_pos, dim=-1)


class open_drawer_bonus(SuccessTracker):
    """Bonus for opening the drawer given by the joint position of the drawer.

    The bonus is given when the drawer is open. If the grasp is around the handle, the bonus is doubled.

    As in Isaac Lab 3.0, the term also records success, a drawer opened further than ``success_threshold``,
    and how far the drawer was opened in the episode, and logs ``Metrics/success_rate`` and
    ``Metrics/drawer_pos`` on reset. A separate term with zero weight would never run.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.best_drawer_pos = torch.zeros(env.num_envs, device=env.device)

    def reset(self, env_ids=None):
        if env_ids is None:
            env_ids = slice(None)
        finished = self.best_drawer_pos[env_ids]
        if finished.numel() > 0:
            self._env.extras.setdefault("log", {})["Metrics/drawer_pos"] = finished.mean()
        self.best_drawer_pos[env_ids] = 0.0
        super().reset(env_ids)

    def __call__(self, env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, success_threshold: float) -> torch.Tensor:
        drawer_pos = env.scene[asset_cfg.name].data.joint_pos.torch[:, asset_cfg.joint_ids[0]]
        self.succeeded |= drawer_pos > success_threshold
        self.best_drawer_pos = torch.maximum(self.best_drawer_pos, drawer_pos)
        return (align_grasp_around_handle(env) + 1.0) * drawer_pos


def multi_stage_open_drawer(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Multi-stage bonus for opening the drawer.

    Depending on the drawer's position, the reward is given in three stages: easy, medium, and hard.
    This helps the agent to learn to open the drawer in a controlled manner.
    """
    drawer_pos = env.scene[asset_cfg.name].data.joint_pos.torch[:, asset_cfg.joint_ids[0]]
    is_graspable = align_grasp_around_handle(env)

    open_easy = (drawer_pos > 0.01) * 0.5
    open_medium = (drawer_pos > 0.2) * is_graspable
    open_hard = (drawer_pos > 0.3) * is_graspable

    return open_easy + open_medium + open_hard
