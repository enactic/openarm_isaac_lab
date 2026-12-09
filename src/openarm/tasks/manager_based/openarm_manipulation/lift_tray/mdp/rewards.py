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

import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import combine_frame_transforms, matrix_from_quat, quat_apply

from ...training_terms import sensor_body_indices
from .observations import tcp_positions_w


def handle_positions_w(env, handle_offset, object_cfg=SceneEntityCfg("object")):
    """Grasp points on the left and right handle, shaped (num_envs, 2, 3)."""
    tray = env.scene[object_cfg.name]
    x, y, z = handle_offset
    offsets = torch.tensor([[x, y, z], [x, -y, z]], device=env.device).expand(env.num_envs, -1, -1)
    quat = tray.data.root_quat_w.torch.unsqueeze(1).expand(-1, 2, -1)
    return tray.data.root_pos_w.torch.unsqueeze(1) + quat_apply(quat, offsets)


def handle_tcp_distance(env, std, handle_offset, object_cfg=SceneEntityCfg("object")):
    """Reward each gripper for reaching its own handle, averaged over the two arms."""
    distance = torch.norm(handle_positions_w(env, handle_offset, object_cfg) - tcp_positions_w(env), dim=-1)
    return (1 - torch.tanh(distance / std)).mean(dim=1)


def close_commands(env):
    """How firmly the policy asks the left and right gripper to close, from zero to one, shaped (num_envs, 2).

    A gripper closes when its output is negative. While it approaches it has to stay open, and its
    output settles well above zero; it then almost never closes by chance. This value follows the
    output smoothly, so a reward on it still has a gradient there. It is never negative: a term that
    turns negative for an open gripper at the object teaches the policy to keep away from the object.
    """
    raw = [env.action_manager.get_term(f"{side}_gripper_action").raw_actions[:, 0] for side in ("left", "right")]
    return 0.5 - 0.5 * torch.tanh(torch.stack(raw, dim=1) / 2.0)


FINGER_BODIES = [f"openarm_{side}_ee_link{i}" for side in ("left", "right") for i in (1, 2)]
PALM_BODIES = [f"openarm_{side}_ee_base_link" for side in ("left", "right")]


def tray_contact_forces(env, bodies, sensor_name):
    """Contact force of each listed body with the tray [N], from a contact sensor filtered to the tray."""
    sensor = env.scene.sensors[sensor_name]
    indices = sensor_body_indices(sensor, bodies)
    return torch.norm(sensor.data.force_matrix_w.torch[:, indices, 0], dim=-1)


def grasping_handles(env, handle_offset, std, force_scale, object_cfg=SceneEntityCfg("object")):
    """Reward each gripper for grasping its handle, averaged over the two grippers.

    Half of it pays for the command to close as the TCP arrives at the handle: random exploration almost never
    closes both grippers there. The other half pays for both fingers pressing on the tray, as the contact
    condition of the Isaac Lab lift task; ``force_scale`` [N] sets how hard a press counts as full.
    """
    distance = torch.norm(handle_positions_w(env, handle_offset, object_cfg) - tcp_positions_w(env), dim=-1)
    closing = (1 - torch.tanh(distance / std)) * close_commands(env)
    force = tray_contact_forces(env, FINGER_BODIES, "finger_contacts").view(env.num_envs, 2, 2)
    pressing = torch.tanh(force[..., 0] / force_scale) * torch.tanh(force[..., 1] / force_scale)
    return (0.5 * closing + 0.5 * pressing).mean(dim=1)


def tray_tilt(env, object_cfg=SceneEntityCfg("object")):
    """Angle between the tray normal and the vertical [rad]."""
    up = matrix_from_quat(env.scene[object_cfg.name].data.root_quat_w.torch)[:, 2, 2]
    return torch.acos(up.clamp(-1.0, 1.0))


def tray_lift(env, rest_height, lift_height, max_tilt, object_cfg=SceneEntityCfg("object")):
    """How far the tray is up, from zero on the table to one at ``lift_height`` above it, scaled down by its tilt.

    The value is min(gain / lift_height, 1) * max(0, 1 - tilt / max_tilt). It needs no grasp: lifting the tray
    level is what counts, in whatever way the two hands do it.
    """
    gain = env.scene[object_cfg.name].data.root_pos_w.torch[:, 2] - rest_height
    level = (1.0 - tray_tilt(env, object_cfg) / max_tilt).clamp(min=0.0)
    return (gain / lift_height).clamp(0.0, 1.0) * level


def goal_distance(env, command_name, robot_cfg=SceneEntityCfg("robot"), object_cfg=SceneEntityCfg("object")):
    """Distance from the object to the commanded position, which is given in the robot root frame."""
    robot = env.scene[robot_cfg.name]
    goal_b = env.command_manager.get_command(command_name)[:, :3]
    goal_w, _ = combine_frame_transforms(robot.data.root_pos_w.torch, robot.data.root_quat_w.torch, goal_b)
    return torch.norm(goal_w - env.scene[object_cfg.name].data.root_pos_w.torch, dim=1)


def tray_goal_distance(
    env,
    std,
    command_name,
    rest_height,
    lift_height,
    max_tilt,
    robot_cfg=SceneEntityCfg("robot"),
    object_cfg=SceneEntityCfg("object"),
):
    """Reward the tray for approaching the commanded position, scaled by how far it is lifted and level."""
    distance = goal_distance(env, command_name, robot_cfg, object_cfg)
    return tray_lift(env, rest_height, lift_height, max_tilt, object_cfg) * (1 - torch.tanh(distance / std))


def tray_at_goal(
    env,
    threshold,
    command_name,
    rest_height,
    lift_height,
    max_tilt,
    robot_cfg=SceneEntityCfg("robot"),
    object_cfg=SceneEntityCfg("object"),
):
    """One when the tray is at least ``lift_height`` up, tilted less than ``max_tilt`` and within ``threshold`` of the
    goal."""
    tray = env.scene[object_cfg.name]
    distance = goal_distance(env, command_name, robot_cfg, object_cfg)
    lifted = tray.data.root_pos_w.torch[:, 2] - rest_height >= lift_height
    return (lifted & (tray_tilt(env, object_cfg) < max_tilt) & (distance < threshold)).float()


def tray_contact_force_excess(env, max_force, max_excess):
    """Sum over the four fingers and the two palms of their contact force with the tray above ``max_force`` [N].

    Each body's excess is limited to ``max_excess``, so that a single contact spike does not decide the return.
    """
    forces = torch.cat(
        [
            tray_contact_forces(env, FINGER_BODIES, "finger_contacts"),
            tray_contact_forces(env, PALM_BODIES, "palm_contacts"),
        ],
        dim=1,
    )
    return (forces - max_force).clamp(0.0, max_excess).sum(dim=1)
