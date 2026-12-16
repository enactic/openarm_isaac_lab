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

"""Pose targets in the arm origin frame, evaluated at the massless TCP.

The V2 assets mark the arm origin with an ``arm_origin`` Xform without mass (0.697 m above ``openarm_body_link0`` on
the pedestal, at ``openarm_cell_lifter_link`` in the Cell). The simulation tracks bodies only, so the command reads
the frame's pose relative to its body from the stage, as the TCP sensors do with the grasp sites
(``site_frames``). The V1 assets have no such frame; there the origin is a body plus a fixed offset.
"""

import torch

from isaaclab.envs.mdp.commands import UniformPoseCommand, UniformPoseCommandCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import combine_frame_transforms, quat_error_magnitude


def frame_on_body(robot, frame):
    """Body name and pose (position, quaternion x, y, z, w) relative to that body of a frame of the robot asset.

    ``frame`` is a path below the robot prim to a prim without mass; its body is its closest rigid ancestor.
    """
    from pxr import UsdGeom, UsdPhysics

    import isaaclab.sim as sim_utils

    robot_path = robot.cfg.prim_path.replace("{ENV_REGEX_NS}", "/World/envs/env_.*")
    prim = sim_utils.find_first_matching_prim(robot_path + "/" + frame)
    if prim is None:
        raise ValueError(f"No prim '{frame}' below the robot at {robot_path}")
    body = prim.GetParent()
    while body.IsValid() and not body.HasAPI(UsdPhysics.RigidBodyAPI):
        body = body.GetParent()
    if not body.IsValid():
        raise ValueError(f"The frame {prim.GetPath()} is not below a rigid body")
    pose = UsdGeom.XformCache().ComputeRelativeTransform(prim, body)[0]
    quat = pose.ExtractRotationQuat()
    return body.GetName(), tuple(pose.ExtractTranslation()), (*quat.GetImaginary(), quat.GetReal())


class TcpPoseCommand(UniformPoseCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        if cfg.origin_frame:
            body_name, offset, rotation = frame_on_body(self.robot, cfg.origin_frame)
        else:
            body_name, offset, rotation = cfg.origin_body_name, cfg.origin_offset, (0.0, 0.0, 0.0, 1.0)
        self.origin_body_id = self.robot.find_bodies(body_name)[0][0]
        self.origin_offset = torch.tensor(offset, device=self.device).repeat(self.num_envs, 1)
        self.origin_rotation = torch.tensor(rotation, device=self.device).repeat(self.num_envs, 1)

    def target_pose_world(self):
        origin_p, origin_q = combine_frame_transforms(
            self.robot.data.body_pos_w.torch[:, self.origin_body_id],
            self.robot.data.body_quat_w.torch[:, self.origin_body_id],
            self.origin_offset,
            self.origin_rotation,
        )
        return combine_frame_transforms(origin_p, origin_q, self.pose_command_b[:, :3], self.pose_command_b[:, 3:])

    def tcp_pose_world(self):
        data = self._env.scene[self.cfg.sensor_name].data
        return data.target_pos_w.torch[:, self.cfg.tcp_index], data.target_quat_w.torch[:, self.cfg.tcp_index]

    def _update_command(self):
        self.pose_command_w[:, :3], self.pose_command_w[:, 3:] = self.target_pose_world()

    def _update_metrics(self):
        target_p, target_q = self.target_pose_world()
        tcp_p, tcp_q = self.tcp_pose_world()
        self.metrics["position_error"] = torch.linalg.vector_norm(target_p - tcp_p, dim=-1)
        self.metrics["orientation_error"] = quat_error_magnitude(target_q, tcp_q)

    def _debug_vis_callback(self, event):
        if not self.robot.is_initialized:
            return
        self.goal_pose_visualizer.visualize(*self.target_pose_world(), environment_ids=self._env.scene._ALL_INDICES)
        self.current_pose_visualizer.visualize(*self.tcp_pose_world(), environment_ids=self._env.scene._ALL_INDICES)


@configclass
class TcpPoseCommandCfg(UniformPoseCommandCfg):
    class_type: type = TcpPoseCommand
    origin_frame: str | None = None
    """Path below the robot prim to the origin frame in the asset, such as the V2 ``arm_origin``. When set, it
    replaces ``origin_body_name`` and ``origin_offset``."""
    origin_body_name: str = "openarm_body_link0"
    origin_offset: tuple[float, float, float] = (0.0, 0.0, 0.697)
    """The origin as a body and an offset from it, for assets without an origin frame."""
    sensor_name: str = "ee_frame"
    tcp_index: int = 0


def tcp_position_error(env, command_name):
    term = env.command_manager.get_term(command_name)
    target, _ = term.target_pose_world()
    actual, _ = term.tcp_pose_world()
    return torch.linalg.vector_norm(target - actual, dim=-1)


def tcp_position_error_tanh(env, command_name, std):
    return 1 - torch.tanh(tcp_position_error(env, command_name) / std)


def tcp_orientation_error(env, command_name):
    term = env.command_manager.get_term(command_name)
    _, target = term.target_pose_world()
    _, actual = term.tcp_pose_world()
    return quat_error_magnitude(target, actual)


def tcp_targets_reached(env, command_names, position_threshold, orientation_threshold):
    """One when every named TCP is within both thresholds of its target."""
    reached = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    for name in command_names:
        reached &= tcp_position_error(env, name) < position_threshold
        reached &= tcp_orientation_error(env, name) < orientation_threshold
    return reached.float()
