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

"""Object goal commands for the lift tasks."""

import torch

from isaaclab.envs.mdp.commands import UniformPoseCommand, UniformPoseCommandCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import subtract_frame_transforms


class SameSideUniformPoseCommand(UniformPoseCommand):
    """Uniform goal poses whose lateral position lies on the side of the robot's midplane where the object is.

    The sampled ``pos_y`` range gives the distance from the midplane; its sign follows the object's position in the
    robot root frame when the goal is sampled, after the reset events have placed the object.
    """

    cfg: "SameSideUniformPoseCommandCfg"

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        robot = self.robot.data
        object_w = self._env.scene[self.cfg.object_name].data.root_pos_w.torch[env_ids]
        object_b, _ = subtract_frame_transforms(
            robot.root_pos_w.torch[env_ids], robot.root_quat_w.torch[env_ids], object_w
        )
        side = torch.where(object_b[:, 1] < 0.0, -1.0, 1.0)
        self.pose_command_b[env_ids, 1] = side * self.pose_command_b[env_ids, 1].abs()


@configclass
class SameSideUniformPoseCommandCfg(UniformPoseCommandCfg):
    class_type: type = SameSideUniformPoseCommand
    object_name: str = "object"
