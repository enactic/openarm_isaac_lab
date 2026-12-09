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

"""Reset events of the reach tasks."""

import torch


def reset_held_joints(env, env_ids, asset_cfg):
    """Put the given joints back at their default positions, at rest, with their position targets there too.

    The Cell reach task holds the fingers and the lifter at their default positions: no action drives them, so the
    reset has to restore their targets as well as their state.
    """
    robot = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = slice(None)
    positions = robot.data.default_joint_pos.torch[env_ids][:, asset_cfg.joint_ids]
    velocities = torch.zeros_like(positions)
    robot.write_joint_state_to_sim(positions, velocities, joint_ids=asset_cfg.joint_ids, env_ids=env_ids)
    robot.set_joint_position_target(positions, joint_ids=asset_cfg.joint_ids, env_ids=env_ids)
