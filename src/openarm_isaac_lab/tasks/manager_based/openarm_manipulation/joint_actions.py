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

"""Joint position drives with optional gravity feedforward, target smoothing, target speed limits or relative
targets."""

import torch

from isaaclab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
from isaaclab.utils import configclass


class GravityCompensatedJointPositionAction(JointPositionAction):
    cfg: "GravityCompensatedJointPositionActionCfg"

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        if cfg.incremental:
            # Relative targets ignore the default pose, as Isaac Lab's relative joint position action does.
            self._offset = 0.0
        self._previous_targets = torch.zeros_like(self.processed_actions)
        # With max_speed_ratio, the targets sent to the drives, moved toward the policy's by physics step.
        self._applied_targets = torch.zeros_like(self.processed_actions)

    def reset(self, env_ids=None):
        if env_ids is None:
            env_ids = slice(None)
        super().reset(env_ids)
        env_index = env_ids
        if isinstance(env_ids, torch.Tensor) and not isinstance(self._joint_ids, slice):
            env_index = env_ids[:, None]
        current = self._asset.data.joint_pos.torch[env_index, self._joint_ids]
        self._previous_targets[env_ids] = current
        self._applied_targets[env_ids] = current

    def process_actions(self, actions):
        super().process_actions(actions)
        if self.cfg.alpha < 1.0 and not self.cfg.incremental:
            targets = self.cfg.alpha * self._processed_actions + (1.0 - self.cfg.alpha) * self._previous_targets
            limits = self._asset.data.soft_joint_pos_limits.torch[:, self._joint_ids]
            self._processed_actions[:] = torch.clamp(targets, limits[..., 0], limits[..., 1])
            self._previous_targets[:] = self._processed_actions

    def apply_actions(self):
        if self.cfg.incremental:
            targets = self.processed_actions + self._asset.data.joint_pos.torch[:, self._joint_ids]
            self._asset.set_joint_position_target_index(target=targets, joint_ids=self._joint_ids)
        elif self.cfg.max_speed_ratio is not None:
            # Called once per physics step: each target moves at most its joint's velocity limit times the ratio.
            limits = self._asset.data.joint_vel_limits.torch[:, self._joint_ids]
            max_step = self.cfg.max_speed_ratio * limits * self._env.physics_dt
            step = torch.maximum(torch.minimum(self.processed_actions - self._applied_targets, max_step), -max_step)
            self._applied_targets += step
            self._asset.set_joint_position_target_index(target=self._applied_targets, joint_ids=self._joint_ids)
        else:
            super().apply_actions()
        if self.cfg.gravity_compensation:
            gravity = self._asset.data.gravity_compensation_forces.torch
            if not self._asset.is_fixed_base:
                gravity = gravity[:, 6:]
            effort = gravity[:, self._joint_ids]
        else:
            effort = torch.zeros_like(self.processed_actions)
        self._asset.actuators.target_command.set_effort_index(value=effort, joint_ids=self._joint_ids)


@configclass
class GravityCompensatedJointPositionActionCfg(JointPositionActionCfg):
    class_type: type = GravityCompensatedJointPositionAction
    gravity_compensation: bool = False
    incremental: bool = False
    """Add the scaled action to the current joint positions, as Isaac Lab's relative joint position action does,
    instead of to the default pose. The smoothing below is then not applied. With a zero action the drive holds no
    position against gravity, so pair it with ``gravity_compensation`` or let the policy hold the arm itself.
    """
    alpha: float = 1.0
    """Weight of the new target in the moving average of the joint targets, in (0, 1].

    One applies each target directly. Smaller values smooth the targets, which are then also kept
    inside the soft joint limits.
    """
    max_speed_ratio: float | None = None
    """Move the targets sent to the drives toward the policy's targets, physics step by physics step, no faster than
    this share of each joint's velocity limit, as a robot controller interpolating between policy commands does.
    None, the default, sends the policy's targets directly. Not applied to ``incremental`` targets.

    PhysX holds the joints to their velocity limits and Newton does not (MuJoCo has no joint velocity limits): a
    handover policy trained on either failed completely on the other. With the targets moving no faster than the
    limits, both get the same commands. Only the ball handover uses it so far.
    """
