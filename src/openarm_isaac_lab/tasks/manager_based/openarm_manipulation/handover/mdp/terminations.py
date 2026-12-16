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

"""The rule of the handover: once off the table, the ball stays in the hands."""

import torch

from isaaclab.managers import ManagerTermBase, SceneEntityCfg

from ...training_terms import partner_contact
from .rewards import _holds


class ball_rules(ManagerTermBase):
    """End the episode when the ball breaks the rule of the handover.

    The ball starts on the table. It counts as lifted once its centre has been more than ``air_margin`` above its
    resting height ``rest_height``. The episode ends when:

    - the ball touches a filter partner of ``structure_sensor_cfg`` (the Cell enclosure), at any time;
    - a lifted ball presses on the table (``table_sensor_cfg``, the tabletop and its ramps) harder than ``table_force``
      [N], until the end of the episode: it was dropped, thrown onto the table or put back down;
    - the right gripper holds the ball while the ball presses on the table: the right hand may not pick it up there.

    The force of the ball-table contact pair is read, not whether the pair exists: PhysX creates contact pairs before
    the shapes touch. Reward terms read :attr:`lifted` through :func:`~.rewards.ball_lifted`.

    Logs, over the finished episodes, the share in which the ball was lifted and the share in which the right gripper
    held it off the table.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        n, device = env.num_envs, env.device
        self.lifted = torch.zeros(n, dtype=torch.bool, device=device)
        self._taken = torch.zeros(n, dtype=torch.bool, device=device)
        self._broken = torch.zeros(n, dtype=torch.bool, device=device)
        self._updated_at = -1

    def reset(self, env_ids=None):
        if env_ids is None:
            env_ids = slice(None)
        lifted, taken = self.lifted[env_ids], self._taken[env_ids]
        if lifted.numel() > 0 and self._updated_at >= 0:
            log = self._env.extras.setdefault("log", {})
            log["Metrics/ball_lifted"] = lifted.float().mean()
            log["Metrics/right_took_ball"] = taken.float().mean()
        for buffer in (self.lifted, self._taken, self._broken):
            buffer[env_ids] = False

    def update(self, env):
        """Advance the rule by the current step, once per step whichever term asks first."""
        if self._updated_at == env.common_step_counter:
            return
        self._updated_at = env.common_step_counter
        p = {"air_margin": 0.02, "object_cfg": SceneEntityCfg("object"), **self.cfg.params}
        height = env.scene[p["object_cfg"].name].data.root_pos_w.torch[:, 2]
        on_table = partner_contact(env, p["table_force"], p["table_sensor_cfg"])
        structure = partner_contact(env, 0.0, p["structure_sensor_cfg"])
        right_holds = _holds(env, "right_tcp", p["grasp_distance"], p["min_closure"], p["max_closure"], p["object_cfg"])
        # A ball lifted in an earlier step only: the physics steps of the step that lifts it off still press.
        self._broken = structure | (self.lifted & on_table) | (right_holds & on_table)
        self.lifted |= height > p["rest_height"] + p["air_margin"]
        self._taken |= right_holds & ~on_table

    def __call__(
        self,
        env,
        rest_height,
        table_sensor_cfg,
        structure_sensor_cfg,
        table_force,
        grasp_distance,
        min_closure,
        max_closure,
        air_margin=0.02,
        object_cfg=SceneEntityCfg("object"),
    ):
        self.update(env)
        return self._broken
