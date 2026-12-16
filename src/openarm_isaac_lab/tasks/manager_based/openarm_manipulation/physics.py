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

"""Physics choices shared by the OpenArm manager-based tasks."""

from isaaclab.utils import configclass
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
from isaaclab_physx.physics import PhysxCfg

from isaaclab_tasks.utils import PresetCfg


def newton_mjwarp_cfg(num_substeps=2, nconmax=None, njmax=300):
    """Newton with the MuJoCo Warp solver settings of the OpenArm assets, split into ``num_substeps`` substeps.

    ``nconmax`` and ``njmax`` size the contact and constraint buffers per environment; Isaac Lab sizes the contact
    buffer itself by default (None) and gives 300 constraint rows.
    """
    return NewtonCfg(
        solver_cfg=MJWarpSolverCfg(
            integrator="implicitfast", cone="elliptic", impratio=10.0, nconmax=nconmax, njmax=njmax
        ),
        num_substeps=num_substeps,
    )


# Contact and constraint buffers per environment for the tasks that handle objects. With the default size, a
# trained two-arm cube lift policy needed 49 contacts per environment: MuJoCo Warp dropped the rest, in the
# environments with the highest indices, and there the cube fell through the table after every reset. An elliptic
# cone takes one constraint row per contact dimension, up to 6.
MANIPULATION_NCONMAX = 128
MANIPULATION_NJMAX = 6 * MANIPULATION_NCONMAX


def manipulation_newton_mjwarp_cfg(num_substeps=2):
    """:func:`newton_mjwarp_cfg` with the buffers of the tasks that handle objects."""
    return newton_mjwarp_cfg(num_substeps, nconmax=MANIPULATION_NCONMAX, njmax=MANIPULATION_NJMAX)


@configclass
class OpenArmPhysicsCfg(PresetCfg):
    isaacsim_physx: PhysxCfg = PhysxCfg()
    # Integrator, friction cone and impratio of the asset's MuJoCo configuration. The default explicit
    # integrator lets the lightly loaded V2 wrist drives oscillate at steps above about 4 ms. Even with the implicit
    # integrator, the V2 wrist joint6 (kp 30, kd 1.05, light hand) at its joint limit can run away to enormous speeds
    # at a 1/120 s physics step; two substeps (about 4.2 ms) removed every such event in V2 Bi reach.
    newton_mjwarp: NewtonCfg = newton_mjwarp_cfg(num_substeps=2)
    default: PhysxCfg = isaacsim_physx
