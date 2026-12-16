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

"""A tray with an upright handle wall on each side, spawned as one rigid body."""

import isaaclab.sim as sim_utils
from isaaclab.sim.utils import clone
from isaaclab.utils import configclass


@clone
def spawn_tray(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """Spawn the base plate as a cuboid and add the two handle walls to the same body."""
    # These modules load USD, which must not happen before the simulation app starts.
    from isaaclab.sim import schemas
    from isaaclab.sim.spawners.shapes.shapes import spawn_geom_from_prim_type
    from isaaclab.sim.spawners.utils import apply_schema_props
    from isaaclab.sim.utils import bind_visual_material, create_prim

    prim = spawn_geom_from_prim_type(prim_path, cfg, "Cube", {"size": 1.0}, translation, orientation, cfg.size)
    height = cfg.size[2] / 2 + cfg.handle_size[2] / 2
    for name, side in [("left_handle", 1.0), ("right_handle", -1.0)]:
        path = f"{prim_path}/geometry/{name}"
        create_prim(
            path,
            "Cube",
            translation=(0.0, side * cfg.handle_y, height),
            scale=cfg.handle_size,
            attributes={"size": 1.0},
        )
        apply_schema_props(
            cfg.collision_props, path, schemas.apply_collision_properties, schemas.define_collision_properties, None
        )
        if cfg.visual_material is not None:
            bind_visual_material(path, f"{prim_path}/geometry/{cfg.visual_material_path}")
    return prim


@configclass
class TrayCfg(sim_utils.CuboidCfg):
    """``size`` is the base plate. The origin of the tray is the center of the plate."""

    func = spawn_tray
    size: tuple[float, float, float] = (0.20, 0.312, 0.01)
    handle_size: tuple[float, float, float] = (0.16, 0.008, 0.04)
    handle_y: float = 0.15
    """Distance of each handle wall from the centerline of the tray."""
