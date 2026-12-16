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

"""Follow a shoulder, elbow and wrist trajectory in an OpenArm articulation.

python scripts/examples/drive_joint_trajectory.py --asset v2_cell --backend physx --cell-front
python scripts/examples/drive_joint_trajectory.py --backend newton --no-gravity-compensation
"""

import argparse
import math
from contextlib import ExitStack

from isaaclab.app import add_launcher_args, launch_simulation

DT = 1 / 120
STEPS = 480
ASSETS = ("v1_single", "v1_bimanual", "v2_bimanual", "v2_cell")


def simulation_cfg(backend, device, render_interval):
    from isaaclab import sim
    from isaaclab_physx.physics import PhysxCfg

    from openarm_isaac_lab.tasks.manager_based.openarm_manipulation.physics import (
        manipulation_newton_mjwarp_cfg,
    )

    physics = PhysxCfg() if backend == "physx" else manipulation_newton_mjwarp_cfg()
    return sim.SimulationCfg(dt=DT, device=device, render_interval=render_interval, physics=physics)


def create_scene(asset):
    from isaaclab.scene import InteractiveScene

    from openarm_isaac_lab.tasks.manager_based.openarm_manipulation.assets.openarm_v1_bimanual import (
        OPEN_ARM_CFG as OPEN_ARM_V1_BIMANUAL_CFG,
    )
    from openarm_isaac_lab.tasks.manager_based.openarm_manipulation.assets.openarm_v1_unimanual import (
        OPEN_ARM_CFG,
    )
    from openarm_isaac_lab.tasks.manager_based.openarm_manipulation.assets.openarm_v2_bimanual import (
        FINGER_OPEN,
        OPEN_ARM_V2_BIMANUAL_CFG,
    )
    from openarm_isaac_lab.tasks.manager_based.openarm_manipulation.assets.openarm_v2_cell import (
        OPEN_ARM_V2_CELL_CFG,
    )

    from openarm_isaac_lab.tasks.manager_based.openarm_manipulation.reach.reach_bi_env_cfg import (
        ReachSceneCfg as BimanualReachSceneCfg,
    )
    from openarm_isaac_lab.tasks.manager_based.openarm_manipulation.reach.reach_env_cfg import (
        ReachSceneCfg as SingleArmReachSceneCfg,
    )

    models = {
        "v1_single": OPEN_ARM_CFG,
        "v1_bimanual": OPEN_ARM_V1_BIMANUAL_CFG,
        "v2_bimanual": OPEN_ARM_V2_BIMANUAL_CFG,
        "v2_cell": OPEN_ARM_V2_CELL_CFG,
    }

    cfg = models[asset].copy()
    cfg.prim_path = "{ENV_REGEX_NS}/Robot"
    if asset.startswith("v2_"):
        # Start with open grippers and the wrist cameras angled toward the table.
        for side, sign in (("left", 1), ("right", -1)):
            cfg.init_state.joint_pos.update(
                {
                    f"openarm_{side}_joint1": -0.46 * sign,
                    f"openarm_{side}_joint4": 1.29,
                    f"openarm_{side}_joint6": -0.73 * sign,
                    f"openarm_{side}_joint7": -0.16 * sign,
                    f"openarm_{side}_finger_joint.*": FINGER_OPEN[side],
                }
            )

    if asset == "v1_single":
        # Use the single-arm mounting height and leave the trajectory's workspace clear.
        scene_cfg = SingleArmReachSceneCfg(num_envs=1, env_spacing=3.0, robot=cfg, table=None)
    else:
        scene_cfg = BimanualReachSceneCfg(num_envs=1, env_spacing=3.0, robot=cfg)
    return InteractiveScene(scene_cfg)


class ArmTrajectory:
    """A smooth four-second excursion starting and ending at the asset's initial pose."""

    def __init__(self, robot):
        self.robot = robot
        self.ids, names = robot.find_joints("openarm_(left_|right_)?joint[1-7]")
        home = robot.data.default_joint_pos.torch
        self.home = home[:, self.ids].clone()
        offset = self.home.new_zeros(self.home.shape)
        for i, name in enumerate(names):
            sign = 1 if "_left_" in name else -1
            joint = name.rsplit("_", 1)[-1]
            offset[:, i] = {"joint1": 0.20 * sign, "joint4": 0.30, "joint6": 0.13 * sign}.get(joint, 0.0)
        lower, upper = robot.data.soft_joint_pos_limits.torch[:, self.ids].unbind(-1)
        self.offset = (self.home + offset).clamp(lower, upper) - self.home
        self.elbow = next(i for i, name in enumerate(names) if name in ("openarm_joint4", "openarm_left_joint4"))
        self.elbow_name = names[self.elbow]
        robot.write_joint_position_to_sim_index(position=home)
        robot.write_joint_velocity_to_sim_index(velocity=robot.data.default_joint_vel.torch)
        robot.reset()
        # Hold the initial gripper and lifter positions while the arms move.
        robot.actuators.target_command.set_position_index(value=home)

    def command(self, time_s, gravity_compensation=True):
        # Hold for half a second at either end. A cosine gives zero velocity at both turns.
        phase = min(1.0, max(0.0, (time_s - 0.5) / 3.0))
        target = self.home + (0.5 - 0.5 * math.cos(math.tau * phase)) * self.offset
        command = self.robot.actuators.target_command
        command.set_position_index(value=target, joint_ids=self.ids)
        if gravity_compensation:
            gravity = self.robot.data.gravity_compensation_forces.torch[:, self.ids]
        else:
            gravity = target.new_zeros(target.shape)
        command.set_effort_index(value=gravity, joint_ids=self.ids)
        return target


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--asset", choices=ASSETS, default="v2_bimanual")
    parser.add_argument("--backend", choices=("physx", "newton"), default="physx")
    parser.add_argument("--gravity-compensation", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--cell-front", action="store_true", help="Open the Cell front operator view in Kit")
    add_launcher_args(parser)
    parser.set_defaults(visualizer=["kit"])
    args = parser.parse_args()
    if args.cell_front and (args.asset != "v2_cell" or "kit" not in args.visualizer):
        parser.error("--cell-front requires --asset v2_cell and the Kit viewer (--viz kit)")
    args.require_kit = True

    from isaaclab import sim

    cfg = simulation_cfg(args.backend, args.device, render_interval=4)
    with launch_simulation(cfg, args), ExitStack() as cleanup:
        world = sim.SimulationContext(cfg)
        scene = create_scene(args.asset)
        if args.asset == "v2_cell":
            world.set_camera_view((-1.3, 0.65, 1.8), (0.45, 0.0, 1.18))
        else:
            world.set_camera_view((1.6, -1.4, 1.35), (0.25, 0.0, 0.55))
        world.reset()
        robot = scene["robot"]
        motion = ArmTrajectory(robot)
        if args.cell_front:
            from omni.kit.viewport.utility import get_active_viewport

            from openarm_isaac_lab.tasks.manager_based.openarm_manipulation.cell_front_view import (
                close_cell_front,
                show_cell_front,
            )

            viewport = get_active_viewport()
            if viewport is None:
                raise RuntimeError("The Cell front view requires an active Kit viewport")
            robot_prim = scene.stage.GetPrimAtPath(f"{scene.env_prim_paths[0]}/Robot")
            show_cell_front(viewport, robot_prim)
            cleanup.callback(close_cell_front)
        for step in range(1, STEPS + 1):
            if not world.is_running():
                break
            target = motion.command(step * DT, args.gravity_compensation)
            robot.write_data_to_sim()
            world.step(render=step % 4 == 0)
            robot.update(DT)
            if step in (1, STEPS // 2, STEPS):
                actual = robot.data.joint_pos.torch[:, motion.ids]
                print(
                    f"{step * DT:.2f} s  {motion.elbow_name}  target {target[0, motion.elbow]:.3f} rad  "
                    f"measured {actual[0, motion.elbow]:.3f} rad",
                    flush=True,
                )


if __name__ == "__main__":
    main()
