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

"""Drive both arms of an OpenArm V2 Cell from its head camera.

    python scripts/examples/simple_task_scene.py --backend physx
    python scripts/examples/simple_task_scene.py --backend newton

Left: W/S, A/D, R/F. Right: I/K, J/L, Y/H. The pairs move along +/− X, Y, Z.
Hold Shift for tool pitch, roll and yaw. C/X and N/M open/close the grippers.
Backspace resets the scene and Esc exits.
"""

import argparse

from isaaclab.app import add_launcher_args, launch_simulation

DT = 1 / 120
CONTROL_STEPS = 4
ROBOT = "/World/envs/env_0/Robot"
# For each axis: positive key, negative key. Rotation uses pitch, roll, yaw respectively.
KEYS = {"left": ("WS", "AD", "RF", "CX"), "right": ("IK", "JL", "YH", "NM")}


def build_scene():
    import isaaclab.sim as sim
    from isaaclab.assets import RigidObjectCfg
    from isaaclab.scene import InteractiveScene
    from isaaclab.utils import configclass
    from openarm_isaac_lab.tasks.manager_based.openarm_manipulation.assets.openarm_v2_cell import OPEN_ARM_V2_CELL_CFG
    from openarm_isaac_lab.tasks.manager_based.openarm_manipulation.assets.openarm_v2_bimanual import FINGER_OPEN
    from openarm_isaac_lab.tasks.manager_based.openarm_manipulation.reach.reach_bi_env_cfg import ReachSceneCfg
    from openarm_isaac_lab.tasks.manager_based.openarm_manipulation.v2_tabletop import CELL_TABLE_TOP

    # The Cell spawner selects the backend USD variant. For Newton it also applies the
    # finger joint stops, mimic equality and fingertip contact settings before physics starts.
    cfg = OPEN_ARM_V2_CELL_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    cfg.spawn.workstation_collisions = True
    for side, sign in (("left", 1), ("right", -1)):
        cfg.init_state.joint_pos.update(
            {
                f"openarm_{side}_joint1": -0.26 * sign,
                f"openarm_{side}_joint6": -0.6 * sign,
                f"openarm_{side}_finger_joint.*": FINGER_OPEN[side],
            }
        )
    edge = 0.04
    cube_cfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Cube",
        spawn=sim.CuboidCfg(
            size=(edge, edge, edge),
            rigid_props=sim.RigidBodyPropertiesCfg(),
            collision_props=sim.CollisionPropertiesCfg(),
            mass_props=sim.MassPropertiesCfg(mass=0.05),
            visual_material=sim.PreviewSurfaceCfg(diffuse_color=(0.84, 0.12, 0.035)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(0.53, 0.04, cfg.init_state.pos[2] + CELL_TABLE_TOP + edge / 2 + 0.008)
        ),
    )

    @configclass
    class CellSceneCfg(ReachSceneCfg):
        cube = cube_cfg

    return InteractiveScene(CellSceneCfg(num_envs=1, env_spacing=3.0, robot=cfg))


class Arm:
    """Seven named joint columns and the grasp frame on this hand."""

    def __init__(self, robot, side, stage):
        import torch
        from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
        from pxr import UsdGeom
        from openarm_isaac_lab.tasks.manager_based.openarm_manipulation.assets.openarm_v2_bimanual import (
            FINGER_OPEN,
            TCP_SITES,
        )

        self.robot = robot
        self.keys = KEYS[side]
        self.joints = [robot.joint_names.index(f"openarm_{side}_joint{i}") for i in range(1, 8)]
        self.body = robot.body_names.index(f"openarm_{side}_ee_base_link")
        self.finger = robot.joint_names.index(f"openarm_{side}_finger_joint1")
        self.finger_open = FINGER_OPEN[side]
        site = stage.GetPrimAtPath(f"{ROBOT}/{TCP_SITES[side]}")
        transform, _ = UsdGeom.XformCache().ComputeRelativeTransform(site, site.GetParent())
        quat = transform.ExtractRotationQuat()
        self.offset = torch.tensor(tuple(transform.ExtractTranslation()), device=robot.device, dtype=torch.float32)
        self.rotation = torch.tensor((*quat.GetImaginary(), quat.GetReal()), device=robot.device, dtype=torch.float32)
        ik_cfg = DifferentialIKControllerCfg(command_type="pose", ik_method="dls", ik_params={"lambda_val": 0.04})
        self.ik = DifferentialIKController(ik_cfg, num_envs=1, device=robot.device)
        self.reset()

    def pose(self):
        from isaaclab.utils.math import quat_apply, quat_mul

        link = self.robot.data.body_link_pose_w.torch[0, self.body]
        offset_w = quat_apply(link[3:], self.offset)
        return link[:3] + offset_w, quat_mul(link[3:], self.rotation), offset_w

    def reset(self):
        p, q, _ = self.pose()
        self.goal_p, self.goal_q = p.clone(), q.clone()
        self.opening = 1.0

    def command(self, held, positions):
        import torch
        from isaaclab.utils.math import quat_from_angle_axis, quat_mul

        robot = self.robot
        delta = [int(pos in held) - int(neg in held) for pos, neg in self.keys]
        dt = DT * CONTROL_STEPS
        if "LEFT_SHIFT" in held or "RIGHT_SHIFT" in held:
            axis = positions.new_tensor([delta[1], delta[0], delta[2]])
            angle = axis.norm() * (0.8 * dt)
            dq = quat_from_angle_axis(angle, axis / axis.norm().clamp_min(1))
            self.goal_q = quat_mul(self.goal_q, dq)
        else:
            self.goal_p += positions.new_tensor(delta[:3]) * (0.15 * dt)
        self.opening = min(1.0, max(0.0, self.opening + delta[3] * 2.5 * dt))
        positions[0, self.finger] = self.opening * self.finger_open

        # Shift the link-origin Jacobian to the grasp point; both pose error and Jacobian use world axes.
        p, q, offset = self.pose()
        jac = robot.data.body_link_jacobian_w.torch[0, self.body - 1][:, self.joints].clone()
        jac[:3] += torch.linalg.cross(jac[3:].T, offset.expand(7, 3)).T
        current = robot.data.joint_pos.torch[:, self.joints]
        self.ik.set_command(torch.cat((self.goal_p, self.goal_q))[None])
        desired = self.ik.compute(p[None], q[None], jac[None], current)
        lower, upper = robot.data.soft_joint_pos_limits.torch[:, self.joints].unbind(-1)
        positions[:, self.joints] = (current + (desired - current).clamp(-0.08, 0.08)).clamp(lower, upper)


def run(sim, gravity_compensation):
    import carb.input
    import omni.appwindow
    from omni.kit.viewport.utility import get_active_viewport
    import isaaclab.sim as sim_utils

    scene = build_scene()
    robot, cube = scene["robot"], scene["cube"]
    sim.reset()
    stage = sim_utils.get_current_stage()
    (head,) = stage.GetPrimAtPath(ROBOT).GetRelationship("openarm:cameras:head_left").GetTargets()
    viewport = get_active_viewport()
    viewport.camera_path = head
    held = set()
    requested = set()

    def key_event(event, *_):
        key = event.input.name
        if event.type == carb.input.KeyboardEventType.KEY_PRESS:
            held.add(key)
            if key in ("ESCAPE", "BACKSPACE"):
                requested.add(key)
        elif event.type == carb.input.KeyboardEventType.KEY_RELEASE:
            held.discard(key)
        return True

    def reset_scene():
        robot.write_joint_state_to_sim(robot.data.default_joint_pos.torch, robot.data.default_joint_vel.torch)
        robot.reset()
        cube.write_root_state_to_sim(cube.data.default_root_state.torch.clone())
        cube.reset()

    reset_scene()
    arms = [Arm(robot, side, stage) for side in KEYS]
    arm_ids = [i for arm in arms for i in arm.joints]
    inputs = carb.input.acquire_input_interface()
    keyboard = omni.appwindow.get_default_app_window().get_keyboard()
    subscription = inputs.subscribe_to_keyboard_events(keyboard, key_event)
    print(__doc__, flush=True)
    try:
        while sim.is_running() and "ESCAPE" not in requested:
            if "BACKSPACE" in requested:
                requested.clear()
                held.clear()
                reset_scene()
                for arm in arms:
                    arm.reset()
            positions = robot.data.default_joint_pos.torch.clone()
            for arm in arms:
                arm.command(held, positions)
            robot.set_joint_position_target(positions)
            for step in range(CONTROL_STEPS):
                if gravity_compensation:
                    gravity = robot.data.gravity_compensation_forces.torch[:, arm_ids]
                    robot.actuators.target_command.set_effort_index(value=gravity, joint_ids=arm_ids)
                robot.write_data_to_sim()
                sim.step(render=step == CONTROL_STEPS - 1)
                robot.update(DT)
                cube.update(DT)
    finally:
        inputs.unsubscribe_to_keyboard_events(keyboard, subscription)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backend", choices=("physx", "newton"), default="physx")
    parser.add_argument("--gravity-compensation", action=argparse.BooleanOptionalAction, default=True)
    add_launcher_args(parser)
    parser.set_defaults(visualizer=["kit"])
    args = parser.parse_args()
    if args.visualizer != ["kit"]:
        parser.error("Keyboard control requires --viz kit")
    # PhysX uses the Cell articulation's 32/1 position/velocity iterations. Newton uses
    # implicitfast, elliptic friction and two MuJoCo Warp substeps per physics step.
    import isaaclab.sim as sim_utils
    from isaaclab_physx.physics import PhysxCfg
    from openarm_isaac_lab.tasks.manager_based.openarm_manipulation.physics import manipulation_newton_mjwarp_cfg

    physics = PhysxCfg() if args.backend == "physx" else manipulation_newton_mjwarp_cfg(num_substeps=2)
    cfg = sim_utils.SimulationCfg(dt=DT, device=args.device, physics=physics, render_interval=CONTROL_STEPS)
    with launch_simulation(cfg, args):
        run(sim_utils.SimulationContext(cfg), args.gravity_compensation)


if __name__ == "__main__":
    main()
