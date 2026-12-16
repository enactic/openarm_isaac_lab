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

"""Record one four-second RGB video per mounted camera while the arms move.

python scripts/examples/record_robot_cameras.py --asset v2_cell
"""

import argparse
import shutil
import subprocess
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from drive_joint_trajectory import (
    DT,
    STEPS,
    ArmTrajectory,
    create_scene,
    simulation_cfg,
)
from isaaclab.app import add_launcher_args, launch_simulation

FPS = 30
STEPS_PER_FRAME = round(1 / (DT * FPS))


def add_camera_subject(asset):
    """A colored block gives the head and wrist cameras a stationary reference."""
    from isaaclab import sim

    if asset == "v2_bimanual":
        table = sim.CuboidCfg(
            size=(0.8, 0.65, 0.04), visual_material=sim.PreviewSurfaceCfg(diffuse_color=(0.3, 0.3, 0.3))
        )
        table.func("/World/Table", table, translation=(0.50, 0, 0.38))
        block_x, surface_z = 0.50, 0.40
    else:
        from openarm_isaac_lab.tasks.manager_based.openarm_manipulation.assets.openarm_v2_cell import (
            OPEN_ARM_V2_CELL_CFG,
        )
        from openarm_isaac_lab.tasks.manager_based.openarm_manipulation.v2_tabletop import (
            CELL_TABLE_TOP,
        )

        block_x, surface_z = 0.68, OPEN_ARM_V2_CELL_CFG.init_state.pos[2] + CELL_TABLE_TOP
    block = sim.CuboidCfg(
        size=(0.07, 0.07, 0.07), visual_material=sim.PreviewSurfaceCfg(diffuse_color=(0.82, 0.12, 0.035))
    )
    block.func("/World/Block", block, translation=(block_x, 0.0, surface_z + 0.035))


def mounted_cameras(robot_prim, asset):
    from isaaclab.sensors import Camera, CameraCfg
    from pxr import UsdGeom

    channels = ["head_left", "head_right", "wrist_left", "wrist_right"]
    if asset == "v2_cell":
        channels.append("ceiling")
    cameras = {}
    for name in channels:
        relation = robot_prim.GetRelationship(f"openarm:cameras:{name}")
        targets = relation.GetTargets() if relation else []
        if len(targets) != 1 or not UsdGeom.Camera.Get(robot_prim.GetStage(), targets[0]):
            raise ValueError(f"Expected one camera for {robot_prim.GetPath()}: {name}, found {targets}")
        prim = robot_prim.GetStage().GetPrimAtPath(targets[0])
        width, height = prim.GetAttribute("openarm:defaultResolution").Get()
        cfg = CameraCfg(prim_path=str(targets[0]), spawn=None, width=width, height=height, data_types=["rgb"])
        cameras[name] = Camera(cfg)
    return cameras


@contextmanager
def mp4_writer(path, width, height):
    """Stream RGB frames to an H.264 encoder without keeping the recording in memory."""
    raw_input = ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(FPS), "-i", "pipe:0"]
    h264 = ["-c:v", "libx264", "-threads", "2", "-pix_fmt", "yuv420p", "-preset", "veryfast", "-movflags", "+faststart"]
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", *raw_input, *h264, str(path)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        try:
            yield encoder.stdin
        finally:
            encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError(f"FFmpeg could not finish {path.name}")


def record(sim, scene, cameras, destination):
    robot = scene["robot"]
    motion = ArmTrajectory(robot)
    for _ in range(8):
        sim.render()

    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination) as temporary:
        staging = Path(temporary)
        with ExitStack() as writers:
            streams = {
                name: writers.enter_context(mp4_writer(staging / f"{name}.mp4", cam.cfg.width, cam.cfg.height))
                for name, cam in cameras.items()
            }
            for step in range(1, STEPS + 1):
                if not sim.is_running():
                    raise RuntimeError("Viewer closed before the recording finished")
                motion.command(step * DT)
                robot.write_data_to_sim()
                render = step % STEPS_PER_FRAME == 0
                sim.step(render=render)
                robot.update(DT)
                if render:
                    for name, cam in cameras.items():
                        cam.update(DT * STEPS_PER_FRAME)
                        rgb = cam.data.output["rgb"].torch[0, :, :, :3].contiguous().cpu().numpy()
                        streams[name].write(rgb)
        for name in cameras:
            path = staging / f"{name}.mp4"
            path.replace(destination / path.name)
    print(f"Saved {len(cameras)} videos to {destination.resolve()}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--asset", choices=("v2_bimanual", "v2_cell"), default="v2_cell")
    parser.add_argument("--backend", choices=("physx", "newton"), default="physx")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/cameras"))
    add_launcher_args(parser)
    args = parser.parse_args()
    if shutil.which("ffmpeg") is None:
        parser.error("Install FFmpeg with the libx264 encoder to record MP4 videos")
    args.require_kit = args.enable_cameras = True

    import isaaclab.sim as sim_utils

    cfg = simulation_cfg(args.backend, args.device, render_interval=STEPS_PER_FRAME)
    with launch_simulation(cfg, args):
        sim = sim_utils.SimulationContext(cfg)
        scene = create_scene(args.asset)
        add_camera_subject(args.asset)
        robot_prim = sim_utils.get_current_stage().GetPrimAtPath(f"{scene.env_prim_paths[0]}/Robot")
        cameras = mounted_cameras(robot_prim, args.asset)
        sim.reset()
        record(sim, scene, cameras, args.output_dir / args.asset / args.backend)


if __name__ == "__main__":
    main()
