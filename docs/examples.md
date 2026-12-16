# Simulation examples

Activate your [Isaac Lab environment](../README.md#installation) and run these commands from the repository root. For joint commands from an external ROS node, use the [ROS 2 joint control guide](ros2.md).

## Preview the assets

Open a robot in the Isaac Sim viewer with the default gray grid. Choose `v1_single`, `v1_bimanual`, `v2_bimanual` or `v2_cell`, or use `--usd path/to/scene.usd` to view a local file.

```bash
python scripts/preview/preview_usd.py --asset v2_bimanual
python scripts/preview/preview_usd.py --asset v2_cell --cell-front
```

In the [PhysX asset viewer](../scripts/preview/preview_usd.py), add `--collisions` to see mesh, box and sphere colliders in gray, or `--inspector` to move the joints with the PhysX Inspector.

## Cell front view

The default Cell view looks in from the rear. With `--cell-front`, a separate operator window looks from `(2.1, -0.5, 1.75)` toward `(0.35, 0, 1.2)` in metres relative to the selected environment, hiding the front, left and right panels for that window. The frame, tabletop and objects stay visible. The mounted cameras keep their view of the solid enclosure. Add `--collisions` in the standalone preview to inspect the gray collision shapes from this angle.

To add that window to an Isaac Lab script, call the same helper after resetting your Cell scene.

```python
from omni.kit.viewport.utility import get_active_viewport
from openarm_isaac_lab.tasks.manager_based.openarm_manipulation.cell_front_view import close_cell_front, show_cell_front

robot_prim = scene.stage.GetPrimAtPath(f"{scene.env_prim_paths[0]}/Robot")
show_cell_front(get_active_viewport(), robot_prim)
try:
    while sim.is_running():
        scene.write_data_to_sim()
        sim.step()
        scene.update(sim.get_physics_dt())
finally:
    close_cell_front()
```

## Joint trajectory

The trajectory, camera recording and keyboard task examples use the Reach training ground and dome light. The ground is 1.05 m below the mount for the V1 single arm and at world height zero for the dual-arm models and Cell.

Select any of the four robots with `--asset`. The arms move through a four-second trajectory and return to their starting pose. The script resolves joints by name and prints target and measured elbow angles at the start, midpoint and end. The viewer opens by default. Use `--viz none` for a terminal-only run. [Trajectory example](../scripts/examples/drive_joint_trajectory.py)

To compare tracking with and without gravity feedforward, use the same asset and backend for both runs.

```bash
python scripts/examples/drive_joint_trajectory.py --asset v2_bimanual --backend physx
python scripts/examples/drive_joint_trajectory.py --asset v2_bimanual --backend physx --no-gravity-compensation
```

For the Cell, add `--cell-front` to watch the trajectory in the [operator window](#cell-front-view). The example below uses Newton.

```bash
python scripts/examples/drive_joint_trajectory.py --asset v2_cell --backend newton --cell-front
```

## Mounted camera videos

Record the same arm motion from the robot’s mounted cameras. The V2 pedestal records four channels (stereo head and two wrists). The Cell adds a fifth, the ceiling camera. Each channel produces its own four-second, 30 fps H.264 video at the resolution specified by the asset. Install FFmpeg with the `libx264` encoder and put `ffmpeg` on your PATH. [Camera recording example](../scripts/examples/record_robot_cameras.py)

```bash
python scripts/examples/record_robot_cameras.py --asset v2_cell --backend physx
python scripts/examples/record_robot_cameras.py --asset v2_bimanual --backend newton
```

Videos are written under `outputs/cameras/<asset>/<backend>/`, e.g. `head_left.mp4` and `wrist_right.mp4`. Use `--output-dir` to choose another parent directory. Recording runs without a window by default. Inside the example, `cam.data.output["rgb"].torch[0, :, :, :3]` is the current RGB frame from one mounted camera.

## Indoor scene

Build a room from USD primitives, assign materials and light it with a dome and two ceiling lights. Use `--cell-light` to set the intensity of the LEDs inside the workstation. The `--iso`, `--shutter` (seconds) and `--f-number` options set the observer camera’s exposure. [Indoor scene example](../scripts/examples/build_indoor_scene.py)

```bash
python scripts/examples/build_indoor_scene.py --iso 800 --shutter 0.02 --f-number 5
```

## Keyboard task scene

Use the Cell’s left head camera to guide either gripper to a 4 cm cube on the workstation. Both physics backends use the same keyboard controls. [Keyboard task example](../scripts/examples/simple_task_scene.py)

```bash
python scripts/examples/simple_task_scene.py --backend physx
python scripts/examples/simple_task_scene.py --backend newton
```

| Motion | Left arm | Right arm |
|---|---|---|
| Forward / back | W / S | I / K |
| Left / right | A / D | J / L |
| Up / down | R / F | Y / H |
| Open / close | C / X | N / M |

Focus the Kit window. Hold **Shift** with the three motion pairs to rotate the tool in pitch, roll and yaw. **Backspace** resets the robot and cube. **Esc** exits.

Each hand tracks its grasp frame using its own seven arm joints. Gravity feedforward is enabled by default. Run with `--no-gravity-compensation` to compare tracking under the same scene gravity. The scene uses 120 physics steps and 30 control updates per simulated second. The [Cell spawner](../src/openarm_isaac_lab/tasks/manager_based/openarm_manipulation/asset_paths.py) selects the USD backend variant, enables workstation contacts when requested, and applies Newton's finger stop, mimic and contact settings. PhysX uses the [Cell's articulation iterations](../src/openarm_isaac_lab/tasks/manager_based/openarm_manipulation/assets/openarm_v2_cell.py). Newton uses the [manipulation solver configuration](../src/openarm_isaac_lab/tasks/manager_based/openarm_manipulation/physics.py) with two substeps.
