# OpenArm Isaac Lab

[![IsaacSim](https://img.shields.io/badge/IsaacSim-6.2.0-silver.svg)](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/index.html)
[![Isaac Lab](https://img.shields.io/badge/IsaacLab-3.0.0-silver)](https://isaac-sim.github.io/IsaacLab/v3.0.0/)
[![Python](https://img.shields.io/badge/python-3.12-blue.svg)](https://docs.python.org/3.12/)
[![Linux platform](https://img.shields.io/badge/platform-linux--64-orange.svg)](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/installation/requirements.html)
[![License](https://img.shields.io/badge/license-Apache2.0-yellow.svg)](LICENSE.txt)

OpenArm manipulation environments for Isaac Lab 3.0.0 and Isaac Sim 6.2.0. Train or replay policies on PhysX or Newton, inspect the robot assets, or control a simulated robot over ROS 2.

[Installation](#installation) · [Training](docs/training.md) · [Examples](docs/examples.md) · [ROS 2](docs/ros2.md)

## Tasks

Isaac Lab 3.0 Contrib includes OpenArm examples for unimanual and bimanual reach, plus unimanual cube lifting and drawer opening, carried over from this repository's Isaac Lab 2.3 release. This package adapts those tasks to the current OpenArm assets, the V1 arm and the V2 robot on its pedestal or in the Cell workstation, and adds tray lifting and ball handover. All 12 tasks have been trained on both PhysX and Newton.

| Task | V1 | V2 pedestal | V2 Cell |
| --- | --- | --- | --- |
| Reach | `Isaac-Reach-OpenArm-v0` (unimanual)<br>`Isaac-Reach-OpenArm-Bi-v0` (bimanual) | `Isaac-Reach-OpenArm-V2-Bi-v0` | `Isaac-Reach-OpenArm-V2-Cell-v0` |
| Cube lift | `Isaac-Lift-Cube-OpenArm-v0` | `Isaac-Lift-Cube-OpenArm-V2-Bi-v0` | `Isaac-Lift-Cube-OpenArm-V2-Cell-v0` |
| Drawer opening | `Isaac-Open-Drawer-OpenArm-v0` | `Isaac-Open-Drawer-OpenArm-V2-Bi-v0` | |
| Tray lift (new) | | `Isaac-Lift-Tray-OpenArm-V2-Bi-v0` | `Isaac-Lift-Tray-OpenArm-V2-Cell-v0` |
| Ball handover (new) | | | `Isaac-Handover-Ball-OpenArm-V2-Cell-v0` |

In the Cell, the lifter stays at its starting height, and contacts between the arms and the tabletop or enclosure are simulated on both backends.

Each animation shows one environment in slow motion.

<img src="video/reach-v2-bimanual.gif" width="300" align="right" alt="Both arms of the V2 pedestal robot following successive pose targets">

**Reach.** Each gripper tracks a pose target; all targets must be reached at once, within 5 cm and 0.2 rad. Unlike the Contrib reach, the error is measured at the grasp point defined in the USD asset rather than at the hand link, and the bimanual reach tasks keep gravity on.

<br clear="right">

<img src="video/cube-lift-v2-bimanual.gif" width="300" align="right" alt="A V2 gripper picking up a cube from the table and lifting it to its goal">

**Cube lift.** A gripper lifts a cube to a goal position. The lift rewards count only while the cube stays within 6 cm of a gripper, and arm actions are increments from the measured joint positions. On V2, either hand may take the cube.

<br clear="right">

<img src="video/drawer-v2-bimanual.gif" width="300" align="right" alt="The V2 pedestal robot pulling the bottom drawer open with its left gripper">

**Drawer opening.** The V1 unimanual robot pulls the bottom drawer 30 cm open. On the V2 bimanual robot, the left arm opens the drawer while the right arm holds position. On Newton, a stiffer drawer stop keeps the drawer from springing back. As in Isaac Lab, opening is rewarded without a grasp, so trained policies tend to hook the handle.

<br clear="right">

<img src="video/tray-lift-v2-bimanual.gif" width="300" align="right" alt="Both V2 grippers lifting a blue tray level by its two handles">

**Tray lift.** Both grippers grasp a tray by its handles and lift it level to a goal. Excessive grip force is penalized.

<br clear="right">

<img src="video/handover-v2-cell.gif" width="300" align="right" alt="The Cell robot picking up the ball, passing it to its right gripper and returning home">

**Ball handover.** The left gripper picks up a ball and passes or tosses it to the right gripper, then both arms return to their initial pose with the ball in the right gripper. The ball may not touch the enclosure, nor the table after pickup. The arm targets move no faster than the joint velocity limits. Play a checkpoint on the backend it was trained on.

<br clear="right">

### Changes from the Isaac Lab setup

- **Newton.** The tasks use the MuJoCo Warp settings of the assets with two substeps (four for the drawer). Newton does not enforce joint velocity limits, so overspeed is penalized and ends the episode above 1.5 times the limit.
- **Collisions.** In tasks with bimanual control, an arm touching the other arm, the robot's body or the Cell enclosure ends the episode.
- **Training.** The drawer, Cell reach, tray and handover tasks smooth the arm targets with a moving average. Most tasks penalize the outer 10% of each joint's range, and the RSL-RL configurations of bimanual reach, V2 cube lift and tray lift use left-right mirror augmentation.

## Installation

These commands use Linux, Python 3.12 and `uv`. Start in the root of the OpenArm checkout containing this README. If you already have an [Isaac Lab v3.0.0](https://github.com/isaac-sim/IsaacLab/releases/tag/v3.0.0) environment with Isaac Sim 6.2, activate it and skip to the editable install.

```bash
git clone --depth 1 --branch v3.0.0 https://github.com/isaac-sim/IsaacLab.git ../IsaacLab
(cd ../IsaacLab && uv sync --frozen --python 3.12 --extra isaacsim)
source ../IsaacLab/.venv/bin/activate
```

In the activated environment, install OpenArm and check that its tasks are registered.

```bash
uv pip install -e .
isaaclab list_envs --keyword OpenArm
```

The keyword filter also lists OpenArm environments from Isaac Lab itself. The [task catalog](#tasks) identifies the environments supplied by this project.

On first use, the package downloads its pinned [OpenArm 2026.12.03_01 USD library](https://huggingface.co/datasets/enactic/openarm-isaac-assets/tree/f1a5be64ad13e00c35b07f1e1f15c39a0a2fe34a/OpenArm_Library/usd). Set `HF_HUB_OFFLINE=1` to reuse a complete cached download, or point `OPENARM_USD_DIR` at the `usd` directory of an unpacked library.

## Train and play

Start a V2 bimanual Reach run with 64 environments.

```bash
isaaclab train --rl_library rsl_rl --task Isaac-Reach-OpenArm-V2-Bi-v0 --num_envs 64 physics=isaacsim_physx
```

See [Training and playback](docs/training.md) for Newton, RL library configurations, checkpoint playback and Cell task settings.

## Examples

Run the scripts from the repository root. The [simulation examples guide](docs/examples.md) includes the commands and keyboard controls.

| Example | What you can do |
| --- | --- |
| <a name="preview-the-assets"></a>[Asset preview](docs/examples.md#preview-the-assets) | Open a robot or a local USD and inspect its collision geometry. |
| <a name="cell-front-view"></a>[Cell front view](docs/examples.md#cell-front-view) | Look through the enclosure from an operator window while the mounted cameras see the panels. |
| <a name="joint-trajectory"></a>[Joint trajectory](docs/examples.md#joint-trajectory) | Move the arms and compare tracking with and without gravity feedforward. |
| <a name="mounted-camera-videos"></a>[Mounted camera videos](docs/examples.md#mounted-camera-videos) | Record RGB from the V2 head, wrists and Cell ceiling. |
| <a name="indoor-scene"></a>[Indoor scene](docs/examples.md#indoor-scene) | Build a room, place lights and adjust the observer camera exposure. |
| <a name="keyboard-task-scene"></a>[Keyboard task scene](docs/examples.md#keyboard-task-scene) | Use both grippers to manipulate a cube from the Cell head camera. |

### ROS 2 joint control

Start the robot in Isaac Sim and send a named joint target from a second terminal. The [ROS 2 guide](docs/ros2.md) covers both processes, their dependencies and the topics to inspect.

## Related links

[OpenArm documentation](https://docs.openarm.dev/) · [Contributing](CONTRIBUTING.md) · [Discord](https://discord.gg/FsZaZ4z3We) · [Contact](mailto:openarm@enactic.ai)

## License

[Apache License 2.0](LICENSE.txt) · Copyright 2025 Enactic, Inc.

## Code of Conduct

All participation in the OpenArm project is governed by our [Code of Conduct](CODE_OF_CONDUCT.md).
