# ROS 2 joint control

Start one robot in an Isaac Sim terminal and control it from a ROS 2 terminal. The simulator uses PhysX and the ROS 2 joint graph included in the robot asset. The [source example](../scripts/examples/robot_ros2.py) and the installed `openarm-isaac-lab-ros2` command use the [same launcher](../src/openarm_isaac_lab/ros2_sim.py).

## Start the simulator

From the repository root, activate the [Isaac Lab environment](../README.md#installation) and configure the Isaac Sim bridge for your platform. Use the same ROS domain and compatible middleware in both terminals. [Isaac Sim 6.2 ROS 2 setup guide](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/installation/install_ros.html)

<details>
<summary>Simulator setup for Ubuntu 24.04 and the Isaac Sim 6.2 pip installation</summary>

Start with `ROS_DISTRO` unset and run the following in the activated Isaac Lab environment.

```bash
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
sim_packages=$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
export LD_LIBRARY_PATH="$sim_packages/isaacsim/exts/isaacsim.ros2.core/jazzy/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

</details>

Choose `v1_single`, `v1_bimanual`, `v2_bimanual` or `v2_cell` (default) with `--asset`. Add `--headless` to run without a window. Leave the simulator running while using the client.

```bash
export ROS_DOMAIN_ID=42
python scripts/examples/robot_ros2.py --asset v2_cell
```

## Command the wrist from ROS 2

The [wrist command example](../scripts/examples/ros2_wrist_command.py) is a standalone ROS 2 node. Use the Python interpreter from a sourced ROS 2 environment with `rclpy`, `sensor_msgs` and an RMW implementation such as Fast DDS. It reads the wrist angle, sends an absolute position and prints a fresh measurement after one second.

For a system Jazzy installation on Ubuntu 24.04, run the following in a separate terminal from the project root. For another ROS distribution, source its setup file and use that environment's Python.

```bash
source /opt/ros/jazzy/setup.bash
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export ROS_DOMAIN_ID=42
python3 scripts/examples/ros2_wrist_command.py --asset v2_cell --position 0.15
```

<details>
<summary>Run the Python client with the simulator's bundled Jazzy libraries on the same machine</summary>

This setup was tested on Ubuntu 24.04 with the Isaac Sim 6.2 pip installation. In a fresh terminal, activate the same Python 3.12 environment as the simulator. The following command uses its bundled Python bindings, shared libraries and ROS package index for this client process.

```bash
sim_packages=$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
ros_bundle="$sim_packages/isaacsim/exts/isaacsim.ros2.core/jazzy"
ROS_DOMAIN_ID=42 ROS_DISTRO=jazzy RMW_IMPLEMENTATION=rmw_fastrtps_cpp \
  PYTHONPATH="$ros_bundle/rclpy" AMENT_PREFIX_PATH="$ros_bundle" \
  LD_LIBRARY_PATH="$ros_bundle/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  python scripts/examples/ros2_wrist_command.py --asset v2_cell --position 0.15
```

</details>

## Inspect topics with the ROS CLI

Each model uses `/openarm_<asset>/joint_states` and `/openarm_<asset>/joint_command`, both of type `sensor_msgs/msg/JointState`. Commands can address a subset of the driven joints by name. Rotary positions use radians and prismatic positions use metres. In a sourced ROS 2 terminal, inspect the state stream or publish a single joint target.

```bash
export ROS_DOMAIN_ID=42
ros2 topic echo --once /openarm_v2_cell/joint_states
ros2 topic pub --once /openarm_v2_cell/joint_command sensor_msgs/msg/JointState \
  "{name: [openarm_left_joint7], position: [0.15]}"
```
