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

"""Read the wrist angle, command a position in radians and read the measured angle again.

python3 scripts/examples/ros2_wrist_command.py --asset v2_cell --position 0.15
"""

import argparse
import math
import time


def drive_wrist(node, asset, target):
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import JointState

    joint = "openarm_joint7" if asset == "v1_single" else "openarm_left_joint7"
    prefix = f"/openarm_{asset}"
    publisher = node.create_publisher(JointState, f"{prefix}/joint_command", 1)
    measured = None
    received_at = 0.0

    def read_state(msg):
        nonlocal measured, received_at
        for name, position in zip(msg.name, msg.position):
            if name == joint and math.isfinite(position):
                measured = position
                received_at = time.monotonic()
                break

    node.create_subscription(JointState, f"{prefix}/joint_states", read_state, qos_profile_sensor_data)

    def wait_until(ready, waiting_for):
        deadline = time.monotonic() + 10.0
        while rclpy.ok() and not ready():
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for {waiting_for} on {prefix}")
            rclpy.spin_once(node, timeout_sec=0.1)
        if not rclpy.ok():
            raise KeyboardInterrupt

    wait_until(
        lambda: measured is not None and publisher.get_subscription_count() > 0, "joint state and command subscriber"
    )
    command = JointState()
    command.name = [joint]
    command.position = [target]
    publisher.publish(command)
    print(f"{joint}: initial {measured:.4f} rad, requested {target:.4f} rad", flush=True)

    # Sample the live state again after the drive has had time to move.
    sample_after = time.monotonic() + 1.0
    wait_until(lambda: received_at >= sample_after, f"updated state for {joint}")
    print(f"{joint}: measured {measured:.4f} rad", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--asset", choices=("v1_single", "v1_bimanual", "v2_bimanual", "v2_cell"), default="v2_cell")
    parser.add_argument("--position", type=float, default=0.15, help="Absolute wrist target in radians")
    args = parser.parse_args()
    if not math.isfinite(args.position):
        parser.error("--position must be finite")

    import rclpy

    rclpy.init()
    node = rclpy.create_node("openarm_wrist_command")
    try:
        drive_wrist(node, args.asset, args.position)
    except TimeoutError as error:
        parser.exit(1, f"{error}\n")
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
