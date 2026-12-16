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

"""Start one OpenArm robot in Isaac Sim with its PhysX and ROS 2 Bridge variants.

    python scripts/examples/robot_ros2.py --asset v2_cell

In a second terminal with ROS 2 sourced, run ros2_wrist_command.py for the same asset.
"""

if __name__ == "__main__":
    from openarm_isaac_lab.ros2_sim import main

    raise SystemExit(main())
