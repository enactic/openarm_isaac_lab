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

"""Preview viewpoints of the OpenArm assets in m; +X is robot forward and -X is the rear."""

# The Cell is seen from straight behind, through its open rear side, in all environments.
CELL_EYE = (-3.2, 0.0, 0.95)
CELL_TARGET = (0.4, 0.0, 0.95)
# The eye or target of the other assets when only one of --eye and --target is given. Without either, the viewer
# frames the asset itself.
DEFAULT_EYE = (-2.7, -2.4, 2.4)
DEFAULT_TARGET = (0.4, 0.0, 1.05)
