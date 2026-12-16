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

"""Run one OpenArm robot with the asset's PhysX and ROS 2 Bridge variants."""

import argparse
import signal
import traceback


def run_robot(app, asset_path, headless):
    import omni.kit.app
    import omni.timeline
    import omni.usd
    from pxr import UsdGeom, UsdLux, UsdPhysics

    manager = omni.kit.app.get_app().get_extension_manager()
    manager.set_extension_enabled_immediate("isaacsim.ros2.bridge", True)
    app.update()

    context = omni.usd.get_context()
    context.new_stage()
    stage = context.get_stage()
    stage.SetEditTarget(stage.GetSessionLayer())
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    UsdLux.DomeLight.Define(stage, "/World/DomeLight").CreateIntensityAttr(1000.0)
    robot = UsdGeom.Xform.Define(stage, "/World/Arm").GetPrim()
    robot.GetReferences().AddReference(asset_path)
    for name in ("PhysX", "ROS2Bridge"):
        variant = robot.GetVariantSet(name)
        if "Enabled" not in variant.GetVariantNames() or not variant.SetVariantSelection("Enabled"):
            raise RuntimeError(f"{asset_path} does not provide the required {name}=Enabled variant.")
    app.update()
    if not manager.is_extension_enabled("isaacsim.ros2.bridge"):
        raise RuntimeError("Isaac Sim could not start the ROS 2 Bridge. Check the ROS library paths in the Kit log.")
    if not headless:
        from omni.kit.viewport.utility import frame_viewport_prims, get_active_viewport

        frame_viewport_prims(get_active_viewport(), [str(robot.GetPath())])

    stop_requested = False

    def request_stop(signum, frame):
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    timeline = omni.timeline.get_timeline_interface()
    timeline.play()
    try:
        print(f"ROS 2 joint control started for {asset_path}", flush=True)
        while not stop_requested and app.is_running():
            app.update()
    finally:
        if app.is_running():
            timeline.stop()
            app.update()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--asset", default="v2_cell", metavar="MODEL", help="v1_single, v1_bimanual, v2_bimanual, or v2_cell (default)"
    )
    parser.add_argument("--headless", action="store_true", help="Run without a viewport window")
    args = parser.parse_args()
    from openarm_isaac_lab.tasks.manager_based.openarm_manipulation.asset_paths import MODELS, asset_usd_path

    if args.asset not in MODELS:
        parser.error(f"--asset must be one of {', '.join(MODELS)}")
    asset_path = asset_usd_path(args.asset)

    from isaacsim import SimulationApp

    app = SimulationApp({"headless": args.headless})
    exit_code = 0
    try:
        run_robot(app, asset_path, args.headless)
    except KeyboardInterrupt:
        pass
    except Exception:
        traceback.print_exc()
        exit_code = 1
    finally:
        app.close(exit_code=exit_code)
    return exit_code
