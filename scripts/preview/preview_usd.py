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

"""Open an OpenArm asset in Isaac Sim's full USD viewer.

The asset is the USD entry of the OpenArm library that the tasks use (``asset_paths.asset_usd_path``), or any USD
file given with ``--usd``. Everything the preview adds (lights, physics settings, the PhysX runtime
variant) lives in the USD session layer and is never saved into the asset.

Examples::

    python scripts/preview/preview_usd.py --asset v2_bimanual
    python scripts/preview/preview_usd.py --asset v2_bimanual --collisions --inspector
    python scripts/preview/preview_usd.py --asset v2_cell --cell-front
"""

import argparse
import asyncio
import sys
import traceback
from pathlib import Path

ASSETS = ["v1_single", "v1_bimanual", "v2_bimanual", "v2_cell"]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--asset", choices=ASSETS, default="v2_cell", help="OpenArm library asset")
    parser.add_argument("--usd", type=Path, help="Open a local USD instead of a library asset")
    parser.add_argument("--cell-front", action="store_true", help="Look through the Cell front panels")
    parser.add_argument("--collisions", action="store_true", help="Show PhysX mesh, box and sphere colliders in gray")
    parser.add_argument("--inspector", action="store_true", help="Drive joints with the PhysX Inspector")
    parser.add_argument("--environment", choices=["default", "native"], default="default")
    parser.add_argument("--eye", nargs=3, type=float, help="Viewport camera position in metres")
    parser.add_argument("--target", nargs=3, type=float, help="Viewport look-at point in metres")
    parser.add_argument("--cell-walls", choices=["solid", "hidden", "transparent"], help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.cell_walls in ("hidden", "transparent"):
        args.cell_front = True
    if args.cell_front and (args.usd or args.asset != "v2_cell"):
        parser.error("--cell-front requires --asset v2_cell")
    return args


def set_lighting_mode(mode):
    """Select the viewport lighting: "stage" uses the lights of the stage, "camera" a light at the camera."""
    from omni.kit.viewport.menubar.lighting.actions import _set_lighting_mode
    from omni.kit.viewport.utility import get_active_viewport

    _set_lighting_mode(mode, viewport=get_active_viewport())


def visible_scene_geometry(stage):
    """Collect the scene objects to frame before the preview adds its floor and lights."""
    from pxr import UsdGeom, UsdLux

    geometry = []
    for prim in stage.Traverse():
        if not (prim.IsA(UsdGeom.Boundable) or prim.IsInstance()) or prim.HasAPI(UsdLux.LightAPI):
            continue
        imageable = UsdGeom.Imageable(prim)
        if imageable and imageable.ComputeVisibility() != UsdGeom.Tokens.invisible:
            geometry.append(prim)
    return geometry


async def open_asset(asset, asset_name, args):
    import omni.kit.app
    import omni.usd
    from omni.kit.viewport.utility import frame_viewport_prims, get_active_viewport
    from preview_exposure import restore_robot_camera_exposure, snapshot_robot_camera_exposure

    context = omni.usd.get_context()
    success, error = await context.open_stage_async(str(asset))
    if not success:
        raise RuntimeError(error)
    stage = context.get_stage()
    robot = stage.GetDefaultPrim()
    # The library entries keep both runtime variants disabled; select PhysX for this session.
    stage.SetEditTarget(stage.GetSessionLayer())
    if robot and "PhysX" in robot.GetVariantSets().GetNames():
        robot.GetVariantSet("PhysX").SetVariantSelection("Enabled")
    source_prims = [robot] if robot else visible_scene_geometry(stage)
    # Record the exposure of the mounted cameras before the renderer starts (see preview_exposure).
    camera_exposure = snapshot_robot_camera_exposure(robot or stage.GetPseudoRoot())
    for _ in range(10):
        await omni.kit.app.get_app().next_update_async()
    stage.SetEditTarget(stage.GetSessionLayer())
    if args.environment == "default":
        from default_environment import add_default_environment

        print("Default preview light", add_default_environment(stage), flush=True)
    if args.environment != "native":
        set_lighting_mode("stage")
    if args.collisions:
        from gray_collision_preview import show_gray_colliders

        root, count = await show_gray_colliders(stage, source_prims)
        frame_paths = [root]
        print("Gray collision shapes", count, flush=True)
        if args.environment == "native":
            # The native viewer lights the scene from the hidden robot's stage; light the gray model from the camera.
            set_lighting_mode("camera")
    else:
        frame_paths = [str(prim.GetPath()) for prim in source_prims]
    frame_viewport_prims(get_active_viewport(), frame_paths)
    viewport = get_active_viewport()
    if args.cell_front:
        from openarm_isaac_lab.tasks.manager_based.openarm_manipulation.cell_front_view import (
            CELL_FRONT_EYE,
            CELL_FRONT_TARGET,
            show_cell_front,
        )

        show_cell_front(viewport, robot, args.eye or CELL_FRONT_EYE, args.target or CELL_FRONT_TARGET)
    elif asset_name == "v2_cell" or args.eye or args.target:
        from omni.kit.viewport.utility.camera_state import ViewportCameraState
        from pxr import Gf
        from view_settings import CELL_EYE, CELL_TARGET, DEFAULT_EYE, DEFAULT_TARGET

        eye = args.eye or (CELL_EYE if asset_name == "v2_cell" else DEFAULT_EYE)
        target = args.target or (CELL_TARGET if asset_name == "v2_cell" else DEFAULT_TARGET)
        camera_state = ViewportCameraState(str(viewport.camera_path), viewport)
        camera_state.set_position_world(Gf.Vec3d(*eye), True)
        camera_state.set_target_world(Gf.Vec3d(*target), True)
    import carb.settings
    from omni.physx.bindings import _physx as physics_settings

    settings = carb.settings.get_settings()
    if args.environment == "default":
        from default_environment import apply_default_render_settings

        from preview_exposure import apply_default_exposure

        apply_default_render_settings(settings)

        apply_default_exposure(settings)
    settings.set_int(physics_settings.SETTING_DISPLAY_COLLIDERS, 0)
    settings.set_bool("/app/runLoops/main/rateLimitEnabled", True)
    settings.set_int("/app/runLoops/main/rateLimitFrequency", 60)
    for _ in range(45):
        await omni.kit.app.get_app().next_update_async()
    restore_robot_camera_exposure(stage, camera_exposure)
    if args.inspector:
        from native_joint_inspector import open_joint_inspector

        await open_joint_inspector(context)
    print("USD preview ready", asset, "collisions=" + str(args.collisions), flush=True)


def run_preview(app, args):
    if args.usd:
        asset = args.usd.expanduser().resolve()
        asset_name = None
    else:
        # Imported after the app starts: it loads the task package, which needs Isaac Sim.
        from openarm_isaac_lab.tasks.manager_based.openarm_manipulation.asset_paths import asset_usd_path

        asset = asset_usd_path(args.asset)
        asset_name = args.asset

    opening = asyncio.ensure_future(open_asset(asset, asset_name, args))
    try:
        while app.is_running() and not opening.done():
            app.update()
        if opening.done():
            opening.result()
        while app.is_running():
            app.update()
    finally:
        if not opening.done():
            opening.cancel()
        # Stop the timeline while the stage and render interfaces still exist; closing the stage first can crash on teardown.
        if app.is_running():
            import omni.timeline

            omni.timeline.get_timeline_interface().stop()
            for _ in range(3):
                app.update()
        if args.cell_front:
            from openarm_isaac_lab.tasks.manager_based.openarm_manipulation.cell_front_view import close_cell_front

            close_cell_front()


def main():
    args = parse_args()
    import isaacsim
    from isaacsim import SimulationApp

    experience = Path(isaacsim.__file__).parent / "apps/isaacsim.exp.full.kit"
    app = SimulationApp(
        {
            "headless": False,
            "width": 1280,
            "height": 720,
            "extra_args": [
                "--/isaac/startup/ros_bridge_extension=",
                "--/isaac/startup/ros_sim_control_extension=false",
                "--/exts/omni.services.transport.server.http/http/enabled=false",
                "--/exts/omni.services.transport.server.http/https/enabled=false",
            ],
        },
        experience=str(experience),
    )
    exit_code = 1
    try:
        run_preview(app, args)
        exit_code = 0
    except (Exception, asyncio.CancelledError):
        traceback.print_exc()
    finally:
        app.close(exit_code=exit_code)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
