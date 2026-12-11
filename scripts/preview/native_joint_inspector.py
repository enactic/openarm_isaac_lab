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

"""Open Isaac Sim's native Physics Inspector in joint drive target position mode."""

import carb.settings
import omni.kit.app
import omni.ui as ui


def _configure_physics(stage):
    """Session settings for interactive use: CPU TGS at 120 Hz, 32 position iterations, drive targets authored."""
    from pxr import Gf, PhysxSchema, UsdPhysics

    stage.GetSessionLayer().timeCodesPerSecond = 60
    stage.GetSessionLayer().framesPerSecond = 60
    if not any(p.IsA(UsdPhysics.Scene) for p in stage.Traverse()):
        scene = UsdPhysics.Scene.Define(stage, "/PreviewPhysics")
        scene.CreateGravityDirectionAttr(Gf.Vec3f(0.0, 0.0, -1.0))
        scene.CreateGravityMagnitudeAttr(9.81)
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.Scene):
            scene_api = PhysxSchema.PhysxSceneAPI.Apply(prim)
            scene_api.CreateTimeStepsPerSecondAttr(120)
            scene_api.CreateSolverTypeAttr("TGS")
            scene_api.CreateEnableGPUDynamicsAttr(False)
            scene_api.CreateBroadphaseTypeAttr("MBP")
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            articulation_api = PhysxSchema.PhysxArticulationAPI.Apply(prim)
            articulation_api.CreateSolverPositionIterationCountAttr(32)
            articulation_api.CreateSolverVelocityIterationCountAttr(1)
        # The Inspector edits the drive targets; author them so that they exist.
        for kind in ("angular", "linear"):
            if prim.HasAPI(UsdPhysics.DriveAPI, kind):
                drive = UsdPhysics.DriveAPI.Get(prim, kind)
                drive.CreateTargetPositionAttr(float(drive.GetTargetPositionAttr().Get() or 0.0))
                drive.CreateTargetVelocityAttr(float(drive.GetTargetVelocityAttr().Get() or 0.0))


async def open_joint_inspector(context):
    """Open the Physics Inspector on the articulation of the open stage and start the simulation."""
    app = omni.kit.app.get_app()
    app.get_extension_manager().set_extension_enabled_immediate("omni.physx.supportui", True)
    from omni import timeline
    from omni.physx.bindings._physx import SETTING_UPDATE_TO_USD
    from omni.physxsupportui import get_physx_supportui_private_interface
    from omni.physxsupportui.bindings import _physxSupportUi as support
    from pxr import UsdPhysics

    stage = context.get_stage()
    _configure_physics(stage)
    settings = carb.settings.get_settings()
    settings.set_bool(support.SETTINGS_PHYSICS_INSPECTOR_ENABLED, False)
    settings.set_bool(support.SETTINGS_PHYSICS_INSPECTOR_ENABLED, True)
    settings.set_bool(SETTING_UPDATE_TO_USD, True)
    root = str(next(p.GetPath() for p in stage.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI)))
    context.get_selection().set_selected_prim_paths([root], False)
    window = None
    for _ in range(30):
        await app.next_update_async()
        window = ui.Workspace.get_window("Physics Inspector: ###PhysicsInspector1")
        if window is not None and hasattr(window, "_model_inspector"):
            break
    if window is None or not hasattr(window, "_model_inspector"):
        raise RuntimeError("Native Physics Inspector window did not initialize")
    model = window._model_inspector
    model.set_selected_paths([root])
    window._inspector_toolbar.label_selection.model.set_value(root)
    model.get_control_type_model().set_value(str(int(support.PhysXInspectorModelControlType.JOINT_DRIVE)))
    for _ in range(10):
        await app.next_update_async()
    backend = get_physx_supportui_private_interface()
    backend.enable_inspector_authoring_mode()
    timeline.get_timeline_interface().set_target_framerate(60)
    timeline.get_timeline_interface().play()
    for _ in range(30):
        await app.next_update_async()
    print(
        "Inspector state",
        backend.get_inspector_state(),
        "selection",
        model.get_inspected_prim_string_model().as_string,
        flush=True,
    )
    print("Physics Inspector ready:", root, "Joint Drives Target Position", flush=True)
    return window
