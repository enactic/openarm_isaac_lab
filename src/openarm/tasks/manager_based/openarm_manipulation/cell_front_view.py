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

"""A rendering-only Cell viewport with three enclosure panels hidden from camera rays."""

from .asset_paths import CELL_WALL_COLLIDERS

CELL_FRONT_EYE = (2.1, -0.5, 1.75)
CELL_FRONT_TARGET = (0.35, 0.0, 1.2)
_CONTEXT = "OpenArmCellObserver"
_observer = None


class _CellObserver:
    def __init__(self, viewport, robot, eye, target):
        import omni.kit.app
        import omni.usd
        import usdrt
        from omni.kit.viewport.utility import create_viewport_window
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdUtils

        self.source_context = omni.usd.get_context(viewport.usd_context_name)
        source = robot.GetStage()
        self.context = omni.usd.get_context(_CONTEXT) or omni.usd.create_context(_CONTEXT)
        self.context.set_timeline(_CONTEXT)
        self.window = None
        self.stage_id = None
        self.update = self.closing = None
        try:
            # A separate root and session keep Kit's camera and render-product edits out of the simulation.
            layer = Sdf.Layer.CreateAnonymous("openarm-operator.usda")
            layer.subLayerPaths = [source.GetSessionLayer().identifier, source.GetRootLayer().identifier]
            self.stage = stage = Usd.Stage.Open(layer)
            UsdGeom.SetStageUpAxis(stage, UsdGeom.GetStageUpAxis(source))
            UsdGeom.SetStageMetersPerUnit(stage, UsdGeom.GetStageMetersPerUnit(source))
            stage.SetEditTarget(stage.GetSessionLayer())
            env_path = robot.GetParent().GetPath()
            env_parent = robot.GetParent().GetParent()
            if env_parent and env_parent.GetPath() == Sdf.Path("/World/envs"):
                for env in env_parent.GetChildren():
                    if env.GetPath() != env_path:
                        stage.OverridePrim(env.GetPath()).SetActive(False)
            panels = {path.name: path for path in robot.GetRelationship("openarm:panelVisual").GetTargets()}
            missing = CELL_WALL_COLLIDERS.keys() - panels.keys()
            if missing:
                raise ValueError(f"{robot.GetPath()} is missing Cell panel visuals: {sorted(missing)}")
            wall_visuals = {panels[wall] for wall in CELL_WALL_COLLIDERS}
            wall_colliders = {str(robot.GetPath().AppendPath(path)) for path in CELL_WALL_COLLIDERS.values()}

            cam_path = env_path.AppendChild("OpenArmCellFrontView")
            camera = UsdGeom.Camera.Define(stage, cam_path)
            view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1))
            camera.MakeMatrixXform().Set(view.GetInverse())
            perspective = UsdGeom.Camera.Get(source, "/OmniverseKit_Persp")
            if perspective:
                camera.CreateFocalLengthAttr(perspective.GetFocalLengthAttr().Get())
                camera.CreateHorizontalApertureAttr(perspective.GetHorizontalApertureAttr().Get())
                camera.CreateVerticalApertureAttr(perspective.GetVerticalApertureAttr().Get())
            camera.MakeInvisible()
            partition = robot.GetParent().GetAttribute("primvars:omni:scenePartition")
            if partition and partition.Get():
                camera.GetPrim().CreateAttribute("omni:scenePartition", Sdf.ValueTypeNames.Token).Set(partition.Get())

            for prim in list(stage.Traverse()):
                if not prim:
                    continue
                # Gray meshes live outside the robot hierarchy and retain the path of their source collider.
                if prim.GetPath() in wall_visuals or (
                    prim.IsA(UsdGeom.Mesh) and prim.GetCustomDataByKey("openarm:sourceCollider") in wall_colliders
                ):
                    UsdGeom.PrimvarsAPI(prim).CreatePrimvar("hideForCamera", Sdf.ValueTypeNames.Bool).Set(True)
                if prim.IsA(UsdPhysics.Scene):
                    prim.SetActive(False)
                elif prim.HasAPI(UsdPhysics.RigidBodyAPI):
                    UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
            self.stage_id = UsdUtils.StageCache.Get().Insert(stage)
            omni.usd.attach_all_hydra_engines(self.context)
            if not self.context.attach_stage_with_callback(self.stage_id.ToLongInt()):
                raise RuntimeError("Could not attach the Cell observer stage")
            stage.SetEditTarget(stage.GetSessionLayer())
            source_fabric = usdrt.Usd.Stage.Attach(self.source_context.get_stage_id())
            observer_fabric = usdrt.Usd.Stage.Attach(self.stage_id.ToLongInt())
            # The multitick RTX renderer needs a clock even when a stage has no physics driver.
            self.clock = observer_fabric.DefinePrim("/ExternalSimulationTime", "").CreateAttribute(
                "omni:time", usdrt.Sdf.ValueTypeNames.Double
            )
            self.elapsed = 0.0
            self.clock.Set(self.elapsed)
            self.bindings = []
            for body in Usd.PrimRange(source.GetPrimAtPath(env_path)):
                if not body.HasAPI(UsdPhysics.RigidBodyAPI):
                    continue
                xf = UsdGeom.Xformable(stage.GetPrimAtPath(body.GetPath()))
                op = xf.AddTransformOp(opSuffix="operatorPose")
                xf.SetXformOpOrder([op], resetXformStack=True)
                rt = usdrt.Rt.Xformable(source_fabric.GetPrimAtPath(str(body.GetPath())))
                self.bindings.append((body, rt, op))
            self.sync(0.0)
            self.window = create_viewport_window(
                "OpenArm Cell Front", usd_context_name=_CONTEXT, camera_path=cam_path, width=960, height=540
            )
            if self.window is None:
                raise RuntimeError("Could not create the Kit observer viewport")
            self.window.visible = True
            self.window.focus()
            self.window.viewport_api.updates_enabled = True
            self.window.viewport_api.fill_frame = False
            self.window.viewport_api.resolution = (960, 540)
            self.update = omni.kit.app.get_app().get_update_event_stream().create_subscription_to_pop(
                lambda e: self.sync(e.payload["dt"]), name="OpenArm Cell observer poses"
            )
            self.closing = self.source_context.get_stage_event_stream().create_subscription_to_pop_by_type(
                int(omni.usd.StageEventType.CLOSING), lambda e: self.close(), name="Close OpenArm Cell observer"
            )
        except Exception:
            self.close()
            raise

    def sync(self, dt):
        from pxr import Gf, Sdf, Usd, UsdGeom

        if self.window is not None and not self.window.visible:
            return
        self.elapsed += dt
        self.clock.Set(self.elapsed)
        cache = UsdGeom.XformCache()

        with Usd.EditContext(self.stage, self.stage.GetSessionLayer()), Sdf.ChangeBlock():
            for body, rt, op in self.bindings:
                if not body or not op:
                    continue
                attr = rt.GetFabricHierarchyWorldMatrixAttr() if rt else None
                raw = attr.Get() if attr else None
                if raw is None:
                    pose = cache.GetLocalToWorldTransform(body)
                else:
                    pose = Gf.Matrix4d(*(v for row in raw for v in row))
                if op.Get() != pose:
                    op.Set(pose)

    def close(self):
        from pxr import UsdUtils

        self.update = self.closing = None
        self.bindings = []
        if self.window is not None:
            self.window.destroy()
            self.window = None
        if self.context is not None:
            self.context.close_stage()
            # Kit viewport camera models can still read their context during deferred UI teardown.
            # Keep this one named context reusable for the process lifetime.
            self.context = None
        if self.stage_id is not None:
            UsdUtils.StageCache.Get().Erase(self.stage_id)
            self.stage_id = None
        self.stage = self.clock = self.source_context = None


def show_cell_front(viewport, robot, eye=CELL_FRONT_EYE, target=CELL_FRONT_TARGET):
    """Open the operator view while the source viewport and all mounted cameras keep the solid panels."""
    global _observer
    if _observer is not None:
        _observer.close()
    _observer = _CellObserver(viewport, robot, eye, target)
    return _observer.window.viewport_api


def close_cell_front():
    global _observer
    if _observer is not None:
        _observer.close()
        _observer = None
