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

"""Session-only background and lighting of the earlier OpenArm Reach scene (Isaac Lab 2.3 / Isaac Sim 5.1)."""

from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics

# NVIDIA's hosted grid. It is a dependency of the preview only, not of the robot assets.
GRID_USD = (
    "https://omniverse-content-production.s3-us-west-2.amazonaws.com"
    "/Assets/Isaac/6.2/Isaac/Environments/Grid/default_environment.usd"
)


def add_default_environment(stage):
    """Add the black-tinted grid and the Reach dome light to the session layer; return the light path."""
    # The Reach scene of the Isaac Lab 2.3 package (October 2026): 100 m grid with a black tint and a dome light of
    # 2500. The Isaac Lab 3.0 tasks light their scenes at 1000.
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        ground = stage.DefinePrim("/PreviewEnvironment/Ground", "Xform")
        ground.GetReferences().AddReference(GRID_USD)
        shader = stage.GetPrimAtPath("/PreviewEnvironment/Ground/Looks/theGrid/Shader")
        if not shader:
            raise RuntimeError("Unable to load the NVIDIA Reach grid background: " + GRID_USD)
        shader.CreateAttribute("inputs:diffuse_tint", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0))
        builtin_light = stage.GetPrimAtPath("/PreviewEnvironment/Ground/SphereLight")
        if builtin_light:
            UsdGeom.Imageable(builtin_light).MakeInvisible()
        # The background is for viewing only; do not add ground contacts to the Physics Inspector.
        for prim in Usd.PrimRange(ground):
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
        light = UsdLux.DomeLight.Define(stage, "/PreviewEnvironment/DomeLight")
        light.CreateColorAttr(Gf.Vec3f(0.75, 0.75, 0.75))
        light.CreateIntensityAttr(2500.0)
        light.CreateExposureAttr(0.0)
        light.CreateNormalizeAttr(False)
        light.GetPrim().CreateAttribute("visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(True)
    return str(light.GetPath())


def apply_default_render_settings(settings):
    """Apply the renderer settings of the Isaac Lab 2.3 / Isaac Sim 5.1 balanced preset; return them.

    These are the live values of that app. The viewport exposure is set separately (``preview_exposure``).
    """
    values = {
        "/rtx/translucency/enabled": False,
        "/rtx/reflections/enabled": False,
        "/rtx/indirectDiffuse/enabled": False,
        "/rtx/ambientOcclusion/enabled": False,
        "/rtx/directLighting/sampledLighting/enabled": True,
        "/rtx/sceneDb/ambientLightIntensity": 1.0,
        "/rtx/domeLight/upperLowerStrategy": 0,
    }
    for key, value in values.items():
        settings.set(key, value)
    return values
