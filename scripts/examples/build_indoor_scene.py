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

"""Build a lit room around an OpenArm Cell and look through its open rear side."""

import argparse
import math

# A dome and two ceiling lights that give about 500 lux on a horizontal plane at (-0.65, 0, 1.0) m in an RTX
# path-traced illuminance render. This is a renderer-based value, not a measurement of a real room.
DOME_INTENSITY = 76.59844946734181
CEILING_LIGHT_INTENSITY = 382.99224733670906


def _room_geometry(stage):
    from pxr import Gf, Sdf, UsdGeom, UsdShade

    # Open-front cutaway. Both inner wall faces are at +2.5 m; the wall thickness extends outward.
    # The second wall ends at the first, without crossing it.
    def material(name, color, roughness=0.8):
        mat = UsdShade.Material.Define(stage, "/PreviewRoom/Materials/" + name)
        shader = UsdShade.Shader.Define(stage, str(mat.GetPath()) + "/Shader")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        return mat

    def box(name, low, high, mat):
        cube = UsdGeom.Cube.Define(stage, "/PreviewRoom/" + name)
        cube.CreateSizeAttr(1.0)
        dimensions = Gf.Vec3d(*(high[i] - low[i] for i in range(3)))
        center = Gf.Vec3d(*((high[i] + low[i]) / 2 for i in range(3)))
        transform = Gf.Matrix4d().SetScale(dimensions)
        transform.SetTranslateOnly(center)
        cube.MakeMatrixXform().Set(transform)
        UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(mat)
        return cube

    wall = material("WallPaint", (0.65, 0.65, 0.65), 0.9)
    grout = material("FloorGrout", (0.13, 0.14, 0.15), 0.95)
    trim = material("Skirting", (0.16, 0.17, 0.18), 0.8)
    tiles = [
        material("FloorTile_" + str(i), tuple(c * factor for c in (0.28, 0.30, 0.32)), 0.85)
        for i, factor in enumerate((0.985, 1.0, 1.015))
    ]
    # The slab and the tile skins meet; they do not occupy the same volume.
    box("Floor/Slab", (-4.0, -4.0, -0.081), (2.6, 2.6, -0.003), grout)
    edge, pitch, gap = 2.5, 0.6, 0.003
    for ix in range(math.ceil((edge + 4.0) / pitch)):
        for iy in range(math.ceil((edge + 4.0) / pitch)):
            x, y = -4.0 + ix * pitch, -4.0 + iy * pitch
            box(
                f"Floor/Tile_{ix:02}_{iy:02}",
                (x + gap / 2, y + gap / 2, -0.003),
                (min(x + pitch, edge) - gap / 2, min(y + pitch, edge) - gap / 2, -0.001),
                tiles[(ix * 7 + iy * 11) % len(tiles)],
            )
    box("Walls/BackWall", (2.5, -4.0, -0.003), (2.6, 2.6, 3.0), wall)
    box("Walls/SideWall", (-4.0, 2.5, -0.003), (2.5, 2.6, 3.0), wall)
    box("Skirting/Back", (2.488, -4.0, -0.001), (2.5, 2.5, 0.099), trim)
    box("Skirting/Side", (-4.0, 2.488, -0.001), (2.488, 2.5, 0.099), trim)


def _room_lights(stage):
    from pxr import Gf, UsdLux

    dome = UsdLux.DomeLight.Define(stage, "/PreviewRoom/Ambient")
    dome.CreateIntensityAttr(DOME_INTENSITY)
    dome.CreateColorAttr(Gf.Vec3f(1.0))
    for i, x in enumerate([-1.0, 1.0]):
        light = UsdLux.RectLight.Define(stage, f"/PreviewRoom/Overhead_{i}")
        light.AddTranslateOp().Set(Gf.Vec3d(x, 0, 2.95))
        light.CreateWidthAttr(2.0)
        light.CreateHeightAttr(1.5)
        light.CreateIntensityAttr(CEILING_LIGHT_INTENSITY)
        light.CreateNormalizeAttr(False)
        light.CreateColorAttr(Gf.Vec3f(1.0))
        light.CreateEnableColorTemperatureAttr(True)
        light.CreateColorTemperatureAttr(6500.0)


def build_scene(args):
    import omni.usd
    from omni.kit.viewport.utility import get_active_viewport
    from pxr import Gf, Sdf, UsdGeom, UsdLux
    from openarm_isaac_lab.tasks.manager_based.openarm_manipulation.asset_paths import asset_usd_path

    context = omni.usd.get_context()
    context.new_stage()
    stage = context.get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    cell = UsdGeom.Xform.Define(stage, "/World/Cell").GetPrim()
    cell.GetReferences().AddReference(str(asset_usd_path("v2_cell")))
    _room_geometry(stage)
    _room_lights(stage)
    if args.cell_light is not None:
        for path in cell.GetRelationship("openarm:ceilingLights").GetTargets():
            UsdLux.RectLight.Get(stage, path).GetIntensityAttr().Set(args.cell_light)
    # Exposure belongs to this observer camera. Each mounted camera keeps its own settings.
    observer = UsdGeom.Camera.Define(stage, "/World/Observer")
    view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(-3.3, -2.6, 2.25), Gf.Vec3d(0.3, 0.0, 1.0), Gf.Vec3d.ZAxis())
    observer.MakeMatrixXform().Set(view.GetInverse())
    observer.CreateFocalLengthAttr(20.0)
    camera = observer.GetPrim()
    camera.AddAppliedSchema("OmniRtxCameraExposureAPI_1")
    camera.CreateAttribute("exposure:iso", Sdf.ValueTypeNames.Float).Set(args.iso)
    camera.CreateAttribute("exposure:time", Sdf.ValueTypeNames.Float).Set(args.shutter)
    camera.CreateAttribute("exposure:fStop", Sdf.ValueTypeNames.Float).Set(args.f_number)
    get_active_viewport().camera_path = camera.GetPath()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iso", type=float, default=800.0)
    parser.add_argument("--shutter", type=float, default=0.02, help="Exposure time in seconds")
    parser.add_argument("--f-number", type=float, default=5.0)
    parser.add_argument("--cell-light", type=float, help="Intensity of the Cell's two LEDs")
    args = parser.parse_args()
    if not all(math.isfinite(v) and v > 0 for v in (args.iso, args.shutter, args.f_number)):
        parser.error("ISO, shutter time and f-number must be positive and finite")
    if args.cell_light is not None and not (math.isfinite(args.cell_light) and args.cell_light >= 0):
        parser.error("Cell light intensity must be finite and nonnegative")

    from isaacsim import SimulationApp

    app = SimulationApp({"headless": False})
    exit_code = 1
    try:
        build_scene(args)
        while app.is_running():
            app.update()
        exit_code = 0
    finally:
        app.close(exit_code=exit_code)


if __name__ == "__main__":
    main()
