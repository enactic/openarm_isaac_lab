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

"""Render enabled colliders as gray geometry in the USD session layer."""

import asyncio

import numpy as np
import omni.kit.app
import omni.usd
from omni.physx import get_physx_cooking_interface
from omni.physx.bindings._physx import PhysxCollisionRepresentationResult
from pxr import Gf, PhysicsSchemaTools, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, UsdUtils, Vt

# Keeps the per-frame update that moves the gray shapes with their colliders alive.
_motion_subscription = None

_CUBE_VERTICES = np.array(
    [[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1], [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]]
)
_CUBE_TRIANGLES = [
    [0, 2, 1],
    [0, 3, 2],
    [4, 5, 6],
    [4, 6, 7],
    [0, 1, 5],
    [0, 5, 4],
    [1, 2, 6],
    [1, 6, 5],
    [2, 3, 7],
    [2, 7, 6],
    [3, 0, 4],
    [3, 4, 7],
]


def _fan(indices):
    """Triangulate one convex polygon as a fan."""
    return [[indices[0], indices[i], indices[i + 1]] for i in range(1, len(indices) - 1)]


async def _cooked_hulls(cooking, stage_id, prim):
    """Ask PhysX for the convex hulls it cooked for ``prim``; return (vertices, triangles) per hull."""
    future = asyncio.get_running_loop().create_future()

    def done(result, hulls):
        if future.done():
            return
        if result != PhysxCollisionRepresentationResult.RESULT_VALID:
            future.set_exception(RuntimeError(str(prim.GetPath()) + ": " + str(result)))
            return
        meshes = []
        for hull in hulls:
            vertices = [[v.x, v.y, v.z] for v in hull.vertices]
            ids = list(hull.indices)
            faces = []
            for polygon in hull.polygons:
                faces.extend(_fan(ids[polygon.index_base : polygon.index_base + polygon.num_vertices]))
            meshes.append((vertices, faces))
        future.set_result(meshes)

    cooking.request_convex_collision_representation(
        stage_id=stage_id,
        collision_prim_id=PhysicsSchemaTools.sdfPathToInt(str(prim.GetPath())),
        run_asynchronously=True,
        on_result=done,
    )
    return await asyncio.wait_for(future, 60.0)


def _mesh_triangles(mesh):
    ids = list(mesh.GetFaceVertexIndicesAttr().Get())
    offset, faces = 0, []
    for count in mesh.GetFaceVertexCountsAttr().Get():
        faces.extend(_fan(ids[offset : offset + count]))
        offset += count
    return [(mesh.GetPointsAttr().Get(), faces)]


async def show_gray_colliders(stage, source_prims):
    """Hide the source visuals and show the enabled colliders in gray; return their root path and count."""
    cache = UsdGeom.XformCache()
    stage_id = UsdUtils.StageCache.Get().GetId(stage).ToLongInt()
    cooking = get_physx_cooking_interface()
    colliders = [
        p
        for p in stage.Traverse(Usd.TraverseInstanceProxies())
        if p.HasAPI(UsdPhysics.CollisionAPI) and p.GetAttribute("physics:collisionEnabled").Get() is not False
    ]
    geometry = []
    spheres = []
    for prim in colliders:
        if prim.IsA(UsdGeom.Sphere):
            spheres.append(prim)
            continue
        matrix = np.asarray(cache.GetLocalToWorldTransform(prim)).T
        if prim.IsA(UsdGeom.Mesh):
            approximation = UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get()
            if approximation in ("convexHull", "convexDecomposition"):
                meshes = await _cooked_hulls(cooking, stage_id, prim)
            else:
                meshes = _mesh_triangles(UsdGeom.Mesh(prim))
        elif prim.IsA(UsdGeom.Cube):
            meshes = [(_CUBE_VERTICES * UsdGeom.Cube(prim).GetSizeAttr().Get() / 2.0, _CUBE_TRIANGLES)]
        else:
            raise ValueError("Unsupported collider shape: " + str(prim.GetPath()))
        for vertices, faces in meshes:
            world = np.asarray(vertices) @ matrix[:3, :3].T + matrix[:3, 3]
            geometry.append((world, faces, prim, cache.GetLocalToWorldTransform(prim).GetInverse()))

    stage.SetEditTarget(stage.GetSessionLayer())
    for prim in source_prims:
        imageable = UsdGeom.Imageable(prim)
        if imageable:
            imageable.MakeInvisible()
    root_path = omni.usd.get_stage_next_free_path(stage, "/CollisionPreview", False)
    root = UsdGeom.Xform.Define(stage, root_path)
    material = UsdShade.Material.Define(stage, f"{root_path}/Gray")
    shader = UsdShade.Shader.Define(stage, f"{root_path}/Gray/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.45))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.8)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    followers = []

    def track(shape, source, initial_inverse):
        UsdShade.MaterialBindingAPI.Apply(shape.GetPrim()).Bind(material)
        shape.GetPrim().SetCustomDataByKey("openarm:sourceCollider", str(source.GetPath()))
        followers.append((shape.AddTransformOp(), source, initial_inverse))

    for i, (vertices, faces, source, initial_inverse) in enumerate(geometry):
        mesh = UsdGeom.Mesh.Define(stage, f"{root_path}/part_{i:03}")
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(vertices, dtype=np.float32)))
        mesh.CreateFaceVertexCountsAttr([3] * len(faces))
        mesh.CreateFaceVertexIndicesAttr(np.asarray(faces).ravel().tolist())
        mesh.CreateSubdivisionSchemeAttr("none")
        mesh.CreateDoubleSidedAttr(True)
        track(mesh, source, initial_inverse)
    for i, source in enumerate(spheres, start=len(geometry)):
        sphere = UsdGeom.Sphere.Define(stage, f"{root_path}/part_{i:03}")
        track(sphere, source, None)

    def follow_motion(event):
        if not root:
            return
        cache.Clear()
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            for op, source, initial_inverse in followers:
                if not source.IsValid():
                    continue
                world = cache.GetLocalToWorldTransform(source)
                if initial_inverse is None:
                    # PhysX uses the largest absolute world scale for a sphere. Scale a unit display sphere uniformly.
                    scale = max(abs(axis) for axis in Gf.Transform(world).GetScale())
                    radius = UsdGeom.Sphere(source).GetRadiusAttr().Get() * scale
                    transform = Gf.Matrix4d(1.0).SetScale(radius)
                    transform.SetTranslateOnly(world.ExtractTranslation())
                else:
                    # Mesh vertices were baked at the initial pose.
                    transform = initial_inverse * world
                if op.Get() != transform:
                    op.Set(transform)

    follow_motion(None)
    global _motion_subscription
    _motion_subscription = omni.kit.app.get_app().get_update_event_stream().create_subscription_to_pop(follow_motion)
    return str(root.GetPath()), len(followers)
