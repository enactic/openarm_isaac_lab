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

"""Resolve OpenArm release assets and articulation frames."""

import os
from functools import lru_cache
from pathlib import Path

from isaaclab.sim.utils import clone

ASSET_REPO = "enactic/openarm-isaac-assets"
ASSET_REVISION = "58598e637d715e43bf88bab35025bb265e2dc5bd"
MODELS = ("v1_single", "v1_bimanual", "v2_bimanual", "v2_cell")


LIBRARY_FOLDER = "OpenArm_Library/usd"

# Cell paths relative to the robot instance, shared by contact sensors and the front viewport.
CELL_COLLIDER_PREFIX = "Environment/openarm_cell_base_link/collisions/openarm_cell_base_link_"
CELL_WALL_COLLIDERS = {
    wall: f"{CELL_COLLIDER_PREFIX}cell_{wall}_col_collision/box" for wall in ("left_wall", "right_wall", "front_wall")
}


@lru_cache(maxsize=1)
def _published_library():
    from concurrent.futures import ThreadPoolExecutor

    from huggingface_hub import HfApi, constants, hf_hub_download, snapshot_download
    from huggingface_hub.hf_api import RepoFile

    download = dict(repo_id=ASSET_REPO, repo_type="dataset", revision=ASSET_REVISION)
    if not constants.HF_HUB_OFFLINE:
        # List only the Library folder and fetch its files one by one. snapshot_download lists a dataset of
        # more than 1000 files as a generator, which tqdm 4.70 rejects ("min() iterable argument is empty").
        files = [
            entry.path
            for entry in HfApi().list_repo_tree(path_in_repo=LIBRARY_FOLDER, recursive=True, **download)
            if isinstance(entry, RepoFile)
        ]
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(lambda name: hf_hub_download(filename=name, **download), files))
    # With every file in the cache this only resolves the local snapshot folder.
    snapshot = snapshot_download(allow_patterns=[LIBRARY_FOLDER + "/**"], local_files_only=True, **download)
    return Path(snapshot) / LIBRARY_FOLDER


def asset_usd_path(case):
    if case not in MODELS:
        raise ValueError(f"Unknown OpenArm configuration: {case}")
    override = os.environ.get("OPENARM_USD_DIR")
    directory = Path(override).expanduser().resolve() if override else _published_library()
    path = directory / f"openarm_{case}.usd"
    if not path.is_file():
        raise FileNotFoundError(f"Missing OpenArm entry: {path}")
    return str(path)


def cell_base_path(usd_path):
    """Path of the Cell's physical base: the body that its one fixed joint to the world holds."""
    from pxr import Usd, UsdPhysics

    stage = Usd.Stage.Open(str(usd_path))
    if not stage or not stage.GetDefaultPrim():
        raise ValueError(f"Invalid Cell USD: {usd_path}")
    anchors = [
        UsdPhysics.Joint(p)
        for p in stage.Traverse()
        if p.IsA(UsdPhysics.FixedJoint) and not UsdPhysics.Joint(p).GetBody0Rel().GetTargets()
    ]
    if len(anchors) != 1 or len(anchors[0].GetBody1Rel().GetTargets()) != 1:
        raise ValueError(f"Expected one fixed world anchor in {usd_path}")
    return anchors[0].GetBody1Rel().GetTargets()[0]


def _runtime_usd_cfg(cfg):
    """Select the release variant using the resolved scene physics backend."""
    from isaaclab.sim import SimulationContext
    from isaaclab_newton.physics import NewtonCfg
    from isaaclab_newton.sim.schemas import MujocoRigidBodyCfg
    from isaaclab_physx.physics import PhysxCfg

    physics = SimulationContext.instance().cfg.physics
    if isinstance(physics, NewtonCfg):
        # Isaac Lab's disable_gravity reaches PhysX only. On Newton, MuJoCo's gravity compensation of the bodies does
        # the same, so a robot configured without gravity behaves alike on both backends. (The gravity compensation
        # switch of the arm actions is separate: it adds the gravity torques to the joint drives.)
        props = MujocoRigidBodyCfg(gravcomp=1.0) if cfg.rigid_props and cfg.rigid_props.disable_gravity else None
        cfg = cfg.replace(variants={"Newton": "Enabled"}, rigid_props=props)
    elif isinstance(physics, PhysxCfg):
        cfg = cfg.replace(variants={"PhysX": "Enabled"})
    else:
        raise ValueError(f"Unsupported OpenArm physics backend: {type(physics).__name__}")
    return cfg


def apply_mujoco_gripper_settings(robot):
    """Author the gripper settings for Newton's MuJoCo solver on a spawned robot.

    The Newton variant carries the finger material and coupling, and leaves the contact, coupling
    and stop response to the solver. These are the values of the asset's MuJoCo variant, which the
    asset's runtime notes list for Newton scenes that grasp objects.
    """
    from pxr import Sdf, Usd, UsdPhysics

    def author(prim, schema, values):
        prim.AddAppliedSchema(schema)
        for name, value in values.items():
            kind = Sdf.ValueTypeNames.Int if isinstance(value, int) else Sdf.ValueTypeNames.DoubleArray
            prim.CreateAttribute(name, kind).Set(value)

    for prim in Usd.PrimRange(robot):
        if prim.IsA(UsdPhysics.Joint) and "finger_joint" in prim.GetName():
            author(
                prim,
                "MjcJointAPI",
                {"mjc:solreflimit": [0.02, 1.0], "mjc:solimplimit": [0.9, 0.95, 0.001, 0.5, 2.0]},
            )
            if prim.GetRelationship("newton:mimicJoint").GetTargets():
                author(
                    prim,
                    "MjcEqualityJointAPI",
                    {"mjc:solref": [0.005, 1.0], "mjc:solimp": [0.95, 0.99, 0.001, 0.5, 2.0]},
                )
        elif prim.HasAPI(UsdPhysics.CollisionAPI) and prim.GetName().split("_")[0] == "finger":
            # V1 has one collider per finger, named "finger"; V2 has five, "finger_inner_00" to "finger_outer_04".
            author(prim, "MjcCollisionAPI", {"mjc:condim": 4, "mjc:priority": 1, "mjc:solref": [0.005, 1.0]})


@clone
def spawn_openarm(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """Spawn an OpenArm robot with the variant of the active physics backend.

    The robot is spawned and its Newton settings are authored once; ``clone`` then copies the finished prim to every
    other matching environment, so that all instances carry the same settings.
    """
    from isaaclab.sim.spawners.from_files.from_files import spawn_from_usd_file

    cfg = _runtime_usd_cfg(cfg)
    prim = spawn_from_usd_file(prim_path, cfg.usd_path, cfg, translation, orientation)
    if "Newton" in cfg.variants:
        apply_mujoco_gripper_settings(prim)
    return prim


@clone
def spawn_usd_at_articulation_root(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """Place the physical root at init_state while preserving the static enclosure.

    Lab uses init_state for both the asset container and its articulation root.
    These frames differ when the Cell entry is normalized for publication.
    Resolve the internal base transform so both old and normalized USDs work.
    As in :func:`spawn_openarm`, every instance is a copy of the finished first one.
    """
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.Open(cfg.usd_path)
    base = stage.GetPrimAtPath(cell_base_path(cfg.usd_path))
    root = stage.GetDefaultPrim()
    if not base or not root:
        raise ValueError(f"Missing Cell entry or articulation root in {cfg.usd_path}")
    cache = UsdGeom.XformCache()
    base_in_asset = cache.GetLocalToWorldTransform(base) * cache.GetLocalToWorldTransform(root).GetInverse()
    position = translation if translation is not None else (0.0, 0.0, 0.0)
    rotation = orientation if orientation is not None else (0.0, 0.0, 0.0, 1.0)
    desired = Gf.Matrix4d().SetRotate(Gf.Quatd(rotation[3], Gf.Vec3d(*rotation[:3])))
    desired.SetTranslateOnly(Gf.Vec3d(*position))
    placement = Gf.Transform(base_in_asset.GetInverse() * desired)
    quat = placement.GetRotation().GetQuat()
    from isaaclab.sim.spawners.from_files.from_files import spawn_from_usd_file

    cfg = _runtime_usd_cfg(cfg)
    prim = spawn_from_usd_file(
        prim_path,
        cfg.usd_path,
        cfg,
        translation=tuple(placement.GetTranslation()),
        orientation=(*quat.GetImaginary(), quat.GetReal()),
        **kwargs,
    )
    if "Newton" in cfg.variants:
        # Newton takes a non-identity world-side pose of a world anchor as absolute coordinates,
        # which would leave the robot at the asset origin instead of in its environment.
        # With an identity pose it derives the anchor from the placed base body.
        for joint in Usd.PrimRange(prim):
            if joint.IsA(UsdPhysics.FixedJoint) and not UsdPhysics.Joint(joint).GetBody0Rel().GetTargets():
                UsdPhysics.Joint(joint).GetLocalPos0Attr().Set(Gf.Vec3f(0.0))
                UsdPhysics.Joint(joint).GetLocalRot0Attr().Set(Gf.Quatf(1.0))
        apply_mujoco_gripper_settings(prim)
    if cfg.workstation_collisions is not None:
        for shape in Usd.PrimRange(prim.GetChild("Environment")):
            if shape.HasAPI(UsdPhysics.CollisionAPI):
                UsdPhysics.CollisionAPI(shape).CreateCollisionEnabledAttr().Set(cfg.workstation_collisions)
    return prim
