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

"""Frame transformer targets on the gripper sites of the OpenArm assets.

Each gripper of the OpenArm assets carries a grasp site: an ``IsaacSiteAPI`` Xform without mass under its
hand body, which also states the approach direction and grip line of the gripper. The frame transformer
of Isaac Lab tracks rigid bodies only, so a site cannot be its target directly. ``SiteFrameTransformerCfg``
accepts such targets: when the sensor is created, after the scene has been spawned, it reads the pose of
each non-rigid target relative to its closest rigid ancestor from the stage and hands the frame
transformer that body with the pose as offset. Nothing is added to the scene, and the asset stays the
only source of the TCP pose.
"""

from isaaclab.sensors import FrameTransformer, FrameTransformerCfg, OffsetCfg
from isaaclab.utils import configclass


def _site_on_body(frame):
    """Return the frame unchanged if it targets a rigid body, else re-target it to the site's body."""
    from pxr import Gf, UsdGeom, UsdPhysics

    import isaaclab.sim as sim_utils

    prim = sim_utils.find_first_matching_prim(frame.prim_path)
    if prim is None:
        raise ValueError(f"No prim matches the frame target '{frame.prim_path}'")
    body, depth = prim, 0
    while body.IsValid() and not body.HasAPI(UsdPhysics.RigidBodyAPI):
        body, depth = body.GetParent(), depth + 1
    if depth == 0:
        return frame
    if not body.IsValid():
        raise ValueError(f"The frame target {prim.GetPath()} is not below a rigid body")
    # The path below the body must be literal, so dropping it from the pattern gives the body pattern.
    pattern = frame.prim_path.split("/")
    if pattern[-depth:] != str(prim.GetPath()).split("/")[-depth:]:
        raise ValueError(f"The part of '{frame.prim_path}' below its rigid body must not be a pattern")
    site = UsdGeom.XformCache().ComputeRelativeTransform(prim, body)[0]
    offset = Gf.Matrix4d().SetRotate(Gf.Quatd(frame.offset.rot[3], Gf.Vec3d(*frame.offset.rot[:3])))
    offset.SetTranslateOnly(Gf.Vec3d(*frame.offset.pos))
    # Gf matrices act on row vectors: the frame offset applies first, then the site pose.
    pose = Gf.Transform(offset * site)
    quat = pose.GetRotation().GetQuat()
    return frame.replace(
        prim_path="/".join(pattern[:-depth]),
        name=frame.name or prim.GetName(),
        offset=OffsetCfg(pos=tuple(pose.GetTranslation()), rot=(*quat.GetImaginary(), quat.GetReal())),
    )


class SiteFrameTransformer:
    """Create the frame transformer of the active physics backend with site targets resolved."""

    def __new__(cls, cfg: "SiteFrameTransformerCfg"):
        return FrameTransformer(cfg.replace(target_frames=[_site_on_body(frame) for frame in cfg.target_frames]))


@configclass
class SiteFrameTransformerCfg(FrameTransformerCfg):
    """Frame transformer whose target frames may also be site prims below a rigid body."""

    class_type: type = SiteFrameTransformer
