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

"""Viewport exposure profiles, kept separate from the exposure of the cameras mounted on the robot."""

_EXPOSURE_PREFIXES = ("exposure", "omni:rtx:autoExposure:")
_EXPOSURE_SCHEMAS = ("OmniRtxCameraExposureAPI", "OmniRtxCameraAutoExposureAPI")


def _apply_viewport_exposure(settings, film_iso):
    # ACES tone mapping, 1/50 s, f/5, automatic exposure off.
    values = {
        "/rtx/post/histogram/enabled": False,
        "/rtx/post/tonemap/op": 6,
        "/rtx/post/tonemap/filmIso": film_iso,
        "/rtx/post/tonemap/exposureTime": 0.02,
        "/rtx/post/tonemap/fNumber": 5.0,
    }
    for path, value in values.items():
        settings.set(path, value)
    return values


def apply_default_exposure(settings):
    """Viewport exposure for the brighter Reach dome of the default environment: ISO 100."""
    return _apply_viewport_exposure(settings, 100.0)


def snapshot_robot_camera_exposure(robot_prim):
    """Read the composed USD exposure of every camera below ``robot_prim``, including overrides.

    Call this before the renderer initializes.
    """
    from pxr import Usd, UsdGeom

    result = {}
    for prim in Usd.PrimRange(robot_prim):
        if not prim.IsA(UsdGeom.Camera):
            continue
        attrs = {
            a.GetName(): (a.GetTypeName(), a.Get())
            for a in prim.GetAttributes()
            if a.GetName().startswith(_EXPOSURE_PREFIXES) and a.HasAuthoredValueOpinion() and a.Get() is not None
        }
        if attrs:
            result[str(prim.GetPath())] = {
                "attributes": attrs,
                "schemas": [s for s in prim.GetAppliedSchemas() if s.startswith(_EXPOSURE_SCHEMAS)],
            }
    return result


def restore_robot_camera_exposure(stage, snapshot):
    """Restore a snapshot of :func:`snapshot_robot_camera_exposure` after the renderer warm-up.

    Isaac Sim 6.1 could copy the viewport exposure onto the robot cameras on the first Replicator step; call this
    after that step. All writes stay in the session layer; lights and viewport exposure are unchanged.
    """
    from pxr import Usd

    with Usd.EditContext(stage, stage.GetSessionLayer()):
        for path, saved in snapshot.items():
            prim = stage.GetPrimAtPath(path)
            for schema in list(prim.GetAppliedSchemas()):
                if schema.startswith(_EXPOSURE_SCHEMAS) and schema not in saved["schemas"]:
                    prim.RemoveAppliedSchema(schema)
            for schema in saved["schemas"]:
                prim.AddAppliedSchema(schema)
            for attr in list(prim.GetAttributes()):
                if attr.GetName().startswith(_EXPOSURE_PREFIXES) and attr.GetName() not in saved["attributes"]:
                    prim.RemoveProperty(attr.GetName())
            for name, (type_name, value) in saved["attributes"].items():
                prim.CreateAttribute(name, type_name).Set(value)
    return list(snapshot)
