"""Bind source objects to explicit benchmark rigid bodies and joints."""

import numpy as np
from scipy.spatial.transform import Rotation


def bind_physics(reference, arrays, profile, *, replacements=None, strict=True):
    """Rename source IDs and verify every bounded hinge against raw part poses."""
    order = reference["object_geometry"]["part_order"]
    bodies = profile["bodies"]
    ids = [value["source_id"] for value in bodies.values()]
    merged = {root: [part["source_id"] for name, part in assembly["components"].items() if name != root]
              for root, assembly in profile.get("rigid_assemblies", {}).items()}
    merged_ids = [source_id for values in merged.values() for source_id in values]
    retained = ids + merged_ids
    excluded = profile.get("excluded_source_ids", [])
    replaced = set(replacements or {})
    if (not isinstance(excluded, list) or len(set(excluded)) != len(excluded)
            or len(set(retained)) != len(retained) or set(retained) & set(excluded)
            or replaced & (set(retained) | set(excluded)) or set(retained) | set(excluded) | replaced != set(order)):
        raise ValueError("Each source object must be retained once or explicitly excluded")
    indices = [order.index(i) for i in ids]
    arrays = dict(arrays, part_pos_m=arrays["part_pos_m"][:, indices],
                  part_quat_wxyz=arrays["part_quat_wxyz"][:, indices])
    for name, fixed in profile.get("fixed_bodies", {}).items():
        index = list(bodies).index(name)
        arrays["part_pos_m"][:, index] = fixed["pos_m"]
        arrays["part_quat_wxyz"][:, index] = fixed["quat_wxyz"]
    reference = dict(reference, object_geometry={**reference["object_geometry"], "part_order": list(bodies),
                                               "source_ids": dict(zip(bodies, ids))},
                     object_selection={"source_ids": list(order), "retained_source_ids": retained,
                                       "excluded_source_ids": excluded})
    if merged:
        reference["object_selection"]["merged_source_ids"] = merged
    if replaced:
        reference["object_selection"]["replaced_source_ids"] = replacements
    diagnostics = {}
    for name, joint in profile["joints"].items():
        if joint["type"] != "hinge":
            raise ValueError("Only bounded hinges are supported")
        parent, child = [list(bodies).index(joint[k]) for k in ("parent", "child")]
        rp, rc = [Rotation.from_quat(arrays["part_quat_wxyz"][:, i], scalar_first=True) for i in (parent, child)]
        p = rp.inv().apply(arrays["part_pos_m"][:, child] - arrays["part_pos_m"][:, parent])
        r = rp.inv() * rc
        rest = Rotation.from_quat(joint["rest_quat_wxyz"], scalar_first=True)
        delta = rest.inv() * r
        axis = np.asarray(joint["axis"])
        if not np.isclose(np.linalg.norm(axis), 1, atol=1e-8):
            raise ValueError("Joint axis must be normalized")
        q = np.unwrap(delta.as_rotvec() @ axis)
        predicted = rest * Rotation.from_rotvec(q[:, None] * axis)
        pivot = np.asarray(joint["origin_m"])
        predicted_pos = np.asarray(joint["rest_pos_m"]) + rest.apply(pivot) - predicted.apply(np.broadcast_to(pivot, p.shape).copy())
        position = np.linalg.norm(predicted_pos - p, axis=1)
        angle = (predicted.inv() * r).magnitude()
        passed = (position.max() <= profile["validation"]["max_fk_position_m"] and
                  np.rad2deg(angle.max()) <= profile["validation"]["max_fk_rotation_deg"])
        if strict and not passed:
            raise ValueError(f"Source poses exceed fixed FK tolerances for {name}")
        arrays[f"joint_{name}_rad"] = q
        diagnostics[name] = {"max_position_m": float(position.max()), "max_rotation_deg": float(np.rad2deg(angle.max())),
                             "frames": len(q), "reference_poses": "input_poses", "passed": bool(passed)}
    return reference, arrays, diagnostics
