"""Place a sequence in task coordinates: the table top at a common height above a floor at z=0.

Datasets record their scenes in their own frames, so table heights differ between sequences. With
`scene.table.top_height_m` set, the whole scene (hands, objects, table and supports) moves along z by
one offset so the authored table top `scene.table.height_m` lands at that height. A version may also set
`scene.placement`: the scene then turns by `yaw_deg` about the vertical and moves so the table center lands
at `table_center_xy_m`, for a robot fixed in task coordinates. A rigid motion that keeps gravity vertical
leaves the physics unchanged; it is recorded with the demo's recipe.
"""

from copy import deepcopy

import numpy as np
from scipy.spatial.transform import Rotation


def scene_offset(config: dict) -> float | None:
    """The z translation from dataset to task coordinates, or None to keep the dataset frame."""
    table = config["scene"]["table"]
    top = table.get("top_height_m")
    if top is None:
        if config["scene"].get("floor"):
            raise ValueError("scene.floor needs scene.table.top_height_m: the floor is placed below the common table")
        return None
    if type(top) not in (int, float) or not np.isfinite(top) or top <= table["thickness_m"]:
        raise ValueError("scene.table.top_height_m must be a finite height above the table thickness")
    return float(top) - float(table["height_m"])


def scene_turn(config: dict) -> dict | None:
    """The turn about the vertical and the horizontal shift of `scene.placement`, or None without one.

    The scene turns by `yaw_deg` about the world z axis, then moves so the table center lands at
    `table_center_xy_m`.
    """
    placement = config["scene"].get("placement")
    if placement is None:
        return None
    if not isinstance(placement, dict) or set(placement) != {"table_center_xy_m", "yaw_deg"}:
        raise ValueError("scene.placement requires exactly table_center_xy_m and yaw_deg")
    if config["scene"]["table"].get("top_height_m") is None:
        raise ValueError("scene.placement needs scene.table.top_height_m")
    yaw, target = placement["yaw_deg"], placement["table_center_xy_m"]
    if type(yaw) not in (int, float) or not np.isfinite(yaw):
        raise ValueError("scene.placement.yaw_deg must be given for each sequence as a finite angle")
    if (not isinstance(target, list) or len(target) != 2
            or not all(type(v) in (int, float) and np.isfinite(v) for v in target)):
        raise ValueError("scene.placement.table_center_xy_m must be two finite coordinates")
    rotation = _yaw_matrix(yaw)
    shift = np.asarray(target, dtype=float) - rotation @ np.asarray(config["scene"]["table"]["center_xy_m"], dtype=float)
    return {"yaw_deg": float(yaw), "shift_xy_m": shift.tolist()}


def _yaw_matrix(yaw_deg: float) -> np.ndarray:
    """The 2x2 rotation by `yaw_deg`, exact for multiples of 90 degrees."""
    if yaw_deg % 90 == 0:
        cos, sin = [(1, 0), (0, 1), (-1, 0), (0, -1)][int(yaw_deg // 90) % 4]
    else:
        cos, sin = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
    return np.array([[cos, -sin], [sin, cos]], dtype=float)


def _is_position(key: str) -> bool:
    return key == "part_pos_m" or key.endswith("_mano_trans")


def _is_orientation(key: str) -> bool:
    """World orientations: object poses and each hand's MANO rotations, whose first entry is the wrist's."""
    return key == "part_quat_wxyz" or key.endswith("_mano_quat")


def _turn(config: dict, arrays: dict, profile, turn: dict):
    """Turn the copies of `place` about the vertical and shift them horizontally, before the z offset."""
    unknown = [key for key in arrays if not _is_orientation(key) and ("quat" in key or "rot" in key)]
    if unknown:
        raise ValueError(f"Source arrays with world orientations this placement does not turn: {unknown}")
    rotation, shift = _yaw_matrix(turn["yaw_deg"]), np.asarray(turn["shift_xy_m"], dtype=float)
    spin = Rotation.from_euler("z", turn["yaw_deg"], degrees=True)

    def position(value):
        value = np.asarray(value, dtype=float)
        return np.concatenate([value[..., :2] @ rotation.T + shift, value[..., 2:]], axis=-1)

    def orientation(value):
        value = np.asarray(value, dtype=float)
        return (spin * Rotation.from_quat(value.reshape(-1, 4), scalar_first=True)).as_quat(
            scalar_first=True).reshape(value.shape)

    for key in arrays:
        if _is_orientation(key):
            arrays[key] = arrays[key].copy()
        if _is_position(key):
            arrays[key][...] = position(arrays[key])
        elif key == "part_quat_wxyz":
            arrays[key][...] = orientation(arrays[key])
        elif _is_orientation(key):
            arrays[key][:, 0] = orientation(arrays[key][:, 0])  # the wrist; finger rotations are relative
    table = config["scene"]["table"]
    table["center_xy_m"] = [float(value) for value in config["scene"]["placement"]["table_center_xy_m"]]
    # A support can already be rotated relative to the source demonstration.
    yaw = table.pop("yaw_deg", 0.0) + turn["yaw_deg"]
    if table.get("shape", "box") == "box" and yaw % 180:
        if yaw % 90 == 0:  # A quarter turn keeps the box axis-aligned: its sides swap.
            table["size_xy_m"] = list(reversed(table["size_xy_m"]))
        else:  # The box turns about its center; a half turn maps it onto itself.
            table["yaw_deg"] = (yaw + 90) % 180 - 90
    for item in [*config["scene"].get("supports", {}).values(), *(profile or {}).get("fixed_bodies", {}).values()]:
        item["pos_m"] = position(item["pos_m"]).tolist()
        item["quat_wxyz"] = orientation(item["quat_wxyz"]).tolist()


def place(config: dict, arrays: dict, profile, offset: float, turn: dict | None = None):
    """Copies of the configuration, the source arrays and the physical profile, moved up by `offset`.

    With a `turn` (scene_turn), the scene first turns about the vertical and shifts horizontally.
    """
    unknown = [key for key in arrays if not _is_position(key) and (key.endswith("_m") or "trans" in key)]
    if unknown:
        raise ValueError(f"Source arrays with world positions this placement does not move: {unknown}")
    config, profile = deepcopy(config), deepcopy(profile)
    arrays = {key: value.copy() if _is_position(key) else value for key, value in arrays.items()}
    if turn is not None:
        _turn(config, arrays, profile, turn)
    for key in arrays:
        if _is_position(key):
            arrays[key][..., 2] += offset
    scene = config["scene"]
    scene["table"]["height_m"] = float(scene["table"]["height_m"]) + offset
    for support in scene.get("supports", {}).values():
        support["pos_m"] = [*support["pos_m"][:2], float(support["pos_m"][2]) + offset]
    for body in (profile or {}).get("fixed_bodies", {}).values():
        body["pos_m"] = [*body["pos_m"][:2], float(body["pos_m"][2]) + offset]
    return config, arrays, profile
