"""Place a sequence in task coordinates: the table top at a common height above a floor at z=0.

Datasets record their scenes in their own frames, so table heights differ between sequences. With
`scene.table.top_height_m` set, the whole scene (hands, objects, table and supports) moves along z by
one offset so the authored table top `scene.table.height_m` lands at that height. A pure translation
along gravity leaves the physics unchanged; the offset is recorded with the demo's recipe.
"""

from copy import deepcopy

import numpy as np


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


def _is_position(key: str) -> bool:
    return key == "part_pos_m" or key.endswith("_mano_trans")


def place(config: dict, arrays: dict, profile, offset: float):
    """Copies of the configuration, the source arrays and the physical profile, moved up by `offset`."""
    unknown = [key for key in arrays if not _is_position(key) and (key.endswith("_m") or "trans" in key)]
    if unknown:
        raise ValueError(f"Source arrays with world positions this placement does not move: {unknown}")
    config, profile = deepcopy(config), deepcopy(profile)
    arrays = {key: value.copy() if _is_position(key) else value for key, value in arrays.items()}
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
