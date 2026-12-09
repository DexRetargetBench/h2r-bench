"""Nominal physics profiles of HOT3D objects (`preprocess/hot3d/objects/<uid>.yaml`).

HOT3D measures no masses: a profile holds a nominal mass by object category and size, spread uniformly
over the surface of the source mesh (a thin shell) for the center of mass and the inertia. The profiles of
the selected tasks were authored the same way; `shell_inertia` reproduces them.
"""

from pathlib import Path

import numpy as np
import yaml

from h2r_io.files import sha256

from .assets import load_mesh, mesh_path

# Nominal masses (kg) by object, from the object category and its mesh size; not measured.
NOMINAL_MASS_KG = {
    "aria_small": 0.075, "birdhouse_toy": 0.4, "bottle_bbq": 0.35, "bottle_mustard": 0.35, "bottle_ranch": 0.35,
    "bowl": 0.4, "can_parmesan": 0.25, "can_soup": 0.35, "can_tomato_sauce": 0.25, "carton_milk": 0.5,
    "carton_oj": 0.5, "cellphone": 0.17, "coffee_pot": 0.4, "dino_toy": 0.2, "dumbbell_5lb": 2.27,
    "dvd_remote": 0.1, "flask": 0.6, "food_vegetables": 0.2, "food_waffles": 0.05, "holder_black": 0.1,
    "holder_gray": 0.1, "keyboard": 0.5, "mouse": 0.09, "mug_patterned": 0.3, "mug_white": 0.3,
    "plate_bamboo": 0.12, "potato_masher": 0.15, "puzzle_toy": 0.15, "spatula_red": 0.06, "spoon_wooden": 0.05,
    "vase": 0.4, "whiteboard_eraser": 0.06, "whiteboard_marker": 0.015,
}


def shell_inertia(mesh, mass):
    """Center of mass (3,) and inertia about it (3, 3) of `mass` spread uniformly over the mesh triangles."""
    tri = mesh.vertices[mesh.faces]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    corners = tri.sum(1)
    com = (area[:, None] * corners / 3).sum(0) / area.sum()
    second = (area[:, None, None] / 12 * (np.einsum("fki,fkj->fij", tri, tri)
                                          + np.einsum("fi,fj->fij", corners, corners))).sum(0) * mass / area.sum()
    inertia = np.trace(second) * np.eye(3) - second - mass * (com @ com * np.eye(3) - np.outer(com, com))
    return com, inertia


def object_profile(root, uid, name):
    """The single body of an object profile file."""
    path = mesh_path(root, uid)
    mass = NOMINAL_MASS_KG[name]
    com, inertia = shell_inertia(load_mesh(path), mass)
    return {"source_id": uid, "mass_kg": mass, "com_m": com.tolist(), "inertia_kg_m2": inertia.tolist(),
            "provenance": "benchmark_nominal",
            "basis": f"{name}: nominal mass based on object category and scale; uniform thin-shell integration "
                     "over the complete transformed source triangles. Not measured HOT3D dynamics.",
            "source_mesh_sha256": sha256(path)}


def write_object_profiles(root, names, directory):
    """Write `<uid>.yaml` for every object of `names` (uid -> name) without one; returns the new paths."""
    written = []
    for uid, name in sorted(names.items()):
        target = Path(directory) / f"{uid}.yaml"
        if target.exists():
            continue
        body = object_profile(root, uid, name)
        target.write_text("# @package _global_\n" + yaml.safe_dump({"physical": {"bodies": {"target": body}}},
                                                                    sort_keys=False, width=110))
        written.append(target)
    return written
