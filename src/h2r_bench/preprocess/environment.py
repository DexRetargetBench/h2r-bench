"""Separate static geometry from tracked objects at the bundle boundary.

Dataset readers and support detection work on source entities. Export keeps the
compiled scene unchanged and gives consumers one explicit, dataset-free layout.
"""

from copy import deepcopy

import numpy as np

from .scene import table_quat


def separate_environment(scene, reference, arrays):
    """Return the canonical scene/reference without changing executable physics."""
    scene, reference, arrays = deepcopy(scene), deepcopy(reference), dict(arrays)
    if "environment" in scene:
        validate_environment(scene, reference, arrays)
        return scene, reference, arrays
    # Recipes retain the exact inputs used to compute the scene identity.
    scene["settings"] = deepcopy(scene["settings"])
    scene["structure"] = deepcopy(scene["structure"])
    settings = scene["settings"]
    table = settings.pop("table")
    shape = ({"shape": "cylinder", "radius_m": table["radius_m"], "length_m": table["thickness_m"]}
             if table.get("shape", "box") == "cylinder" else
             {"shape": "box", "size_m": [*table["size_xy_m"], table["thickness_m"]]})
    environment = {
        "table": {
            "body": "world", "pos_m": [*table["center_xy_m"], table["height_m"] - table["thickness_m"] / 2],
            "quat_wxyz": table_quat(table), **shape,
            "collision_geoms": ["table"], "contact": deepcopy(settings["contact"]),
            "basis": "Authored finite tabletop", "source_id": None, "contact_role": "table",
        }
    }
    if settings.pop("floor", False):
        environment["floor"] = {
            "body": "world", "pos_m": [0., 0., 0.], "quat_wxyz": [1., 0., 0., 0.], "shape": "plane",
            "collision_geoms": ["floor"], "contact": deepcopy(settings["contact"]),
            "basis": "Benchmark floor at z=0 below the common table height", "source_id": None,
            "contact_role": "environment",
        }
    for name, support in settings.pop("supports", {}).items():
        environment[f"support_{name}"] = {
            "body": "world", "shape": "box", "source_id": None, "contact_role": "table",
            **deepcopy(support), "collision_geoms": [f"support_{name}"],
            "contact": deepcopy(settings["contact"]),
        }
    structure = scene["structure"]
    objects = {}
    fixed = structure.pop("fixed_bodies", {})
    for name, pose in fixed.items():
        if name in environment:
            raise ValueError(f"Duplicate environment entity: {name}")
        environment[name] = {
            "body": f"object_{name}", "shape": "mesh", "source_id": pose["source_id"],
            "contact_role": "environment",
            "pos_m": pose["pos_m"], "quat_wxyz": pose["quat_wxyz"],
            "resources": scene["resources"].pop(name),
            "collision_geoms": [g for g in scene["compiled"]["geoms"]
                                if g.startswith(f"{name}_collision_")],
            "contact": deepcopy(settings["contact"]),
            "basis": pose["reason"], "freeze": deepcopy(pose),
        }
        scene["parts"].pop(name)
        structure["bodies"].pop(name)
    # This field now describes only fixed *interaction roots*, if any.
    structure["fixed_bodies"] = {}
    for root in structure["roots"]:
        parts = {root: f"object_{root}"}
        joints = {}
        pending = dict(structure["joints"])
        while pending:
            ready = [n for n, j in pending.items() if j["parent"] in parts]
            if not ready:
                break  # Remaining joints belong to another object.
            for name in ready:
                joint = pending.pop(name)
                parts[joint["child"]] = f"object_{joint['child']}"
                joints[name] = {**joint, "mjcf_name": f"object_{name}",
                                "reference_key": f"joint_{name}_rad"}
        objects[root] = {"root": {"part": root, "body": f"object_{root}",
                                  "joint": f"object_{root}_free", "motion": "free"},
                         "parts": parts, "joints": joints}
    scoring = list(structure["scoring_parts"])
    old_geometry = reference["object_geometry"]
    order = [name for name in old_geometry["part_order"] if name in scene["parts"]]
    columns = [old_geometry["part_order"].index(name) for name in order]
    for field in ("part_pos_m", "part_quat_wxyz"):
        arrays[field] = arrays[field][:, columns].copy()
    old_geometry["part_order"] = order
    if "source_ids" in old_geometry:
        old_geometry["source_ids"] = {n: old_geometry["source_ids"][n] for n in order}
    if "object_selection" in reference:
        reference["object_selection"]["interaction_source_ids"] = list(old_geometry["source_ids"].values())
        reference["object_selection"]["environment_source_ids"] = [
            e["source_id"] for e in environment.values() if e["source_id"] is not None]
    scene.update(environment=environment, interaction_objects=objects, scoring_parts=scoring)
    validate_environment(scene, reference, arrays)
    return scene, reference, arrays


def validate_environment(scene, reference, arrays):
    """Check the public partition and asset bindings, independent of a simulator."""
    environment, objects = scene["environment"], scene["interaction_objects"]
    parts, joints, roots = {}, set(), set()
    for name, obj in objects.items():
        if not name or not obj["parts"] or set(parts) & set(obj["parts"]):
            raise ValueError("Interaction parts must have unique identities")
        root = obj["root"]
        if root["part"] not in obj["parts"] or root["body"] != obj["parts"][root["part"]]:
            raise ValueError("Invalid interaction root binding")
        if root["motion"] not in {"free", "fixed"} or (root["motion"] == "free") != bool(root["joint"]):
            raise ValueError("Invalid interaction root motion")
        if root["joint"] and root["joint"] in roots:
            raise ValueError("Duplicate interaction root joint")
        if root["joint"]:
            roots.add(root["joint"])
        if joints & set(obj["joints"]):
            raise ValueError("Interaction joint IDs must be globally unique")
        joints.update(obj["joints"])
        reached = {root["part"]}
        pending = dict(obj["joints"])
        while pending:
            ready = [n for n, j in pending.items() if j["parent"] in reached]
            if not ready:
                raise ValueError("Disconnected interaction joints")
            for key in ready:
                joint = pending.pop(key)
                if joint["type"] != "hinge" or joint["child"] in reached or joint["child"] not in obj["parts"]:
                    raise ValueError("Invalid interaction joint tree")
                if joint["reference_key"] not in arrays:
                    raise ValueError("Missing interaction joint reference")
                reached.add(joint["child"])
        if reached != set(obj["parts"]):
            raise ValueError("Incomplete interaction object")
        parts.update(obj["parts"])
    order = reference["object_geometry"]["part_order"]
    if (not objects or set(parts) != set(order) or len(order) != len(parts)
            or set(parts) != set(scene["parts"]) or set(parts) != set(scene["resources"])
            or len(set(parts.values())) != len(parts)):
        raise ValueError("Interaction assets and reference columns disagree")
    targets = scene["scoring_parts"]
    if not targets or len(set(targets)) != len(targets) or not set(targets) <= set(parts):
        raise ValueError("Invalid interaction scoring parts")
    if any(arrays[k].shape != (len(arrays["time_s"]), len(order), size)
           for k, size in (("part_pos_m", 3), ("part_quat_wxyz", 4))):
        raise ValueError("Invalid interaction reference shape")
    geoms = set()
    for name, entity in environment.items():
        if entity["contact_role"] not in {"table", "environment"}:
            raise ValueError("Invalid environment contact role")
        pos, quat = np.asarray(entity["pos_m"]), np.asarray(entity["quat_wxyz"])
        if (not name or name in parts or entity["body"] in parts.values()
                or pos.shape != (3,) or quat.shape != (4,) or not np.isfinite(pos).all()
                or not np.isfinite(quat).all() or not np.isclose(np.linalg.norm(quat), 1, atol=1e-8)):
            raise ValueError("Invalid static environment binding or pose")
        if entity["shape"] == "box":
            size = np.asarray(entity["size_m"])
            if size.shape != (3,) or not np.isfinite(size).all() or np.any(size <= 0):
                raise ValueError("Invalid environment box")
        elif entity["shape"] == "cylinder":  # axis along the local z axis
            size = np.asarray([entity["radius_m"], entity["length_m"]], dtype=float)
            if not np.isfinite(size).all() or np.any(size <= 0):
                raise ValueError("Invalid environment cylinder")
        elif entity["shape"] == "mesh":
            if not entity["resources"]["visual"] or not entity["resources"]["collision"]:
                raise ValueError("Environment mesh requires visual and collision assets")
        elif entity["shape"] == "plane":  # The infinite floor at z=0.
            if name != "floor" or entity["body"] != "world" or not np.allclose(pos, 0) or not np.allclose(quat, [1, 0, 0, 0]):
                raise ValueError("Only the floor is a plane: in the world at z=0, unrotated")
        else:
            raise ValueError("Unsupported environment shape")
        if not entity["collision_geoms"] or geoms.intersection(entity["collision_geoms"]):
            raise ValueError("Environment collision geometry must belong to one entity")
        geoms.update(entity["collision_geoms"])
