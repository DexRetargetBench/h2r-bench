"""Collapse explicitly selected source parts into one rigid interaction body."""

from copy import deepcopy

import numpy as np
from scipy.spatial.transform import Rotation
import trimesh

from ..appearance import export_appearance
from h2r_io.files import write_json
from ..collision import build_collision
from ..physics import complete_part


def collapse_assemblies(profile, source_reference, raw, meshes, scales):
    """Freeze component poses at an authored source frame and combine their inertials."""
    profile = deepcopy(profile)
    order = source_reference["object_geometry"]["part_order"]
    merged_meshes, used = {}, set()
    for root, spec in profile.get("rigid_assemblies", {}).items():
        names = [root, *spec["parts"]]
        if (set(spec) != {"parts", "freeze_source_frame", "basis"} or not spec["basis"]
                or root not in profile["roots"] or len(names) < 2
                or len(set(names)) != len(names) or used.intersection(names)
                or not set(names) <= profile["bodies"].keys()
                or set(names).intersection(profile.get("fixed_bodies", {}))):
            raise ValueError("Rigid assemblies require disjoint dynamic parts and a free root")
        frames = np.flatnonzero(raw["source_frame"] == spec["freeze_source_frame"])
        if len(frames) != 1:
            raise ValueError("Rigid assembly freeze_source_frame must lie in the selected window")
        frame = int(frames[0])
        root_index = order.index(profile["bodies"][root]["source_id"])
        root_rotation = Rotation.from_quat(raw["part_quat_wxyz"][frame, root_index], scalar_first=True)
        root_position = raw["part_pos_m"][frame, root_index]
        components, geometry, masses, centers, inertias = {}, [], [], [], []
        for name in names:
            body = profile["bodies"][name]
            if "collision_primitive" in body:
                raise ValueError("Rigid assembly components currently require mesh collision geometry")
            source_id = body["source_id"]
            index = order.index(source_id)
            rotation = root_rotation.inv() * Rotation.from_quat(
                raw["part_quat_wxyz"][frame, index], scalar_first=True)
            position = root_rotation.inv().apply(raw["part_pos_m"][frame, index] - root_position)
            components[name] = {"source_id": source_id, "pos_m": position.tolist(),
                                "quat_wxyz": rotation.as_quat(scalar_first=True).tolist()}
            transform = np.eye(4)
            transform[:3, :3], transform[:3, 3] = rotation.as_matrix(), position
            geometry.append(meshes[source_id].copy().apply_transform(transform))
            physical = complete_part(meshes[source_id], body, 1000., geometry_scale=scales[source_id])
            masses.append(physical["mass_kg"])
            centers.append(rotation.apply(physical["com_m"]) + position)
            inertias.append(rotation.as_matrix() @ physical["inertia_kg_m2"] @ rotation.as_matrix().T)
        mass = sum(masses)
        center = np.average(centers, axis=0, weights=masses)
        inertia = sum(tensor + m * (np.dot(delta, delta) * np.eye(3) - np.outer(delta, delta))
                      for tensor, m, delta in zip(inertias, masses, np.asarray(centers) - center))
        scale = scales[profile["bodies"][root]["source_id"]]
        profile["bodies"][root].update(mass_kg=mass, com_m=(center / scale).tolist(),
            inertia_kg_m2=(inertia / scale**2).tolist(), provenance="benchmark_nominal",
            basis=spec["basis"] + " Component masses summed; COM and inertia transformed with the parallel-axis theorem.")
        for name in names[1:]:
            del profile["bodies"][name]
        profile["roots"] = [name for name in profile["roots"] if name not in names[1:]]
        profile["scoring_parts"] = list(dict.fromkeys(
            root if name in names else name for name in profile["scoring_parts"]))
        for name, joint in list(profile["joints"].items()):
            connected = {joint["parent"], joint["child"]}
            if connected <= set(names):
                del profile["joints"][name]
            elif connected.intersection(names):
                raise ValueError("A rigid assembly must include its complete articulated tree")
        profile["rigid_assemblies"][root] = {**spec, "components": components}
        merged_meshes[root] = trimesh.util.concatenate(geometry)
        used.update(names)
    return profile, merged_meshes


def component_transform(component):
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_quat(component["quat_wxyz"], scalar_first=True).as_matrix()
    transform[:3, 3] = component["pos_m"]
    return transform


def export_visual(name, assembly, sources, scales, destination):
    """Pack source textures into one visual mesh without changing triangle geometry."""
    meshes = []
    for component in assembly["components"].values():
        source_id = component["source_id"]
        mesh = trimesh.load_mesh(sources[source_id], process=False)
        mesh.apply_scale(scales[source_id])
        mesh.apply_transform(component_transform(component))
        meshes.append(mesh)
    combined = trimesh.util.concatenate(meshes)
    if combined.visual.kind == "texture":
        combined.visual.material.name = f"{name}_material"
    text, textures = trimesh.exchange.obj.export_obj(
        combined, return_texture=True, mtl_name=f"{name}.mtl", digits=12)
    target = destination / f"{name}_visual.obj"
    target.write_text(text)
    for filename, content in (textures or {}).items():
        (destination / filename).write_bytes(content)
    appearance = export_appearance(target, target)
    appearance.update(source_obj=f"meshes/{target.name}", rigid_assembly=assembly)
    write_json(target.with_suffix(".appearance.json"), appearance)


def export_collision(name, assembly, meshes, settings, overrides, cache, destination):
    """Reuse each component's convex decomposition, then rigidly transform its pieces."""
    files = []
    for part, component in assembly["components"].items():
        source_id = component["source_id"]
        options = overrides.get(source_id, {})
        if not set(options) <= set(settings):
            raise ValueError(f"Unknown collision overrides for {part}")
        pieces = build_collision(meshes[source_id], {**settings, **options}, cache,
                                 destination, f"{name}_{part}")
        for filename in pieces:
            path = destination.parent / filename
            mesh = trimesh.load_mesh(path, process=False)
            mesh.apply_transform(component_transform(component))
            mesh.export(path)
        files.extend(pieces)
    return files
