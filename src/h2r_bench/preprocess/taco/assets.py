"""TACO OBJ meshes are centimetres; poses and sealed assets are metres."""

from pathlib import Path
import re

import numpy as np

from ..appearance import appearance_inputs, export_appearance


def mesh_path(root, source_id):
    if not isinstance(source_id, str) or not re.fullmatch(r"(tool|target)_\d{3}", source_id):
        raise ValueError("TACO source ID must include tool/target role and three-digit mesh ID")
    return Path(root) / "object_models_released" / f"{source_id.rsplit('_', 1)[1]}_cm.obj"


def load_mesh(path):
    import trimesh

    mesh = trimesh.load(path, force="mesh", process=False)
    if not len(mesh.faces) or not np.isfinite(mesh.vertices).all():
        raise ValueError(f"Invalid TACO mesh: {path}")
    mesh.apply_scale(.01)
    return mesh


def export_visual(source, mesh, path, *, scale=1.0, fallback=None):
    mesh.export(path)
    export_appearance(source, path, .01*scale, fallback=fallback)


def extra_inputs(root, source_paths):
    return appearance_inputs(source_paths)
