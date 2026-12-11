"""HRDexDB v2 object meshes (`assets/mesh_v2/<object>/<object>.obj`), in metres."""

from pathlib import Path
import re

from ..appearance import appearance_inputs, export_appearance


def mesh_path(root, name):
    if not isinstance(name, str) or not re.fullmatch(r"[a-z0-9_]+", name):
        raise ValueError(f"Invalid HRDexDB object name: {name}")
    return Path(root) / "assets" / "mesh_v2" / name / f"{name}.obj"


def load_mesh(path):
    import trimesh

    return trimesh.load_mesh(path, process=False, skip_materials=True)


def export_visual(source, mesh, path, *, scale=1.0, fallback=None):
    mesh.export(path)
    export_appearance(source, path, scale, fallback=fallback)


def extra_inputs(root, source_paths):
    return appearance_inputs(source_paths)
