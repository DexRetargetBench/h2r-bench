"""HOI4D rigid CAD models (`HOI4D_CAD_Model_for_release/rigid/<category>/<id>.obj`), in metres."""

from pathlib import Path
import re

from ..appearance import appearance_inputs, export_appearance


def mesh_path(root, source_id):
    """`<category>_<id>`, e.g. Kettle_026."""
    found = re.fullmatch(r"([A-Za-z]+)_(\d{3})", str(source_id))
    if not found:
        raise ValueError(f"Invalid HOI4D object: {source_id}")
    return Path(root) / "HOI4D_CAD_Model_for_release" / "rigid" / found.group(1) / f"{found.group(2)}.obj"


def load_mesh(path):
    import trimesh

    return trimesh.load_mesh(path, process=False, skip_materials=True)


def export_visual(source, mesh, path, *, scale=1.0, fallback=None):
    mesh.export(path)
    export_appearance(source, path, scale, fallback=fallback)


def extra_inputs(root, source_paths):
    return appearance_inputs(source_paths)
