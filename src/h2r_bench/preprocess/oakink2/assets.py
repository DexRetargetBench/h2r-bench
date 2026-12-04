"""Explicit source meshes and benchmark physical bindings, never affordance joints."""

from pathlib import Path

from ..appearance import appearance_inputs, export_appearance


def mesh_path(root, object_id):
    if Path(object_id).name != object_id or object_id in {"", ".", ".."}:
        raise ValueError("Invalid object ID")
    repaired = Path(root) / "object_repair/align_ds" / object_id / "model.obj"
    if repaired.is_file():
        return repaired
    candidates = sorted((Path(root) / "object_affordance/affordance_part" / object_id).glob("*.obj"))
    if len(candidates) != 1:
        raise ValueError(f"No unambiguous source mesh for {object_id}")
    return candidates[0]


def load_mesh(path):
    import trimesh

    return trimesh.load_mesh(path, process=False, skip_materials=True)


def export_visual(source, mesh, path, *, scale=1.0, fallback=None):
    mesh.export(path)
    export_appearance(source, path, scale, fallback=fallback)


def extra_inputs(root, source_paths):
    return appearance_inputs(source_paths)
