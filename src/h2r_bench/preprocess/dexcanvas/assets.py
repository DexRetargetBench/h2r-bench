"""DexCanvas object meshes (`assets/objects/<category>/mesh.stl`), in metres; the release has no appearance."""

from pathlib import Path
import re

from h2r_io.files import sha256, write_json

from ..appearance import validate_display_material


def mesh_path(root, category):
    if not isinstance(category, str) or not re.fullmatch(r"[a-z0-9_]+", category):
        raise ValueError(f"Invalid DexCanvas object category: {category}")
    return Path(root) / "assets" / "objects" / category / "mesh.stl"


def load_mesh(path):
    import trimesh

    return trimesh.load_mesh(path, process=False)


def export_visual(source, mesh, path, *, scale=1.0, fallback=None):
    """The mesh and an appearance sidecar that records the missing texture."""
    mesh.export(path)
    info = dict(format="h2r-mesh-appearance-v1", source_mesh_sha256=sha256(source), mesh_sha256=sha256(path),
                unit_to_m=scale, status="untextured", has_source_material=False, has_vertex_colors=False,
                reason="DexCanvas releases STL meshes without appearance")
    if fallback is not None:
        info.update(display_material=validate_display_material(fallback), display_material_source="benchmark_authored")
    write_json(path.with_suffix(".appearance.json"), info)


def extra_inputs(root, source_paths):
    return {}
