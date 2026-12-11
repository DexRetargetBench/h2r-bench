"""HRDexDB v2 object meshes (`assets/mesh_v2/<object>/<object>.obj`), in metres.

Some released meshes have an appearance the common export cannot carry (several textures, a material library that
is not in the release, no texture coordinates); they are drawn untextured, with the reason. Appearance does not
change physics.
"""

from pathlib import Path
import re

from h2r_io.files import sha256, write_json

from ..appearance import appearance_inputs, export_appearance, source_appearance, validate_display_material


def mesh_path(root, name):
    if not isinstance(name, str) or not re.fullmatch(r"[a-z0-9_]+", name):
        raise ValueError(f"Invalid HRDexDB object name: {name}")
    return Path(root) / "assets" / "mesh_v2" / name / f"{name}.obj"


def unsupported_appearance(source):
    """Why the source appearance cannot be exported, or None."""
    try:
        source_appearance(source)
    except (ValueError, FileNotFoundError) as error:
        return f"{type(error).__name__}: {error}"
    return None


def load_mesh(path):
    import trimesh

    return trimesh.load_mesh(path, process=False, skip_materials=True)


def export_visual(source, mesh, path, *, scale=1.0, fallback=None):
    mesh.export(path)
    reason = unsupported_appearance(source)
    if reason is None:
        export_appearance(source, path, scale, fallback=fallback)
        return
    info = dict(format="h2r-mesh-appearance-v1", source_obj_sha256=sha256(source), mesh_sha256=sha256(path),
                unit_to_m=scale, status="untextured", has_source_material=True, has_vertex_colors=False,
                reason=f"Source appearance not supported: {reason}")
    if fallback is not None:
        info.update(display_material=validate_display_material(fallback), display_material_source="benchmark_authored")
    write_json(path.with_suffix(".appearance.json"), info)


def extra_inputs(root, source_paths):
    return appearance_inputs({k: p for k, p in source_paths.items() if unsupported_appearance(p) is None})
