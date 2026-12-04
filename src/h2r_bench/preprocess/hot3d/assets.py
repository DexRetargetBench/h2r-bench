"""Preserve complete GLB geometry, transforms and supported source textures."""

from pathlib import Path

import numpy as np

from h2r_io.files import member as file_in_bundle, sha256, write_json


def mesh_path(root, uid):
    if not isinstance(uid, str) or not uid.isdecimal():
        raise ValueError("HOT3D object UID must be a decimal string")
    return Path(root) / "assets" / f"{uid}.glb"


def load_mesh(path):
    import trimesh

    scene = trimesh.load(path, force="scene", process=False)
    # The selected HOT3D assets have one geometry node. Reject unsupported scenes
    # explicitly instead of dropping nodes or silently discarding their materials.
    if len(scene.graph.nodes_geometry) != 1:
        raise ValueError(f"Expected one HOT3D geometry node: {path}")
    node = next(iter(scene.graph.nodes_geometry))
    transform, geometry = scene.graph[node]
    mesh = scene.geometry[geometry].copy()
    mesh.apply_transform(transform)
    if not len(mesh.faces) or not np.isfinite(mesh.vertices).all():
        raise ValueError(f"Invalid HOT3D geometry: {path}")
    return mesh


def export_visual(source, mesh, path, *, scale=1.0, fallback=None):
    """Write named OBJ resources and the common portable appearance sidecar."""
    if fallback is not None:
        raise ValueError("HOT3D assets carry their own materials; fallback appearance is not supported")
    from trimesh.exchange.obj import export_obj
    import trimesh

    visual = mesh.copy()
    if visual.visual.kind == "texture":
        material = visual.visual.material
        if hasattr(material, "to_simple"):
            material = material.to_simple()
        material.name = path.stem
        visual.visual.material = material
    obj, resources = export_obj(visual, return_texture=True, mtl_name=f"{path.stem}.mtl", digits=12)
    path.write_text(obj)
    for name, data in (resources or {}).items():
        target = file_in_bundle(path.parent, name)
        target.write_bytes(data.encode() if isinstance(data, str) else data)
    restored = trimesh.load(path, force="mesh", process=False)
    if mesh.faces.shape != restored.faces.shape or not np.allclose(mesh.triangles, restored.triangles, rtol=0, atol=1e-9):
        raise ValueError("GLB-to-OBJ export changed visual geometry")
    images = [name for name in (resources or {}) if Path(name).suffix.lower() in {".png", ".jpg", ".jpeg"}]
    info = dict(format="h2r-mesh-appearance-v1", source_glb_sha256=sha256(source), mesh_sha256=sha256(path),
                unit_to_m=scale, status="untextured", reason="Source asset has no supported base-color image")
    if images:
        if len(images) != 1 or not np.allclose(visual.visual.uv[visual.faces], restored.visual.uv[restored.faces], rtol=0, atol=1e-7):
            raise ValueError("GLB-to-OBJ export changed texture coordinates")
        info.update(status="textured", image=images[0], image_sha256=sha256(path.parent / images[0]))
        info.pop("reason")
    write_json(path.with_suffix(".appearance.json"), info)


def extra_inputs(root, source_paths):
    path = Path(root) / "assets/instance.json"
    return {"instances": {"path": str(path), "sha256": sha256(path)}}
