"""Closed primitive meshes built from the DexterHand metadata; the release has no mesh files.

Shapes follow the official viewer (dataset.VIEWER_REVISION), centred at the object origin with the
axis of revolution or extrusion along local Y and profile points (r cos t, y, r sin t).
"""

import numpy as np

from h2r_io.files import sha256, write_json
from ..appearance import validate_display_material
from .dataset import primitive_spec, read_metadata

SECTIONS = 64  # Polygon sides approximating each circle of Cylinder, Plate and Ring.


def _ring(radius, angles, height):
    """Top (y = +h/2) and bottom profile vertices of one polygon."""
    profile = np.stack([radius * np.cos(angles), np.zeros_like(angles), radius * np.sin(angles)], axis=1)
    return np.concatenate([profile + [0, height / 2, 0], profile - [0, height / 2, 0]])


def _sides(top, bottom, count):
    faces = []
    for i in range(count):
        j = (i + 1) % count
        faces += [[top + i, top + j, bottom + i], [top + j, bottom + j, bottom + i]]
    return faces


def primitive(kind, size, sections=SECTIONS):
    """A closed, outward-oriented triangle mesh in metres."""
    import trimesh

    if kind == "Cuboid":
        return trimesh.creation.box(extents=size)
    if kind == "Ring":
        outer, inner, height = size[0] / 2, size[1] / 2, size[2]
        angles = 2 * np.pi * np.arange(sections) / sections
        n = sections
        vertices = np.concatenate([_ring(outer, angles, height), _ring(inner, angles, height)])
        # Rings: outer top 0, outer bottom n, inner top 2n, inner bottom 3n.
        faces = _sides(0, n, n) + _sides(2 * n, 3 * n, n) + _sides(0, 2 * n, n) + _sides(n, 3 * n, n)
    else:
        if kind == "Prism":
            radius, height, count = size[0] / np.sqrt(3), size[1], 3
            angles = 2 * np.pi * np.arange(3) / 3 + np.pi / 6 + np.pi
        elif kind in ("Cylinder", "Plate"):
            radius, height, count = size[0] / 2, size[1], sections
            angles = 2 * np.pi * np.arange(sections) / sections
        else:
            raise ValueError(f"Unknown DexterHand primitive: {kind}")
        vertices = np.concatenate([_ring(radius, angles, height), [[0, height / 2, 0], [0, -height / 2, 0]]])
        caps = [[2 * count, i, (i + 1) % count] for i in range(count)]
        caps += [[2 * count + 1, count + (i + 1) % count, count + i] for i in range(count)]
        faces = _sides(0, count, count) + caps
    mesh = trimesh.Trimesh(vertices, np.asarray(faces), process=True)
    trimesh.repair.fix_normals(mesh)
    if not mesh.is_volume or mesh.volume <= 0:
        raise ValueError(f"Primitive {kind} {size} is not a closed positive volume")
    return mesh


def load_mesh(path):
    """The session's primitive; `path` is its 60 Hz NPZ, whose metadata defines the geometry."""
    meta, _ = read_metadata(path)
    return primitive(*primitive_spec(meta, meta.get("mocap_session_name")))


def export_visual(source, mesh, path, *, scale=1.0, fallback=None):
    """The generated mesh and an appearance sidecar: the source has no texture or material."""
    mesh.export(path)
    info = dict(format="h2r-mesh-appearance-v1", source_npz_sha256=sha256(source), mesh_sha256=sha256(path),
                unit_to_m=scale, status="untextured", has_source_material=False, has_vertex_colors=False,
                reason="Primitive generated from DexterHand metadata; the release has no object appearance")
    if fallback is not None:
        info.update(display_material=validate_display_material(fallback), display_material_source="benchmark_authored")
    write_json(path.with_suffix(".appearance.json"), info)


def extra_inputs(root, source_paths):
    return {}
