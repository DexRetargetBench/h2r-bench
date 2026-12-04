"""Pinned CoACD meshes and explicit native capsule collision geometry."""

import fcntl
from importlib.metadata import version
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np

from h2r_io.files import content_hash, sha256, write_json
from .physics import vector


def resolve_primitive(value: dict, geometry_scale: float = 1.0) -> dict:
    """Validate an authored capsule and scale local lengths with the source object."""
    fields = {"type", "radius_m", "half_length_m", "pos_m", "quat_wxyz", "basis"}
    if not isinstance(value, dict) or set(value) != fields or value["type"] != "capsule":
        raise ValueError("collision_primitive requires a capsule with radius_m, half_length_m, pos_m, quat_wxyz and basis")
    size = vector([value["radius_m"], value["half_length_m"]], 2, "capsule size")
    pos = vector(value["pos_m"], 3, "capsule position")
    quat = vector(value["quat_wxyz"], 4, "capsule quaternion")
    if np.any(size <= 0) or not np.isfinite(geometry_scale) or geometry_scale <= 0:
        raise ValueError("Capsule dimensions and geometry scale must be positive")
    if not np.isclose(np.linalg.norm(quat), 1, rtol=0, atol=1e-8):
        raise ValueError("Capsule quaternion must be normalized")
    if not isinstance(value["basis"], str) or not value["basis"].strip():
        raise ValueError("Capsule collision requires an explicit basis")
    return {**value, "radius_m": float(size[0] * geometry_scale),
            "half_length_m": float(size[1] * geometry_scale),
            "pos_m": (pos * geometry_scale).tolist(), "quat_wxyz": quat.tolist()}


def _decompose(mesh, options: dict, identity: dict, cache: Path, folder: Path, part: str) -> None:
    import coacd
    import trimesh

    coacd.set_log_level("warn")
    pieces = coacd.run_coacd(coacd.Mesh(np.asarray(mesh.vertices, dtype=np.float64),
                                        np.asarray(mesh.faces, dtype=np.int32)), **options)
    if not pieces:
        raise ValueError(f"CoACD returned no collision geometry for {part}")
    pieces.sort(key=lambda piece: tuple(np.mean(piece[0], axis=0)))
    with tempfile.TemporaryDirectory(prefix="coacd-", dir=cache) as temp:
        staging = Path(temp) / "ready"
        staging.mkdir()
        for index, (vertices, faces) in enumerate(pieces):
            piece = trimesh.Trimesh(vertices, faces, process=False)
            if not np.isfinite(piece.vertices).all() or len(piece.faces) < 4:
                raise ValueError("Invalid CoACD convex piece")
            piece.export(staging / f"{index:03d}.obj")
        manifest = {"identity": identity, "files": {p.name: sha256(p) for p in sorted(staging.glob("*.obj"))}}
        write_json(staging / "collision.json", manifest)
        staging.rename(folder)


def build_collision(mesh, settings: dict, cache: Path, destination: Path, part: str) -> list[str]:
    """Copy the pinned CoACD pieces of `mesh` into `destination`.

    The cache is addressed by the geometry, the CoACD version and every option, so one cache can
    serve every output directory and every process.
    """
    if settings["recipe"] != "coacd_detailed_v1":
        raise ValueError("Only coacd_detailed_v1 is implemented")
    options = {key: value for key, value in settings.items() if key != "recipe"}
    identity = {"geometry": content_hash([mesh.vertices.tolist(), mesh.faces.tolist()]),
                "coacd": version("coacd"), "options": options}
    folder = cache / content_hash(identity)
    if not folder.exists():
        cache.mkdir(parents=True, exist_ok=True)
        # Sequences prepared in parallel may share a mesh: one process decomposes it, the others wait and reuse it.
        with open(cache / f"{folder.name}.lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not folder.exists():
                _decompose(mesh, options, identity, cache, folder, part)
    manifest = json.loads((folder / "collision.json").read_text())
    for name, digest in manifest["files"].items():
        if sha256(folder / name) != digest:
            raise ValueError(f"Collision cache changed: {folder / name}")
    destination.mkdir(parents=True, exist_ok=True)
    names = []
    for name in manifest["files"]:
        target = destination / f"{part}_collision_{name}"
        shutil.copyfile(folder / name, target)
        names.append(f"meshes/{target.name}")
    return names
