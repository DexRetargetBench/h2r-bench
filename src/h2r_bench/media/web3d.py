"""Scenes for the project page's interactive 3D viewer.

Reads task scenes (task_scene.py) and writes, per scene, <out>/<dataset>--<sequence>/scene.json and data.bin.gz:
quantized meshes with Blender's split normals, the moving parts' poses per frame, each hand as a rigid motion
plus a PCA of its shape in that frame, and JPEG textures. The MANO subdivision the page applies is precomputed
once, as a stencil per hand side shared by every scene: <out>/mano.json and mano.bin.gz.

The style block (lights, sky, surfaces, skin) mirrors the Blender studio of the project page's rendered videos,
so the page lights a scene the way those videos are lit; change them together.
"""

import gzip
import hashlib
import io
import itertools
import json
import math

import numpy as np
from PIL import Image
import trimesh.remesh

# Mirrors studio() in paper/teaser/render.py of the DexRetargetBench/media repository: offsets are
# (side, front, up) multiples of the studio distance, relative to the view's azimuth; power is in Blender watts per square studio distance.
LIGHTS = [
    dict(name="Key", offset=[-.65, .65, 1.2], power=42, size=.78, color=[1, .94, .86]),
    dict(name="Fill", offset=[.95, .35, .65], power=21, size=1.05, color=[.82, .9, 1]),
    dict(name="Rim", offset=[.25, -.8, 1.15], power=48, size=.84, color=[1, .98, .93]),
]
STYLE = dict(
    lights=LIGHTS,
    # A Blender area light of P watts gives irradiance P / pi / d^2 straight ahead (measured with Cycles);
    # the page converts with this factor so its lights match in physical units.
    watts_to_intensity=1 / math.pi,
    world=dict(color=[.74, .8, .89], strength=.32),  # linear Rec.709
    surface=dict(srgb="c4c7c5", roughness=.72, metallic=0),  # the backdrop, hidden from the camera
    tabletop=dict(srgb="9ea3ad", roughness=.6, metallic=0),  # website/human_render.py of the media repository
    skin=dict(srgb="b9805f", roughness=.48),  # SKIN of website/human_render.py, without subsurface
    sharp_angle_deg=38,
    hand_subdivision=2,
    view_transform="AgX",
)

ALIGN = 4
MAX_TEXTURE = 2048        # longest texture side in pixels
JPEG_QUALITY = 85
HAND_TOLERANCE_MM = .5    # worst hand vertex error allowed by the compressed motion
MAX_TRIANGLES = 150_000   # untextured meshes above this are decimated for the page (needs fast-simplification)


class Blob:
    """Typed arrays packed into one buffer; each is described by offset, count and type."""

    TYPES = {np.float32: "f32", np.int16: "i16", np.uint16: "u16", np.int8: "i8", np.uint8: "u8", np.uint32: "u32"}

    def __init__(self):
        self.parts, self.size = [], 0

    def add(self, array, dtype):
        array = np.ascontiguousarray(array, dtype=dtype)
        pad = -self.size % ALIGN
        if pad:
            self.parts.append(b"\0" * pad)
            self.size += pad
        entry = dict(o=self.size, n=int(array.size), t=self.TYPES[np.dtype(dtype).type])
        self.parts.append(array.tobytes())
        self.size += array.nbytes
        return entry

    def write(self, path):
        raw = b"".join(self.parts)
        path.write_bytes(gzip.compress(raw, compresslevel=9, mtime=0))
        return len(raw), path.stat().st_size


def split_normals(vertices, faces, sharp_deg):
    """Per-corner normals: the corner-angle weighted mean of the faces at the vertex whose normal lies
    within sharp_deg of the corner's face, so flats and hard edges stay sharp as in Blender."""
    tri = vertices[faces]  # F, 3, 3
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    length = np.linalg.norm(cross, axis=1, keepdims=True)
    fn = np.divide(cross, length, out=np.zeros_like(cross), where=length > 0)
    angles = np.empty(faces.shape)
    for k in range(3):
        a = tri[:, (k + 1) % 3] - tri[:, k]
        b = tri[:, (k + 2) % 3] - tri[:, k]
        cos = (a * b).sum(1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-30)
        angles[:, k] = np.arccos(np.clip(cos, -1, 1))
    corner_vertex = faces.ravel()
    corner_face = np.repeat(np.arange(len(faces)), 3)
    order = np.argsort(corner_vertex, kind="stable")
    counts = np.bincount(corner_vertex, minlength=len(vertices))
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    degree = counts[corner_vertex]  # partners of each corner, itself included
    i = np.repeat(np.arange(corner_vertex.size), degree)
    block = np.repeat(np.cumsum(degree) - degree, degree)
    j = order[starts[corner_vertex[i]] + np.arange(i.size) - block]
    same = (fn[corner_face[i]] * fn[corner_face[j]]).sum(1) >= math.cos(math.radians(sharp_deg))
    weight = np.where(same, angles.ravel()[j], 0)
    normals = np.zeros((corner_vertex.size, 3))
    for axis in range(3):
        normals[:, axis] = np.bincount(i, weight * fn[corner_face[j], axis], minlength=corner_vertex.size)
    length = np.linalg.norm(normals, axis=1, keepdims=True)
    fallback = fn[corner_face]
    return np.where(length > 1e-12, normals / np.maximum(length, 1e-30), fallback)


def decimate(vertices, faces, max_triangles):
    """The page's copy of a mesh above max_triangles, simplified by quadric decimation (fast-simplification,
    from the media extra). Texture coordinates would not survive,
    so a textured mesh above the limit is refused instead."""
    import fast_simplification
    # Weld coincident vertices first: a triangle soup (STL) has no shared edges to collapse.
    welded = trimesh.Trimesh(vertices, faces, process=True)
    v, f = fast_simplification.simplify(np.asarray(welded.vertices, np.float32), np.asarray(welded.faces, np.int32),
                                        target_reduction=1 - max_triangles / len(welded.faces))
    return v.astype(vertices.dtype), f.astype(np.int64)


def pack_mesh(blob, vertices, faces, uv, face_uv, sharp_deg):
    normals = split_normals(vertices.astype(np.float64), faces, sharp_deg)
    q_normal = np.round(normals * 127).astype(np.int64)
    corner_uv = face_uv.ravel() if uv is not None else np.zeros(faces.size, np.int64)
    keys = np.column_stack([faces.ravel(), corner_uv, q_normal])
    unique, inverse = np.unique(keys, axis=0, return_inverse=True)
    inverse = inverse.ravel()
    position = vertices[unique[:, 0]].astype(np.float64)
    low, high = position.min(0), position.max(0)
    center, half = (low + high) / 2, np.maximum((high - low) / 2, 1e-9)
    entry = dict(
        count=len(unique),
        triangles=len(faces),
        position=blob.add(np.round((position - center) / half * 32767), np.int16),
        center=center.tolist(),
        half=half.tolist(),
        normal=blob.add(unique[:, 2:5], np.int8),
    )
    if uv is not None:
        tex = uv[unique[:, 1]].astype(np.float64)
        tex[:, 1] = 1 - tex[:, 1]  # MuJoCo stores OBJ texture rows with the opposite V origin.
        entry["uv"] = blob.add(np.round(np.clip(tex, 0, 1) * 65535), np.uint16)
    index_type = np.uint16 if len(unique) <= 65535 else np.uint32
    entry["index"] = blob.add(inverse.reshape(-1, 3), index_type)
    return entry


def quantize_rows(array):
    """int16 per row with a scale per row: value = q * scale. Adds at most 1/65534 of each row's range."""
    scale = np.maximum(np.abs(array).max(axis=-1, keepdims=True), 1e-30) / 32767
    return np.round(array / scale).astype(np.int16), scale.ravel()


def rigid_and_pca(vertices, tolerance):
    """Each frame as R_f (local + mean shape coefficients) + t_f, local shapes by PCA, with the smallest
    number of components whose worst vertex error over the sequence stays within tolerance (metres)."""
    v = vertices.astype(np.float64)
    t = v.mean(1)
    centered = v - t[:, None]
    ref = centered[0]
    h = np.einsum("vi,fvj->fij", ref, centered)
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(np.einsum("fij,fjk->fik", u, vt)))
    fix = np.ones((len(v), 3))
    fix[:, 2] = d
    # R maps the reference into frame f: y = R x, R = V diag(1, 1, d) U^T.
    rot = np.einsum("fji,fj,fkj->fik", vt, fix, u)
    local = np.einsum("fvi,fij->fvj", centered, rot).reshape(len(v), -1)  # x = R^T y, as rows y R
    mean = local.mean(0)
    _, _, comps = np.linalg.svd(local - mean, full_matrices=False)
    for k in itertools.chain(range(4, 64, 4), range(64, comps.shape[0] + 1, 16), [comps.shape[0]]):
        basis = comps[:k]
        coef = (local - mean) @ basis.T
        recon = (coef @ basis + mean).reshape(v.shape[0], -1, 3)
        world = np.einsum("fij,fvj->fvi", rot, recon) + t[:, None]
        error = np.linalg.norm(world - v, axis=2).max()
        if error <= tolerance:
            break
    return rot, t, mean, basis, coef, error


def loop_stencil(faces, n_vertices, levels):
    """Subdivided vertices as fixed weights of the base vertices: subdivision is linear in position."""
    columns = []
    for start in range(0, n_vertices, 3):
        basis = np.zeros((n_vertices, 3))
        for axis in range(3):
            if start + axis < n_vertices:
                basis[start + axis, axis] = 1
        out, sub_faces = trimesh.remesh.subdivide_loop(basis, faces, iterations=levels)
        columns.append(out)
    dense = np.concatenate([c[:, :, None] for c in columns], axis=2)  # S, 3, ceil(n/3)
    weights = dense.transpose(0, 2, 1).reshape(dense.shape[0], -1)[:, :n_vertices]
    return weights, sub_faces


def export_mano(out, scenes, levels):
    faces_by_side = {}
    for directory in scenes:
        with np.load(directory / "scene.npz", allow_pickle=False) as src:
            for side in ("left", "right"):
                key = f"hand_{side}_faces"
                if key in src.files:
                    faces = src[key].astype(np.int64)
                    known = faces_by_side.setdefault(side, (faces, src[f"hand_{side}_vertices"].shape[1],
                                                            src[f"hand_{side}_vertices"][0]))
                    if not np.array_equal(known[0], faces):
                        raise ValueError(f"{directory.name}: {side} hand topology differs from the other scenes")
    blob, meta = Blob(), dict(levels=levels, sides={})
    for side, (faces, n, sample) in sorted(faces_by_side.items()):
        weights, sub_faces = loop_stencil(faces, n, levels)
        expected, expected_faces = trimesh.remesh.subdivide_loop(sample, faces, iterations=levels)
        if not np.array_equal(sub_faces, expected_faces) or np.abs(weights @ sample - expected).max() > 1e-6:
            raise ValueError(f"The {side} hand stencil does not reproduce trimesh's subdivision")
        rows, cols = np.nonzero(np.abs(weights) > 1e-7)
        vals = weights[rows, cols]
        # Renormalize each row so a rigid shape stays rigid after the dropped tiny weights.
        sums = np.bincount(rows, vals, minlength=weights.shape[0])
        vals = vals / sums[rows]
        starts = np.concatenate([[0], np.cumsum(np.bincount(rows, minlength=weights.shape[0]))])
        meta["sides"][side] = dict(
            base=n, count=weights.shape[0], triangles=len(sub_faces),
            start=blob.add(starts, np.uint32), column=blob.add(cols, np.uint16), weight=blob.add(vals, np.float32),
            index=blob.add(sub_faces, np.uint16 if weights.shape[0] <= 65535 else np.uint32),
        )
    raw, packed = blob.write(out / "mano.bin.gz")
    (out / "mano.json").write_text(json.dumps(meta, indent=1) + "\n")
    return f"mano: {raw / 1e6:.2f} MB raw, {packed / 1e6:.2f} MB gzip"


def export_scene(directory, out):
    """Write the page's copy of one task scene; returns a one-line summary."""
    data = json.loads((directory / "scene.json").read_text())
    target = out / directory.name
    target.mkdir(parents=True, exist_ok=True)
    blob = Blob()
    textures = {}

    def texture(name):
        if name not in textures:
            image = Image.open(directory / name).convert("RGB")
            scale = MAX_TEXTURE / max(image.size)
            if scale < 1:
                image = image.resize((round(image.width * scale), round(image.height * scale)), Image.LANCZOS)
            buffer = io.BytesIO()
            image.save(buffer, "JPEG", quality=JPEG_QUALITY, optimize=True, progressive=True)
            file = hashlib.sha256(buffer.getvalue()).hexdigest()[:16] + ".jpg"
            (target / file).write_bytes(buffer.getvalue())
            textures[name] = file
        return textures[name]

    with np.load(directory / "scene.npz", allow_pickle=False) as src:
        transforms = src["transforms"]  # F, A, 3, 4
        frames = len(transforms)
        meshes, mesh_index = [], {}
        actors, tracks = [], []
        lowest_z = float("inf")
        for j, actor in enumerate(data["actors"]):
            mid = actor["mesh"]
            vertices = src[f"vertices_{mid}"]
            if mid not in mesh_index:
                has_uv = f"uv_{mid}" in src.files
                mesh_index[mid] = len(meshes)
                mesh_vertices, faces = vertices, src[f"faces_{mid}"].astype(np.int64)
                source_triangles = len(faces)
                if source_triangles > MAX_TRIANGLES:
                    if has_uv:
                        raise ValueError(f"{directory.name}: textured mesh {mid} has {source_triangles} triangles, "
                                         f"above {MAX_TRIANGLES}")
                    mesh_vertices, faces = decimate(vertices, faces, MAX_TRIANGLES)
                entry = pack_mesh(
                    blob, mesh_vertices, faces,
                    src[f"uv_{mid}"] if has_uv else None, src[f"face_uv_{mid}"].astype(np.int64) if has_uv else None,
                    STYLE["sharp_angle_deg"])
                if len(faces) != source_triangles:
                    entry["source_triangles"] = source_triangles
                meshes.append(entry)
            corners = np.array(list(itertools.product(*zip(vertices.min(0), vertices.max(0)))))
            lowest_z = min(lowest_z, float((transforms[:, j, 2, :3] @ corners.T + transforms[:, j, 2, 3, None]).min()))
            material = {k: v for k, v in actor["material"].items() if k != "basis"}
            if "image" in material:
                material["image"] = texture(material["image"])
            record = dict(name=actor["name"], mesh=mesh_index[mid], material=material)
            if np.abs(transforms[:, j] - transforms[0, j]).max() < 1e-7:
                record["matrix"] = transforms[0, j].ravel().tolist()
            else:
                record["track"] = len(tracks)
                tracks.append(transforms[:, j].reshape(frames, 12))
            actors.append(record)
        motion = blob.add(np.stack(tracks, 1), np.float32) if tracks else None
        hands = []
        for side in data["hands"]:
            vertices = src[f"hand_{side}_vertices"]
            lowest_z = min(lowest_z, float(vertices[:, :, 2].min()))
            rot, t, mean, basis, coef, error = rigid_and_pca(vertices, HAND_TOLERANCE_MM / 1000)
            rigid = np.concatenate([rot.reshape(frames, 9), t], axis=1)
            # Basis rows and coefficient columns as int16, each with its own scale.
            q_basis, basis_scale = quantize_rows(basis)
            q_coef, coef_scale = quantize_rows(coef.T)
            hands.append(dict(
                side=side, components=len(basis), max_error_mm=round(error * 1000, 3),
                rigid=blob.add(rigid, np.float32), mean=blob.add(mean, np.float32),
                basis=blob.add(q_basis, np.int16), basis_scale=basis_scale.tolist(),
                coef=blob.add(q_coef.T, np.int16), coef_scale=coef_scale.tolist(),
            ))

    studio = data["studio"]
    backdrop_z = min(t["pos"][2] - t["size"][2] / 2 for t in data["tables"]) - .06 * studio["distance"]
    backdrop_z = min(backdrop_z, lowest_z - .005)
    raw, packed = blob.write(target / "data.bin.gz")
    meta = dict(
        format="drb-web3d-1",
        dataset=data["dataset"], sequence=data["sequence"], fps=data["fps"], length=frames,
        size=data["size"], camera=data["camera"], studio=studio, tables=data["tables"], backdrop_z=backdrop_z,
        style=STYLE, meshes=meshes, actors=actors, motion=motion, hands=hands,
        source=dict(scene=data["case"], suite=data["suite"], suite_id=data["suite_id"], task_id=data["task_id"]),
    )
    (target / "scene.json").write_text(json.dumps(meta, separators=(",", ":")) + "\n")
    tex = sum((target / f).stat().st_size for f in textures.values())
    errors = ", ".join(f"{h['side']} {h['components']} comps {h['max_error_mm']} mm" for h in hands)
    return (f"{directory.name}: {sum(m['triangles'] for m in meshes)} triangles, {len(tracks)} moving parts; "
            f"data {raw / 1e6:.2f} MB raw, {packed / 1e6:.2f} MB gzip; textures {tex / 1e6:.2f} MB; hands {errors}")


