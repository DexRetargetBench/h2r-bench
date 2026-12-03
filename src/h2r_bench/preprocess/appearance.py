"""Normalize source OBJ appearances into portable, dataset-independent mesh sidecars."""

from pathlib import Path
import shlex
import shutil

import numpy as np

from h2r_io.files import member as file_in_bundle, sha256, write_json


def read_obj(path, *, require_uv=True):
    """Read the triangular OBJ subset used by the source assets, without loading materials."""
    vertices, uv, faces, face_uv, libraries, materials = [], [], [], [], [], []
    for line in Path(path).read_text().splitlines():
        fields = line.split()
        if not fields:
            continue
        if fields[0] == "v":
            vertices.append([float(x) for x in fields[1:4]])
        elif fields[0] == "vt":
            uv.append([float(x) for x in fields[1:3]])
        elif fields[0] == "f":
            corners = [x.split("/") for x in fields[1:]]
            if len(corners) != 3:
                raise ValueError(f"OBJ requires triangular faces: {path}")
            faces.append([int(x[0]) - 1 for x in corners])
            face_uv.append([int(x[1]) - 1 if len(x) > 1 and x[1] else -1 for x in corners])
        elif fields[0] == "mtllib":
            libraries.extend(shlex.split(line)[1:])
        elif fields[0] == "usemtl":
            materials.extend(shlex.split(line)[1:])
    vertices, uv = np.asarray(vertices), np.asarray(uv)
    faces, face_uv = np.asarray(faces, dtype=int), np.asarray(face_uv, dtype=int)
    if (vertices.ndim != 2 or vertices.shape[1] != 3
            or not len(faces) or faces.min() < 0 or faces.max() >= len(vertices)
            or not np.isfinite(vertices).all()
            or (require_uv and (uv.ndim != 2 or uv.shape[1] != 2
                or face_uv.min() < 0 or face_uv.max() >= len(uv) or not np.isfinite(uv).all()))):
        raise ValueError(f"Invalid textured OBJ: {path}")
    return vertices, uv, faces, face_uv, set(libraries), set(materials)


def texture_source(directory, obj):
    """Resolve one diffuse texture, including ARCTIC's known MTL filename mismatch."""
    libraries, materials = obj[4:]
    if len(libraries) != 1 or len(materials) != 1:
        raise ValueError("Textured appearance requires one material library and one used material")
    declared = next(iter(libraries))
    material = file_in_bundle(directory, declared)
    if not material.exists() and declared == "material_0.mtl":
        material = directory / "material.mtl"
    current, textures = None, []
    for line in material.read_text().splitlines():
        fields = shlex.split(line, comments=True)
        if fields and fields[0] == "newmtl":
            current = fields[1]
        elif fields and fields[0] == "map_Kd" and current in materials:
            if len(fields) != 2:
                raise ValueError("Texture map options are not supported; expected map_Kd <image>")
            textures.append(file_in_bundle(material.parent, fields[1]))
    if len(textures) != 1:
        raise ValueError(f"Expected one diffuse texture for {materials}: {material}")
    return material, textures[0], declared


def source_appearance(source):
    """Distinguish absent source textures from broken declared texture resources."""
    source = Path(source)
    lines = source.read_text().splitlines()
    fields = [line.split() for line in lines]
    flags = [name for name in ("NO_TEXTURE", "TRANSPARENT") if (source.parent / name).is_file()]
    has_material = any(row[:1] in (["mtllib"], ["usemtl"]) for row in fields)
    has_vertex_colors = any(row[:1] == ["v"] and len(row) >= 7 for row in fields)
    info = {"source_obj": str(source), "source_obj_sha256": sha256(source), "source_flags": flags,
            "has_source_material": has_material, "has_vertex_colors": has_vertex_colors}
    if "NO_TEXTURE" in flags or not has_material:
        return {**info, "status": "untextured", "reason": "NO_TEXTURE" if "NO_TEXTURE" in flags
                else "Source OBJ has no material library"}
    original = read_obj(source)
    material, image, declared = texture_source(source.parent, original)
    return {**info, "status": "textured", "declared_mtllib": declared,
            "material": str(material), "material_sha256": sha256(material),
            "source_image": str(image), "source_image_sha256": sha256(image)}


def appearance_inputs(meshes):
    """Include texture dependencies and source flags in the preprocessing cache identity."""
    inputs = {}
    for name, path in meshes.items():
        path = Path(path)
        info = source_appearance(path)
        files = {flag: path.parent / flag for flag in info["source_flags"]}
        if info["status"] == "textured":
            files.update(material=Path(info["material"]), image=Path(info["source_image"]))
        inputs.update({f"appearance_{name}_{key}": {"path": str(p), "sha256": sha256(p)}
                       for key, p in files.items()})
    return inputs


def describe_appearance(source, sealed, scale):
    """Verify triangle corners and UV, allowing vertex splits at OBJ texture seams."""
    info = source_appearance(source)
    info.update(format="h2r-mesh-appearance-v1", mesh_sha256=sha256(sealed), unit_to_m=scale)
    if info["status"] == "textured":
        vertices, uv, faces, face_uv = read_obj(source)[:4]
        sv, su, sf, sfu = read_obj(sealed)[:4]
        if (faces.shape != sf.shape
                or not np.allclose(vertices[faces] * scale, sv[sf], rtol=0, atol=1e-8)
                or not np.allclose(uv[face_uv], su[sfu], rtol=0, atol=1e-7)):
            raise ValueError(f"Original geometry or UV differs from sealed visual mesh: {sealed}")
    return info


def validate_display_material(value):
    """Validate authored display values independently of simulator and dataset."""
    allowed = {"rgba", "specular", "shininess", "reflectance", "basis"}
    if not isinstance(value, dict) or set(value) - allowed or not {"rgba", "basis"} <= value.keys():
        raise ValueError("Appearance material requires rgba and basis; optional specular, shininess, reflectance")
    if not isinstance(value["basis"], str) or not value["basis"].strip():
        raise ValueError("Appearance material basis must describe the authored appearance")
    material = {"specular": .15, "shininess": .2, "reflectance": 0., **value}
    rgba = material["rgba"]
    if not isinstance(rgba, list) or len(rgba) != 4:
        raise ValueError("Appearance rgba must contain four numbers")
    for number in [*rgba, material["specular"], material["shininess"], material["reflectance"]]:
        if type(number) not in (int, float) or not np.isfinite(number) or not 0 <= number <= 1:
            raise ValueError("Appearance color, alpha and material values must be finite numbers in [0, 1]")
    return material


def validate_appearance_config(value, source_ids=None):
    if not isinstance(value, dict) or any(not isinstance(key, str) or not key for key in value):
        raise ValueError("appearance must map source object IDs to fallback materials")
    if source_ids is not None and not set(value) <= set(source_ids):
        raise ValueError("Appearance overrides must name retained source objects")
    return {key: validate_display_material(material) for key, material in value.items()}


def export_appearance(source, mesh, scale=1.0, *, fallback=None, output_dir=None):
    """Place optional image and provenance next to the mesh; physics stays unchanged."""
    mesh = Path(mesh)
    info = describe_appearance(source, mesh, scale)
    if fallback is not None:
        material = validate_display_material(fallback)
        if info["status"] != "untextured" or info["has_source_material"] or info["has_vertex_colors"]:
            raise ValueError(f"Fallback appearance cannot replace source texture, material or vertex colors: {source}")
        original, saved = read_obj(source, require_uv=False), read_obj(mesh, require_uv=False)
        if (original[2].shape != saved[2].shape
                or not np.allclose(original[0][original[2]] * scale, saved[0][saved[2]], rtol=0, atol=1e-8)):
            raise ValueError(f"Original geometry differs from fallback visual mesh: {mesh}")
        info.update(display_material=material, display_material_source="benchmark_authored")
    directory = mesh.parent if output_dir is None else Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    if info["status"] == "textured":
        image = Path(info["source_image"])
        name = f"{info['source_image_sha256']}{image.suffix.lower()}"
        shutil.copyfile(image, directory / name)
        info.update(image=name, image_sha256=info["source_image_sha256"])
    write_json(directory / mesh.with_suffix(".appearance.json").name, info)
    return info


def legacy_sources(reference, asset_root):
    """Resolve pre-sidecar bundles at the source boundary, only with an explicit root."""
    if not asset_root:
        return {}
    root = Path(asset_root).expanduser().resolve()
    geometry = reference["object_geometry"]
    scale = geometry["mesh_unit_to_m"] * geometry.get("scale", 1)
    object_scales = geometry.get("object_scales", {})
    if reference.get("dataset") == "arctic":
        directory = file_in_bundle(root, reference["object"])
        return {part: (file_in_bundle(directory, f"{part}.obj"), scale * object_scales.get(part, 1.0))
                for part in geometry.get("part_order", ["bottom", "top"])}
    if reference.get("dataset") == "oakink2":
        from .oakink2.assets import mesh_path
        return {part: (mesh_path(root, source), scale * object_scales.get(source, 1.0))
                for part, source in geometry["source_ids"].items()}
    raise ValueError("Legacy appearance source layout is unknown; preprocess with portable appearances")
