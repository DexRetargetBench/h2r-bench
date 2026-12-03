"""Common object appearances and display-only materials for saved evaluation states."""

from pathlib import Path
import json

import numpy as np

from h2r_io.files import member as file_in_bundle, sha256
from ...preprocess.appearance import validate_display_material


def bind_textures(spec, recording, asset_root, output, *, textures=True):
    """Bind common display resources; optional external sidecars must match sealed geometry."""
    import mujoco

    resources, images = {}, {}
    # Visual meshes and their appearances are sealed files of the task's demo.
    demo = Path(recording.task["demo"])
    sealed_files = json.loads((demo / "demo.json").read_text())["files"]

    def member(path):
        return path.relative_to(demo).as_posix() if path.is_relative_to(demo) else None

    for part, body in recording.task["object"]["parts"].items():
        geom = spec.geom(f"{part}_visual")
        owner = spec.body(body)
        visuals = [] if owner is None else [g for g in owner.geoms if not g.contype and not g.conaffinity]
        if visuals and all(not g.meshname for g in visuals) and not asset_root:
            resources[part] = {"body": body, "status": "untextured", "reason": "Primitive visual geometry"}
            continue
        if geom is None or not geom.meshname or owner is None or geom.name not in {g.name for g in owner.geoms}:
            raise ValueError(f"Missing object visual mesh: {part}")
        mesh = spec.mesh(geom.meshname)
        sealed = (Path(spec.modelfiledir) / spec.meshdir / mesh.file).resolve()
        relative = member(sealed)
        if relative not in sealed_files:
            raise ValueError(f"Visual mesh is not a sealed demo asset: {sealed}")
        if not np.array_equal(mesh.scale, [1, 1, 1]):
            raise ValueError("Original texture binding requires unit MJCF mesh scale")
        manifest = sealed.with_suffix(".appearance.json")
        packaged = manifest.is_file()
        if not packaged and asset_root:
            root = Path(asset_root).expanduser().resolve()
            external = root / manifest.name
            if external.is_file():
                manifest = external
            elif any(root.glob("*.appearance.json")):
                raise ValueError(f"Missing external appearance for visual mesh: {part}")
        if manifest.is_file():
            if packaged and sealed_files.get(member(manifest)) != sha256(manifest):
                raise ValueError(f"Appearance is not a sealed demo asset: {member(manifest)}")
            info = json.loads(manifest.read_text())
            if info["format"] != "h2r-mesh-appearance-v1" or info["mesh_sha256"] != sha256(sealed):
                raise ValueError(f"Appearance does not match visual mesh: {part}")
            info.update(appearance_manifest=str(manifest), appearance_manifest_sha256=sha256(manifest))
            if info["status"] == "textured":
                image = file_in_bundle(manifest.parent, info["image"])
                if sha256(image) != info["image_sha256"] or (
                        packaged and sealed_files.get(member(image)) != sha256(image)):
                    raise ValueError(f"Appearance image is not a sealed demo asset: {part}")
        else:
            info = {"status": "unavailable", "reason": "No packaged or external appearance"}
        resources[part] = {**info, "body": body, "mesh": relative, "mesh_sha256": sha256(sealed)}
        if "display_material" in info:
            if (info["status"] != "untextured" or info.get("has_source_material")
                    or info.get("has_vertex_colors") or info.get("display_material_source") != "benchmark_authored"):
                raise ValueError(f"Fallback material conflicts with source appearance: {part}")
            material = validate_display_material(info["display_material"])
            display = spec.add_material(name=f"h2r_object_{part}",
                                        **{key: value for key, value in material.items() if key != "basis"})
            geom.material, geom.rgba = display.name, material["rgba"]
        if info["status"] in {"untextured", "unavailable"}:
            continue
        if info["status"] != "textured":
            raise ValueError(f"Invalid appearance status for {part}: {info['status']}")
        if not textures:
            resources[part]["texture_applied"] = False
            continue
        if output is None:
            raise ValueError("Textured rendering requires an output directory")
        digest = sha256(image)
        if digest not in images:
            from PIL import Image

            destination = output / "appearance" / f"{digest}.png"
            destination.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(image) as pixels:
                size = list(pixels.size)
                pixels.convert("RGB").save(destination)
            name = f"h2r_texture_{len(images)}"
            spec.add_texture(name=name, type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(destination))
            images[digest] = (name, destination, size)
        name, destination, size = images[digest]
        display = spec.add_material(name=f"h2r_object_{part}", rgba=[1, 1, 1, 1],
                                    specular=.15, shininess=.2)
        display.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = name
        geom.material, geom.rgba = display.name, [1, 1, 1, 1]
        resources[part].update(image_size=size, image=str(destination.relative_to(output)),
                               image_sha256=sha256(destination))
    return resources


def style_scene(spec, config):
    """Apply a uniform sky background and fixed lighting to the display copy."""
    import mujoco

    if config["background_rgb"] != [0, 0, 0]:
        color = config["background_rgb"]
        spec.add_texture(name="h2r_background", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
                         builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT, width=32, height=192,
                         rgb1=color, rgb2=color)
    for name, rgb in config["headlight"].items():
        setattr(spec.visual.headlight, name, rgb)
    spec.visual.quality.offsamples = 4


def style_robot(model, task, profile):
    """Use known Sharpa mesh names; leave other hands' source appearance intact."""
    if profile != "presentation":
        return {"mode": "source"}
    # Tasks sealed before robots were named <arm>_<hand> carry no semantics hand; their robot name is the hand.
    if task["semantics"].get("hand", task["robot_name"]) != "sharpa_wave":
        return {"mode": "source", "reason": "No presentation materials for this robot"}
    bodies = set(task["semantics"]["body_names"])
    pads = {"thumb_elastomer", "elastomer"}
    connectors = {f"{side}_{name}_visual" for side in ("left", "right")
                  for name in ("thumb_CMC_VL", "thumb_MCP_VL", "MCP_VL")}
    counts = {"shell": 0, "connector": 0, "pad": 0}
    for geom in range(model.ngeom):
        if (model.body(model.geom_bodyid[geom]).name not in bodies
                or model.geom_contype[geom] or model.geom_conaffinity[geom]):
            continue
        mesh = int(model.geom_dataid[geom])
        name = model.mesh(mesh).name if mesh >= 0 else None
        group = "pad" if name in pads else "connector" if name in connectors else "shell"
        counts[group] += 1
        if group == "pad":
            continue  # Keep the common Sharpa model's elastomer color and material.
        model.geom_rgba[geom] = {"connector": [.5, .52, .55, 1], "shell": [.72, .74, .77, 1]}[group]
        model.geom_matid[geom] = model.material(f"h2r_robot_{group}").id
    return {"mode": "sharpa", "visual_geoms": counts, "pad_appearance": "source"}
