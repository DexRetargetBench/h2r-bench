"""One preprocessing pipeline for every dataset.

A dataset adapter (datasets.py) reads the source sequence and its assets; everything after that
is shared. The source is always read, because it determines the recipe identity; a cached run then
only validates and loads the sealed files.

The recipe is the identity of the demo (h2r_io.demo), so it holds inputs only: effective settings and
the hash of every input file, never a value computed from them. Computed values differ in their last
digits between machines.
"""

from copy import deepcopy
from importlib.metadata import version
from pathlib import Path
import tempfile

from h2r_io.demo import FORMAT
from h2r_io.files import content_hash, read_json, sha256, write_json
import numpy as np

from .. import equivalence
from . import collision_geometry, datasets, export
from .appearance import validate_appearance_config
from .binding import bind_physics
from .bundle import load_bundle
from .penetration import inspect_collisions, validate_config as validate_collisions
from .config import check_keys, configuration_history, resolve_object_scales
from .placement import place, scene_offset, scene_turn
from .environment import separate_environment
from .mano import decode_reference
from .physics import complete_part, resolve_joint
from .processing import VERSION as PROCESSING_VERSION, process, write_reports
from .quality import validate_output_config
from .quaternion import normalize_reference, validate_reference
from .resample import resample, validate_sampling
from .scene import inspect_named_trajectory, validate_settings, validate_structure, verify_compilation, write_named_scene
from .support import check_static_window, inspect_rest, retain_endpoint_supports


BUILD_FORMAT = "h2r-preprocess-build-v1"
# Part of every recipe. Raise it when a code change makes a recipe produce a different demo, so that the
# result gets a new demo_id; a rebuild that changes a demo under its old id is refused (equivalence.py).
RECIPE_REVISION = 1


def _implementation():
    """Hashes of the preprocessing sources; any change invalidates cached packages, not their identity."""
    root = Path(__file__).parent
    return {str(path.relative_to(root)): sha256(path)
            for path in sorted(root.rglob("*.py")) if "visualization" not in path.parts}


def _parts(staging, adapter, config, reference, profile, meshes, source_paths, scales, appearances):
    """Export every part's visual and collision assets and complete its inertial properties."""
    physical = profile is not None
    cache = Path(config["collision_cache"]).expanduser().resolve()
    parts, resources = {}, {}
    for name in reference["object_geometry"]["part_order"]:
        uid = reference["object_geometry"]["source_ids"][name]
        mesh = meshes[uid]
        visual = staging / "meshes" / f"{name}_visual.obj"
        adapter.export_visual(source_paths[uid], mesh, visual, scale=scales[uid], fallback=appearances.get(uid))
        resources[name] = {"visual": f"meshes/{visual.name}", "collision": []}
        if not physical:
            continue
        part = profile["bodies"][name]
        if name in profile.get("fixed_bodies", {}):
            parts[name] = {**part, "mass_kg": 0., "com_m": [0., 0., 0.], "inertia_kg_m2": np.zeros((3, 3)).tolist(),
                           "constraint": "fixed; no dynamic mass or inertia"}
        else:
            if any(part.get(field) is None for field in ("mass_kg", "com_m", "inertia_kg_m2", "basis", "provenance")):
                raise ValueError(f"Explicit inertia and evidence required for {name}; no density fallback")
            parts[name] = complete_part(mesh, part, 1000., geometry_scale=scales[uid])
        settings = dict(config["scene"]["collision"])
        overrides = config["collision_overrides"].get(uid, {})
        if not set(overrides) <= set(settings):
            raise ValueError(f"Unknown collision overrides for {name}")
        if "collision_primitive" in part:
            if overrides:
                raise ValueError(f"Capsule collision cannot also use CoACD overrides: {name}")
            resources[name]["collision_primitive"] = collision_geometry.resolve_primitive(part["collision_primitive"], scales[uid])
        else:
            resources[name]["collision"] = collision_geometry.build_collision(
                mesh, {**settings, **overrides}, cache, staging / "meshes", name)
    return parts, resources


def preprocess_human_demo(config: dict) -> Path:
    """Create or reuse the sealed bundle of one configured sequence window."""
    import torch

    threads = torch.get_num_threads()
    torch.set_num_threads(1)  # The MANO forward pass gives other last digits with other thread counts.
    try:
        return _preprocess(config)
    finally:
        torch.set_num_threads(threads)


def _preprocess(config: dict) -> Path:
    check_keys(config)
    frequency = config["sampling"]["frequency_hz"]
    if not np.isfinite(frequency) or frequency <= 0:
        raise ValueError("sampling.frequency_hz must be positive and finite")
    dataset = config["dataset"]
    adapter = datasets.adapter(dataset)
    physical = not config["reference_only"]
    validate_output_config(config["quality"])
    validate_collisions(config["collision_check"])
    if type(config["support"]["rest_checks_enabled"]) is not bool:
        raise ValueError("support.rest_checks_enabled must be a boolean")
    if physical:
        validate_settings(config["scene"])
    root, mano = adapter.roots(config)

    source_ref, raw = adapter.read_sequence(root, config, mano)
    source_ref["task"] = config["task"]
    if not set(config["task"]["hand_sides"]) <= set(source_ref["mano"]["sides"]):
        raise ValueError(f"task.hand_sides {config['task']['hand_sides']} are not all recorded by the source "
                         f"(MANO sides {source_ref['mano']['sides']})")
    source_objects = source_ref["object_geometry"]["part_order"]
    scales = resolve_object_scales(config["object_scales"], source_objects)
    if not set(config["collision_overrides"]) <= set(source_objects):
        raise ValueError("Collision overrides must name source objects")
    appearances = validate_appearance_config(config["appearance"], source_objects)
    source_paths = adapter.mesh_paths(root, source_ref)
    sources = dict(source_ref["inputs"])
    sources.update({f"mesh_{uid}": {"path": str(path), "sha256": sha256(path)} for uid, path in source_paths.items()})
    sources.update({f"mano_{side}": {"path": str(mano / f"MANO_{side}.pkl"), "sha256": sha256(mano / f"MANO_{side}.pkl")}
                    for side in ("LEFT", "RIGHT")})
    sources.update(adapter.extra_inputs(root, source_paths))
    profile = deepcopy(adapter.physical_profile(config, sources)) if physical else None

    history = configuration_history(config)
    # Task coordinates: the authored values above are traced as written; everything after uses the moved scene.
    offset, turn = scene_offset(config), scene_turn(config)
    if offset is not None:
        config, raw, profile = place(config, raw, profile, offset, turn)
    # How the package is built (code, libraries, configuration files) decides when the cache is stale,
    # but not what the package is: the recipe below alone gives the demo_id.
    build = {"implementation": _implementation(),
             "versions": {name: version(name) for name in ("smplx", "torch", "numpy", "scipy", "trimesh", "pillow")
                          + (("mujoco", "coacd") if physical else ())},
             "config_files": history.pop("config_files")}
    # The recipe holds input contents and effective settings, never local paths or output directories.
    recipe = {"format": FORMAT if physical else export.SOURCE_FORMAT, "revision": RECIPE_REVISION,
              "dataset": dataset, "profile": config["profile"], "task": config["task"],
              "sources": {name: entry["sha256"] for name, entry in sources.items()},
              # What the physical profile is made from; a profile read from source files holds computed values.
              "physical": {"physics_source": config["input"].get("physics_source"), "physical": config.get("physical"),
                           "hinge": config.get("hinge")} if physical else None,
              "scene": config["scene"] if physical else None,
              "object_scales": scales, "sampling": config["sampling"],
              "source_frame_range": source_ref["source_frame_range"], "history": history,
              "processing": {key: config[key] for key in ("quality", "smoothing", "support", "collision_overrides",
                                                          "collision_check", "appearance")}}
    if offset is not None:  # z translation from the dataset frame to task coordinates
        recipe["scene_offset_m"] = offset
    if turn is not None:  # and the turn about the vertical and horizontal shift that precede it
        recipe["scene_turn"] = turn
    key = content_hash(recipe)
    cache_key = content_hash({"input_key": key, "build": build})
    output = Path(config["output_root"]).expanduser().resolve()
    # The directory name is the cache key, so a cached result is found by path alone; the build
    # record beside it (outside the sealed package) says how the package was made.
    destination = output / "demos" / dataset / config["profile"] / cache_key[:12]
    record = destination.parent / f"{destination.name}.build.json"
    if destination.exists():
        if (load_bundle(destination).manifest["input_key"] != key or not record.is_file()
                or read_json(record).get("cache_key") != cache_key):
            raise ValueError(f"Cached package belongs to a different recipe or build: {destination}")
        return destination

    meshes = {uid: adapter.load_mesh(path) for uid, path in source_paths.items()}
    for uid, mesh in meshes.items():
        mesh.apply_scale(scales[uid])
    native, quality, dependencies, report = process(source_ref, raw, config)
    # Resample the complete scene before selecting endpoint supports or physical bodies.
    reference, arrays = resample(source_ref, native, frequency)
    reference["processing"] = {"version": PROCESSING_VERSION,
                               "reference_variant": "gaussian" if config["smoothing"]["enabled"] else "unfiltered"}
    support, profile = retain_endpoint_supports(arrays, source_objects, meshes, config["support"], profile,
                                                config["scene"]["supports"])
    if physical:
        validate_structure(profile)
        check_static_window(raw, source_objects, profile, config["support"], support)
        replacements = config["support"]["replacements"]
        reference, arrays, fk = bind_physics(reference, arrays, profile, replacements=replacements, strict=False)
        _, native, native_fk = bind_physics(source_ref, native, profile, replacements=replacements, strict=False)
        _, raw_bound, raw_fk = bind_physics(source_ref, raw, profile, replacements=replacements, strict=False)
        for name, joint in profile["joints"].items():
            profile["joints"][name] = resolve_joint(joint, arrays[f"joint_{name}_rad"])
    reference["object_geometry"] = {**reference["object_geometry"], "object_scales": scales}

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".prepare-", dir=destination.parent) as temp:
        staging = Path(temp) / "ready"
        (staging / "meshes").mkdir(parents=True)
        parts, resources = _parts(staging, adapter, config, reference, profile, meshes, source_paths, scales,
                                  appearances)
        scene = {"recipe": recipe, "inputs": sources, "resources": resources, "parts": parts,
                 "parameter_sources": history, "settings": config["scene"]}
        collisions = ({"format": "h2r-collisions-v1", "scope": "reference_only", "passed": False, "pairs": []}, {})
        if physical:
            write_named_scene(staging / "scene.xml", config["scene"], parts, resources, profile, arrays)
            model, compiled = verify_compilation(staging / "scene.xml", parts, profile)
            check_collision = config["collision_check"]["enabled"]
            check_rest = config["support"]["rest_checks_enabled"]
            inspect = dict(strict=False, check_table=check_collision, check_dynamics=check_rest)
            scene.update(structure=profile, compiled=compiled,
                         validation=inspect_named_trajectory(model, arrays, profile, **inspect),
                         raw_validation=inspect_named_trajectory(model, raw_bound, profile, **inspect),
                         source_fk=raw_fk, processed_fk=native_fk, output_fk=fk)
            support.update(rest_checks_enabled=check_rest, rest_checks_status="completed" if check_rest else "disabled",
                           rest_checks=inspect_rest(model, native, profile, config["support"]["rest_checks"]) if check_rest else [])
            collisions = inspect_collisions(model, arrays, profile, config["collision_check"])
            # In the order the meshes were written; a directory listing has a different order on every filesystem.
            written = [name for entry in resources.values() for name in (entry["visual"], *entry["collision"])]
            if {staging / name for name in written} != set((staging / "meshes").glob("*.obj")):
                raise ValueError("The scene resources do not name every mesh of the package")
            collisions[0]["inputs"] = {"mesh_files": {Path(name).name: sha256(staging / name) for name in written},
                                        "compiled": compiled, "source_window": source_ref["source_frame_range"]}
        decode_reference(reference, arrays, mano)
        normalize_reference(reference, arrays)
        validate_reference(reference, arrays)
        validate_sampling(reference, arrays)
        audit_scene, audit_reference, audit_arrays = scene, reference, arrays
        if physical:
            scene, reference, arrays = separate_environment(scene, reference, arrays)
        export.write_reference(staging, reference, arrays, config["profile"], source_ref, raw)
        write_reports(staging, source_ref, raw, audit_reference, audit_arrays, quality, dependencies,
                      report, support, collisions, audit_scene, config)
        export.seal(staging, scene, config, key, {dataset: root, "mano": mano, "artigrasp": config["input"].get("artigrasp_root")})
        load_bundle(staging)
        if physical:
            earlier = [path for path in sorted(destination.parent.iterdir()) if (path / "demo.json").is_file()
                       and read_json(path / "demo.json").get("input_key") == key]
            equivalence.check_unchanged(staging, earlier, equivalence.demo_changes, "RECIPE_REVISION (pipeline.py)")
        # The record goes first: a record without its package is rebuilt, a package without one is rejected.
        write_json(record, {"format": BUILD_FORMAT, "cache_key": cache_key, "input_key": key, **build})
        staging.rename(destination)
    return destination
