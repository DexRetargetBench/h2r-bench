"""Write a finished sequence as the common demo package (docs/formats.md).

The pipeline works on dataset-shaped dictionaries; this module is the only place that turns
them into the dataset-free layout that methods read through h2r_io.
"""

import json
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from h2r_io.demo import HAND_ARRAYS, seal_demo
from h2r_io.files import file_hashes, write_json

FORMAT = "h2r-demo-v1"
SOURCE_FORMAT = "h2r-source-reference-v1"  # A source-only package: reference and reports, no physical scene.
SOURCE_MANIFEST = "source.json"
SCENE_KEYS = ("environment", "interaction_objects", "scoring_parts", "parts", "resources", "settings",
              "compiled", "parameter_sources", "recipe", "inputs")
DIAGNOSTICS = ("validation", "raw_validation", "source_fk", "processed_fk", "output_fk")
SAMPLING_ARRAYS = ("source_frame_left", "source_frame_right", "source_weight")
DROPPED = ("evaluation", "status", "stop_exclusive", "reference_sha256", "scene_id", "inputs", "format", "speed")


def demo_reference(reference, profile):
    """Common keys at the top level; everything dataset-specific under `source`."""
    reference = json.loads(json.dumps(reference))
    geometry, coordinates, sampling = (reference.pop(key) for key in ("object_geometry", "coordinates", "sampling"))
    mano = reference.pop("mano")
    order = geometry.pop("part_order")
    scales = geometry.pop("object_scales")
    ids = geometry.get("source_ids", {part: part for part in order})
    sampling.pop("source_frame_ids")
    result = {"dataset": reference.pop("dataset"), "profile": profile, "task": reference.pop("task"),
              "reference_hz": reference.pop("reference_hz"), "duration_s": reference.pop("duration_s"),
              "coordinates": {"units": "metres", "quaternion": "wxyz", "up": "+z",
                              "source_to_benchmark": coordinates.pop("source_to_benchmark")},
              "quaternion_convention": reference.pop("quaternion_convention"), "mano": mano,
              "object_geometry": {"part_order": order, "object_scales": {part: scales[ids[part]] for part in order}},
              "sampling": sampling,
              "processing": {key: reference["processing"][key] for key in ("version", "reference_variant")}}
    reference.pop("processing")
    for key in DROPPED:
        reference.pop(key, None)
    clock = reference.get("source_clock")
    if clock is not None:
        clock.pop("timestamps_ns", None)  # Kept as an array in sampling.npz.
    result["source"] = {**reference, "coordinates": coordinates, "object_geometry": geometry}
    return result


def demo_arrays(reference, arrays):
    """The reference arrays every dataset shares, for participating hands only."""
    names = ["time_s", "source_time_s", "part_pos_m", "part_quat_wxyz"]
    names += sorted(name for name in arrays if name.startswith("joint_") and name.endswith("_rad"))
    names += [f"{side}_{name}" for side in reference["task"]["hand_sides"] for name in HAND_ARRAYS]
    return {name: arrays[name] for name in names}


def _portable(value, roots):
    """Replace local dataset locations by '<root name>:<relative path>' so packages do not depend on the machine."""
    if isinstance(value, dict):
        return {key: _portable(item, roots) for key, item in value.items()}
    if isinstance(value, list):
        return [_portable(item, roots) for item in value]
    if isinstance(value, str):
        for name, root in roots.items():
            if value == root or value.startswith(root + "/"):
                return f"{name}:{value[len(root) + 1:]}"
    return value


def write_reference(staging, reference, arrays, profile, source_ref, raw):
    """reference.json/.npz and the sampling map; called before the processing reports hash them."""
    np.savez_compressed(staging / "reference.npz", **demo_arrays(reference, arrays))
    write_json(staging / "reference.json", demo_reference(reference, profile))
    sampling = {name: arrays[name] for name in SAMPLING_ARRAYS}
    sampling["source_frame"] = raw["source_frame"]
    clock = source_ref.get("source_clock")
    if clock is not None:
        sampling["source_timestamp_ns"] = np.asarray(clock["timestamps_ns"], dtype=np.int64)
    np.savez_compressed(staging / "sampling.npz", **sampling)


def seal(staging, scene, config, input_key, roots):
    """Write the scene files, strip machine-specific paths from every file, then seal.

    A source-only run (no physical scene) is sealed as a source reference, which h2r_io does not load.
    """
    physical = "interaction_objects" in scene
    if physical:
        settings = {key: value for key, value in scene["settings"].items() if key != "object"}
        write_json(staging / "scene.json", {**{key: scene[key] for key in SCENE_KEYS}, "settings": settings})
        write_json(staging / "diagnostics.json", {key: scene[key] for key in DIAGNOSTICS})
    # The suite version only locates the configuration files: equal content is the same demo in every version.
    saved = {key: value for key, value in config.items() if key != "suite_version"}
    saved.update(output_root=None, collision_cache=None, input={key: None if key.endswith("_root") else value
                                                                for key, value in config["input"].items()})
    OmegaConf.save(OmegaConf.create(saved), staging / "resolved_config.yaml")
    roots = {name: str(root) for name, root in roots.items() if root}
    for path in sorted(staging.rglob("*.json")):
        write_json(path, _portable(json.loads(path.read_text()), roots))
    if physical:
        return seal_demo(staging, input_key)
    provenance = _portable({key: scene[key] for key in ("recipe", "inputs", "parameter_sources", "resources")}, roots)
    manifest = {"format": SOURCE_FORMAT, "input_key": input_key, **provenance, "files": file_hashes(staging)}
    write_json(staging / SOURCE_MANIFEST, manifest)
    return manifest
