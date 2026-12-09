"""Compose and validate demonstration profiles and track their sources."""

import json
from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf

from ..config import suite_version_directory


def preprocess_directory(version) -> Path:
    """The preprocessing configuration root of one suite version."""
    return suite_version_directory(version) / "preprocess"


def compose_config(version, overrides=()) -> DictConfig:
    """Compose from one suite version's preprocessing tree; the result names its `suite_version`.

    The version only locates the configuration files; it is not part of any demo's recipe.
    """
    root = preprocess_directory(version)
    with initialize_config_dir(config_dir=str(root), version_base="1.3"):
        return compose(config_name="config", overrides=[*overrides, f"+suite_version={version}"])


def profile_config(version, dataset: str, profile: str, overrides=()) -> DictConfig:
    """The configuration of one sequence profile, as selected by `dataset=<name> profile=<name>`.

    A profile without its own sequence file is looked up in the dataset's segment list.
    """
    if not (preprocess_directory(version) / dataset / "sequences" / f"{profile}.yaml").is_file():
        records = segment_records(version, dataset)
        if profile in records:
            record = records[profile]
            if record["status"] != "included":
                raise ValueError(f"Segment {profile} is not included: {record.get('reason')}")
            return segment_config(version, dataset, record["config"], overrides)
    return compose_config(version, [f"+{dataset}/sequences@_global_={profile}", *overrides])


# An automatically selected segment list: preprocess/<dataset>/<SEGMENT_LIST>/segments.jsonl, one JSON record
# per candidate segment ({profile, status, reason, config}), in profile order.
SEGMENT_LIST = "segments"


def segment_records(version, dataset: str) -> dict:
    """Every record of a dataset's segment list by profile; empty without a list."""
    path = preprocess_directory(version) / dataset / SEGMENT_LIST / "segments.jsonl"
    if not path.is_file():
        return {}
    records = [json.loads(line) for line in path.read_text().splitlines() if line]
    return {record["profile"]: record for record in records}


def segment_config(version, dataset: str, fragment: dict, overrides=()) -> DictConfig:
    """The dataset defaults with one segment's configuration fragment.

    A body of `physical.bodies` that gives only its `source_id` takes the physics of the object profile
    `objects/<source_id>.yaml`, whose single body is renamed to the segment's body name.
    The fragment is taken in the key order of the segment list (sorted): the recipe does not record the order
    of the bodies, so a demo built while authoring the list must match one built from the list.
    """
    fragment = json.loads(json.dumps(fragment, sort_keys=True))
    for name, body in fragment["physical"]["bodies"].items():
        path = preprocess_directory(version) / dataset / "objects" / f"{body['source_id']}.yaml"
        (authored,) = OmegaConf.to_container(OmegaConf.load(path))["physical"]["bodies"].values()
        fragment["physical"]["bodies"][name] = {**authored, **body}
    base = compose_config(version, [f"+{dataset}@_global_={dataset}_defaults", *overrides])
    OmegaConf.set_struct(base, False)  # the fragment adds named bodies and supports, as a sequence file does
    return OmegaConf.merge(base, fragment)


def sequence_groups(version, dataset: str) -> dict:
    """The categories of a dataset's sequences.yaml (`included`, `excluded`, ...) in one suite version."""
    return OmegaConf.to_container(OmegaConf.load(preprocess_directory(version) / dataset / "sequences.yaml"))


# Configuration groups whose values and sources are recorded with every package.
GROUPS = ("scene", "physical", "task", "hinge", "quality", "smoothing", "support", "collision_overrides",
          "collision_check", "appearance", "object_scales")


def flatten(mapping: dict, prefix="") -> dict:
    result = {}
    for key, value in mapping.items():
        name = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            result.update(flatten(value, name))
        else:
            result[name] = value
    return result


def object_profiles(config: dict) -> list[str]:
    """Check that provenance names match the objects actually selected by defaults."""
    dataset, profile = config["dataset"], config.get("profile")
    if not isinstance(profile, str) or Path(profile).name != profile or profile in {"", ".", ".."}:
        raise ValueError("Profile names must be individual names")
    if config.get("segment"):  # the bodies are a mapping, read back from JSON in any order
        names = config.get("object_profile")
        if not isinstance(names, list) or sorted(names) != sorted(
                body["source_id"] for body in config["physical"]["bodies"].values()):
            raise ValueError("object_profile must list the segment's bodies")
        return names
    path = preprocess_directory(config["suite_version"]) / dataset / "sequences" / f"{profile}.yaml"
    authored = OmegaConf.to_container(OmegaConf.load(path))
    expected = []
    for entry in authored.get("defaults", []):
        if isinstance(entry, dict):
            for group, names in entry.items():
                if group == f"/{dataset}/objects@_global_":
                    expected.extend(names if isinstance(names, list) else [names])
    names = config.get("object_profile")
    names = names if isinstance(names, list) else ([] if names is None else [names])
    if names != expected:
        raise ValueError("object_profile must match the sequence's object defaults in order")
    return names


def configuration_history(config: dict) -> dict:
    """Track shared numerical defaults, scene profiles and explicit overrides."""
    from h2r_io.files import sha256
    from hydra.core.hydra_config import HydraConfig

    from h2r_io.files import content_hash

    root = preprocess_directory(config["suite_version"])
    dataset = config["dataset"]
    segment = config.get("segment")
    files = [("common_default", "config.yaml"), ("scene_default", "scene_defaults.yaml"),
             ("processing_default", "processing_defaults.yaml"),
             ("dataset_default", f"{dataset}/{dataset}_defaults.yaml"),
             *(("object", f"{dataset}/objects/{name}.yaml") for name in object_profiles(config)),
             *([] if segment else [("sequence", f"{dataset}/sequences/{config['profile']}.yaml")])]
    files.insert(1, ("physics_default", "../physics/mujoco.yaml"))
    layers = []
    for layer, name in files:
        path = root / name
        values = OmegaConf.to_container(OmegaConf.load(path), resolve=False)
        if layer == "physics_default":
            values = {"scene": values}
        if layer == "object" and segment:  # the object's single body under its name in the segment
            body = next(key for key, item in config["physical"]["bodies"].items()
                        if item["source_id"] == path.stem)
            values = {"physical": {"bodies": {body: next(iter(values["physical"]["bodies"].values()))}}}
        layers.append((layer, name, values, sha256(path)))
    if segment:  # the record of the segment list, which is not a file of its own
        values = {"scene": {key: config["scene"][key] for key in ("table", "supports")}, "task": config["task"],
                  "physical": config["physical"]}
        values["physical"] = {key: value for key, value in values["physical"].items() if key != "bodies"}
        values["physical"]["bodies"] = {name: {"source_id": body["source_id"]}
                                        for name, body in config["physical"]["bodies"].items()}
        name = f"{dataset}/{SEGMENT_LIST}/segments.jsonl#{config['profile']}"
        layers.append(("segment", name, values, content_hash({key: config.get(key) for key in (
            "profile", "start", "end", "task", "selection", "segment", "physical", "scene", "evidence")})))
    history = {}
    sources = []
    for layer, name, values, digest in layers:
        sources.append({"file": name, "sha256": digest})
        for group in GROUPS:
            for field, value in flatten(values.get(group) or {}, group).items():
                history.setdefault(field, []).append({"layer": layer, "file": name, "value": value})
    effective = {**flatten(config["scene"], "scene"), **flatten(config.get("physical") or {}, "physical")}
    for group in GROUPS[2:]:
        effective.update(flatten(config.get(group) or {}, group))
    explicit = ({arg.lstrip("+").split("=", 1)[0] for arg in HydraConfig.get().overrides.task}
                if HydraConfig.initialized() else set())
    for field, value in effective.items():
        if field in explicit or field not in history or history[field][-1]["value"] != value:
            history.setdefault(field, []).append({"layer": "runtime_override", "value": value})
    return {"fields": history, "config_files": sources, "evidence": config["evidence"]}


def check_keys(config: dict) -> None:
    """Reject forced Hydra additions instead of silently ignoring misspellings."""
    from .datasets import NAMES

    dataset = config.get("dataset")
    if dataset not in NAMES:
        raise ValueError(f"Unknown preprocessing dataset: {dataset}")
    # The schema must not depend on any selected, excluded or historical sequence.
    base = OmegaConf.to_container(compose_config(config.get("suite_version"),
                                                 [f"+{dataset}@_global_={dataset}_defaults"]), resolve=True)

    def visit(value, template, prefix=""):
        if not isinstance(value, dict):
            raise ValueError(f"Expected a mapping: {prefix.rstrip('.')}")
        for key, item in value.items():
            if key not in template:
                raise ValueError(f"Unknown configuration field: {prefix}{key}")
            if key == "physical" and not prefix:
                check_physical_keys(item, dataset)
                continue
            if key == "appearance" and not prefix:
                from .appearance import validate_appearance_config
                validate_appearance_config(item)
                continue
            if key == "object_scales" and not prefix:
                resolve_object_scales(item)
                continue
            if key == "collision_overrides" and not prefix:
                if not isinstance(item, dict):
                    raise ValueError("collision_overrides must be a mapping")
                for source_id, options in item.items():
                    visit(options, base["scene"]["collision"], f"collision_overrides.{source_id}.")
                continue
            if key in {"evidence", "supports", "replacements", "fixed_objects", "overrides"}:
                continue
            if isinstance(template[key], dict):
                if not isinstance(item, dict):
                    raise ValueError(f"Expected a mapping: {prefix}{key}")
                visit(item, template[key], prefix + key + ".")
            elif type(template[key]) is bool and type(item) is not bool:
                raise ValueError(f"{prefix}{key} must be a boolean")

    visit(config, base)
    from .task import validate_task
    validate_task(config["task"])
    object_profiles(config)


def check_physical_keys(value, dataset: str) -> None:
    """Validate authored field names before optional physics can fall back to defaults."""
    if value is None:
        return

    def fields(mapping, allowed, path):
        if not isinstance(mapping, dict):
            raise ValueError(f"Expected a mapping: {path}")
        unknown = set(mapping) - set(allowed)
        if unknown:
            raise ValueError(f"Unknown configuration field: {path}.{sorted(unknown)[0]}")

    body_fields = {"source_id", "mass_kg", "com_m", "inertia_kg_m2", "provenance",
                   "basis", "source_mesh_sha256", "collision_primitive"}
    joint_fields = {"type", "parent", "child", "axis", "origin_m", "rest_pos_m", "rest_quat_wxyz",
                    "limits_rad", "friction", "damping", "armature", "solimpfriction",
                    "stiffness", "springref_rad", "provenance", "basis"}
    allowed = {"bodies"} if dataset == "arctic" else {
        "bodies", "roots", "joints", "scoring_parts", "excluded_source_ids", "validation",
        "basis", "fixed_bodies"}
    fields(value, allowed, "physical")
    for group, allowed_fields in (
        ("bodies", body_fields), ("joints", joint_fields),
        ("fixed_bodies", {"source_id", "pos_m", "quat_wxyz", "freeze_frame_idx", "physical_object_id", "basis"}),
    ):
        entries = value.get(group, {})
        if not isinstance(entries, dict):
            raise ValueError(f"Expected a mapping: physical.{group}")
        for name, spec in entries.items():
            fields(spec, allowed_fields, f"physical.{group}.{name}")
            if group == "bodies" and "collision_primitive" in spec:
                from .collision_geometry import resolve_primitive
                resolve_primitive(spec["collision_primitive"])
    if "validation" in value:
        fields(value["validation"], {"max_fk_position_m", "max_fk_rotation_deg", "max_table_penetration_m"},
               "physical.validation")


def resolve_object_scales(value, source_ids=None):
    """Validate local uniform scales and fill unspecified source objects with 1.0."""
    import math

    if (not isinstance(value, dict)
            or any(not isinstance(key, str) or not key for key in value)):
        raise ValueError("object_scales must map source object IDs to positive finite scalars")
    for key, scale in value.items():
        if type(scale) not in (int, float) or not math.isfinite(scale) or scale <= 0:
            raise ValueError(f"object_scales.{key} must be a positive finite scalar")
    if source_ids is None:
        return dict(value)
    if not set(value) <= set(source_ids):
        raise ValueError(f"object_scales names unknown source objects: {sorted(set(value) - set(source_ids))}")
    return {key: float(value.get(key, 1.0)) for key in source_ids}
