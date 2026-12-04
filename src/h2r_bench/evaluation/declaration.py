"""Predeclare evaluation-set entries with the same condition identity as evaluate-server."""

import json
import os
from pathlib import Path

from omegaconf import OmegaConf

from h2r_io.files import write_json

from ..config import config_directory
from .conditions import BACKENDS, BATCH_MODES, DEFAULT_MODES, METHOD_SIM, method_sim_condition
from .execution_config import (check_condition, resolve_initialization, resolve_physics_hz,
                               resolve_termination, validate_seeds, validate_training_seed)
from .layout import batch_path, directory_name
from .randomization import resolve_disturbance, resolve_dr
from .resources import read_build_record
from .specification import load_spec
from .task import load_task

CONDITION_OVERRIDES = ("dr.", "physics_hz=", "initialization.", "disturbance.", "termination.")


def condition_config(overrides=()):
    """Compose evaluate.yaml exactly as evaluate-server does for the settings that identify a condition."""
    from hydra import compose, initialize_config_dir

    if any(not item.startswith(CONDITION_OVERRIDES) for item in overrides):
        raise ValueError("Only dr.*, physics_hz, initialization.*, disturbance.* and termination.* overrides affect "
                         "the declared evaluation condition")
    with initialize_config_dir(config_dir=str(config_directory() / "evaluation"), version_base="1.3"):
        cfg = compose(config_name="evaluate", overrides=list(overrides))
    value = OmegaConf.to_container(OmegaConf.masked_copy(cfg, ["dr", "physics_hz", "initialization", "disturbance",
                                                                 "termination", "record_hz"]),
                                   resolve=True)
    resolve_physics_hz(value["physics_hz"])
    return value


def declare(batch, *, method, case_id, task, spec, run_prefix, backend, modes=DEFAULT_MODES, seeds=tuple(range(10)),
            method_sim_trajectories=10, training_seed=None, training_backend=None, group_prefix=None, variant=None,
            overrides=(), checkpoint_environment_steps=None, build_record=None, shared_build_record=None):
    """Append one entry per mode before any rollout exists; failures keep this denominator.

    `method-sim` declares the method's own-simulator rollout, imported with import-method-rollout: its
    trajectories are numbered 0..method_sim_trajectories-1 (1 for a deterministic simulator).
    `build_record` is the case's time-stage record; `{case_id}` in it is replaced by the case.
    `shared_build_record` is a time-stage record of builds serving several cases (`--cases`); it must list this
    case; its stages join the case's build (summed with the case's own runs of the same stage) as shared parts.
    """
    batch = batch_path(batch)
    if not isinstance(method, str) or not method:
        raise ValueError("method must be the controller's binding identity")
    if (backend not in BACKENDS or not modes or len(set(modes)) != len(modes)
            or not set(modes).issubset(BATCH_MODES)):
        raise ValueError("Standard declarations use sim/sim-dr on mujoco or mjwarp, and method-sim")
    seeds = list(seeds)
    validate_seeds(seeds)
    if type(method_sim_trajectories) is not int or method_sim_trajectories < 1:
        raise ValueError("method_sim_trajectories must be a positive integer")
    validate_training_seed(training_seed)
    if training_backend is not None and (not isinstance(training_backend, str) or not training_backend):
        raise ValueError("training_backend must be a nonempty string or null")
    if variant is not None and (not isinstance(variant, str) or not variant):
        raise ValueError("variant must be a nonempty string or null")
    if checkpoint_environment_steps is not None and (type(checkpoint_environment_steps) is not int
                                                     or checkpoint_environment_steps < 0):
        raise ValueError("checkpoint_environment_steps must be a nonnegative integer")
    directory_name(run_prefix)

    def declared(path):
        path = Path(path).resolve() if Path(path).is_absolute() else (batch / path).resolve()
        if not path.is_dir():
            raise ValueError(f"Missing declared input: {path}")
        return path

    task, spec = declared(task), declared(spec)
    if build_record is not None:
        build_record = Path(str(build_record).replace("{case_id}", str(case_id)))
        build_record = build_record.resolve() if build_record.is_absolute() else (batch / build_record).resolve()
        if not build_record.is_file():
            raise ValueError(f"Missing build record: {build_record}")
        records = read_build_record(build_record)
        if not records:
            raise ValueError(f"Build record has no stages: {build_record}")
        if any("cases" in r for r in records):
            raise ValueError(f"{build_record} holds shared stages; declare it as the shared build record")
    if shared_build_record is not None:
        shared_build_record = Path(shared_build_record)
        shared_build_record = (shared_build_record.resolve() if shared_build_record.is_absolute()
                               else (batch / shared_build_record).resolve())
        if not shared_build_record.is_file():
            raise ValueError(f"Missing shared build record: {shared_build_record}")
        if not any(case_id in r.get("cases", ()) for r in read_build_record(shared_build_record)):
            raise ValueError(f"Shared build record {shared_build_record} lists no stage for {case_id}")
    config = condition_config(overrides)
    view = load_task(task, physics_hz=config["physics_hz"])[1]
    # The checks evaluate-server makes before any world exists: a declared entry can run.
    disturbances = {mode: resolve_disturbance(config["disturbance"], mode) for mode in modes if mode != METHOD_SIM}
    for disturbance in (None, *disturbances.values()):
        check_condition(view, config["record_hz"], load_spec(spec, task)[1], disturbance)
    # The same for every mode: the physics step of this task, the initial-pose admission rule and the
    # object-deviation termination.
    shared = {"dt_s": view["dt_s"], "initialization": resolve_initialization(config["initialization"]),
              "termination": resolve_termination(config["termination"])}
    manifest_path = batch / "evaluation_set.json"
    manifest = json.loads(manifest_path.read_text())
    entries = []
    for mode in modes:
        # Relative paths survive host/container mount differences, also across batches.
        entry = {"method": method, "case_id": case_id,
                 "group": f"{group_prefix}-{mode}" if group_prefix else mode,
                 "simulator": backend, "seeds": seeds, "training_seed": training_seed,
                 "training_backend": training_backend, "task": os.path.relpath(task, batch),
                 "spec": os.path.relpath(spec, batch), "run": f"rollouts/{run_prefix}-{mode}"}
        if mode == METHOD_SIM:
            entry.update(method_sim_condition(**shared), simulator="method",
                         seeds=list(range(method_sim_trajectories)), dr_enabled=False,
                         has_nonzero_randomization=False)
        else:
            dr = resolve_dr(config["dr"], mode, backend)
            entry.update(evaluation_mode=mode, backend_implementation="unisim", dr_config_sha256=dr["sha256"],
                         **shared, disturbance=disturbances[mode], dr_enabled=dr["enabled"],
                         has_nonzero_randomization=dr["has_nonzero_randomization"])
        if variant is not None:
            entry["variant"] = variant
        if checkpoint_environment_steps is not None:
            entry["checkpoint_environment_steps"] = checkpoint_environment_steps
        if build_record is not None:
            entry["build_record"] = os.path.relpath(build_record, batch)
        if shared_build_record is not None:
            entry["shared_build_record"] = os.path.relpath(shared_build_record, batch)
        if any(e["run"] == entry["run"] or (e["method"], e.get("case_id"), e["group"]) ==
               (method, case_id, entry["group"]) for e in manifest["entries"]):
            raise ValueError(f"Evaluation set already declares {entry['run']} or {method}/{case_id}/{entry['group']}")
        if (batch / entry["run"]).exists():
            raise ValueError(f"Declare before running; rollout already exists: {entry['run']}")
        entries.append(entry)
    manifest["entries"].extend(entries)
    temporary = manifest_path.with_suffix(".tmp")
    write_json(temporary, manifest)
    temporary.replace(manifest_path)
    return entries


def declare_suite(batch, suite, *, method, backend, overrides=(), **options):
    """Declare one method on every case of a suite, in suite order.

    Each case gets the default metric spec for the declared physics step, prepared once in the batch
    and shared by all methods. A case's name is its case_id (`<dataset>/<sequence>/<robot>`) with `/` replaced
    by `-` and `+` by `_`; its spec is `inputs/metric-specs/<name>` and its rollouts `<method>-<name>-<mode>`.
    A build record path must contain `{case_id}`: every case has its own build. A shared build record (one
    build serving several cases) is linked as is and must list each declared case.
    """
    import h2r_io

    from .specification import compose_config, prepare_spec

    batch = batch_path(batch)
    if options.get("build_record") is not None and "{case_id}" not in str(options["build_record"]):
        raise ValueError("A suite's build record path must contain {case_id}")
    physics_hz = condition_config(overrides)["physics_hz"]
    metrics = OmegaConf.to_container(compose_config().metrics, resolve=True)
    entries = []
    for case in h2r_io.load_suite(suite).cases:
        name = directory_name(case.case_id.replace("/", "-").replace("+", "_"))
        spec = batch / "inputs/metric-specs" / name
        if not spec.exists():
            prepare_spec(case.task, spec, metrics, physics_hz=physics_hz)
        entries += declare(batch, method=method, case_id=case.case_id, task=case.task, spec=spec,
                           run_prefix=f"{directory_name(method)}-{name}", backend=backend, overrides=overrides, **options)
    return entries


def declared_run(batch, name):
    """The entry of the batch's evaluation set that declares `rollouts/<name>`, or None."""
    manifest = json.loads((batch_path(batch) / "evaluation_set.json").read_text())
    return next((entry for entry in manifest["entries"] if entry["run"] == f"rollouts/{name}"), None)


def check_declared_run(entry, task, config, *, training_seed, seeds):
    """Reject evaluate-server settings that differ from the declaration of the run, before anything runs.

    The summary would refuse such a run; the method is checked when the controller starts.
    """
    mode = config["mode"]
    actual = {"mode": mode, "backend": config["backend"], "seeds": sorted(seeds), "training_seed": training_seed,
              "dr (sha256)": config["dr"]["sha256"], "physics step dt_s": task["dt_s"],
              "initialization": resolve_initialization(config.get("initialization")),
              "disturbance": resolve_disturbance(config.get("disturbance"), mode),
              "termination": resolve_termination(config.get("termination"))}
    declared = {"mode": entry.get("evaluation_mode"), "backend": entry.get("simulator"),
                "seeds": sorted(entry.get("seeds") or []), "training_seed": entry.get("training_seed"), "dr (sha256)": entry.get("dr_config_sha256"),
                "physics step dt_s": entry.get("dt_s"), "initialization": entry.get("initialization"),
                "disturbance": entry.get("disturbance"),
                "termination": {"object_deviation_m": (entry.get("termination") or {}).get("object_deviation_m")}}
    differences = [f"{key} is {actual[key]!r}, declared {declared[key]!r}"
                   for key in actual if actual[key] != declared[key]]
    if differences:
        raise ValueError(f"evaluate-server differs from the declaration of {entry['run']}: {'; '.join(differences)}. "
                         "Give evaluate-server the declared settings (the same overrides as declare-evaluation "
                         "--override), or declare another run")
