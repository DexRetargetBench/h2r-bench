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
from .specification import compose_config, load_spec, prepare_spec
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


def declare(batch, **options):
    """Append one entry per mode before any rollout exists; failures keep this denominator.

    The options are those of `declaration_entries`.
    """
    batch = batch_path(batch)
    entries = declaration_entries(batch, **options)
    _append(batch, entries)
    return entries


def _append(batch, entries):
    """Add new entries to the batch's evaluation set in one write; refuse a run or case declared twice."""
    manifest_path = batch / "evaluation_set.json"
    manifest = json.loads(manifest_path.read_text())
    runs = {e["run"] for e in manifest["entries"]}
    cells = {(e["method"], e.get("case_id"), e["group"]) for e in manifest["entries"]}
    for entry in entries:
        cell = (entry["method"], entry["case_id"], entry["group"])
        if entry["run"] in runs or cell in cells:
            raise ValueError(f"Evaluation set already declares {entry['run']} or {'/'.join(map(str, cell))}")
        for key in ("run", "timing_run"):
            if key in entry and (batch / entry[key]).exists():
                raise ValueError(f"Declare before running; rollout already exists: {entry[key]}")
        runs.add(entry["run"])
        cells.add(cell)
    manifest["entries"].extend(entries)
    _save_manifest(manifest_path, manifest)


def _save_manifest(manifest_path, manifest):
    temporary = manifest_path.with_suffix(".tmp")
    write_json(temporary, manifest)
    temporary.replace(manifest_path)


def resume_entries(batch, runs, *, timing):
    """Look up the selected suite runs, optionally adding timing to an existing declaration."""
    path = batch / "evaluation_set.json"
    manifest = json.loads(path.read_text())
    declared = {entry["run"]: entry for entry in manifest["entries"]}
    entries = []
    changed = False
    for run in runs:
        entry = declared.get(f"rollouts/{run}")
        if entry is None:
            raise ValueError(f"{run} is not declared in {batch}; --resume continues a declared evaluation")
        if timing and "timing_run" in entry and entry["timing_run"] != entry["run"] + "-timing":
            raise ValueError(f"Unexpected timing run for {run}")
        if timing and "timing_run" not in entry:
            entry["timing_run"] = entry["run"] + "-timing"
            changed = True
        entries.append(entry)
    if changed:
        _save_manifest(path, manifest)
    return entries


def declaration_entries(batch, *, method, case_id, task, spec, run_prefix, backend, modes=DEFAULT_MODES,
                        seeds=tuple(range(10)), method_sim_trajectories=10, training_seed=None, training_backend=None,
                        group_prefix=None, variant=None, overrides=(), checkpoint_environment_steps=None,
                        build_record=None, shared_build_record=None, timing=False, config=None):
    """The checked evaluation-set entries of one case, one per mode; nothing is written.

    `method-sim` declares the method's own-simulator rollout, imported with import-method-rollout: its
    trajectories are numbered 0..method_sim_trajectories-1 (1 for a deterministic simulator).
    `build_record` is the case's time-stage record; `{case_id}` in it is replaced by the case.
    `shared_build_record` is a time-stage record of builds serving several cases (`--cases`); it must list this
    case; its stages join the case's build (summed with the case's own runs of the same stage) as shared parts.
    `config` is `condition_config(overrides)` when the caller has composed it already.
    """
    batch = batch_path(batch)
    if not isinstance(method, str) or not method:
        raise ValueError("method must be the controller's binding identity")
    if (backend not in BACKENDS or not modes or len(set(modes)) != len(modes)
            or not set(modes).issubset(BATCH_MODES)):
        raise ValueError(f"Standard declarations use sim/sim-dr on {' or '.join(BACKENDS)}, and method-sim")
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
    config = condition_config(overrides) if config is None else config
    view = load_task(task, physics_hz=config["physics_hz"])[1]
    # The checks evaluate-server makes before any world exists: a declared entry can run.
    disturbances = {mode: resolve_disturbance(config["disturbance"], mode) for mode in modes if mode != METHOD_SIM}
    for disturbance in (None, *disturbances.values()):
        check_condition(view, config["record_hz"], load_spec(spec, task)[1], disturbance)
    # The same for every mode: the physics step of this task, the initial-pose admission rule and the
    # object-deviation termination.
    shared = {"dt_s": view["dt_s"], "initialization": resolve_initialization(config["initialization"]),
              "termination": resolve_termination(config["termination"])}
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
            if timing:
                entry["timing_run"] = entry["run"] + "-timing"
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
        entries.append(entry)
    return entries


def case_name(case_id):
    """A suite case's directory name: its case_id with `/` replaced by `-` and `+` by `_`."""
    return directory_name(case_id.replace("/", "-").replace("+", "_"))


def _suite_case(case, batch, metrics, options):
    """The entries of one suite case, after preparing its shared metric spec if the batch has none yet."""
    name = case_name(case.case_id)
    spec = batch / "inputs/metric-specs" / name
    if not spec.exists():
        prepare_spec(case.task, spec, metrics, physics_hz=options["config"]["physics_hz"])
    return declaration_entries(batch, case_id=case.case_id, task=case.task, spec=spec,
                               run_prefix=f"{directory_name(options['method'])}-{name}", **options)


def suite_cases(suite, case_ids=None, robot=None):
    """The cases of a suite in suite order, or only those of `robot` or `case_ids` (each must be in the suite)."""
    import h2r_io

    cases = h2r_io.load_suite(suite).cases
    if robot is not None:
        robots = sorted({c.robot for c in cases})
        if robot not in robots:
            raise ValueError(f"{suite} has no robot {robot}, only {', '.join(robots)}")
        cases = tuple(c for c in cases if c.robot == robot)
    if case_ids is None:
        return cases
    wanted = set(case_ids)
    unknown = wanted - {c.case_id for c in cases}
    if unknown:
        raise ValueError(f"Not cases of {suite}{f' with robot {robot}' if robot else ''}: {sorted(unknown)[:5]}")
    return tuple(c for c in cases if c.case_id in wanted)


def declare_suite(batch, suite, *, method, backend, overrides=(), workers=None, case_ids=None, robot=None, **options):
    """Declare one method on every case of a suite, in suite order.

    Each case gets the default metric spec for the declared physics step, prepared once in the batch
    and shared by all methods. A case's name is its case_id (`<dataset>/<sequence>/<robot>`) with `/` replaced
    by `-` and `+` by `_`; its spec is `inputs/metric-specs/<name>` and its rollouts `<method>-<name>-<mode>`.
    A build record path must contain `{case_id}`: every case has its own build. A shared build record (one
    build serving several cases) is linked as is and must list each declared case. The cases are checked and
    their specs prepared in `workers` processes (default: the CPU count); the evaluation set is written once.
    `robot` and `case_ids` restrict the declaration to those cases of the suite.
    """
    from concurrent.futures import ProcessPoolExecutor
    from functools import partial

    batch = batch_path(batch)
    if options.get("build_record") is not None and "{case_id}" not in str(options["build_record"]):
        raise ValueError("A suite's build record path must contain {case_id}")
    options = dict(options, method=method, backend=backend, overrides=overrides,
                   config=condition_config(overrides))
    metrics = OmegaConf.to_container(compose_config().metrics, resolve=True)
    cases = suite_cases(suite, case_ids, robot)
    with ProcessPoolExecutor(max_workers=max(1, min(workers or os.cpu_count() or 1, len(cases)))) as pool:
        per_case = pool.map(partial(_suite_case, batch=batch, metrics=metrics, options=options), cases, chunksize=8)
        entries = [entry for case_entries in per_case for entry in case_entries]
    _append(batch, entries)
    return entries


def declared_run(batch, name):
    """The entry of the batch's evaluation set that declares `rollouts/<name>`, or None."""
    manifest = json.loads((batch_path(batch) / "evaluation_set.json").read_text())
    for entry in manifest["entries"]:
        if entry["run"] == f"rollouts/{name}":
            return entry
        if entry.get("timing_run") == f"rollouts/{name}":
            return {**entry, "run": entry["timing_run"], "seeds": entry["seeds"][:1]}
    return None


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
