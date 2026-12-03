"""Curated result releases: a fixed target grid filled cell by cell from scored reports, then frozen.

A release fixes the suite, methods, training seeds, evaluation seeds and the resolved evaluation
condition of every mode before any result is added. Each cell (mode × case × method × training seed)
holds at most one result, taken from an ordinary `h2r-summary-v2` report; adding checks the recorded
condition, task, seeds, metric protocol and scoring code against the release. Selections are an
append-only log; replacing a filled cell needs an explicit reason. Freezing writes the release's
comparison report and refuses further changes. Nothing is copied or re-scored.

A mode may target only some of the release's methods (its condition lists them under `methods`),
e.g. `sim-dr` for the method under study only; the other methods have no cells in that mode.

The mode `method-sim` holds each method's own-simulator rollout (self-reported). Its condition fixes
only what methods share, the scoring clock and the initial-pose rule; a cell has one trajectory
(deterministic simulator) or as many as the release has evaluation seeds, and must be of the same
artifact as the method's other cells of that case.

A release whose efficiency metric is `training_iterations` may select a second result per cell, the
efficiency checkpoint (`efficiency.jsonl`, same checks and record as a selection): the Efficiency column
counts its training iterations, every other metric stays with the cell's result. Once the log exists,
a cell without an efficiency checkpoint has no recorded efficiency.
"""

import json
import os
from pathlib import Path

from .comparison import build_comparison, file_hash, save_comparison
from .conditions import BATCH_MODES, CONDITION_FIELDS, DEFAULT_MODES, METHOD_SIM, method_sim_condition
from .layout import TIMEZONE, directory_name, pacific_now

FORMAT = "h2r-release-v1"
SPEC = "release.json"
SELECTIONS = "selections.jsonl"
EFFICIENCY = "efficiency.jsonl"
FROZEN = "frozen"
# The scoring code a result was computed with; one release uses one version.
SCORING_FILES = ("metrics.py", "specification.py", "scoring.py", "recording.py")
CELL_FIELDS = ("evaluation_mode", "case_id", "method", "training_seed")


# Transitional: demo packages built before 2026-11-18 recorded how they were built (preprocessing source
# hashes, library versions, configuration file hashes) inside scene.json, so their task_id changed with any
# code change. Results on such a task are accepted for a suite task whose content is otherwise identical.
# Remove once no release selects a result through this rule and no checkpoint is bound to such a task.
LEGACY_BUILD_FIELDS = (("recipe", "implementation"), ("recipe", "versions"), ("recipe", "history", "config_files"),
                       ("parameter_sources", "config_files"))
EQUIVALENCE_RULE = "legacy-build-provenance"


def _without_build(scene):
    scene = json.loads(json.dumps(scene))
    for *parents, name in LEGACY_BUILD_FIELDS:
        node = scene
        for parent in parents:
            node = node.get(parent, {})
        node.pop(name, None)
    return scene


def task_difference(evaluated, suite_task):
    """None when two tasks differ only in recorded build provenance; otherwise what differs."""
    import h2r_io
    from h2r_io.files import read_json

    old, new = h2r_io.load_task(evaluated), h2r_io.load_task(suite_task)  # Both verified against their seals.
    if old.robot.robot_id != new.robot.robot_id:
        return "robot"
    tasks = [read_json(task.path / "task.json") for task in (old, new)]
    if tasks[0]["scene_sha256"] != tasks[1]["scene_sha256"]:
        return "task scene"
    compiled = [{k: v for k, v in task.compiled.items() if k != "demo_id"} for task in (old, new)]
    if compiled[0] != compiled[1]:
        return "task compiled parameters"
    manifests = [read_json(task.demo.path / "demo.json") for task in (old, new)]
    if manifests[0]["format"] != manifests[1]["format"]:
        return "demo format"
    files = [{k: v for k, v in m["files"].items() if k != "scene.json"} for m in manifests]
    if files[0] != files[1]:
        changed = sorted(set(files[0].items()) ^ set(files[1].items()))
        return f"demo files ({', '.join(sorted({name for name, _ in changed})[:3])})"
    if _without_build(old.demo.scene) != _without_build(new.demo.scene):
        return "demo scene.json"
    return None


def cell_key(record):
    return tuple(record[k] for k in CELL_FIELDS)


def relative_path(target, release):
    """The shortest path from the release to the same file or directory.

    The same results directory can be mounted under several names (e.g. /outputs in the bench container
    and the runs/ symlink); a path through one of the release's own ancestors stays valid on every mount.
    """
    target, release = Path(target), Path(release)
    best = os.path.relpath(target, release)
    for start in range(1, len(target.parts)):
        suffix = target.parts[start:]
        for ancestor in release.parents:
            candidate = ancestor.joinpath(*suffix)
            if candidate.exists() and os.path.samefile(candidate, target):
                text = os.path.relpath(candidate, release)
                if len(Path(text).parts) < len(Path(best).parts):
                    best = text
    return best


def create_release(root, name, *, suite, methods, modes=DEFAULT_MODES, training_seeds=(42,),
                   seeds=tuple(range(10)), backend="mujoco", overrides=(), title=None, mode_methods=None,
                   efficiency_metric=None):
    """Write the target grid and resolved conditions; the condition identity matches declare-evaluation.

    `mode_methods` maps a mode to the methods it targets (default: all methods).
    """
    import h2r_io

    from .declaration import BACKENDS, condition_config
    from .execution_config import resolve_initialization, resolve_termination, validate_seeds, validate_training_seed
    from .randomization import resolve_disturbance, resolve_dr
    from .task import load_task

    directory_name(name)
    methods, modes, training_seeds, seeds = list(methods), list(modes), list(training_seeds), sorted(seeds)
    if not methods or len(set(methods)) != len(methods) or not all(isinstance(m, str) and m for m in methods):
        raise ValueError("A release needs distinct, nonempty method names")
    if (backend not in BACKENDS or not modes or len(set(modes)) != len(modes)
            or not set(modes).issubset(BATCH_MODES)):
        raise ValueError("A release uses sim/sim-dr on mujoco or mjwarp, and method-sim")
    if not training_seeds or len(set(training_seeds)) != len(training_seeds):
        raise ValueError("A release needs distinct training seeds")
    mode_methods = {mode: list(selected) for mode, selected in (mode_methods or {}).items()}
    for mode, selected in mode_methods.items():
        if mode not in modes or not selected or len(set(selected)) != len(selected) or not set(selected) <= set(methods):
            raise ValueError(f"Methods of mode {mode} must be distinct release methods of a release mode")
    for seed in training_seeds:
        validate_training_seed(seed)
    validate_seeds(seeds)
    path = Path(root).resolve() / name
    if path.exists():
        raise FileExistsError(path)
    config = condition_config(overrides)
    suite_path = Path(suite).resolve()
    loaded = h2r_io.load_suite(suite_path)
    cases, steps, robots = [], set(), set()
    for case in loaded.cases:
        view = load_task(case.task, physics_hz=config["physics_hz"])[1]
        steps.add(view["dt_s"])
        robots.add(view["robot_name"])
        cases.append({"case_id": case.case_id, "dataset": case.dataset, "label": case.profile, "task_id": case.task_id})
    # Robot packages may differ by case (e.g. one-hand tasks); each case's task_id pins its own.
    if len(steps) != 1 or len(robots) != 1:
        raise ValueError("A release needs one robot and one physics step across its cases; set physics_hz")
    robot_name, = robots
    dt, = steps
    conditions, initialization = [], resolve_initialization(config["initialization"])
    termination = resolve_termination(config["termination"])
    for mode in modes:
        conditions.append(method_sim_condition(dt, initialization, termination) if mode == METHOD_SIM else
                          {"evaluation_mode": mode, "backend_implementation": "unisim",
                           "dr_config_sha256": resolve_dr(config["dr"], mode, backend)["sha256"],
                           "dt_s": dt, "initialization": initialization,
                           "disturbance": resolve_disturbance(config["disturbance"], mode),
                           "termination": termination})
        if mode in mode_methods:
            # Release order, so a mode's columns keep the release's column order.
            conditions[-1]["methods"] = [m for m in methods if m in mode_methods[mode]]
    spec = {"format": FORMAT, "name": name, "title": title or name, "created_at": pacific_now().isoformat(),
            "timezone": TIMEZONE.key, "derived_from": None,
            "suite": {"path": os.path.relpath(suite_path, path), "suite_id": loaded.suite_id, "name": loaded.name},
            "robot_name": robot_name, "evaluation_simulator": backend,
            "methods": methods, "training_seeds": training_seeds, "evaluation_seeds": seeds,
            "overrides": list(overrides), "conditions": conditions, "cases": cases}
    if efficiency_metric is not None:
        if efficiency_metric not in {"synthesis_time_ratio", "training_iterations"}:
            raise ValueError(f"Unknown release efficiency metric: {efficiency_metric}")
        spec["efficiency_metric"] = efficiency_metric
    path.mkdir(parents=True)
    (path / SPEC).write_text(json.dumps(spec, indent=2) + "\n")
    (path / SELECTIONS).touch()
    return path


def derive_release(source, name, *, title=None):
    """Start a new draft from a release: the same target grid and current selections."""
    source, spec, current = load_release(source)
    directory_name(name)
    path = source.parent / name
    if path.exists():
        raise FileExistsError(path)
    spec.update(name=name, title=title or name, created_at=pacific_now().isoformat(), derived_from=source.name)
    path.mkdir()
    (path / SPEC).write_text(json.dumps(spec, indent=2) + "\n")
    # Releases share one parent directory, so relative report and run paths stay valid.
    lines = [json.dumps({**record, "action": "add", "reason": None, "previous": None,
                         "copied_from": source.name}) + "\n" for record in current.values()]
    (path / SELECTIONS).write_text("".join(lines))
    efficiency = load_efficiency(source)
    if efficiency is not None:
        (path / EFFICIENCY).write_text("".join(json.dumps({**record, "action": "add", "reason": None, "previous": None,
                                                           "copied_from": source.name}) + "\n"
                                               for record in efficiency.values()))
    return path


def _current(log):
    current = {}
    for line in log.read_text().splitlines():
        if line.strip():
            record = json.loads(line)
            current[cell_key(record)] = record
    return current


def load_release(path):
    """Return the release directory, its spec and the current selection of every filled cell."""
    path = Path(path).resolve()
    spec = json.loads((path / SPEC).read_text())
    if spec.get("format") != FORMAT:
        raise ValueError(f"Expected a {FORMAT} release: {path}")
    return path, spec, _current(path / SELECTIONS)


def load_efficiency(path):
    """The current efficiency checkpoint of every cell that has one; None when the release selects none."""
    log = Path(path) / EFFICIENCY
    return _current(log) if log.is_file() else None


def is_frozen(path):
    return (Path(path) / FROZEN / "summary.json").is_file()


def condition_methods(spec, condition):
    """The methods with target cells in one condition's mode."""
    return condition.get("methods", spec["methods"])


def target_cells(spec):
    return [(c["evaluation_mode"], case["case_id"], method, seed) for c in spec["conditions"] for case in spec["cases"]
            for method in condition_methods(spec, c) for seed in spec["training_seeds"]]


def targeted(spec, current):
    """Selections of target cells only; a mode that no longer targets a method hides its earlier selections."""
    cells = set(target_cells(spec))
    return {key: record for key, record in current.items() if key in cells}


def progress(spec, current):
    """Filled and target cells per method and mode."""
    rows = []
    for condition in spec["conditions"]:
        for method in condition_methods(spec, condition):
            mode = condition["evaluation_mode"]
            filled = sum(1 for key in current if key[0] == mode and key[2] == method)
            rows.append({"method": method, "evaluation_mode": mode, "filled": filled,
                         "target": len(spec["cases"]) * len(spec["training_seeds"])})
    return rows


def add_to_release(release, report, *, groups=None, replace=False, reason=None, efficiency=False):
    """Fill cells from one report. Returns (added, skipped, rejected) messages; writes only added cells.

    `efficiency` selects the report's results as the cells' efficiency checkpoints instead of their results.

    Groups outside the release (other methods, training seeds or modes) and cases outside the suite
    are skipped. Groups or cases that belong to the release but differ in condition, task, evaluation
    seeds, metric protocol or scoring code are rejected.
    """
    from .aggregate import AGGREGATION_POLICY
    from .reporting import FORMAT as REPORT_FORMAT

    path, spec, selected = load_release(release)
    if is_frozen(path):
        raise ValueError(f"Release {spec['name']} is frozen; start a new draft with create-release --from")
    if efficiency and spec.get("efficiency_metric") != "training_iterations":
        raise ValueError("Efficiency checkpoints need a release with the efficiency metric training_iterations")
    current = (load_efficiency(path) or {}) if efficiency else selected
    if replace and not (isinstance(reason, str) and reason.strip()):
        raise ValueError("Replacing a filled cell needs --reason")
    report = Path(report).resolve()
    if report.is_dir():
        report = report / "summary.json"
    digest = file_hash(report)
    report_text = relative_path(report, path)
    data = json.loads(report.read_text())
    if data.get("format") != REPORT_FORMAT or data.get("aggregation_policy") != AGGREGATION_POLICY:
        raise ValueError(f"Releases take {REPORT_FORMAT} reports with {AGGREGATION_POLICY}; regenerate the report")
    if data.get("comparison"):
        raise ValueError("Add the ordinary reports a comparison was made from, not the comparison")
    scoring = {k: (data.get("code_hashes") or {}).get(k) for k in SCORING_FILES}
    if any(v is None for v in scoring.values()):
        raise ValueError("Report lacks scoring provenance; regenerate it")
    if groups and set(groups) - {g["id"] for g in data["groups"]}:
        raise ValueError(f"Unknown report groups: {sorted(set(groups) - {g['id'] for g in data['groups']})}")
    pinned = next(iter(selected.values()), None)  # Efficiency checkpoints are scored as the release's results.
    if pinned and pinned["scoring"] != scoring:
        raise ValueError("Report was scored by different code than the release's selections; "
                         "a scoring change needs a new release")
    sources = {s["id"]: s for s in data["inputs"]}
    suite_tasks, differences = None, {}
    seeds_by_input = {}
    for episode in data["episodes"]:
        seeds_by_input.setdefault(episode["input_id"], []).append(episode["seed"])
    cases = {c["case_id"]: c for c in spec["cases"]}
    conditions = {c["evaluation_mode"]: c for c in spec["conditions"]}
    skipped, rejected, candidates = [], [], {}
    for group in data["groups"]:
        if groups and group["id"] not in groups:
            continue
        where = f"{group['id']} ({group['group']})"
        mode = group.get("evaluation_mode")
        method = group["method"]
        variant_column = f"{method} · {group['variant']}" if group.get("variant") else None
        if mode in conditions and variant_column in condition_methods(spec, conditions[mode]):
            method = variant_column
        if method not in spec["methods"]:
            skipped.append(f"{where}: method {group['method']} is not in the release")
            continue
        if group.get("training_seed") not in spec["training_seeds"]:
            skipped.append(f"{where}: training seed {group.get('training_seed')} is not in the release")
            continue
        if mode not in conditions:
            skipped.append(f"{where}: mode {mode} is not in the release")
            continue
        if method not in condition_methods(spec, conditions[mode]):
            skipped.append(f"{where}: the release has no {mode} cells for method {group['method']}")
            continue
        differs = [k for k in CONDITION_FIELDS if group.get(k) != conditions[mode][k]]
        # A method-sim group ran in the method's own simulator, which is recorded with its run.
        shared = ("robot_name",) if mode == METHOD_SIM else ("robot_name", "evaluation_simulator")
        differs += [k for k in shared if group.get(k) != spec[k]]
        if pinned and group.get("protocol_id") != pinned["protocol_id"]:
            differs.append("protocol_id")
        if differs:
            rejected.append(f"{where}: differs from the release in {', '.join(differs)}")
            continue
        for sequence in group["sequences"]:
            case = cases.get(sequence["case_id"])
            if case is None:
                skipped.append(f"{where} · {sequence['case_id']}: case is not in the release suite")
                continue
            here = f"{where} · {case['case_id']}"
            if len(sequence["input_ids"]) != 1:
                rejected.append(f"{here}: several runs in one sequence")
                continue
            source = sources[sequence["input_ids"][0]]
            equivalence = None
            if source.get("task_id") != case["task_id"]:
                evaluated = (report.parent / source["task"]).resolve() if source.get("task") else None
                if evaluated is None or not evaluated.is_dir():
                    rejected.append(f"{here}: task_id differs from the suite and the evaluated task is not on disk")
                    continue
                if suite_tasks is None:
                    import h2r_io
                    suite_tasks = {c.case_id: c.task for c in h2r_io.load_suite(path / spec["suite"]["path"]).cases}
                if evaluated not in differences:
                    differences[evaluated] = task_difference(evaluated, suite_tasks[case["case_id"]])
                if differences[evaluated] is not None:
                    rejected.append(f"{here}: task differs from the suite in {differences[evaluated]}")
                    continue
                equivalence = {"rule": EQUIVALENCE_RULE, "task_id": source["task_id"],
                               "task": relative_path(evaluated, path)}
            seeds = sorted(seeds_by_input.get(source["id"], []))
            if mode == METHOD_SIM:
                if seeds not in ([0], list(range(len(spec["evaluation_seeds"])))):
                    rejected.append(f"{here}: a method-sim cell has 1 or {len(spec['evaluation_seeds'])} trajectories")
                    continue
            elif seeds != spec["evaluation_seeds"]:
                rejected.append(f"{here}: evaluation seeds differ from the release")
                continue
            key = (mode, case["case_id"], method, group["training_seed"])
            record = {"evaluation_mode": mode, "case_id": case["case_id"], "method": method,
                      "training_seed": group["training_seed"], "variant": group.get("variant"),
                      "report": report_text, "report_sha256": digest, "group_id": group["id"],
                      "run": relative_path((report.parent / source["run"]).resolve(), path),
                      "run_sha256": source.get("run_sha256"), "checkpoint": source.get("checkpoint"),
                      "protocol_id": group.get("protocol_id"), "scoring": scoring,
                      "n_success": sequence.get("n_success"), "n_expected": sequence.get("n_expected"),
                      "task_equivalence": equivalence}
            if efficiency and ((record["checkpoint"] or {}).get("progress") or {}).get("unit") != "iterations":
                rejected.append(f"{here}: the checkpoint records no training iterations")
                continue
            if key in candidates:
                candidates[key] = None
                rejected.append(f"{here}: several groups fill this cell; choose one with --groups")
                continue
            candidates[key] = (here, record)
    added, lines = [], []
    if pinned is None:
        protocols = {c[1]["protocol_id"] for c in candidates.values() if c}
        if len(protocols) > 1:
            raise ValueError("Report groups use different metric protocols; add them separately with --groups")
    # A method-sim cell shows the artifact of the method's evaluated cells of this case. Compare against the
    # cells as they stand after this report is added, so both modes of a retrained artifact can be replaced together.
    after = dict(current)
    after.update({key: c[1] for key, c in candidates.items() if c and (replace or key not in current)})
    for key, candidate in candidates.items():
        if candidate is None:
            continue
        here, record = candidate
        artifact = (record.get("checkpoint") or {}).get("sha256")
        paired = [(c.get("checkpoint") or {}).get("sha256") for k, c in after.items()
                  if k[1:] == key[1:] and (k[0] == METHOD_SIM) != (key[0] == METHOD_SIM)]
        if not efficiency and artifact and any(other and other != artifact for other in paired):
            rejected.append(f"{here}: the method-sim rollout and the evaluated result are of different artifacts")
            continue
        previous = current.get(key)
        if previous and (previous["report"], previous["group_id"]) == (record["report"], record["group_id"]) \
                and previous["report_sha256"] == digest:
            skipped.append(f"{here}: already selected")
            continue
        if previous and not replace:
            skipped.append(f"{here}: already filled from {previous['report']}; use --replace with --reason")
            continue
        record.update(action="replace" if previous else "add", added_at=pacific_now().isoformat(),
                      reason=reason.strip() if previous else None,
                      previous={k: previous[k] for k in ("report", "report_sha256", "group_id")} if previous else None)
        lines.append(json.dumps(record) + "\n")
        added.append(f"{here}: {record['action']}"
                     + (f" (variant {record['variant']})" if record["variant"] else "")
                     + (" (task equivalent apart from legacy build provenance)" if record["task_equivalence"] else ""))
    if lines:
        with (path / (EFFICIENCY if efficiency else SELECTIONS)).open("a") as stream:
            stream.write("".join(lines))
    return added, skipped, rejected


def freeze_release(release, *, allow_incomplete=False):
    """Write the frozen comparison report of the current selections; the release then refuses changes."""
    path, spec, current = load_release(release)
    if is_frozen(path):
        raise ValueError(f"Release {spec['name']} is already frozen")
    current = targeted(spec, current)
    if not current:
        raise ValueError("The release has no selected results")
    missing = [dict(zip(CELL_FIELDS, key)) for key in target_cells(spec) if key not in current]
    if missing and not allow_incomplete:
        raise ValueError(f"{len(missing)} target cells are empty; fill them or freeze with --allow-incomplete")
    datasets = {c["case_id"]: c["dataset"] for c in spec["cases"]}
    selections = {}
    # Cohorts appear in the release's column order, whatever order the cells were added in.
    modes = [c["evaluation_mode"] for c in spec["conditions"]]
    for record in sorted(current.values(), key=lambda r: modes.index(r["evaluation_mode"])):
        source = (str((path / record["report"]).resolve()), record["group_id"])
        label = f"{datasets[record['case_id']]} · {record['evaluation_mode']}"
        if record.get("variant") and record["method"].endswith(f" · {record['variant']}"):
            label += f" · {record['variant']}"
        item = selections.setdefault(source, {"report": source[0], "groups": [record["group_id"]],
                                              "sha256": record["report_sha256"], "cases": [],
                                              "label": label})
        item["cases"].append(record["case_id"])
    report = build_comparison(list(selections.values()), title=spec["title"])
    # A cohort pools a method's cases in one mode; deployment variants stay recorded per input.
    for group in report["groups"]:
        group.pop("variant", None)
    report["comparison"]["release"] = {"name": spec["name"], "n_target_cells": len(target_cells(spec)),
                                       "n_selected_cells": len(current), "missing_cells": missing}
    return save_comparison(report, path / FROZEN)


def status_lines(release):
    path, spec, current = load_release(release)
    state = "frozen" if is_frozen(path) else "draft"
    lines = [f"{spec['name']} ({state}): {spec['title']}",
             f"suite {spec['suite']['name']} · {len(spec['cases'])} cases · training seeds {spec['training_seeds']}"]
    for row in progress(spec, current):
        lines.append(f"  {row['method']:<28} {row['evaluation_mode']:<10} {row['filled']}/{row['target']}")
    efficiency = load_efficiency(path)
    if efficiency is not None:
        lines.append(f"  efficiency checkpoints: {len(targeted(spec, efficiency))}/{len(target_cells(spec))} cells")
    return lines


def report_of(record, release_path):
    """The source report of a selection, as an absolute path."""
    return (Path(release_path) / record["report"]).resolve()

