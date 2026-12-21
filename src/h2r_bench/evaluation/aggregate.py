"""Report AUC over all expected and SR-successful trajectories separately, and action quality over complete rollouts."""

from collections import defaultdict
from contextlib import contextmanager
import json
import os
from pathlib import Path

import numpy as np

from .execution_config import validate_training_seed
from .layout import bench_source, utc_now
from .metrics import ACCELERATION, CONTACT, HUMAN_HAND, JERK, SUCCESS_RATES, UNITS, metric
from .reporting import (AGGREGATION_POLICY, FORMAT, METRIC_GROUPS, checkpoint_metadata, file_sha256,
                        read_evaluation_set, seed_name, sequence_label, write_report)
from .resources import (artifact_hashes, build_resources, efficiency, group_resources, online_control_time,
                        online_efficiency, online_resources, read_build_record, sequence_resources)
from .scoring import Scorer, code_hashes
from .conditions import BACKENDS, CONDITION_FIELDS, METHOD_SIM, condition_metadata


# Both AUC summaries reuse the same per-trajectory score; only selection differs. The efficiency metric
# `synthesis_time_ratio` is a property of a case's build, not of a trajectory: it comes from the build records
# (`resources.efficiency`), and the deferred per-trajectory placeholder is not summarized.
SUMMARY_METRICS = {name: name for name in UNITS if name not in {"add_auc_10_pct", "synthesis_time_ratio"}}
SUMMARY_METRICS.update(add_auc_10_all_pct="add_auc_10_pct", add_auc_10_success_pct="add_auc_10_pct")
# Action Quality and Human Hand Fidelity describe how the robot moved, so they read every trajectory that ran the
# whole task, whether or not it tracked the object; a trajectory cut short (terminated, crashed, rejected at
# initialization) has no measurement over the task. The remaining quality metrics describe tracking that succeeded.
ACTION_QUALITY = frozenset(METRIC_GROUPS["Action Quality"])
COMPLETE_ROLLOUT = ACTION_QUALITY | frozenset(METRIC_GROUPS["Human Hand Fidelity"])
assert COMPLETE_ROLLOUT - ACTION_QUALITY == set(HUMAN_HAND)
assert COMPLETE_ROLLOUT <= set(SUMMARY_METRICS)
SUCCESS_ONLY = frozenset(SUMMARY_METRICS) - {*SUCCESS_RATES, "add_auc_10_all_pct"} - COMPLETE_ROLLOUT
# Metrics measured per hand; their summaries also keep each hand's mean.
PER_HAND = frozenset({*ACCELERATION, *JERK, *HUMAN_HAND})


def population(name):
    return "sr_success" if name in SUCCESS_ONLY else "complete_rollout" if name in COMPLETE_ROLLOUT else "all_expected"


def selected(name, row):
    """Whether a trajectory is in the population a summary metric is averaged over."""
    kind = population(name)
    if kind == "sr_success":
        return row["success"]
    return row["complete_valid_rollout"] if kind == "complete_rollout" else True


# A seed without a trajectory in a metric's population, or whose measured trajectories never touched the target,
# has no value; it is excluded and counted.
EXCLUDED_SEED_STATUSES = {"no_successful_trajectories", "no_complete_rollouts", "not_applicable", "no_contact"}


def summarize_metrics(rows, names=SUMMARY_METRICS):
    result = {}
    for name in names:
        source = SUMMARY_METRICS[name]
        recorded = [r["metrics"][source] for r in rows]
        kind = population(name)
        values = [v for r, v in zip(rows, recorded) if selected(name, r)]
        # Applicability is a property of the expected trajectories (a task without joints has no
        # articulation error), not of which of them succeeded.
        applicable = [r for r, v in zip(rows, recorded) if v["status"] != "not_applicable"]
        valid = [v["value"] for v in values if v["value"] is not None]
        na = sum(v["status"] == "not_applicable" for v in values)
        no_contact = sum(v["status"] == "no_contact" for v in values)
        incomplete_auc = name == "add_auc_10_all_pct" and len(valid) != len(rows)
        result[name] = {"value": float(np.mean(valid)) if valid and not incomplete_auc else None, "unit": UNITS[source],
                        "direction": metric(source)["direction"],
                        "population": kind, "n_expected": len(rows),
                        "n_excluded_failed": len(rows) - len(values) if kind == "sr_success" else 0,
                        "n_excluded_incomplete": len(rows) - len(values) if kind == "complete_rollout" else 0,
                        "n_eligible": len(values) - na,
                        "n_valid": len(valid), "n_not_applicable": na,
                        "n_invalid": len(values) - na - len(valid),
                        "status": ("incomplete_coverage" if incomplete_auc else
                                   "not_applicable" if rows and not applicable else
                                   "no_successful_trajectories" if kind == "sr_success"
                                   and not any(r["success"] for r in applicable) else
                                   "no_complete_rollouts" if kind == "complete_rollout"
                                   and not any(r["complete_valid_rollout"] for r in applicable) else
                                   "valid" if valid else
                                   "no_contact" if no_contact and no_contact == len(values) - na else "unavailable")}
        if name in CONTACT:
            # Of the invalid values: measured trajectories without any contact, and unavailable traces.
            result[name].update(n_no_contact=no_contact, n_unavailable=len(values) - na - len(valid) - no_contact)
        if name in PER_HAND:
            sides = sorted({s for v in recorded for s in v.get("hands", {})})
            result[name]["hands"] = {}
            for side in sides:
                a = [v["hands"][side]["value"] for v in values
                     if side in v.get("hands", {}) and v["hands"][side]["value"] is not None]
                result[name]["hands"][side] = {"value": float(np.mean(a)) if a else None, "n_valid": len(a)}
    return result


def across_seeds(per_seed):
    result = {}
    for name, source in SUMMARY_METRICS.items():
        statuses = [s["metrics"][name]["status"] for s in per_seed]
        eligible = [s for s in per_seed if s["metrics"][name]["status"] not in EXCLUDED_SEED_STATUSES]
        a = [s["metrics"][name]["value"] for s in eligible if s["metrics"][name]["value"] is not None]
        incomplete_auc = name == "add_auc_10_all_pct" and len(a) != len(per_seed)
        result[name] = {"mean": float(np.mean(a)) if a and not incomplete_auc else None,
                        "std": float(np.std(a, ddof=1)) if len(a) > 1 and not incomplete_auc else None,
                        "unit": UNITS[source], "direction": per_seed[0]["metrics"][name]["direction"],
                        "population": population(name), "n_seeds_expected": len(per_seed),
                        "n_seeds_valid": len(a), "std_ddof": 1,
                        "n_seeds_eligible": len(eligible),
                        "n_seeds_excluded_no_success": statuses.count("no_successful_trajectories"),
                        "n_seeds_excluded_no_complete": statuses.count("no_complete_rollouts"),
                        "n_seeds_not_applicable": statuses.count("not_applicable"),
                        "n_seeds_excluded_no_contact": statuses.count("no_contact"),
                        "status": ("not_applicable" if per_seed and statuses.count("not_applicable") == len(per_seed) else
                                   "no_contact" if not eligible and "no_contact" in statuses else
                                   "no_complete_rollouts" if not eligible
                                   and population(name) == "complete_rollout" else
                                   "no_successful_trajectories" if not eligible else
                                   "valid" if len(a) == len(eligible) else
                                   # Never measured anywhere, e.g. contact metrics without a recorded force trace.
                                   "unavailable" if not a and all(s["metrics"][name]["status"] == "unavailable"
                                                                  for s in eligible) else "incomplete_coverage"),
                        "per_seed_counts": [{"seed": s["seed"], **{k: v for k, v in s["metrics"][name].items() if k.startswith("n_")}}
                                            for s in per_seed]}
        if name in PER_HAND:
            sides = sorted({side for s in per_seed for side in s["metrics"][name].get("hands", {})})
            result[name]["hands"] = {}
            for side in sides:
                values = [s["metrics"][name].get("hands", {}).get(side, {}).get("value") for s in per_seed]
                valid = [v for v in values if v is not None]
                result[name]["hands"][side] = {"mean": float(np.mean(valid)) if valid else None,
                    "std": float(np.std(valid, ddof=1)) if len(valid) > 1 else None, "n_seeds_valid": len(valid)}
    return result


def paired_motion(rows, methods, names, missing_field):
    by_seed = defaultdict(list)
    for row in rows:
        by_seed[row["seed"]].append(row)
    per_seed = []
    for seed, records in sorted(by_seed.items()):
        lookup = {(r["method"], r["case_id"]): r for r in records}
        # Action Quality pairs the cases every method ran to the end, like its summaries.
        common = set.intersection(*[{r["case_id"] for r in records
                                     if r["method"] == method and r["complete_valid_rollout"]} for method in methods])
        entry = {"seed": seed, "population": "complete_rollout", "common_cases": sorted(common),
                 "n_common": len(common), "metrics": {}}
        for name in names:
            cases = sorted(case for case in common if all(
                lookup[method, case]["metrics"][name]["value"] is not None for method in methods))
            entry["metrics"][name] = {"n_paired": len(cases), "cases": cases,
                missing_field: sorted(common - set(cases)),
                "methods": {method: summarize_metrics([lookup[method, case] for case in cases], [name])[name] for method in methods}}
        per_seed.append(entry)
    summaries = {}
    for name in names:
        summaries[name] = {}
        for method in methods:
            values = [s["metrics"][name]["methods"][method]["value"] for s in per_seed]
            valid = [v for v in values if v is not None]
            summaries[name][method] = {"mean": float(np.mean(valid)) if valid else None,
                "std": float(np.std(valid, ddof=1)) if len(valid) > 1 else None,
                "unit": UNITS[name], "direction": metric(name)["direction"], "n_seeds_valid": len(valid),
                "n_seeds_expected": len(per_seed)}
    return {"methods": methods, "per_seed": per_seed, "summary": summaries}


def summarize_trajectories(rows):
    """Use the same seed-first aggregation for a single case and the full set."""
    per_seed = []
    for seed in sorted({r["seed"] for r in rows}):
        records = [r for r in rows if r["seed"] == seed]
        complete = sum(r["complete_valid_rollout"] for r in records)
        per_seed.append({"seed": seed, "n_expected": len(records), "n_complete_valid": complete,
                         "n_success": sum(r["success"] for r in records),
                         "complete_valid_coverage": complete / len(records),
                         "metrics": summarize_metrics(records)})
    return {"n_expected": len(rows), "n_complete_valid": sum(r["complete_valid_rollout"] for r in rows),
            "n_success": sum(r["success"] for r in rows), "metrics": across_seeds(per_seed),
            "per_seed": per_seed,
            "coverage_by_seed": [{k: s[k] for k in ("seed", "n_expected", "n_complete_valid", "complete_valid_coverage")}
                                 for s in per_seed]}


def summarize_case(rows):
    """`summarize_trajectories` of one case, without copies of what the report's episodes hold.

    A case has one trajectory per seed, so its per-seed summaries are its episodes; each metric keeps the
    totals of its per-seed counts.
    """
    summary = summarize_trajectories(rows)
    del summary["per_seed"]
    for totals in summary["metrics"].values():
        for counts in totals.pop("per_seed_counts"):
            for key, value in counts.items():
                if key != "seed":
                    totals[key] = totals.get(key, 0) + value
    return summary


def method_rollout_summary(run):
    """What a method reported with its own-simulator rollout: its simulator, success rule and verdicts."""
    record = run.get("method_rollout")
    if not record:
        return None
    episodes = list(record["episodes"].values())
    verdicts = [episode["verdict"]["success"] for episode in episodes]
    return {"simulator": record["simulator"], "criteria": record["criteria"],
            "manifest_sha256": record["manifest_sha256"],
            "verdict": {"n_success": sum(v is True for v in verdicts), "n_reported": sum(v is not None for v in verdicts),
                        "n_expected": len(verdicts)},
            "interpolated": any((episode["resampling"] or {}).get("interpolated_frames") for episode in episodes)}


def shared_durations(record, case_id, task_path, known, cache):
    """Human seconds of the cases a shared build serves with this case: from the evaluation set when it holds
    them (`known`), otherwise from the suite holding this case's task."""
    import h2r_io

    served = {c for r in read_build_record(record) if case_id in r.get("cases", ()) for c in r["cases"]}
    missing = served - set(known)
    if missing:
        root = next((parent for parent in Path(task_path).parents if (parent / "suite.json").is_file()), None)
        if root is None:
            raise ValueError(f"Shared build record {record} serves cases outside the evaluation set "
                             f"({', '.join(sorted(missing))}) and {task_path} is not in a suite")
        if root not in cache:
            cache[root] = ({case.case_id: case for case in h2r_io.load_suite(root).cases}, {})
        cases, seconds = cache[root]
        for case in missing - set(seconds):
            if case not in cases:
                raise ValueError(f"Shared build record {record} lists {case}, which is not in suite {root}")
            seconds[case] = cases[case].load().duration_s
        known = {**known, **seconds}
    return {case: known[case] for case in served}


def with_efficiency(summary, resources):
    """Add the build and single-episode timing metrics at case level only."""
    return {**summary, "metrics": {**summary["metrics"], "synthesis_time_ratio": efficiency(resources),
                                   "online_control_time_ratio": online_efficiency(resources)}}


def executed(rows):
    """False when every trajectory of a case was rejected at initialization: the method's product never ran."""
    return not rows or any(row.get("failure_reason") != "initial_collision" for row in rows)


def summarize_group(rows, sources):
    """Assemble per-case and overall summaries from scored rows and their sources."""
    sequences = []
    by_case = defaultdict(list)
    for row in rows:
        by_case[row["case_id"]].append(row)
    for case, records in sorted(by_case.items()):
        input_ids = sorted({row["input_id"] for row in records})
        resources = {**sequence_resources([sources[key] for key in input_ids]), "executed": executed(records)}
        sequences.append({"case_id": case, "label": sources[input_ids[0]]["label"], "input_ids": input_ids,
                          "resources": resources,
                          **with_efficiency(summarize_case(records), [resources])})
    return {"sequences": sequences, "n_sequences": len(sequences), "resources": group_resources(sequences),
            **with_efficiency(summarize_trajectories(rows), [sequence["resources"] for sequence in sequences])}


@contextmanager
def located(entry):
    """Name the declared run, method and group in an error about one entry of the evaluation set."""
    try:
        yield
    except ValueError as error:
        raise ValueError(f"Run {entry.get('run')} (method {entry.get('method')}, group {entry.get('group')}): "
                         f"{error}") from error


def group_name(group):
    return f"group {group[0]} ({group[3]}, training seed {seed_name(group[5])})"


def _score_entries(entries, manifest_path):
    """Score consecutive entries of an evaluation set: per entry (scorer key, scorer, {seed: episode row}).

    Consecutive entries of one specification and task share a scorer; its expanded surface grid is released when
    the specification changes and after the last entry. An exception raised for an entry takes its place in
    the result, for the caller to raise with the entry named.
    """
    scored, key, scorer = [], None, None
    for entry in entries:
        try:
            spec, run_path, task = ((manifest_path.parent / entry[name]).resolve() if name in entry else None
                                    for name in ("spec", "run", "task"))
            if (spec, task) != key:
                if scorer is not None:
                    scorer.release_surface_reference()
                key = scorer = None  # No scorer to share if this one cannot be built.
                key, scorer = (spec, task), Scorer(spec, task)
            run, error = scorer.run_metadata(run_path)
            rows = {seed: scorer.episode(run_path, seed, run=run, run_error=error)[0] for seed in entry["seeds"]}
            scored.append((key, scorer, rows))
        except Exception as error:  # noqa: BLE001 - raised by the caller at this entry
            scored.append(error)
    if scorer is not None:
        scorer.release_surface_reference()
    return scored


def _scored(entries, manifest_path, workers):
    """`_score_entries` of all entries, in order, split among `workers` processes (in this process when 1)."""
    if workers == 1 or len(entries) < 2:
        return _score_entries(entries, manifest_path)
    from concurrent.futures import ProcessPoolExecutor
    from functools import partial

    chunks = [entries[i:i + 4] for i in range(0, len(entries), 4)]
    with ProcessPoolExecutor(max_workers=min(workers, len(chunks))) as pool:
        return [item for chunk in pool.map(partial(_score_entries, manifest_path=manifest_path), chunks)
                for item in chunk]


def _split_entries(entries, split_suite):
    """The entries with each group divided by the train/test split of `split_suite`, and the split's record."""
    import h2r_io
    from h2r_io.files import content_hash

    from ..suite import suite_split

    suite = h2r_io.load_suite(split_suite)
    split = suite_split(suite)
    if split is None:
        raise ValueError(f"Suite {suite.path} has no train/test split")
    divided = []
    for entry in entries:
        if entry.get("case_id") not in split["cases"]:
            raise ValueError(f"Case {entry.get('case_id')} of run {entry.get('run')} is not in suite {suite.path}")
        divided.append({**entry, "group": f"{split['cases'][entry['case_id']]}-{entry['group']}"})
    tasks = {case.case_id: case.task_id for case in suite.cases}
    return divided, tasks, {"suite_id": suite.suite_id, "suite_name": suite.name, "sha256": content_hash(split)}


def summarize_set(manifest_path, output, *, workers=None, split_suite=None):
    """Score every declared trajectory and write the report to `output`.

    The trajectories are scored in `workers` processes (default: the CPU count); the checks across entries and
    the aggregation run in this process. With `split_suite`, a suite with a train/test split, each declared group
    is reported as `train-<group>` and `test-<group>`; each case must be in that suite with the same task_id.
    """
    manifest_path, output = Path(manifest_path).resolve(), Path(output).resolve()
    manifest = read_evaluation_set(manifest_path)
    if output.exists():
        raise FileExistsError(output)
    split_tasks, split = None, None
    if split_suite is not None:
        divided, split_tasks, split = _split_entries(manifest["entries"], split_suite)
        manifest = {**manifest, "entries": divided}
    prepared, unique, protocols, cases, cohorts = [], set(), {}, {}, defaultdict(lambda: defaultdict(set))
    conditions = {}
    sample_ids = {}
    scorers = {}
    for entry in manifest["entries"]:
        if not {"method", "spec", "run", "seeds", "simulator", "group"} <= entry.keys():
            raise ValueError(f"Run {entry.get('run')}: entries require method, spec, run, seeds, simulator and group")
    episode_rows = []
    for entry, scored in zip(manifest["entries"],
                             _scored(manifest["entries"], manifest_path, workers or os.cpu_count() or 1)):
        if isinstance(scored, Exception):
            with located(entry):
                raise scored
        key, scorer, rows = scored
        scorers.setdefault(key, scorer)
        episode_rows.append(rows)
    artifacts = defaultdict(dict)  # (method, variant, case, training seed) -> group -> hashes of the deployed artifact
    for entry in manifest["entries"]:
        with located(entry):
            prepared.append(prepare_entry(entry, manifest_path, output, scorers, conditions, protocols, cases,
                                          unique, cohorts, artifacts, sample_ids))
    for group, methods in cohorts.items():
        (first, declared), *others = sorted(methods.items())
        for method, other in others:
            if other != declared:
                case, seed = min(declared ^ other)
                raise ValueError(f"In {group_name(group)}, methods {first} and {method} declare different cases or "
                                 f"seeds (e.g. {case}, seed {seed}); every method of a group declares the same "
                                 "cases and seeds, including failures. Declare other sets under another "
                                 "--group-prefix")
    for (method, _, case, _), recorded in artifacts.items():
        own = [hashes for self_reported, hashes in recorded.values() if self_reported]
        if own and any(hashes != own[0] for _, hashes in recorded.values()):
            raise ValueError(f"The method-sim rollout of {method} on {case} is of another artifact than the "
                             "one evaluated")
    # Retain one input snapshot and compact episode records; frame arrays remain
    # available through the explicit score-evaluation diagnostic command.
    saved_entries, inputs, episodes, groups = [], [], [], defaultdict(list)
    # Human seconds per declared case; a shared build is split among its cases by these.
    human, suites = {}, {}
    for _, _, scorer, *_, case in prepared:
        if split_tasks is not None and split_tasks[case] != scorer.spec["task_id"]:
            raise ValueError(f"Case {case} was evaluated on another task than the split suite's")
        seconds = scorer.task["end_tick"] * scorer.task["dt_s"]
        # The same task evaluated at another physics step gives the same duration up to rounding.
        if not np.isclose(human.setdefault(case, seconds), seconds, rtol=0, atol=1e-9):
            raise ValueError(f"Case {case} is declared with tasks of different human durations")
    episode_fields = ("seed", "metrics", "success", "complete_valid_rollout", "rollout_complete",
                      "termination_reason", "failure_reason", "failure_detail", "initialization_collision",
                      "recording_errors", "first_violation",
                      "maximum_errors", "physical_frame_coverage", "auc_frame_coverage", "n_physics_frames",
                      "n_expected_physics_frames", "n_frames", "wrist_pose_source", "metric_binding", "source", "input_files",
                      "contact")
    for i, (entry, paths, scorer, run, error, group, case) in enumerate(prepared):
        spec = scorer.spec
        relocated = {key: os.path.relpath(path, output) for key, path in paths.items()}
        relocated["task"] = os.path.relpath(scorer.task_path, output)
        saved_entries.append({**entry, **relocated})
        source = {"id": f"run-{i}", "case_id": case, "label": sequence_label(spec["reference"], case),
                  **condition_metadata(run, entry), "dr_samples": run.get("dr_samples"),
                  "evaluation_simulator": entry["simulator"],
                  "training_backend": run.get("training_backend", entry.get("training_backend")),
                  "method": entry["method"], "training_seed": entry.get("training_seed"),
                  "checkpoint": checkpoint_metadata(run, entry), "variant": entry.get("variant"), **relocated,
                  "provenance": "self_reported" if entry.get("evaluation_mode") == METHOD_SIM else None,
                  "method_rollout": method_rollout_summary(run),
                  "observation": scorer.task["observation"],
                  "task_id": spec["task_id"], "spec_id": spec["spec_id"],
                  "protocol_id": spec["protocol_id"], "parameters": spec["parameters"],
                  "reference": {k: spec["reference"][k] for k in ("dataset", "profile")},
                  "recorded_metric_spec_id": run.get("metric_spec_id"),
                  "bench": run.get("bench"),  # None for runs made before the bench recorded its commit
                  "run_sha256": file_sha256(paths["run"] / "run.json") if (paths["run"] / "run.json").is_file() else None}
        build, shared_build = paths.get("build_record"), paths.get("shared_build_record")
        with located(entry):
            served = (shared_durations(shared_build, case, scorer.task_path, human, suites) if shared_build else None)
            timing = None
            if not error and "timing_run" in paths and (paths["timing_run"] / "run.json").is_file():
                measured = json.loads((paths["timing_run"] / "run.json").read_text())
                if paths["timing_run"] == paths["run"]:
                    raise ValueError("Timing requires a separate run")
                if measured.get("status") == "finished":
                    timing = online_control_time(measured, run, paths["timing_run"] / "controller_wait.npz",
                                                 main_path=paths["run"], seed=entry["seeds"][0])
            source["resources"] = {"build": build_resources(build, source["checkpoint"]["sha256"], shared=shared_build,
                                                            case_id=case, durations=served)
                                   if build or shared_build else None,
                                   "online_control_time": timing,
                                   "online": None if error else online_resources(run),
                                   "human_s": human[case]}
        inputs.append(source)
        for seed in entry["seeds"]:
            row = dict(episode_rows[i][seed])
            row.update(method=entry["method"], case_id=case, group=entry["group"],
                       evaluation_simulator=entry["simulator"], training_seed=entry.get("training_seed"), input_id=source["id"])
            record = {k: row[k] for k in episode_fields if k in row}
            if record.get("contact"):
                # Event tick ranges stay in score-evaluation's metrics.json; the report keeps their counts.
                record["contact"] = {k: v for k, v in record["contact"].items() if k != "events"}
            episodes.append({"id": len(episodes), "input_id": source["id"], **record})
            groups[group].append(row)
    sources = {source["id"]: source for source in inputs}
    summaries, paired, paired_acceleration, paired_contact = [], [], [], []
    for group, rows in groups.items():
        labels = dict(zip(("group", "robot_name", "robot_id", "dataset", "evaluation_simulator", "training_seed"), group),
                      **conditions[group])
        for key in ("dr_enabled", "has_nonzero_randomization"):
            values = {sources[row["input_id"]][key] for row in rows}
            labels[key] = values.pop() if len(values) == 1 else None
        labels["seed_axis"] = "evaluation"
        labels["provenance"] = "self_reported" if labels["evaluation_mode"] == METHOD_SIM else None
        labels["protocol_id"] = protocols[group]
        labels["aggregation_policy"] = AGGREGATION_POLICY
        methods = sorted({r["method"] for r in rows})
        for method in methods:
            selected = [r for r in rows if r["method"] == method]
            group_id = f"group-{len(summaries)}"
            for case in sorted({r["case_id"] for r in selected}):
                records = [r for r in selected if r["case_id"] == case]
                input_ids = sorted({r["input_id"] for r in records})
                checkpoints = {json.dumps(sources[key]["checkpoint"], sort_keys=True) for key in input_ids
                               if sources[key]["checkpoint"]["path"] or sources[key]["checkpoint"]["sha256"]}
                if len(checkpoints) > 1:
                    raise ValueError(f"Different checkpoints for case {case} of method {method} in "
                                     f"{group_name(group)} require separate comparison groups")
                for key in input_ids:
                    sources[key]["group_id"] = group_id
            iterations = {sources[r["input_id"]]["checkpoint"]["iteration"] for r in selected}
            progress = [sources[r["input_id"]]["checkpoint"]["progress"] for r in selected]
            variants = {sources[r["input_id"]]["variant"] for r in selected}
            if len(variants) > 1:
                raise ValueError(f"Different variants of method {method} in {group_name(group)} require "
                                 "separate comparison groups")
            summaries.append({"id": group_id, **labels, "method": method,
                              "training_backends": sorted({sources[r["input_id"]]["training_backend"] or "unrecorded" for r in selected}),
                              "variant": next(iter(variants)),
                              "checkpoint_progress": progress[0] if all(p == progress[0] for p in progress) else None,
                              "iteration": next(iter(iterations)) if len(iterations) == 1 else None,
                              **summarize_group(selected, sources)})
        # Paired comparisons exist only between methods.
        if len(methods) > 1:
            paired.append({**labels, **paired_motion(rows, methods, JERK, "missing_jerk_cases")})
            paired_acceleration.append({**labels, **paired_motion(rows, methods, ACCELERATION, "missing_acceleration_cases")})
            paired_contact.append({**labels, **paired_motion(rows, methods, CONTACT, "missing_contact_cases")})
    report = {"format": FORMAT, "created_at": utc_now().isoformat(), "report_id": output.name, "bench": bench_source(),
              "batch_id": output.parent.parent.name if output.parent.name == "reports" else None,
              "aggregation_policy": AGGREGATION_POLICY, "metric_groups": METRIC_GROUPS,
              "evaluation_set": {**manifest, "entries": saved_entries},
              "source_manifest": {"path": os.path.relpath(manifest_path, output), "sha256": file_sha256(manifest_path)},
              "split": split, "groups": summaries, "inputs": inputs, "episodes": episodes, "paired_jerk": paired,
              "paired_acceleration": paired_acceleration, "paired_contact": paired_contact,
              "code_hashes": {**code_hashes(), "reporting.py": file_sha256(Path(__file__).with_name("reporting.py"))}}
    return write_report(report, output)


def prepare_entry(entry, manifest_path, output, scorers, conditions, protocols, cases, unique, cohorts, artifacts,
                  sample_ids):
    """Check one declared entry against its run and the rest of the set; record its group, case and seeds."""
    # A method's own-simulator rollout: scored like the others, compared only with the same method.
    self_reported = entry.get("evaluation_mode") == METHOD_SIM
    simulators = {"method"} if self_reported else set(BACKENDS)
    if entry["simulator"] not in simulators or not isinstance(entry["method"], str) or not entry["method"]:
        raise ValueError("Invalid simulator/method")
    # Build records are optional: a case whose build stages were timed with time-stage, on its own
    # and/or as one of the cases of a shared build.
    paths = {key: (manifest_path.parent / entry[key]).resolve()
             for key in ("spec", "run", "timing_run", "build_record", "shared_build_record") if key in entry}
    task_path = (manifest_path.parent / entry["task"]).resolve() if "task" in entry else None
    scorer_key = (paths["spec"], task_path)
    if scorer_key not in scorers:
        scorers[scorer_key] = Scorer(*scorer_key)
    scorer = scorers[scorer_key]
    spec = scorer.spec
    training_seed = entry.get("training_seed")
    validate_training_seed(training_seed)
    run, error = scorer.run_metadata(paths["run"])
    condition = {k: v for k, v in condition_metadata(run, entry).items() if k in CONDITION_FIELDS}
    group = (entry["group"], spec["robot_name"], spec["robot_id"], spec["reference"]["dataset"],
             entry["simulator"], training_seed, json.dumps(condition, sort_keys=True),
             entry["method"] if self_reported else None)
    conditions[group] = condition
    if group in protocols and protocols[group] != spec["protocol_id"]:
        raise ValueError(f"{group_name(group)} contains different metric protocols")
    protocols[group] = spec["protocol_id"]
    case = entry.get("case_id", spec["task_id"])
    identity = (group, case)
    if identity in cases and cases[identity] != spec["task_id"]:
        raise ValueError(f"Paired cases {case} have different tasks")
    cases[identity] = spec["task_id"]
    seeds = entry["seeds"]
    if not seeds or any(type(s) is not int or s < 0 for s in seeds):
        raise ValueError("Expected nonnegative integer seeds")
    for seed in seeds:
        key = (group, entry["method"], case, seed)
        if key in unique:
            raise ValueError(f"Duplicate expected trajectory: case {case}, seed {seed}")
        unique.add(key)
        cohorts[group][entry["method"]].add((case, seed))
    if run and run.get("training_seed") != training_seed:
        raise ValueError(f"Run training_seed differs from declared training_seed ({run.get('training_seed')} "
                         f"recorded, {training_seed} declared)")
    if not error:
        if run.get("simulator") != entry["simulator"]:
            raise ValueError(f"Run simulator {run.get('simulator')} differs from the declared {entry['simulator']}")
        recorded = run.get("binding", {}).get("method", entry["method"])
        if recorded != entry["method"]:
            raise ValueError(f"Run method differs from declared method ({recorded} recorded)")
        hashes = artifact_hashes(run)
        if self_reported and not hashes:
            raise ValueError("A method-sim run must record the hash of the artifact it rolled out")
        if hashes:
            artifacts[entry["method"], entry.get("variant"), case, training_seed][entry["group"]] = (self_reported, hashes)
        if run.get("mode") and not self_reported:
            for seed in seeds:
                sample = run.get("dr_samples", {}).get(str(seed))
                key = (identity, seed)
                if sample is None or (key in sample_ids and sample_ids[key] != sample):
                    raise ValueError(f"Paired task/seed DR samples differ or are unrecorded (case {case}, seed {seed})")
                sample_ids[key] = sample
    if any(output.is_relative_to(p) for p in (*paths.values(), scorer.task_path)):
        raise ValueError("Report output must be outside all inputs")
    return entry, paths, scorer, run, error, group, case
