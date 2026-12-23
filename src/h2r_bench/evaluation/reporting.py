"""Portable result reports and Markdown; no scoring or simulator dependencies."""

import gzip
import hashlib
import html
import json
from pathlib import Path
from threading import Lock

from .conditions import METHOD_SIM


FORMAT = "h2r-summary-v3"
# v3 keeps the episode records in a file next to summary.json and, for the cases of a group, no copies of what
# the episodes hold; v2 reports, with everything in summary.json, stay readable.
FORMATS = ("h2r-summary-v2", FORMAT)
EPISODES_FILE = "episodes.jsonl.gz"
# Action Quality and Human Hand Fidelity are summarized over every complete rollout, failed or not; the success
# rates and AUC10-All over every expected trajectory.
AGGREGATION_POLICY = "auc_all_and_success_v2"
# The scoring code a result was computed with; results scored by different code are never pooled or compared.
SCORING_FILES = ("metrics.py", "specification.py", "scoring.py", "recording.py")
# Report, comparison and dashboard headings. Saved reports keep the labels they were written with.
METRIC_GROUPS = {
    "Success": {
        # The rates that also require the human hand first, then the object-only rates; task average before every frame.
        "mean_success_rate_pct": "SR-Mean (%) ↑",
        "max_success_rate_pct": "SR-Max (%) ↑",
        "object_mean_success_rate_pct": "SR-Obj-Mean (%) ↑",
        "success_rate_pct": "SR-Obj-Max (%) ↑",
    },
    "Object Tracking": {
        "add_auc_10_all_pct": "AUC10-All (%) ↑",
        "add_auc_10_success_pct": "AUC10-SR (%) ↑",
        "object_position_error_cm": "Object position (cm) ↓",
        "object_orientation_error_deg": "Object orientation (deg) ↓",
        "articulation_joint_error_deg": "Articulation (deg) ↓",
        "surface_position_error_cm": "Surface position (cm) ↓",
        "surface_velocity_error_m_s": "Surface velocity (m/s) ↓",
    },
    "Human Hand Fidelity": {
        "human_fingertip_error_cm": "Fingertip vs human (cm)",
        "human_wrist_position_error_cm": "Wrist position vs human (cm)",
        "human_wrist_orientation_error_deg": "Wrist orientation vs human (deg)",
    },
    "Action Quality": {
        "wrist_translation_acceleration_m_s2": "Wrist translation acceleration (m/s²) ↓",
        "wrist_rotation_acceleration_rad_s2": "Wrist angular acceleration (rad/s²) ↓",
        "finger_joint_acceleration_rad_s2": "Finger joint acceleration (rad/s²) ↓",
        "hand_keypoint_acceleration_m_s2": "Hand keypoint acceleration (m/s²) ↓",
        "wrist_translation_jerk_m_s3": "Wrist translation jerk (m/s³) ↓",
        "wrist_rotation_jerk_rad_s3": "Wrist rotation jerk (rad/s³) ↓",
        "finger_joint_jerk_rad_s3": "Finger joint jerk (rad/s³) ↓",
        "hand_keypoint_jerk_m_s3": "Hand keypoint jerk (m/s³) ↓",
        "contact_chattering_rate_200ms": "CCR 33–200 ms (events/finger/s) ↓",
        "contact_force_fluctuation_per_s": "Contact force fluctuation (1/s) ↓",
        "contact_coverage_pct": "Contact coverage (%)",
        "grip_force_to_weight": "Grip force (× object weight)",
    },
    "Efficiency": {
        "synthesis_time_ratio": "Offline time (× human time) ↓",
        "online_control_time_ratio": "Online control time (× task) ↓",
    },
}


_hashes, _hash_lock = {}, Lock()


def file_sha256(path):
    """sha256 of a file, recomputed only when the file changes (inode, size or modification time)."""
    path = Path(path).resolve()
    stat = path.stat()
    stamp = (stat.st_ino, stat.st_size, stat.st_mtime_ns)
    with _hash_lock:
        cached = _hashes.get(path)
    if cached and cached[0] == stamp:
        return cached[1]
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    with _hash_lock:
        _hashes[path] = (stamp, digest)
    return digest


def read_report(path):
    """A report's summary.json with its episode records, which a v3 report keeps in EPISODES_FILE."""
    path = Path(path)
    data = json.loads(path.read_text())
    stored = data.get("episodes_file") if isinstance(data, dict) else None
    if stored is not None:
        episodes = path.with_name(EPISODES_FILE)
        if file_sha256(episodes) != stored["sha256"]:
            raise ValueError(f"{episodes} is not the episode file of {path.name}")
        with gzip.open(episodes, "rt") as lines:
            data["episodes"] = [json.loads(line) for line in lines]
    return data


def load_scored_report(path):
    """A summary report as (data, file hash, scoring code hashes); comparisons and releases take only these.

    The hash of summary.json covers the episode records through the hash it holds of their file.
    """
    path = Path(path)
    digest = file_sha256(path)
    data = read_report(path)
    if data.get("format") not in FORMATS or data.get("aggregation_policy") != AGGREGATION_POLICY:
        raise ValueError(f"{path}: expected a {FORMAT} report with {AGGREGATION_POLICY}; regenerate it")
    scoring = {k: (data.get("code_hashes") or {}).get(k) for k in SCORING_FILES}
    if any(v is None for v in scoring.values()):
        raise ValueError(f"{path}: the report lacks scoring provenance; regenerate it")
    return data, digest, scoring


def read_evaluation_set(path):
    """The embedded snapshot uses paths relative to its containing report."""
    data = json.loads(Path(path).read_text())
    if data.get("format") in FORMATS:
        data = data["evaluation_set"]
    if data.get("format") != "h2r-evaluation-set-v1" or not data.get("entries"):
        raise ValueError(f"Expected a nonempty evaluation set or {FORMAT} report")
    return data


def seed_name(seed):
    """A training seed as shown; null is a method without training."""
    return "none" if seed is None else str(seed)


def sequence_label(reference, fallback):
    return str(reference.get("profile") or fallback)


def checkpoint_metadata(run, entry=None):
    """Use recorded controller/manifest fields; a filename is not a training clock."""
    controller = (run.get("binding") or {}).get("controller") or {}
    if not isinstance(controller, dict):
        controller = {}
    iteration = controller.get("completed_iterations", controller.get("iteration"))
    if type(iteration) is not int or iteration < 0:
        iteration = None
    steps = (entry or {}).get("checkpoint_environment_steps")
    if type(steps) is not int or steps < 0:
        steps = None
    progress = ({"value": iteration, "unit": "iterations", "source": "run.binding.controller"}
                if iteration is not None else
                {"value": steps, "unit": "environment_steps", "source": "evaluation_set.checkpoint_environment_steps"}
                if steps is not None else None)
    return {"path": controller.get("checkpoint"), "sha256": controller.get("sha256"),
            "iteration": iteration, "progress": progress}


def checkpoint_label(checkpoint):
    progress = checkpoint.get("progress")
    if progress:
        return f"{progress['value']} {progress['unit']}"
    return Path(checkpoint['path']).name if checkpoint.get('path') else checkpoint.get('sha256') or "Unrecorded"


def write_report(report, output):
    """Publish the discovery file last; never overwrite a saved report.

    The episode records go to EPISODES_FILE, one JSON line each; summary.json holds the rest and the hash of
    that file (`read_report` joins them again).
    """
    output = Path(output)
    markdown = render_markdown(report)

    def text(value):
        return json.dumps(value, separators=(",", ":"), allow_nan=False) + "\n"

    lines = "".join(text(episode) for episode in report["episodes"]).encode()
    output.mkdir(parents=True, exist_ok=False)
    (output / "results.md").write_text(markdown)
    with open(output / EPISODES_FILE, "wb") as file, gzip.GzipFile("", "wb", fileobj=file, mtime=0) as stream:
        stream.write(lines)  # no name or time in the header: the same records give the same file
    stored = {"path": EPISODES_FILE, "sha256": file_sha256(output / EPISODES_FILE), "count": len(report["episodes"])}
    payload = text({("episodes_file" if key == "episodes" else key): (stored if key == "episodes" else value)
                    for key, value in report.items() if key != "episodes_file"})
    (output / ".summary.json.tmp").write_text(payload)
    (output / ".summary.json.tmp").replace(output / "summary.json")
    return output


def markdown_cell(value):
    return html.escape(str(value)).replace("|", "&#124;").replace("\n", " ").replace("\r", " ")


def metric_text(metric):
    if metric.get("mean") is None:
        return f"— ({metric.get('status', 'unavailable')})"
    result = f"{metric['mean']:.3f}"
    if metric.get("std") is not None:
        result += f" ± {metric['std']:.3f}"
    # A mean over part of the seeds or sequences, e.g. incomplete_coverage, carries its status.
    status = metric.get("status", "valid")
    return result if status == "valid" else f"{result} ({status})"


def disturbance_text(disturbance):
    if not disturbance or not disturbance.get("enabled"):
        return "off" if disturbance else "unrecorded"
    return (f"hold {disturbance['hold_s']:.4g} s, linear std {disturbance['linear_acceleration_std_m_s2']:g} m/s², "
            f"angular std {disturbance['angular_acceleration_std_rad_s2']:g} rad/s²")


def markdown_table(headers, rows):
    return ["| " + " | ".join(map(markdown_cell, headers)) + " |",
            "| " + " | ".join("---" for _ in headers) + " |",
            *("| " + " | ".join(map(markdown_cell, row)) + " |" for row in rows), ""]


def number(value, digits=1):
    return "—" if value is None else f"{value:.{digits}f}"


def resource_lines(group):
    """Wall-clock build and controller time per sequence; resources are reported beside, never inside, scores."""
    resources = group.get("resources")
    if not resources:
        return []

    def stage(build, name):
        value = (build or {}).get("stages", {}).get(name)
        if value is None:
            return "—"
        text = number(value["wall_s"]) + (f" (+{value['n_failed']} failed)" if value["n_failed"] else "")
        shared = value.get("shared")
        return text + (f" (incl. {number(shared['wall_s'])} shared by {shared['n_cases']} cases)" if shared else "")

    def statistic(value, key, digits=1):
        return number((value or {}).get(key), digits)

    matches = {"checkpoint_sha256": "yes", "unverified": "unverified"}
    rows = []
    for sequence in group["sequences"]:
        build, online = sequence["resources"]["build"], sequence["resources"]["online"] or {}
        rows.append([sequence["label"], stage(build, "prepare"), stage(build, "train"),
                     number((build or {}).get("wall_s")), number((build or {}).get("processing_s")),
                     number(sequence["resources"].get("human_s"), 2),
                     matches[build["verification"]] if build else "unrecorded",
                     number(online.get("controller_step_ms"), 2), number(online.get("controller_s_per_simulated_s"), 3),
                     number(online.get("controller_start_wait_s")),
                     statistic(sequence["resources"].get("online_control_time"), "first_step_wait_s", 3),
                     statistic(sequence["metrics"].get("online_control_time_ratio"), "mean", 3)])
    build, online = resources["build"], resources["online"]
    stages = build["stages"]
    efficiency = group["metrics"].get("synthesis_time_ratio") or {}
    rows.append(["Mean over recorded sequences", statistic(stages.get("prepare"), "mean"),
                 statistic(stages.get("train"), "mean"), statistic(build["wall_s"], "mean"), "", "",
                 f"{build['n_verified']} / {build['n_recorded']} / {resources['n_sequences']}",
                 statistic(online["controller_step_ms"], "mean", 2),
                 statistic(online["controller_s_per_simulated_s"], "mean", 3),
                 statistic(online["controller_start_wait_s"], "mean"), "—", "—"])
    rows.append(["Total", statistic(stages.get("prepare"), "total"), statistic(stages.get("train"), "total"),
                 statistic(build["wall_s"], "total"), number(efficiency.get("processing_s")),
                 number(efficiency.get("human_s"), 2), "", "—", "—", "—", "—",
                 statistic(group["metrics"].get("online_control_time_ratio"), "mean", 3)])
    timed = group["metrics"].get("online_control_time_ratio", {}).get("n_timed", 0)
    gpus = ", ".join(build["visible_gpus"]) or "unrecorded"
    return ["Wall-clock resources (not scores). Build stages are timed outside the method with `time-stage`. "
            "Build stages repeat "
            "in every condition of a case; failed attempts are counted separately, except failed runs that a "
            "successful run resumed (`time-stage --continues`), which count as build time. A shared part (one build "
            "serving several cases) appears in full in each case it serves and counts once in the totals. Offline "
            "time is the "
            "case's own successful time plus its human-duration share of each shared run, the numerator of the "
            "efficiency metric. Checkpoint match: the record's "
            f"latest training artifact has the evaluated checkpoint's hash (mean row: verified / recorded / sequences). "
            f"Visible GPUs: {markdown_cell(gpus)}. Controller time is the evaluator's wait for the commands of all "
            "episodes of a run, stepped together. Online control time measures one episode separately, "
            "excluding setup, physics, recording and the first command with its task interval. "
            f"Timed {timed} of {resources['n_sequences']} cases.", "",
            *markdown_table(["Sequence", "Prepare (s)", "Train (s)", "Build (s)", "Offline time (s)", "Human input (s)",
                             "Checkpoint match",
                             "Batch controller (ms/step)", "Batch controller (s/simulated s)", "Controller setup (s)",
                             "First command wait (s)", "Online control time (× task)"], rows)]


def method_sim_lines(report):
    """Each method's own-simulator rollout beside the bench's evaluation of the same artifact.

    Rows compare one method with itself. Simulators differ between methods, so the method-sim columns
    of different methods are not comparable and are never ranked.
    """
    def key(group, sequence):
        return group["method"], group.get("variant"), group["training_seed"], sequence["case_id"]

    physical = {(group["evaluation_mode"], *key(group, sequence)): sequence
                for group in report["groups"] if group["evaluation_mode"] != METHOD_SIM
                for sequence in group["sequences"]}
    sources = {source["id"]: source for source in report["inputs"]}

    def scores(sequence):
        if sequence is None:
            return ["—", "—"]
        return [number(sequence["metrics"][name]["mean"]) for name in ("success_rate_pct", "add_auc_10_all_pct")]

    rows = []
    for group in report["groups"]:
        if group["evaluation_mode"] != METHOD_SIM:
            continue
        for sequence in group["sequences"]:
            rollout = sources[sequence["input_ids"][0]].get("method_rollout")
            own, sim = sequence["metrics"]["success_rate_pct"]["mean"], physical.get(("sim", *key(group, sequence)))
            gap = None if sim is None else sim["metrics"]["success_rate_pct"]["mean"] - own
            simulator, verdict = (rollout or {}).get("simulator"), (rollout or {}).get("verdict")
            rows.append([sequence["label"], group["method"],
                         f"{simulator['name']} {simulator['version']}, {1 / simulator['physics_dt_s']:g} Hz"
                         if simulator else "not imported",
                         f"{verdict['n_success']} / {verdict['n_reported']}" if verdict else "—",
                         sequence["n_expected"], *scores(sequence), *scores(sim),
                         *scores(physical.get(("sim-dr", *key(group, sequence)))), number(gap)])
    if not rows:
        return []
    return ["## Method rollouts (self-reported)", "",
            "Each method's own-simulator rollout of the evaluated artifact, from the evaluation initial state "
            "without assistance or disturbance, imported from the method's files and scored with the common "
            "metrics (`method-sim`). The bench did not run these rollouts and cannot verify their dynamics. "
            "Rows compare a method with itself; simulators differ between methods, so method-sim values are "
            "not ranked across methods. Method verdict: trajectories passing the method's own success rule. "
            "SR gap: sim SR minus method-sim SR, in percentage points; it includes the bench's seed "
            "disturbance, not only the change of simulator.", "",
            *markdown_table(["Sequence", "Method", "Method simulator", "Method verdict", "Trajectories",
                             "method-sim SR (%)", "method-sim AUC10-All (%)", "sim SR (%)", "sim AUC10-All (%)",
                             "sim-dr SR (%)", "sim-dr AUC10-All (%)", "SR gap (pp)"], rows)]


def seed_totals(metric, keys=("n_valid", "n_eligible", "n_expected", "n_excluded_failed", "n_excluded_incomplete",
                                 "n_invalid", "n_no_contact")):
    # A group's metric lists the counts of each seed; a case's metric holds their totals itself.
    counts = (metric or {}).get("per_seed_counts") or [metric or {}]
    totals = {key: sum(c.get(key, 0) for c in counts) for key in keys}
    # Outside the metric's population: an SR failure, or for Action Quality a rollout that did not run to the end.
    totals["n_excluded"] = totals["n_excluded_failed"] + totals["n_excluded_incomplete"]
    return totals


def render_markdown(report):
    metric_groups = report["metric_groups"]
    lines = ["# Evaluation results", "", f"Report: {markdown_cell(report['report_id'])}", "",
             *([f"Groups are divided into train-* and test-* by the train/test split of suite "
                f"{markdown_cell(report['split']['suite_name'])} (`{report['split']['suite_id']}`).", ""]
               if report.get("split") else []),
             f"Aggregation: `{report['aggregation_policy']}`. Mean ± sample standard deviation across evaluation seeds.",
             "Training seeds remain separate. Overall uses the full declared set, aggregating cases within each "
             "evaluation seed before averaging seeds; it is not the arithmetic mean of the sequence rows.", "",
             "The success rates and AUC10-All include every expected trajectory. SR-Mean needs SR-Obj-Mean and "
             "each hand's distances from the human hand averaged over the task within thresholds; SR-Max needs "
             "SR-Obj-Max and the same distances at every frame. SR-Obj-Mean needs each object error averaged over the "
             "task within its thresholds and SR-Obj-Max every frame within looser ones. AUC10-SR and the object tracking errors use SR-Obj-Max-successful "
             "trajectories. Human Hand Fidelity and Action Quality use complete rollouts, successful or not. Missing "
             "frames contribute zero to AUC with the full reference denominator.",
             "Fingertip, wrist position and wrist orientation vs human: mean distance of the robot hand from the "
             "demonstrated MANO hand under the bench's correspondence, over all frames and hands; a reference with no "
             "better direction, since a method may rightly deviate from the human hand.",
             "Hand keypoint acceleration and jerk: RMS acceleration and jerk of the world positions of each hand's "
             "keypoints (wrist frame and points along every finger), from the task model at the recorded joint "
             "positions.",
             "CCR (contact chattering rate): internal finger–object touches and dropouts lasting from one 30 Hz "
             "frame (33.3 ms) to the stated duration, per selected finger per second of the full task, from the "
             "physical solve of every step; shorter breaks of the contact model are absorbed. Contact force "
             "fluctuation: mean rate of change of each loaded finger's frame-mean force over its mean force. Grip "
             "force: summed finger force on the target over its nominal weight, while loaded. Trajectories in which "
             "no finger touched the target are excluded from these and counted as no contact; contact coverage "
             "includes them at zero.",
             "Complete means a complete valid recording, not task success. Empty values retain their status; "
             "a single valid seed has no sample standard deviation.",
             "Offline time measures successful build time (preparation and training, CPU and GPU stages; "
             "failed attempts and evaluation rollouts excluded, resumed runs included) per second of human input over "
             "every declared sequence; a build shared by several cases is split by their human duration. It has no seed spread "
             "and depends on the recorded hardware.", ""]
    lines += method_sim_lines(report)
    if report.get("comparison"):
        comparison = report["comparison"]
        lines += [f"## {markdown_cell(comparison['title'])}", "",
                  "Descriptive comparison. Training seeds remain separate; no paired statistics are inferred.",
                  f"Repeated rollout references removed: {comparison['n_duplicates_removed']}.", ""]
        lines += markdown_table(['Cohort ID', 'Method / variant', 'Training seed'],
                                [[g['id'], g['label'], seed_name(g['training_seed'])] for g in report['groups']])
        lines += ['<details><summary>Condition and coverage details</summary>', '']
        lines += markdown_table(["Condition / coverage", "Case", "Recorded values"],
                                [[i['field'], i.get('case_id', 'All'), json.dumps(i['values'], ensure_ascii=False)]
                                 for i in comparison['issues']])
        lines += ['</details>', '']
        for section, metrics in metric_groups.items():
            lines += [f"### {section} · comparison", ""]
            rows = []
            cases = sorted({s['case_id'] for g in report['groups'] for s in g['sequences']})
            for case in [*cases, None]:
                for g in report['groups']:
                    row = g if case is None else next((s for s in g['sequences'] if s['case_id'] == case), None)
                    if row is None:
                        rows.append([case, g['label'], '—', seed_name(g['training_seed']), 'Not evaluated', '—', '—', *['—'] * len(metrics)])
                        continue
                    head = [row.get('label', 'Overall') if case else 'Overall', g['label'], row['checkpoint_label'],
                            seed_name(g['training_seed'])]
                    rows.append([*head, row['n_expected'], row['n_complete_valid'], row['n_success'],
                                 *(metric_text(row['metrics'][name]) for name in metrics)])
            lines += markdown_table(['Sequence', 'Method / variant', 'Checkpoint', 'Training seed',
                                     'Expected', 'Complete', 'Successful', *metrics.values()], rows)
        lines += ['Source selections are pinned by report hash in `summary.json`.', '']
    for group in report["groups"]:
        # One section per dataset: a suite spans several, and they are otherwise indistinguishable here.
        title = (f"{group['dataset']} · {group['group']} · {group['method']} · training seed {seed_name(group['training_seed'])} "
                 f"· {group['evaluation_mode']} · {group['evaluation_simulator']}")
        lines += [f"## {markdown_cell(title)}", "",
                  f"Robot: {markdown_cell(group['robot_name'])}. Protocol: `{group['protocol_id']}`.",
                  f"Training → evaluation backend: {markdown_cell(', '.join(group['training_backends']))} → {group['evaluation_simulator']}.",
                  f"DR enabled: {markdown_cell(group.get('dr_enabled'))}; "
                  f"effective config: `{group.get('dr_config_sha256')}`; implementation: {group['backend_implementation']}.",
                  f"Physics step: {markdown_cell(group.get('dt_s'))} s; initialization rule: "
                  f"{markdown_cell(', '.join(f'{k}={v}' for k, v in (group.get('initialization') or {}).items()))}; "
                  f"seed disturbance: {markdown_cell(disturbance_text(group.get('disturbance')))}; "
                  f"object deviation termination: {markdown_cell((group.get('termination') or {}).get('object_deviation_m'))} m.", ""]
        if group["evaluation_mode"] == METHOD_SIM:
            lines += ["Self-reported: the method's own-simulator rollout, imported and scored by the bench; "
                      "not independently verified and not comparable across methods.", ""]
        for section, metrics in ({} if report.get('comparison') else metric_groups).items():
            lines += [f"### {section}", ""]
            headers = ["Sequence", "Expected", "Complete", "Successful", *metrics.values()]
            rows = []
            for row in [*group["sequences"], {**group, "label": "Overall — full declared set"}]:
                rows.append([row["label"], row["n_expected"], row["n_complete_valid"], row["n_success"],
                             *(metric_text(row["metrics"][name]) for name in metrics)])
            lines += markdown_table(headers, rows)
            if "synthesis_time_ratio" in metrics:
                # Build records and online controller timing belong beside the efficiency metric.
                lines += resource_lines(group)
        lines += ["Metric coverage (valid / eligible / expected trajectories; excluded = outside the metric's "
                  "population: SR failures for sr_success, incomplete rollouts for complete_rollout). A sequence is "
                  "listed only for the metrics with excluded or invalid trajectories:", ""]
        rows = []
        for overall, row in [*((False, sequence) for sequence in group["sequences"]),
                             (True, {**group, "label": "Overall"})]:
            for name, metric in row["metrics"].items():
                if name in METRIC_GROUPS["Efficiency"]:
                    continue
                totals = seed_totals(metric)
                if not (overall or totals["n_excluded"] or totals["n_invalid"]):
                    continue
                rows.append([row["label"], name, metric["population"],
                             f"{totals['n_valid']} / {totals['n_eligible']} / {totals['n_expected']}",
                             totals["n_excluded"], totals["n_invalid"], totals["n_no_contact"]])
        lines += ["<details><summary>Coverage details</summary>", ""]
        lines += markdown_table(["Sequence", "Metric", "Population", "Valid / eligible / expected", "Excluded",
                                 "Invalid", "Of which no contact"], rows)
        lines += ["</details>", ""]
        if report.get("comparison"):
            lines += resource_lines(group)
    for key, quantity in (("jerk", "jerk"), ("acceleration", "acceleration"),
                          ("contact", "contact metrics")):
        for pair in report.get(f"paired_{key}", []):
            lines += [f"## Paired {quantity} · {markdown_cell(pair['group'])} · training seed "
                      f"{seed_name(pair['training_seed'])}", "",
                      "Only cases every method ran to the end (complete rollouts, any SR) with a valid value of "
                      "each metric enter its paired comparison.", ""]
            rows = [[seed["seed"], name, stats["n_paired"], ", ".join(stats[f"missing_{key}_cases"])]
                    for seed in pair["per_seed"] for name, stats in seed["metrics"].items()]
            lines += markdown_table(["Evaluation seed", "Metric", "Paired cases", "Missing cases"], rows)
            rows = [[name, method, metric_text(metric)] for name, methods in pair["summary"].items()
                    for method, metric in methods.items()]
            lines += markdown_table(["Metric", "Method", "Mean ± std"], rows)
    failures = [e for e in report.get("episodes", []) if e.get("failure_reason") == "initial_collision"]
    if failures:
        inputs = {entry["id"]: entry for entry in report["inputs"]}
        lines += ["## Initial-frame collision failures", ""]
        lines += markdown_table(["Sequence", "Method", "Evaluation seed", "Collision details"], [
            [inputs[e["input_id"]]["label"], inputs[e["input_id"]]["method"], e["seed"],
             e.get("failure_detail", "initial_collision")] for e in failures])
    invalid = {}
    for e in report.get("episodes", []):
        if e.get("failure_reason") == "invalid_recording":
            errors = "; ".join(map(str, e.get("recording_errors") or ["invalid_recording"]))
            invalid.setdefault((e["input_id"], errors), []).append(e["seed"])
    if invalid:
        inputs = {entry["id"]: entry for entry in report["inputs"]}
        lines += ["## Missing or invalid runs", "",
                  "Declared trajectories without a valid recording; each counts as a failure in every denominator.", ""]
        lines += markdown_table(["Sequence", "Method", "Run", "Evaluation seeds", "Recording errors"], [
            [inputs[key]["label"], inputs[key]["method"], inputs[key].get("run", "—"),
             ", ".join(map(str, seeds)), errors] for (key, errors), seeds in invalid.items()])
    lines += ["Full precision, per-seed counts, hand-specific acceleration and jerk, checkpoint identities and failure details "
              "are preserved in [summary.json](summary.json).", ""]
    return "\n".join(lines)
