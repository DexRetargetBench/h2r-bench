"""Export a frozen result release as data for the project page leaderboard.

One leaderboard group per evaluation mode of the release (`method-sim` is self-reported and left out), and per part
of a suite with a train/test split (`split`: "train" or "test", null without a split), one entry per method and
training seed. Each entry holds the metrics of every dataset, taken from the release's frozen
comparison report, and of all cases together, pooled by trajectory with the same seed-first aggregation.
The processing time comes from the authors' build records even when the maintainers re-ran the controller, so
each entry also carries where it comes from: the GPUs the records name and how many cases match the evaluated
checkpoint by hash.
Only a frozen release of a released suite version is exported, and by default only a complete one; with
`allow_incomplete`, an entry missing cases is exported with `ranked: false`, its pooled metrics covering only the
cases it has. Display information (names, links, tier) is not part of the release and is added on the page side.
"""

from collections import Counter, defaultdict
from pathlib import Path

from .aggregate import summarize_trajectories, with_efficiency
from .conditions import METHOD_SIM
from .release import FROZEN, is_frozen, load_release
from .reporting import read_report
from .resources import online_efficiency

FORMAT = "h2r-leaderboard-v2"
# Why a metric has no value, in words for a tooltip.
NOTES = {
    "no_successful_trajectories": "No successful trajectory",
    "no_complete_rollouts": "No complete rollout",
    "not_applicable": "Not applicable to these tasks",
    "no_contact": "No finger touched the object",
    "unavailable": "Not recorded",
    "incomplete_coverage": "Not available for every case or seed",
    "first_step_only": "No task time after the first command",
    "not_timed": "No single-episode timing run",
    "unrecorded": "No build record",
    "incomplete_build": "Build incomplete",
    "not_executed": "Never executed",
}


def metric_values(metrics):
    values = {}
    for name, record in metrics.items():
        mean = record.get("mean")
        values[name] = {"mean": mean, "sd": record.get("std")}
        if mean is None:
            values[name]["note"] = NOTES.get(record.get("status"), record.get("status"))
    return values


def build_provenance(resources):
    """Source of an entry's processing time: the authors' build records, never re-run by the bench."""
    builds = [r["build"] for r in resources if r.get("build")]
    return {"reported_by": "authors", "gpus": sorted({gpu for b in builds for gpu in b.get("visible_gpus") or []}),
            "n_cases": len(resources), "n_recorded": len(builds),
            "n_checkpoint_verified": sum(b.get("verification") == "checkpoint_sha256" for b in builds)}


def online_provenance(resources):
    """Hardware of the single-episode measurements. Preserve distinct models across cases."""
    hosts = [r["online_control_time"]["host"] for r in resources if r.get("online_control_time")]
    cpus = sorted({h["cpu"] for h in hosts if h["cpu"]})
    counts = sorted({h["cpu_count"] for h in hosts if h["cpu_count"]})
    gpus = set()
    for host in hosts:
        for name, n in Counter(host["gpus"] or []).items():
            gpus.add(f"{n} × {name}" if n > 1 else name)
    return {"n_cases": len(resources), "n_timed": len(hosts), "cpu": ", ".join(cpus) or None,
            "cpu_count": counts[0] if len(counts) == 1 else None,
            "gpus": sorted(gpus)}


def export_leaderboard(release, *, allow_incomplete=False):
    from ..suite import released_versions

    path, spec, _ = load_release(release)
    if not is_frozen(path):
        raise ValueError(f"Release {spec['name']} is not frozen")
    report = read_report(Path(path) / FROZEN / "summary.json")
    missing = [cell for cell in report["comparison"]["release"]["missing_cells"]
               if cell["evaluation_mode"] != METHOD_SIM]
    if missing and not allow_incomplete:
        raise ValueError(f"Release {spec['name']} has {len(missing)} empty cells; the leaderboard ranks only "
                         "entries with every case (allow_incomplete lists them unranked)")
    versions = sorted(version for version, record in released_versions().items()
                      if record["suite_id"] == spec["suite"]["suite_id"])
    if not versions:
        raise ValueError(f"Suite {spec['suite']['name']} of release {spec['name']} is not a released suite version")

    splits = {case["case_id"]: case.get("split") for case in spec["cases"]}
    order = [None] if None in splits.values() else ["train", "test"]
    sizes = {part: sum(value == part for value in splits.values()) for part in order}
    sources = {source["id"]: source for source in report["inputs"]}
    group_split = {}  # every case of a frozen cohort is in the same part
    for source in sources.values():
        part = splits[source["case_id"]]
        if group_split.setdefault(source["group_id"], part) != part:
            raise ValueError(f"Group {source['group_id']} of release {spec['name']} mixes train and test cases")
    rows = defaultdict(list)
    for episode in report["episodes"]:
        source = sources[episode["input_id"]]
        rows[source["group_id"]].append({**episode, "case_id": source["case_id"]})

    cohorts = {}
    for group in report["groups"]:
        mode = group["evaluation_mode"]
        if mode == METHOD_SIM:
            continue
        part = group_split[group["id"]]
        cohort = cohorts.setdefault((mode, part), {"condition": mode, "split": part, "protocol_id": group["protocol_id"],
                                                   "entries": {}})
        key = (group["method"], group.get("training_seed"))
        entry = cohort["entries"].setdefault(key, {"method": group["method"], "training_seed": group.get("training_seed"),
                                                   "results": {}, "rows": [], "resources": []})
        if group["dataset"] in entry["results"]:
            raise ValueError(f"{group['method']} has two {mode} results for dataset {group['dataset']}")
        resources = [sequence["resources"] for sequence in group["sequences"]]
        metrics = {**group["metrics"], "online_control_time_ratio": online_efficiency(resources)}
        entry["results"][group["dataset"]] = metric_values(metrics)
        entry["rows"] += rows[group["id"]]
        entry["resources"] += resources

    groups = []
    for condition in spec["conditions"]:
        for part in order:
            cohort = cohorts.get((condition["evaluation_mode"], part))
            if cohort is None:
                continue
            entries = []
            for method in spec["methods"]:
                for seed in spec["training_seeds"]:
                    entry = cohort["entries"].get((method, seed))
                    if entry is None:
                        continue
                    trajectories = entry.pop("rows")
                    resources = entry.pop("resources")
                    summary = with_efficiency(summarize_trajectories(trajectories), resources)
                    entry["build"] = build_provenance(resources)
                    entry["online"] = online_provenance(resources)
                    entry["results"] = {"all": metric_values(summary["metrics"]), **entry["results"]}
                    entry["n_cases"] = len({row["case_id"] for row in trajectories})
                    entry["ranked"] = entry["n_cases"] == sizes[part]
                    entries.append(entry)
            groups.append({"condition": cohort["condition"], "split": part, "n_cases": sizes[part],
                           "protocol_id": cohort["protocol_id"], "entries": entries})
    return {"format": FORMAT, "release": spec["name"], "title": spec["title"], "frozen": report["created_at"],
            "suite": {"version": versions[0], "name": spec["suite"]["name"], "suite_id": spec["suite"]["suite_id"]},
            "robot": spec["robot_name"], "backend": spec["evaluation_simulator"],
            "seeds": spec["evaluation_seeds"], "n_cases": len(spec["cases"]), "groups": groups}
