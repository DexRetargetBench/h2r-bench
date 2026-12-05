"""Export a frozen result release as data for the project page leaderboard.

One leaderboard group per evaluation mode of the release (`method-sim` is self-reported and left out), one entry
per method and training seed. Each entry holds the metrics of every dataset, taken from the release's frozen
comparison report, and of all cases together, pooled by trajectory with the same seed-first aggregation.
Only a complete, frozen release of a released suite version is exported. Display information (names, links,
who evaluated) is not part of the release and is added on the page side.
"""

import json
from collections import defaultdict
from pathlib import Path

from .aggregate import summarize_trajectories, with_efficiency
from .conditions import METHOD_SIM
from .release import FROZEN, is_frozen, load_release

FORMAT = "h2r-leaderboard-v1"
# Why a metric has no value, in words for a tooltip.
NOTES = {
    "no_successful_trajectories": "No successful trajectory",
    "no_complete_rollouts": "No complete rollout",
    "not_applicable": "Not applicable to these tasks",
    "no_contact": "No finger touched the object",
    "unavailable": "Not recorded",
    "incomplete_coverage": "Not available for every case or seed",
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


def export_leaderboard(release):
    from ..suite import released_versions

    path, spec, _ = load_release(release)
    if not is_frozen(path):
        raise ValueError(f"Release {spec['name']} is not frozen")
    report = json.loads((Path(path) / FROZEN / "summary.json").read_text())
    missing = [cell for cell in report["comparison"]["release"]["missing_cells"]
               if cell["evaluation_mode"] != METHOD_SIM]
    if missing:
        raise ValueError(f"Release {spec['name']} has {len(missing)} empty cells; the leaderboard needs every case")
    versions = sorted(version for version, record in released_versions().items()
                      if record["suite_id"] == spec["suite"]["suite_id"])
    if not versions:
        raise ValueError(f"Suite {spec['suite']['name']} of release {spec['name']} is not a released suite version")

    sources = {source["id"]: source for source in report["inputs"]}
    rows = defaultdict(list)
    for episode in report["episodes"]:
        source = sources[episode["input_id"]]
        rows[source["group_id"]].append({**episode, "case_id": source["case_id"]})

    cohorts = {}
    for group in report["groups"]:
        mode = group["evaluation_mode"]
        if mode == METHOD_SIM:
            continue
        cohort = cohorts.setdefault(mode, {"condition": mode, "protocol_id": group["protocol_id"], "entries": {}})
        key = (group["method"], group.get("training_seed"))
        entry = cohort["entries"].setdefault(key, {"method": group["method"], "training_seed": group.get("training_seed"),
                                                   "results": {}, "rows": [], "resources": []})
        if group["dataset"] in entry["results"]:
            raise ValueError(f"{group['method']} has two {mode} results for dataset {group['dataset']}")
        entry["results"][group["dataset"]] = metric_values(group["metrics"])
        entry["rows"] += rows[group["id"]]
        entry["resources"] += [sequence["resources"] for sequence in group["sequences"]]

    groups = []
    for condition in spec["conditions"]:
        cohort = cohorts.get(condition["evaluation_mode"])
        if cohort is None:
            continue
        entries = []
        for method in spec["methods"]:
            for seed in spec["training_seeds"]:
                entry = cohort["entries"].get((method, seed))
                if entry is None:
                    continue
                trajectories = entry.pop("rows")
                summary = with_efficiency(summarize_trajectories(trajectories), entry.pop("resources"))
                entry["results"] = {"all": metric_values(summary["metrics"]), **entry["results"]}
                entry["n_cases"] = len({row["case_id"] for row in trajectories})
                entries.append(entry)
        groups.append({"condition": cohort["condition"], "protocol_id": cohort["protocol_id"], "entries": entries})
    return {"format": FORMAT, "release": spec["name"], "title": spec["title"], "frozen": report["created_at"],
            "suite": {"version": versions[0], "name": spec["suite"]["name"], "suite_id": spec["suite"]["suite_id"]},
            "robot": spec["robot_name"], "backend": spec["evaluation_simulator"],
            "seeds": spec["evaluation_seeds"], "groups": groups}
