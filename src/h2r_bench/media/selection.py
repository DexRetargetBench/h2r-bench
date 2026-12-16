"""Which evaluation seed of each release cell the project page shows.

The shown seed is the median of the cell's seeds by AUC10-All (the per-episode `add_auc_10_pct`); with an even
number of seeds, the upper of the two middle ones. Ties are broken by the seed number. A seed without a scored
episode counts as 0. The rule depends only on the release's reports, so anyone can recompute it.
"""

from ..evaluation.release import load_release, report_of, targeted
from ..evaluation.reporting import read_report

RULE = "median of AUC10-All over the evaluation seeds; the upper one for an even count; ties by seed"
METRIC = "add_auc_10_pct"
SUCCESS = {  # page label: per-episode metric
    "SR-Mean": "mean_success_rate_pct", "SR-Max": "max_success_rate_pct",
    "SR-Obj-Mean": "object_mean_success_rate_pct", "SR-Obj-Max": "success_rate_pct",
}


def median_seed(values):
    """values maps seed -> AUC10-All (None for a seed without one); returns the shown seed."""
    order = sorted(values, key=lambda seed: (values[seed] or 0.0, seed))
    return order[len(order) // 2]


def metric_value(metrics, name):
    metric = (metrics or {}).get(name)
    return metric.get("value") if isinstance(metric, dict) else None


def select(release, *, methods=(), mode="sim"):
    """One record per filled cell of the release in the given mode, in release case order."""
    path, spec, current = load_release(release)
    reports, selected = {}, []
    order = {case["case_id"]: i for i, case in enumerate(spec["cases"])}
    cells = sorted(targeted(spec, current).items(), key=lambda item: (item[0][2], order[item[0][1]], item[0][3]))
    for (cell_mode, case_id, method, training_seed), record in cells:
        if cell_mode != mode or (methods and method not in methods):
            continue
        report_path = report_of(record, path)
        if report_path not in reports:
            reports[report_path] = read_report(report_path)
        report = reports[report_path]
        inputs = {source["id"] for source in report["inputs"]
                  if (source["method"], source.get("evaluation_mode"), source["case_id"],
                      source.get("training_seed"), source.get("variant"))
                  == (method, mode, case_id, training_seed, record.get("variant"))}
        if len(inputs) != 1:
            raise ValueError(f"Expected one report input of {method} {case_id}, found {len(inputs)}")
        episodes = {episode["seed"]: episode for episode in report["episodes"] if episode["input_id"] in inputs}
        values = {seed: metric_value(episodes.get(seed, {}).get("metrics"), METRIC) for seed in spec["evaluation_seeds"]}
        seed = median_seed(values)
        episode = episodes.get(seed, {})
        selected.append({
            "case_id": case_id, "method": method, "training_seed": training_seed, "evaluation_mode": mode,
            "run": str((path / record["run"]).resolve()), "run_sha256": record["run_sha256"],
            "seed": seed, METRIC: {str(key): value for key, value in values.items()},  # JSON object keys
            "success": {label: metric_value(episode.get("metrics"), name) for label, name in SUCCESS.items()},
            "termination": {key: episode.get(key) for key in (
                "rollout_complete", "termination_reason", "failure_reason", "n_physics_frames",
                "n_expected_physics_frames")},
        })
    return path, spec, selected
