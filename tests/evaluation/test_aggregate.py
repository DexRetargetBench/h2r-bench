import json

import pytest

from h2r_bench.evaluation.aggregate import summarize_metrics, summarize_set
from h2r_bench.evaluation.metrics import UNITS, metric
from h2r_bench.evaluation.reporting import metric_text
from h2r_io.files import write_json
import test_scoring

CONDITION, scoring_case = test_scoring.CONDITION, test_scoring.scoring_case  # A shared fixture.


def test_direction_comes_from_the_metric_definition_without_measured_trajectories():
    # A seed in which nothing ran to the end has no Action Quality values; context metrics stay unranked.
    row = {"success": False, "complete_valid_rollout": False,
           "metrics": {name: metric(name, status="incomplete_or_invalid") for name in UNITS}}
    summary = summarize_metrics([row])
    assert summary["contact_coverage_pct"]["direction"] == "none"
    assert summary["grip_force_to_weight"]["direction"] == "none"
    assert summary["add_auc_10_success_pct"]["direction"] == "higher"


def test_a_partial_mean_carries_its_status():
    assert metric_text({"mean": 1.0, "std": None, "status": "incomplete_coverage"}) == "1.000 (incomplete_coverage)"
    assert metric_text({"mean": 1.0, "std": .5, "status": "valid"}) == "1.000 ± 0.500"
    assert metric_text({"mean": None, "status": "no_contact"}) == "— (no_contact)"


def entry(spec, run, **changes):
    return {"method": "fixture", "spec": str(spec), "run": str(run), "seeds": [11, 23], "simulator": "mujoco",
            "group": "nominal", **CONDITION, **changes}


def test_missing_runs_are_listed_and_pairs_need_two_methods(scoring_case, tmp_path):
    _, spec, run, _, _ = scoring_case
    manifest = tmp_path / "set.json"
    write_json(manifest, {"format": "h2r-evaluation-set-v1", "entries": [entry(spec, run)]})
    alone = json.loads((summarize_set(manifest, tmp_path / "alone") / "summary.json").read_text())
    assert alone["paired_jerk"] == alone["paired_acceleration"] == alone["paired_contact"] == []
    write_json(manifest, {"format": "h2r-evaluation-set-v1",
                          "entries": [entry(spec, run), entry(spec, tmp_path / "never-ran", method="absent")]})
    output = summarize_set(manifest, tmp_path / "report")
    assert [pair["methods"] for pair in json.loads((output / "summary.json").read_text())["paired_jerk"]] == [
        ["absent", "fixture"]]
    text = (output / "results.md").read_text()
    section = text[text.index("## Missing or invalid runs"):]
    assert "| absent |" in section and "| 11, 23 | missing_run |" in section


@pytest.mark.parametrize("change, match", [
    (dict(training_seed=44), "training_seed differs"),
    (dict(seeds=[11]), "--group-prefix"),
])
def test_mismatch_errors_name_the_run_method_and_group(scoring_case, tmp_path, change, match):
    _, spec, run, _, _ = scoring_case
    manifest = tmp_path / "set.json"
    other = entry(spec, tmp_path / "other", method="other")
    entries = [entry(spec, run, **change), other] if "training_seed" in change else [entry(spec, run), {**other, **change}]
    write_json(manifest, {"format": "h2r-evaluation-set-v1", "entries": entries})
    with pytest.raises(ValueError, match=match) as error:
        summarize_set(manifest, tmp_path / "report")
    message = str(error.value)
    if "training_seed" in change:
        assert str(run) in message and "method fixture" in message and "group nominal" in message
    else:
        assert "group nominal" in message and "fixture" in message and "other" in message
