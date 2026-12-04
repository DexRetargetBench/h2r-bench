import hashlib
from http.client import HTTPConnection
import json
import subprocess
import sys
from threading import Thread

import pytest

from h2r_bench.evaluation import conditions
from h2r_bench.evaluation.reporting import FORMAT, METRIC_GROUPS, markdown_cell
from h2r_bench.evaluation.visualization.results_server import CONDITION_FIELDS, CONTEXT_FIELDS, ResultsStore, make_server


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def video_summary(run, seeds=(7,)):
    return {"status": "complete", "config": {"appearance": {"name": "presentation"},
                                             "references": {"object": {"enabled": True}, "human_hand": {"enabled": True},
                                                            "robot_hand": {"enabled": False}}},
            "source": {"files": {"run.json": hashlib.sha256((run / "run.json").read_bytes()).hexdigest()}},
            "episodes": {f"seed-{s}": {"status": "complete", "path": f"seed-{s}/video.mp4"} for s in seeds}}


@pytest.fixture
def reports(tmp_path):
    root = tmp_path / "evaluation"
    batch = root / "batch"
    save(batch / "evaluation_set.json", {"format": "h2r-evaluation-set-v1", "entries": []})
    run = root / "reused-batch/rollouts/run"
    save(run / "run.json", {"task_id": "task"})
    video = run / "seed-7/video.mp4"
    video.parent.mkdir()
    video.write_bytes(b"0123456789")
    save(run / "video.json", video_summary(run))
    report = batch / "reports/new/summary.json"
    relative = "../../../reused-batch/rollouts/run"
    data = {"format": FORMAT, "report_id": "new", "metric_groups": METRIC_GROUPS,
            "groups": [{"id": "g", "method": "method", "dataset": "fixture", "metrics": {}, "sequences": [
                {"case_id": "case", "label": "case", "input_ids": ["run-0"], "metrics": {}}]}],
            "inputs": [{"id": "run-0", "case_id": "case", "group_id": "g", "run": relative, "task_id": "task",
                        "run_sha256": hashlib.sha256((run / "run.json").read_bytes()).hexdigest()}],
            "episodes": [{"id": 0, "input_id": "run-0", "seed": 7}], "paired_jerk": [],
            "evaluation_set": {"entries": [{"run": relative, "seeds": [7]}]}}
    save(report, data)
    report.with_name("results.md").write_text("# Results\n")
    save(batch / "reports/score-run/score_manifest.json", {})
    broken = batch / "reports/broken/summary.json"
    broken.parent.mkdir(); broken.write_text("{unfinished")
    save(root / "unscored/evaluation_set.json", {"format": "h2r-evaluation-set-v1", "entries": [{"run": "missing"}]})
    return root, report, run


def test_catalog_skips_score_folders_rejects_other_formats_and_refreshes(reports):
    root, report, _ = reports
    store = ResultsStore(root)
    batches = store.catalog()["batches"]
    assert next(b for b in batches if b["id"] == "unscored")["status"] == "not_scored"
    entries = next(b for b in batches if b["id"] == "batch")["reports"]
    assert {r["name"] for r in entries} == {"new", "broken"}  # Per-run score folders are not reports.
    assert next(r for r in entries if r["name"] == "broken")["status"] == "unavailable"
    current = next(r for r in entries if r["name"] == "new")
    assert current["n_sequences"] == 1 and current["n_episodes"] == 1
    # The catalog pins each report by hash, so selecting it for a comparison does not download it.
    assert current["sha256"] == hashlib.sha256(report.read_bytes()).hexdigest()
    assert store.episodes(current["id"], {"group": "g", "case": "case"})["total"] == 1
    assert store.episodes(current["id"], {"group": "different"})["total"] == 0
    with pytest.raises(ValueError, match="page"):
        store.episodes(current["id"], {"offset": "-1"})
    report.write_text('{"format": "future", "groups": []}')
    entries = next(b for b in store.catalog()["batches"] if b["id"] == "batch")["reports"]
    changed = next(r for r in entries if r["name"] == "new")
    assert changed["status"] == "unavailable" and "regenerate" in changed["error"]


def test_http_navigation_video_ranges_and_path_boundaries(reports, tmp_path):
    root, report, run = reports
    server = make_server(root, port=0)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()

    def request(path, headers=None):
        conn = HTTPConnection(*server.server_address, timeout=5)
        conn.request("GET", path, headers=headers or {})
        response = conn.getresponse()
        result = response.status, dict(response.getheaders()), response.read()
        conn.close()
        return result

    try:
        assert b"Evaluation Results" in request("/")[2]
        assert request("/js/missing.js")[0] == 404
        assert request("/../evaluation_set.json")[0] == 404
        assert request("/api/reports/00000000000000000000")[0] == 404
        catalog = json.loads(request("/api/catalog")[2])
        entry = next(r for b in catalog["batches"] for r in b["reports"] if r["name"] == "new")
        report_id = entry["id"]
        assert request(f"/api/reports/{report_id}")[0] == 200
        assert request(f"/api/reports/{report_id}/episodes?limit=1000")[0] == 400
        assert request(f"/reports/{report_id}/results.md")[2] == b"# Results\n"
        media = f"/media/{report_id}/0.mp4"
        status, headers, body = request(media, {"Range": "bytes=2-5"})
        assert status == 206 and body == b"2345" and headers["Content-Range"] == "bytes 2-5/10"
        assert request(media, {"Range": "bytes=-3"})[2] == b"789"
        assert request(media, {"Range": "bytes=99-"})[0] == 416
        assert request(f"/media/{report_id}/99.mp4")[0] == 404
        outside = tmp_path / "outside.mp4"; outside.write_bytes(b"private")
        video = run / "seed-7/video.mp4"
        video.unlink(); video.symlink_to(outside)
        assert request(media)[0] == 400
        video.unlink(); video.write_bytes(b"0123456789")
        (run / "run.json").write_text('{"task_id": "changed"}')
        assert request(media)[0] == 400
        # Known filenames must not become an escape via symlinks either.
        report.with_name("results.md").unlink()
        report.with_name("results.md").symlink_to(outside)
        assert request(f"/reports/{report_id}/results.md")[0] == 400
    finally:
        server.shutdown(); server.server_close(); thread.join(timeout=5)


def test_recorded_videos_are_listed_per_result_and_seed(reports):
    root, _, run = reports
    store = ResultsStore(root)
    store.catalog()
    result = next(r for r in store.index({})["results"] if r["case_id"] == "case")
    assert result["videos"] == [{"seed": 7, "episode": 0}]
    report_id = result["report_id"]
    episode = store.episodes(report_id, {})["episodes"][0]
    assert episode["video"] == {"available": True, "appearance": "presentation", "references": ["object", "human_hand"]}
    assert store.video(report_id, 0) == run / "seed-7/video.mp4"
    # Only complete videos rendered from the scored run count; nothing is rendered on demand.
    for summary in ({**video_summary(run), "episodes": {"seed-7": {"status": "rendering"}}},
                    {**video_summary(run), "source": {"files": {"run.json": "other"}}}):
        save(run / "video.json", summary)
        assert next(r for r in store.index({})["results"] if r["case_id"] == "case")["videos"] == []
        assert store.episodes(report_id, {})["episodes"][0]["video"]["available"] is False
        with pytest.raises(FileNotFoundError):
            store.video(report_id, 0)
    (run / "video.json").write_text("{unfinished")
    assert store.episodes(report_id, {})["episodes"][0]["video"]["available"] is False


def test_conditions_split_into_context_and_condition_fields():
    assert set(CONDITION_FIELDS) | set(CONTEXT_FIELDS) >= set(conditions.CONDITION_FIELDS)
    assert not set(CONDITION_FIELDS) & set(CONTEXT_FIELDS)


def test_markdown_cells_are_escaped_and_server_imports_without_simulator():
    assert markdown_cell("<script>|\ntext") == "&lt;script&gt;&#124; text"
    subprocess.run([sys.executable, "-c", "import sys; import h2r_bench.evaluation.visualization.results_server; "
                    "assert not {'mujoco', 'unisim', 'torch', 'numpy'} & sys.modules.keys()"], check=True)
