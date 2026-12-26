"""Task scenes show a demonstration without a robot: the cases of several robots share them."""

import json
from types import SimpleNamespace

import pytest

from h2r_bench.media import cli

pytest.importorskip("PIL")  # The media extra.


def two_robots(tmp_path):
    cases = []
    for robot in ("a", "b"):
        task = tmp_path / "tasks" / robot
        task.mkdir(parents=True)
        (task / "task.json").write_text(json.dumps({"demo": {"demo_id": "demo"}}))
        cases.append(SimpleNamespace(case_id=f"taco/pour/{robot}", dataset="taco", profile="pour", robot=robot,
                                     task_id=f"task-{robot}", task=task))
    return SimpleNamespace(cases=tuple(cases))


def test_a_scene_serves_every_robot_of_its_demo(tmp_path):
    from h2r_bench.media.leaderboard_media import task_scenes

    suite, scene = two_robots(tmp_path), tmp_path / "scenes/taco--pour"
    scene.mkdir(parents=True)
    (scene / "scene.json").write_text(json.dumps({"demo_id": "demo", "task_id": "task-a"}))
    assert task_scenes(tmp_path, suite) == {"taco/pour/a": scene, "taco/pour/b": scene}
    (scene / "scene.json").write_text(json.dumps({"demo_id": "other", "task_id": "task-a"}))
    with pytest.raises(ValueError, match="another demo"):
        task_scenes(tmp_path, suite)


def test_each_demo_is_exported_once(tmp_path, monkeypatch):
    pytest.importorskip("trimesh")
    from h2r_bench.media import web3d

    jobs = []

    class Pool:
        def __init__(self, processes):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exception):
            pass

        def imap(self, function, items):
            jobs.append([item[1] for item in items])
            return []

    monkeypatch.setattr("h2r_io.suite.load_suite", lambda path: two_robots(tmp_path))
    monkeypatch.setattr(cli, "Pool", Pool)
    monkeypatch.setattr(web3d, "export_mano", lambda *arguments: "")
    (tmp_path / "out/scenes").mkdir(parents=True)
    cli.export_task_media(tmp_path, tmp_path / "out")
    assert jobs[0] == ["taco/pour/a"]
