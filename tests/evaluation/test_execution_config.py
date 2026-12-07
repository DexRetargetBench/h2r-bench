"""Trajectory counts reach independent worlds and remain explicit in records."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import socket
import sys
import time

from hydra import compose, initialize_config_dir
import numpy as np
import pytest

from h2r_io import client as protocol_client
from h2r_bench.cli import main
from h2r_bench.config import config_directory
from h2r_bench.evaluation import episode, server
from h2r_bench.evaluation.cli import resolve_config


def configuration(tmp_path, *overrides):
    with initialize_config_dir(config_dir=str(config_directory() / "evaluation"), version_base="1.3"):
        return compose(config_name="evaluate", overrides=[
            f"task={tmp_path / 'task'}", f"socket={tmp_path / 'eval.sock'}",
            f"output={tmp_path / 'run'}", *overrides])


@pytest.mark.parametrize("overrides,seeds", [
    ([], list(range(10))),
    (["seeds=[11,23]"], [11, 23]),
    (["num_trajectories=3"], [0, 1, 2]),
    (["num_trajectories=2", "seeds=[11,23]"], [11, 23]),
])
def test_count_follows_explicit_seeds_or_default(tmp_path, overrides, seeds):
    value = resolve_config(configuration(tmp_path, *overrides))
    assert value["seeds"] == seeds
    assert value["num_trajectories"] == len(seeds)


@pytest.mark.parametrize("overrides,match", [
    (["num_trajectories=0"], "positive integer"),
    (["num_trajectories=true"], "positive integer"),
    (["num_trajectories=10", "seeds=[11,23]"], "length"),
    (["num_trajectories=2", "seeds=[11,11]"], "distinct"),
    (["num_trajectories=1", "seeds=[-1]"], "nonnegative"),
    (["num_trajectories=1", "seeds=[true]"], "int64"),
    (["training_seed=-1"], "training_seed"),
    (["timeout_s=0"], "timeout_s"),
    (["record_hz=0"], "record_hz"),
    (["physics_hz=0"], "physics_hz"),
    (["physics_hz=.inf"], "physics_hz"),
    (["initialization.max_penetration_m=-0.001"], "max_penetration_m"),
    (["mjwarp_capacity.njmax=0"], "mjwarp_capacity.njmax"),
    (["+mjwarp_capacity.naconmax=1"], "requires only nconmax and njmax"),
    (["+initialization.warmup_ticks=3"], "initialization requires only max_penetration_m"),
    (["contact_sensing.enabled=0"], "contact_sensing.enabled must be a boolean"),
    (["+contact_sensing.unknown=true"], "requires enabled and include_robot_robot"),
])
def test_invalid_settings_fail_before_creating_output(tmp_path, overrides, match):
    with pytest.raises(ValueError, match=match):
        resolve_config(configuration(tmp_path, *overrides))
    assert not (tmp_path / "run").exists()


def test_default_ten_trajectories_through_server(tmp_path, monkeypatch, physics_backend, task_view):
    # The fake physics stands in for the simulator; the CLI, socket, lifecycle and recordings are real.
    monkeypatch.setattr(episode, "PhysicsBatch", physics_backend)
    # A nominal 120 Hz task evaluated at 300 Hz, as evaluation.task.load_task presents it.
    monkeypatch.setattr(server, "load_task", lambda path, *, physics_hz=None: (
        Path(path), task_view(dt_s=1 / physics_hz, end_tick=round(physics_hz / 15))))
    sock = tmp_path / "s"  # AF_UNIX paths must fit 108 bytes, including pytest's temporary prefix.
    monkeypatch.setattr(sys, "argv", ["h2r-bench", "evaluate-server", "task=task", "training_seed=42",
        f"socket={sock}", f"output={tmp_path / 'run'}", "timeout_s=5", "video.enabled=false", "physics_hz=300",
        # The fixture task has no reference trajectory for the object-base check.
        "termination.object_deviation_m=null"])

    def controller():
        deadline = time.monotonic() + 10
        while not sock.exists():
            if time.monotonic() > deadline:
                raise TimeoutError("Evaluator did not start")
            time.sleep(.01)
        with socket.socket(socket.AF_UNIX) as client:
            client.settimeout(5)
            client.connect(str(sock))
            hello = protocol_client.receive(client)
            assert (hello["dt_s"], hello["end_tick"]) == (1 / 300, 20)
            assert [e["seed"] for e in hello["episodes"]] == list(range(10))
            assert len({e["controller_seed"] for e in hello["episodes"]}) == 10
            pose = {"wrist": 0, "finger": 0}
            protocol_client.send(client, protocol_client.start_request(
                hello, method="fixture", controller={"name": "fixture"}, control_dt_s=1 / 60,
                initial_robot={e["episode_id"]: pose for e in hello["episodes"]}))
            frames = protocol_client.receive(client)
            while not frames["done"]:
                protocol_client.send(client, {"type": "step", "commands": {
                    e["episode_id"]: {"tick": e["tick"], "joint_targets": pose}
                    for e in frames["episodes"] if not e["done"]}})
                frames = protocol_client.receive(client)

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(controller)
        main()
        future.result(timeout=10)
    run = tmp_path / "run"
    info = json.loads((run / "run.json").read_text())
    assert (info["training_seed"], info["num_trajectories"], info["seeds"]) == (42, 10, list(range(10)))
    assert all(e["complete"] for e in info["episodes"].values()) and len(info["episodes"]) == 10
    assert (info["control_ticks"], info["dt_s"]) == (5, 1 / 300)
    assert info["binding"] == {"demo_id": "demo", "robot_id": "robot", "method": "fixture",
                               "controller": {"name": "fixture"}}
    for seed in range(10):
        with np.load(run / f"seed-{seed}" / "physical.npz") as states:
            ticks = np.arange(0, 21, info["record_stride_ticks"])  # 30 Hz grid
            np.testing.assert_array_equal(states["tick"], ticks)
            np.testing.assert_allclose(states["physics_time_s"], ticks / 300)
    assert not sock.exists()


@pytest.mark.parametrize("name", ["missing/s", "s" * 120])
def test_an_unusable_socket_fails_before_the_run_takes_its_name(tmp_path, monkeypatch, physics_backend, task_view,
                                                                name):
    monkeypatch.setattr(episode, "PhysicsBatch", physics_backend)
    monkeypatch.setattr(server, "load_task", lambda path, *, physics_hz=None: (Path(path), task_view()))
    with pytest.raises(OSError, match="Cannot create the evaluation socket"):
        server.serve(tmp_path, "mujoco", [0], tmp_path / "run", tmp_path / name, video_config={"enabled": False})
    assert not (tmp_path / "run").exists()
