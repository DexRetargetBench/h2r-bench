import ast
from pathlib import Path
import socket
import struct
import sys

import pytest

from h2r_io import client
from h2r_bench.evaluation import protocol
from h2r_bench.evaluation.protocol import receive, send


def test_framing_rejects_duplicate_keys_non_finite_numbers_and_truncated_streams():
    first, second = socket.socketpair()
    with first, second:
        send(first, {"type": "step", "commands": {"seed-1": {"tick": 4}}})
        assert receive(second)["commands"]["seed-1"]["tick"] == 4
        for payload, match in ((b'{"tick": 0, "tick": 4}', "Duplicate"), (b'{"target": NaN}', "Non-finite"),
                               (b'{"target": Infinity}', "Non-finite"), (b'{"target": 1e999}', "Non-finite")):
            first.sendall(struct.pack("!I", len(payload)) + payload)
            with pytest.raises(ValueError, match=match):
                receive(second)
        first.close()
        with pytest.raises(EOFError):
            receive(second)


def test_server_and_controllers_share_one_dependency_free_implementation():
    assert (protocol.send, protocol.receive, protocol.encode) == (client.send, client.receive, client.encode)
    # A controller may use the module alone: standard library only, in Python 3.10 syntax.
    tree = ast.parse(Path(client.__file__).read_text(), feature_version=(3, 10))
    imported = {alias.name.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
    assert not any(isinstance(node, ast.ImportFrom) for node in ast.walk(tree))
    assert imported <= sys.stdlib_module_names


@pytest.mark.parametrize("period", [1 / 45, 1 / 600, 0, -1 / 30])
def test_client_rejects_a_period_that_is_not_whole_physics_steps(period):
    hello = {"type": "hello", "protocol": client.PROTOCOL, "task_id": "task", "demo_id": "demo", "robot_id": "robot",
             "dt_s": 1 / 300, "end_tick": 30, "episodes": [{"episode_id": "seed-11", "seed": 11, "controller_seed": 5}]}
    with pytest.raises(ValueError, match="whole number"):
        client.control_ticks(hello, period)
    with pytest.raises(ValueError, match="whole number"):
        client.start_request(hello, method="m", controller={}, initial_robot={}, control_dt_s=period)


def test_client_start_request_is_accepted_by_the_server(tmp_path, monkeypatch, physics_backend, task_view):
    from h2r_bench.evaluation import episode

    monkeypatch.setattr(episode, "PhysicsBatch", physics_backend)
    batch = episode.Episodes(tmp_path, task_view(dt_s=1 / 300, end_tick=30), "mujoco", [11, 23], tmp_path / "run")
    try:
        hello = batch.hello()
        request = client.start_request(hello, method="fixture", controller={"checkpoint": "model.pt"},
                                       initial_robot={e["episode_id"]: {"wrist": .1, "finger": .2}
                                                      for e in hello["episodes"]},
                                       control_dt_s=1 / 60, bodies=["top"], contacts=True)
        first, second = socket.socketpair()
        with first, second:
            client.send(first, request)
            frames = batch.start(receive(second))
        assert batch.control_ticks == client.control_ticks(hello, 1 / 60) == 5
        assert batch.manifest["binding"] == request["binding"]
        assert [list(frame["bodies"]) for frame in frames["episodes"]] == [["top"], ["top"]]
    finally:
        batch.close()
