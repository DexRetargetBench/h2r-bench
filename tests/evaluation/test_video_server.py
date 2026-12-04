"""Automatic video runs only after the controller socket and physics have closed."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import socket
import time

import pytest

from h2r_bench.evaluation import episode, server
from h2r_bench.evaluation.protocol import receive, send
from h2r_bench.evaluation.visualization import video


@pytest.mark.parametrize("enabled", [True, False])
def test_automatic_video_lifecycle(tmp_path, monkeypatch, enabled, physics_backend, task_view, start_request):
    closed, rendered = [], []
    class CheckedPhysics(physics_backend):
        def close(self):
            closed.append(True)

    monkeypatch.setattr(episode, "PhysicsBatch", CheckedPhysics)
    task = task_view()
    monkeypatch.setattr(server, "load_task", lambda path, **_: (Path(path), task))
    sock, output = tmp_path / "s", tmp_path / "run"

    def render(path, config):
        assert closed and not sock.exists()
        assert (path / "seed-0/physical.npz").is_file()
        rendered.append(path)

    monkeypatch.setattr(video, "automatic_video", render)

    def controller():
        deadline = time.monotonic() + 5
        while not sock.exists():
            if time.monotonic() > deadline:
                raise TimeoutError("Evaluator did not start")
            time.sleep(.01)
        with socket.socket(socket.AF_UNIX) as client:
            client.settimeout(5)
            client.connect(str(sock))
            receive(client)
            pose = {"wrist": 0, "finger": 0}
            send(client, start_request(task, ["seed-0"]))
            frames = receive(client)
            while not frames["done"]:
                send(client, {"type": "step", "commands": {"seed-0": {
                    "tick": frames["episodes"][0]["tick"], "joint_targets": pose}}})
                frames = receive(client)

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(controller)
        server.serve(tmp_path, "mujoco", [0], output, sock,
                     video_config={"enabled": enabled})
        future.result(timeout=5)
    assert rendered == ([output] if enabled else [])
