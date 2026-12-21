"""One local controller connection owns a batch of independent evaluation episodes."""

import os
import math
from pathlib import Path
import socket
import sys
import time

from .episode import Episodes
from .protocol import encode, receive, send
from .task import load_task


def listen(path):
    """Bind the controller socket, readable and writable by this user only; errors name the path."""
    listener = socket.socket(socket.AF_UNIX)
    try:
        listener.bind(str(path))
    except OSError as error:
        listener.close()
        raise OSError(f"Cannot create the evaluation socket {path}: {error.strerror or error} "
                      "(its directory must exist and the path must be shorter than about 100 bytes)") from error
    os.chmod(path, 0o600)
    listener.listen(1)
    return listener


def serve(task_path, simulator, seeds, output, socket_path, *, timeout_s=120.0, spec_path=None,
          training_seed=None, evaluation_config=None, video_config=None, declaration=None):
    """Run one batch of episodes for the controller that connects to `socket_path`.

    `declaration` is the batch's entry for this run, if any: its method, training seed, backend, seeds and
    condition must match, the method when the controller starts, the rest before anything runs.
    """
    from .declaration import check_declared_run
    from .visualization.video_config import resolve_video_config, validate_robot_reference

    if video_config is None and evaluation_config is not None:
        video_config = evaluation_config.get("video")
    video_config = resolve_video_config(video_config)
    path = Path(socket_path)
    if path.exists():
        raise FileExistsError(f"Refusing to replace socket: {path}")
    if not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError("timeout_s must be positive and finite")
    task_path, task = load_task(task_path, physics_hz=(evaluation_config or {}).get("physics_hz"))
    if declaration is not None:
        check_declared_run(declaration, task, evaluation_config, training_seed=training_seed, seeds=seeds)
    if video_config["enabled"]:
        validate_robot_reference(video_config, task)
    spec = None
    if spec_path is not None:
        from .scoring import load_spec
        _, spec = load_spec(spec_path, task_path)
    # Bind first: an unusable socket path fails here, before the run directory takes the name.
    listener = listen(path)
    try:
        batch = Episodes(task_path, task, simulator, seeds, output, metric_spec=spec, training_seed=training_seed,
                         evaluation_config=evaluation_config,
                         method=declaration["method"] if declaration is not None else None)
    except BaseException:
        listener.close()
        path.unlink(missing_ok=True)
        raise
    try:
        # The timeout covers waiting for the controller to connect as well as each exchange.
        listener.settimeout(timeout_s)
        print(f"Evaluation ready: {path}", file=sys.stderr, flush=True)
        connection, _ = listener.accept()
        with connection:
            connection.settimeout(timeout_s)
            send(connection, batch.hello())
            wait_s = 0.0
            while not all(batch.done):
                started = time.monotonic()
                request = receive(connection)
                if batch.started:
                    wait_s += time.monotonic() - started
                else:
                    batch.start_wait_s += time.monotonic() - started
                try:
                    response = batch.step(request, wait_s=wait_s) if batch.started else batch.start(request)
                    wait_s = 0.0  # A rejected request and its retry belong to the same control step.
                except (ValueError, TypeError, KeyError) as error:
                    # A rejected request does not advance any physical world.
                    send(connection, {"type": "error", "message": str(error)})
                    continue
                payload = encode(response)
                batch.log_frames(payload)
                send(connection, payload)
    except ValueError as error:
        batch.fail_remaining("invalid_protocol", str(error))
    except (EOFError, OSError) as error:
        reason = "timeout" if isinstance(error, TimeoutError) else "controller_disconnected"
        batch.fail_remaining(reason, str(error))
    except BaseException as error:
        batch.fail_remaining("runtime_error", str(error))
        raise
    finally:
        listener.close()
        path.unlink(missing_ok=True)
        batch.close()
        if video_config["enabled"]:
            from .visualization.video import automatic_video
            automatic_video(batch.output, video_config)
    return batch.manifest
