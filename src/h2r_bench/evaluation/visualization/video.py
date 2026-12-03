"""Render evaluator-owned physical records in an isolated, headless process."""

import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
from omegaconf import OmegaConf

from h2r_io.files import sha256, write_json
from ..recording import Recording
from .video_config import resolve_video_config, validate_robot_reference
from .video_scene import VideoScene, fit_camera  # noqa: F401 (public video helper)


def frame_indices(ticks, dt_s, fps):
    """Recorded frames at the video clock, without stretching a failure prefix.

    Each video frame shows the latest recorded state at or before its time; the
    final recorded state is always included.
    """
    ticks = np.asarray(ticks)
    times = np.arange(int(math.floor(ticks[-1] * dt_s * fps + 1e-9)) + 1) / fps
    indices = np.searchsorted(ticks, np.floor(times / dt_s + 1e-9), side="right") - 1
    if indices[-1] != len(ticks) - 1:
        indices = np.append(indices, len(ticks) - 1)
    return indices


def render_videos(run, config=None, task_path=None, seeds=None, output=None):
    """Write one MP4 and a timing/result sidecar per seed, retaining failure prefixes.

    A run's own video attachment can later gain more seeds under the identical configuration;
    existing videos are never overwritten.
    """
    import mujoco

    started = time.monotonic()
    config = resolve_video_config(config)
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("Evaluation video requires system ffmpeg")
    recording = Recording(run, task_path)
    validate_robot_reference(config, recording.task)
    seeds = recording.seeds if seeds is None else seeds
    if (not seeds or any(type(seed) is not int or seed not in recording.seeds for seed in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError("Video seeds must be distinct recorded seeds")
    destination_root = Path(output).resolve() if output is not None else recording.path
    if destination_root.is_relative_to(recording.task_path):
        raise ValueError("Video output cannot be inside the sealed task")
    if output is not None:
        destination_root.mkdir(parents=True, exist_ok=False)
    previous = None
    if (destination_root / "video.json").exists():
        previous = json.loads((destination_root / "video.json").read_text())
        _check_extension(previous, config, recording, destination_root)
    for seed in seeds:
        if (destination_root / f"seed-{seed}/video.mp4").exists() or f"seed-{seed}" in (previous or {}).get("episodes", {}):
            raise FileExistsError(f"Video already exists for seed {seed}")
    source_files = [recording.path / "run.json"]
    for seed in seeds:
        source_files.extend(p for name in ("physical.npz", "physical.jsonl", "result.json")
                            if (p := recording.path / f"seed-{seed}" / name).is_file())
    input_hashes = {str(p.relative_to(recording.path)): sha256(p) for p in source_files}
    fps = recording.frame_hz
    summary = {"status": "rendering", "config": config, "fps": fps,
               "renderer": f"mujoco {mujoco.__version__}", "episodes": dict((previous or {}).get("episodes", {})),
               "source": {"run": str(recording.path), "task": str(recording.task_path),
                          "task_id": recording.task["task_id"],
                          "files": {**(previous or {}).get("source", {}).get("files", {}), **input_hashes},
                          "simulator": recording.run["simulator"],
                          "binding": recording.run.get("binding"),
                          "training_seed": recording.run.get("training_seed")}}
    OmegaConf.save(OmegaConf.create(config), destination_root / "resolved_video.yaml")
    write_json(destination_root / "video.json", summary)
    try:
        return _render(recording, config, seeds, destination_root, ffmpeg, fps, summary, started)
    except BaseException as error:
        summary.update(status="error", detail=str(error), elapsed_s=time.monotonic() - started)
        write_json(destination_root / "video.json", summary)
        raise


def _check_extension(previous, config, recording, destination):
    """Only a complete set rendered with the same settings from the same run can gain seeds."""
    if previous.get("status") != "complete":
        raise FileExistsError(f"Existing video output is not complete ({previous.get('status')}); "
                              f"render into a new output directory: {destination}")
    if previous.get("config") != config:
        raise FileExistsError("Existing videos use a different video configuration; "
                              f"render into a new output directory: {destination}")
    robot = previous.get("appearance", {}).get("robot", {})
    if (robot.get("mode") == "sharpa" and robot.get("visual_geoms", {}).get("pad")
            and robot.get("pad_appearance") != "source"):
        raise FileExistsError("Existing videos use different Sharpa pad materials; "
                              f"render into a new output directory: {destination}")
    source = previous.get("source", {})
    if (source.get("task_id") != recording.task["task_id"]
            or source.get("files", {}).get("run.json") != sha256(recording.path / "run.json")):
        raise ValueError(f"Existing videos were rendered from a different run: {destination}")


def _render(recording, config, seeds, output, ffmpeg, fps, summary, started):
    import mujoco

    scene = VideoScene(recording, config, output)
    summary.update(camera=scene.camera_config, appearance=scene.appearance, references=scene.overlays.provenance,
                   initialization_s=time.monotonic() - started)
    with mujoco.Renderer(scene.model, height=config["height"], width=config["width"],
                         max_geom=max(10000, scene.model.ngeom * 2)) as renderer:
        for seed in seeds:
            arrays, result, _ = recording.load_seed(seed)
            identity = f"seed-{seed}"
            if not len(arrays["tick"]):
                summary["episodes"][identity] = {"status": "no_physical_frames", "result": result}
                continue
            directory = output / identity
            directory.mkdir(exist_ok=True)
            destination, temporary = directory / "video.mp4", directory / "video.partial.mp4"
            if destination.exists():
                raise FileExistsError(f"Refusing to overwrite {destination}")
            indices = frame_indices(arrays["tick"], recording.task["dt_s"], fps)
            hold = round(config["terminal_hold_s"] * fps)
            command = [ffmpeg, "-nostdin", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                       "-s", f"{config['width']}x{config['height']}", "-r", str(fps), "-i", "pipe:0",
                       "-an", "-c:v", "libx264", "-threads", "2", "-pix_fmt", "yuv420p",
                       "-crf", "18", "-movflags", "+faststart", str(temporary)]
            try:
                with (directory / "video-ffmpeg.log").open("w") as log:
                    process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=log)
                    try:
                        for index in indices:
                            frame = scene.render(renderer, arrays, int(index)).tobytes()
                            process.stdin.write(frame)
                        for _ in range(hold):
                            process.stdin.write(frame)
                        process.stdin.close()
                        if process.wait() != 0:
                            raise RuntimeError(f"FFmpeg failed; see {directory / 'video-ffmpeg.log'}")
                    finally:
                        if process.poll() is None:
                            process.kill()
                            process.wait()
                        process.stdin.close()
                temporary.replace(destination)
            finally:
                temporary.unlink(missing_ok=True)
            info = {"status": "complete", "path": f"{identity}/video.mp4", "fps": fps,
                    "physical_ticks": arrays["tick"][indices].tolist(),
                    "physical_time_s": arrays["time_s"][indices].tolist(),
                    "terminal_hold_frames": hold, "encoded_frames": len(indices) + hold,
                    "camera": scene.camera_config, "renderer": summary["renderer"], "result": result}
            write_json(directory / "video.json", info)
            summary["episodes"][identity] = info
            print(f"Evaluation video: {destination}", flush=True)
    scene.overlays.verify_sources()
    for name, digest in summary["source"]["files"].items():
        if sha256(recording.path / name) != digest:
            raise ValueError(f"Physical recording changed during rendering: {name}")
    summary.update(status="complete", elapsed_s=time.monotonic() - started)
    write_json(output / "video.json", summary)
    return summary


def automatic_video(output, config=None):
    """Rendering errors are visible diagnostics; they cannot change physical results."""
    output = Path(output)
    # Automatic runs are new; keep rendering settings separate from physical provenance.
    config_path = output / "video-request.yaml"
    environment = dict(os.environ)
    environment.setdefault("MUJOCO_GL", "egl")
    print(f"Rendering evaluation videos: {output} (progress: video.log)", file=sys.stderr, flush=True)
    try:
        OmegaConf.save(OmegaConf.create(config or {}), config_path)
        with (output / "video.log").open("w") as log:
            result = subprocess.run([sys.executable, "-m", __name__, str(output), str(config_path)],
                                    env=environment, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f"Video renderer exited with {result.returncode}; see {output / 'video.log'}")
        print(f"Evaluation videos: {output}/seed-*/video.mp4", file=sys.stderr, flush=True)
    except Exception as error:
        print(f"Evaluation video failed: {error}", file=sys.stderr, flush=True)
        try:
            status = output / "video.json"
            previous = json.loads(status.read_text()) if status.exists() else {}
            if previous.get("status") != "error":
                write_json(status, {**previous, "status": "error", "detail": str(error)})
        except (OSError, ValueError) as metadata_error:
            print(f"Cannot save video failure: {metadata_error}", file=sys.stderr, flush=True)


if __name__ == "__main__":  # The isolated process started by automatic_video.
    run, request = sys.argv[1:]
    render_videos(run, OmegaConf.to_container(OmegaConf.load(request)))
