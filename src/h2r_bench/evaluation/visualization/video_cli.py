"""Hydra entry for rendering saved physical states."""

import json
import os
from pathlib import Path
import sys

import hydra
from omegaconf import OmegaConf

from ...config import config_directory
from .video_config import resolve_video_config, validate_appearance_choice


def export(value):
    if set(value) != {"run", "task", "seeds", "output", "video"}:
        raise ValueError("Unknown render-evaluation-video field")
    config = resolve_video_config(value["video"])
    run = Path(value["run"])
    task = Path(value["task"]) if value["task"] is not None else None
    output = Path(value["output"]) if value["output"] is not None else None
    os.environ.setdefault("MUJOCO_GL", "egl")
    from .video import render_videos

    destination = output or run
    try:
        render_videos(run, config, task, value["seeds"], output)
        if not (destination / "video.log").exists():
            (destination / "video.log").write_text(
                f"Completed video export from {run.resolve()}\nSee video.json for timing and provenance.\n")
    except Exception as error:
        status = destination / "video.json"
        if status.exists() and json.loads(status.read_text()).get("status") == "error":
            with (destination / "video.log").open("a") as log:
                log.write(f"{type(error).__name__}: {error}\n")
        raise


def main(arguments):
    @hydra.main(config_path=str(config_directory() / "evaluation"), config_name="render_video", version_base="1.3")
    def run(cfg):
        validate_appearance_choice(cfg.video)
        export(OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True))

    previous = sys.argv
    try:
        sys.argv = [previous[0], *arguments]
        run()
    finally:
        sys.argv = previous
