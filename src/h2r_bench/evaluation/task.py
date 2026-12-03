"""Prepare task packages, and give evaluation its view of one."""

import json
import os
from pathlib import Path
import shutil

import numpy as np

import h2r_io
from h2r_io.task import SCENE, seal_task

from ..robots.assembly import assemble_scene
from .contacts import FULL_COVERAGE, SCHEMA
from .execution_config import resolve_physics_hz


def prepare_task(demo, robot, output, *, embed=True) -> Path:
    """Assemble one demo with one robot into a task package (docs/formats.md).

    A standalone task (`embed`) holds copies of both packages; inside a suite it references
    the suite's shared ones by relative path. The task carries no method or evaluation settings.
    """
    if not (Path(demo) / "demo.json").is_file() and (Path(demo) / "source.json").is_file():
        raise ValueError("A source-only package has no physical scene and cannot become a task; "
                         "preprocess the sequence with a physical profile")
    demo, robot = h2r_io.load_demo(demo), h2r_io.load_robot(robot)
    output = Path(output).resolve()
    if not set(demo.hand_sides) <= set(robot.hands):
        raise ValueError(f"Robot hands {sorted(robot.hands)} must include task.hand_sides {sorted(demo.hand_sides)}")
    readiness = json.loads((demo.path / "readiness.json").read_text())
    if not readiness["ready"]:
        raise ValueError(f"Reference is not ready for tracking: {readiness['reasons']}")
    if output.is_relative_to(demo.path) or output.is_relative_to(robot.path):
        raise ValueError("Task output must be outside its inputs")
    output.mkdir(parents=True, exist_ok=False)
    try:
        if embed:
            shutil.copytree(demo.path, output / "demo")
            shutil.copytree(robot.path, output / "robot")
            references = ("demo", "robot")
        else:
            references = tuple(Path(os.path.relpath(package.path, output)).as_posix() for package in (demo, robot))
        assemble_scene(demo, robot, output, *references)
        seal_task(output, *references)
    except Exception:
        shutil.rmtree(output)
        raise
    return output


def load_task(path, *, physics_hz=None) -> tuple[Path, dict]:
    """The verified task as the evaluator reads it.

    The task fixes the physical model, the reference and the object start state. The physics
    step is the task's nominal one unless the evaluation overrides it with `physics_hz`.
    """
    task = h2r_io.load_task(path)
    resolve_physics_hz(physics_hz)
    dt = task.timestep_s if physics_hz is None else 1 / physics_hz
    end = round(task.duration_s / dt)
    if end < 1 or not np.isclose(end * dt, task.duration_s, rtol=0, atol=1e-12):
        raise ValueError("The reference endpoint must coincide with a physics tick")
    semantics, objects = task.robot.semantics, task.object_binding
    collisions = json.loads((task.demo.path / "collisions.json").read_text())
    return task.path, {
        "task_id": task.task_id, "demo_id": task.demo.demo_id, "robot_id": task.robot.robot_id,
        "dataset": task.dataset, "profile": task.profile, "robot_name": task.robot.name,
        "hand_sides": list(task.hand_sides), "semantics": semantics,
        "scene": SCENE, "demo": str(task.demo.path), "dt_s": dt, "end_tick": end,
        "object": objects, "environment": task.demo.environment,
        "initialization": {"robot": "method_proposal", "velocity": "zero", **task.initial_object_state},
        "observation": {"bodies": [*semantics["body_names"], *objects["parts"].values()],
                        "contacts": True, "contact_schema": SCHEMA, "contact_coverage": FULL_COVERAGE,
                        "quaternion": "wxyz", "body_velocity": "world_at_body_origin"},
        # Preprocessing collision queries, when enabled, cover MuJoCo geometry only.
        "collision_backends": ["mujoco", "mjwarp"] if collisions.get("parameters", {}).get("enabled", True) else None,
    }
