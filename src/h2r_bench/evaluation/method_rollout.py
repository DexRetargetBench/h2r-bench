"""Import a method's own-simulator rollout as a self-reported `method-sim` run.

Nothing is simulated here. The package (h2r_io.method_rollout) holds the generalized coordinates of every
physics step of the method's rollout. They are resampled to the recording grid, body poses come from the
task model's forward kinematics, and the bench's initial-pose admission and object-deviation rules are
applied to the result. The written run has the ordinary rollout format, so scoring, summaries and viewers
read it like a physical rollout; `mode: method-sim` and `provenance: self_reported` mark where it came from.
"""

import os
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation, RotationSpline

import h2r_io
from h2r_io import method_rollout as package_format

from ..robots.model import joint_addresses
from h2r_io.arrays import write_arrays
from h2r_io.files import sha256, write_json
from .conditions import METHOD_SIM, method_sim_condition
from .layout import bench_source
from .episode import EXACT_RECORD_ARRAYS, object_base_reference
from .execution_config import check_condition, resolve_initialization, resolve_termination
from .initialization import InitialCollisionError, check_initial_collisions
from .metrics import transform_pose
from .recording import FORMAT
from .specification import load_spec
from .task import load_task

SAME_TIME_S = 1e-9  # A grid time this close to a recorded state takes that state as it is.
# The first state must be the task's object start state; simulators store it in single precision.
INITIAL_TOLERANCE = {"position_m": 1e-4, "rotation_rad": 1e-3, "joint_rad": 1e-3}


def resample(states, times, robot_quaternions=()):
    """States at `times`, which lie inside the recorded span.

    Recorded states are used where a time coincides with one. Other times are interpolated with cubic splines
    through every recorded state (a rotation spline for orientations: object roots and the `robot_quaternions`
    columns of robot_q), so that velocities and accelerations stay continuous for the jerk metrics. Returns the
    states and how they were obtained.
    """
    source = states["time_s"]
    right = np.clip(np.searchsorted(source, times), 1, len(source) - 1)
    nearest = np.where(times - source[right - 1] <= source[right] - times, right - 1, right)
    exact = np.abs(source[nearest] - times) <= SAME_TIME_S
    result = {key: states[key][nearest] for key in ("robot_q", "object_root_poses", "object_q")}
    if not exact.all():
        for key in ("robot_q", "object_q"):
            if result[key].shape[1]:
                result[key][~exact] = CubicSpline(source, states[key])(times[~exact])
        for columns in robot_quaternions:
            spline = RotationSpline(source, Rotation.from_quat(states["robot_q"][:, columns], scalar_first=True))
            result["robot_q"][np.ix_(~exact, np.arange(columns.start, columns.stop))] = spline(
                times[~exact]).as_quat(scalar_first=True)
        poses = states["object_root_poses"]
        result["object_root_poses"][~exact, :, :3] = CubicSpline(source, poses[..., :3])(times[~exact])
        for root in range(poses.shape[1]):
            spline = RotationSpline(source, Rotation.from_quat(poses[:, root, 3:], scalar_first=True))
            result["object_root_poses"][~exact, root, 3:] = spline(times[~exact]).as_quat(scalar_first=True)
    return result, {"method": "cubic_spline", "interpolated_frames": int((~exact).sum()), "frames": len(times),
                    "sample_dt_s": float(np.diff(source).max())}


class Kinematics:
    """Body poses of the task model at given generalized coordinates; no physics is stepped."""

    def __init__(self, task_path, task, hands):
        import mujoco

        self.mujoco, self.task, self.hands = mujoco, task, hands
        self.model = mujoco.MjModel.from_xml_path(str(task_path / task["scene"]))
        self.data = mujoco.MjData(self.model)
        self.start = self.model.key("reference_initial").qpos.copy()
        objects = task["object"]
        self.robot = joint_addresses(self.model, task["semantics"])[0]  # robot_q is the robot's q layout
        self.layout = h2r_io.joint_layout(task["semantics"])
        self.quaternions = [slice(q.start + 3, q.stop) for q, _ in self.layout.values() if q.stop - q.start == 7]
        self.roots = [self._address(root["joint"]) for root in objects["roots"].values()]
        self.joints = [self._address(joint) for joint in objects["joints"].values()]

    def _address(self, joint):
        return int(self.model.joint(joint).qposadr[0])

    def qpos(self, robot_q, roots, object_q):
        q = self.start.copy()
        q[self.robot], q[self.joints] = robot_q, object_q
        for address, pose in zip(self.roots, roots):
            q[address:address + 7] = pose
        return q

    def admit(self, robot_q):
        """The evaluation's check of a proposed robot start pose, with the objects at their start state."""
        initial = self.task["initialization"]
        for name, (columns, _) in self.layout.items():
            joint, value = self.model.joint(name), robot_q[columns.start]
            if columns.stop - columns.start == 1 and joint.limited[0] and not (
                    joint.range[0] - 1e-6 <= value <= joint.range[1] + 1e-6):
                raise ValueError(f"Initial joint outside mechanical range: {name}")
        self.data.qpos[:] = self.qpos(robot_q, initial["object_roots"].values(), list(initial["object_joints"].values()))
        self.mujoco.mj_forward(self.model, self.data)
        check_initial_collisions(self.model, self.data, initial["max_penetration_m"])

    def record(self, states):
        """The arrays a physical rollout records, for states on the recording grid."""
        bodies = {**{f"object_{part}_pose": body for part, body in self.task["object"]["parts"].items()},
                  **{f"wrist_{side}_pose_wxyz": hand["wrist_body"] for side, hand in self.hands.items()}}
        poses = {key: np.empty((len(states["robot_q"]), 7)) for key in bodies}
        for i, q in enumerate(zip(states["robot_q"], states["object_root_poses"], states["object_q"])):
            self.data.qpos[:] = self.qpos(*q)
            self.mujoco.mj_kinematics(self.model, self.data)
            for key, body in bodies.items():
                poses[key][i] = (*self.data.body(body).xpos, *self.data.body(body).xquat)
        for side, hand in self.hands.items():
            key = f"wrist_{side}_pose_wxyz"
            poses[key] = transform_pose(poses[key], hand["wrist_frame_in_body"])
        return {"robot_q": states["robot_q"], "object_q": states["object_q"], **poses}


def check_initial_object(states, task):
    """Reject a rollout that did not start from the task's object state."""
    initial, limit = task["initialization"], INITIAL_TOLERANCE
    for pose, (name, start) in zip(states["object_root_poses"][0], initial["object_roots"].items()):
        angle = (Rotation.from_quat(pose[3:], scalar_first=True)
                 * Rotation.from_quat(start[3:], scalar_first=True).inv()).magnitude()
        if np.linalg.norm(pose[:3] - start[:3]) > limit["position_m"] or angle > limit["rotation_rad"]:
            raise ValueError(f"Object {name} does not start at the task's first reference frame")
    for value, (name, start) in zip(states["object_q"][0], initial["object_joints"].items()):
        if abs(value - start) > limit["joint_rad"]:
            raise ValueError(f"Object joint {name} does not start at the task's first reference frame")


def import_episode(states, verdict, kinematics, ticks, base_reference, deviation_limit, record_dt):
    """Recorded arrays (None without a valid first frame) and the result fields the bench decides."""
    task = kinematics.task
    check_initial_object(states, task)
    last, end = states["time_s"][-1], task["end_tick"] * task["dt_s"]
    if np.diff(states["time_s"]).max() > record_dt + SAME_TIME_S:
        raise ValueError("States are recorded more sparsely than the recording grid; record every physics step")
    if (verdict["ended_at_s"] is None) != (last >= end - SAME_TIME_S):
        raise ValueError("ended_at_s must be set exactly when the states stop before the end of the task")
    try:
        kinematics.admit(states["robot_q"][0])
    except InitialCollisionError as error:
        return None, None, {"reason": "initial_collision", "detail": str(error),
                            "initialization_collision": error.diagnostics}
    except ValueError as error:
        return None, None, {"reason": "invalid_initialization", "detail": str(error)}
    count = int(np.searchsorted(ticks * task["dt_s"], last + SAME_TIME_S, side="right"))
    sampled, resampling = resample(states, ticks[:count] * task["dt_s"], kinematics.quaternions)
    arrays = kinematics.record(sampled)
    result = ({"reason": "target_end", "detail": None} if count == len(ticks) else
              {"reason": "method_terminated", "detail": verdict["reason"]})
    # The bench's own early end, as in a physical rollout: the state that left the reference stays recorded.
    parts = {body: part for part, body in task["object"]["parts"].items()}
    for body, reference in base_reference.items():
        deviation = np.linalg.norm(arrays[f"object_{parts[body]}_pose"][:count, :3] - reference[:count], axis=1)
        beyond = np.flatnonzero(deviation > deviation_limit)
        if beyond.size:
            count = int(beyond[0]) + 1
            result = {"reason": "object_deviation", "detail": f"{body} origin {deviation[beyond[0]]:.3f} m from its "
                                                              f"reference (limit {deviation_limit} m)"}
    arrays = {"tick": ticks[:count], "physics_time_s": ticks[:count] * task["dt_s"],
              **{key: value[:count] for key, value in arrays.items()}}
    return arrays, resampling, result


def import_method_rollout(package, task, spec, output, *, overrides=()):
    """Write `output` as a method-sim run of the task, scored later with the metric spec `spec`.

    The package must declare the required rollout conditions and belong to this task. Episodes become
    seeds 0..N-1. A rollout that broke the protocol is rejected as a whole; a first frame the evaluation
    would not admit, an early end by the method and an object leaving its reference are recorded as
    failed episodes, with the same reasons a physical rollout uses. `overrides` are the condition overrides
    given to declare-evaluation (`physics_hz`, `initialization.*`, `termination.*`; the others do not apply).
    """
    from .declaration import condition_config

    package, output = Path(package).resolve(), Path(output).resolve()
    task_path, spec = load_spec(spec, task)
    config = condition_config(overrides)
    # Ticks are labels on the evaluation clock, which the metric spec must share; the method's own step is in
    # the package.
    task = load_task(task_path, physics_hz=config["physics_hz"])[1]
    initialization = resolve_initialization(config["initialization"])
    task["initialization"] = {**task["initialization"], **initialization}
    termination = resolve_termination(config["termination"])
    stride = check_condition(task, config["record_hz"], spec)
    manifest, episodes = package_format.load_method_rollout(package, h2r_io.load_task(task_path))
    if manifest["conditions"] != package_format.CONDITIONS:
        raise ValueError(f"A method-sim rollout needs the conditions {package_format.CONDITIONS}; "
                         f"the package declares {manifest['conditions']}")
    if manifest["simulator"]["deterministic"] and len(episodes) != 1:
        raise ValueError("A deterministic simulator gives one trajectory")
    kinematics = Kinematics(task_path, task, spec["hands"])
    ticks = np.arange(0, task["end_tick"] + 1, stride)
    limit = termination["object_deviation_m"]
    base_reference = object_base_reference(task, ticks) if limit is not None else {}
    imported = [import_episode(states, entry["verdict"], kinematics, ticks, base_reference, limit, stride * task["dt_s"])
                for states, entry in zip(episodes, manifest["episodes"])]
    output.mkdir(parents=True, exist_ok=False)
    results, details = {}, {}
    for seed, ((arrays, resampling, result), entry) in enumerate(zip(imported, manifest["episodes"])):
        identity = f"seed-{seed}"
        last = int(arrays["tick"][-1]) if arrays is not None else None
        results[identity] = {"episode_id": identity, "seed": seed, **result, "last_valid_tick": last,
                             "last_recorded_tick": last, "ended_tick": last or 0, "end_tick": task["end_tick"],
                             "coverage": 0.0 if last is None else last / task["end_tick"],
                             "complete": result["reason"] == "target_end"}
        details[identity] = {"verdict": entry["verdict"], "resampling": resampling}
        (output / identity).mkdir()
        if arrays is not None:
            write_arrays(output / identity / "physical.npz", arrays, exact=EXACT_RECORD_ARRAYS)
        write_json(output / identity / "result.json", results[identity])
    seeds = list(range(len(episodes)))
    run = {"format": FORMAT, "bench": bench_source(), "task_id": task["task_id"], "task_path": str(task_path),
           "mode": METHOD_SIM, "provenance": "self_reported", "simulator": "method",
           **{key: value for key, value in method_sim_condition(task["dt_s"], initialization, termination).items()
              if key not in ("evaluation_mode", "termination")},
           "dr_enabled": False, "has_nonzero_randomization": False,
           "seeds": seeds, "num_trajectories": len(seeds), "training_seed": manifest["training_seed"],
           "training_backend": manifest["simulator"]["name"], "end_tick": task["end_tick"],
           "record_hz": config["record_hz"], "record_stride_ticks": stride,
           "termination": {**termination, "object_deviation_bodies": list(base_reference)},
           "hands": spec["hands"], "metric_spec_id": spec["spec_id"], "binding": manifest["binding"],
           "method_rollout": {"package": os.path.relpath(package, output),
                              "manifest_sha256": sha256(package / package_format.MANIFEST),
                              "simulator": manifest["simulator"], "conditions": manifest["conditions"],
                              "criteria": manifest["criteria"], "episodes": details},
           "status": "finished", "episodes": results}
    write_json(output / "run.json", run)
    return output
