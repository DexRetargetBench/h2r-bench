"""Physical record format, reading and strict replay validation.

Rollouts record the metric-relevant state on a common grid of physics ticks
(`record_stride_ticks`).
"""

import json
from pathlib import Path
from zipfile import BadZipFile
from zlib import error as ZlibError

import h2r_io
from h2r_io.arrays import read_arrays
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .task import load_task


FLOAT32_CLOCK = "float32_sequential_v1"
FORMAT = "h2r-rollout-v3"
# v3 stores the arrays compactly (h2r_io.arrays) and the controller's commands in controls.npz; v2 runs, with
# plain NPZ arrays and events.jsonl, stay readable.
FORMATS = ("h2r-rollout-v2", FORMAT)
RECORD_HZ = 30.0  # Default recording grid; evaluate.yaml sets record_hz for each run.


def grid_stride(task, hz, name="Recording grid"):
    """Physics ticks per sample of a grid that includes tick 0 and the task endpoint."""
    if type(hz) not in (int, float) or not 0 < hz < float("inf"):
        raise ValueError(f"{name} frequency must be positive and finite")
    dt = 1 / hz
    stride = round(dt / task["dt_s"])
    if stride < 1 or not np.isclose(dt, stride * task["dt_s"], atol=1e-12, rtol=0) or task["end_tick"] % stride:
        raise ValueError(f"{name} ({hz} Hz) must include the task endpoint on integer physics ticks")
    return stride


def physics_time_grid(task, clock=None):
    """Expected backend readback; the benchmark clock remains tick * dt.

    MJWarp and MotrixSim accumulate time with one float32 addition per step.
    Reproduce those rounding operations instead of mistaking their accumulated
    error for a reset.
    """
    if clock is None:
        return np.arange(task["end_tick"] + 1) * task["dt_s"]
    if clock != FLOAT32_CLOCK:
        raise ValueError(f"Unsupported physics time clock: {clock}")
    increments = np.full(task["end_tick"] + 1, task["dt_s"], dtype=np.float32)
    increments[0] = 0
    return np.cumsum(increments, dtype=np.float32).astype(float)


def read_record_arrays(path):
    """The arrays of a rollout file, float values as float64 (a v3 file stores them as float32)."""
    return {key: value.astype(np.float64) if value.dtype == np.float32 else value
            for key, value in read_arrays(path).items()}


def read_physical(directory):
    """Read all saved arrays, preserving missing/non-finite values for the scorer.

    An unfinished final JSONL line is not a frame. Contradictory finalized NPZ
    and JSONL records are rejected rather than choosing the better trajectory.
    """
    directory = Path(directory)
    arrays, rows = {}, []
    npz, stream = directory / "physical.npz", directory / "physical.jsonl"
    if stream.is_file():
        with stream.open() as source:
            for index, line in enumerate(source):
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    if not line.endswith("\n"):
                        break
                    raise ValueError(f"Invalid physical record at line {index + 1}") from None
                if not isinstance(row, dict):
                    raise ValueError(f"Physical record at line {index + 1} must be an object")
                rows.append(row)
        for key in set().union(*(r.keys() for r in rows)):
            sample = next(r[key] for r in rows if key in r)
            arrays[key] = np.asarray([r.get(key, np.full(np.shape(sample), np.nan)) for r in rows])
    if npz.is_file():
        try:
            saved = read_record_arrays(npz)
        except (BadZipFile, EOFError, ZlibError) as error:
            raise ValueError(f"Invalid physical NPZ: {error}") from error
        if rows:
            if set(saved) != set(arrays) or any(
                    not np.array_equal(saved[k], arrays[k], equal_nan=True) for k in saved):
                raise ValueError("NPZ and JSONL physical recordings disagree")
        elif stream.is_file() and saved.get("tick", np.array([])).size:
            raise ValueError("NPZ and JSONL physical recordings disagree")
        return saved, "Finalized NPZ"
    return arrays, "JSONL prefix"


class Recording:
    """A fixed task and a snapshot of one evaluation run, including failed seeds."""

    def __init__(self, run_path, task_path=None):
        self.path = Path(run_path).resolve()
        self.run = json.loads((self.path / "run.json").read_text())
        if self.run["format"] not in FORMATS:
            raise ValueError("Unsupported evaluation recording")
        self.stride = self.run["record_stride_ticks"]
        self.frame_hz = self.run["record_hz"]  # Videos play the recording grid.
        path = Path(task_path) if task_path is not None else self.path / self.run["task_path"]
        if not (path / "task.json").is_file():
            raise FileNotFoundError(f"Task unavailable at {path}; pass its local path as the task option")
        self.task_path, task = load_task(path)
        if self.run["task_id"] != task["task_id"]:
            raise ValueError("Recording and task identities differ")
        # The run owns its clock: an evaluation may override the task's nominal physics step.
        self.task = {**task, "dt_s": self.run["dt_s"], "end_tick": self.run["end_tick"]}
        self.seeds = self.run["seeds"]
        if not self.seeds or any(type(seed) is not int or seed < 0 for seed in self.seeds):
            raise ValueError("Recording must contain nonnegative integer seeds")
        self.parts = list(self.task["object"]["parts"])
        demo = Path(self.task["demo"])
        self.reference_info = json.loads((demo / "reference.json").read_text())
        with np.load(demo / "reference.npz", allow_pickle=False) as data:
            self.reference = {key: data[key] for key in data.files}
        with np.load(demo / "sampling.npz", allow_pickle=False) as data:
            # Each reference frame blends two neighbouring source frames.
            self.source_frames = data["source_frame_left"] + data["source_weight"] * (
                data["source_frame_right"] - data["source_frame_left"])
        order = self.reference_info["object_geometry"]["part_order"]
        self.part_columns = {part: order.index(part) for part in self.parts}
        self.rotations = {part: Slerp(self.reference["time_s"], Rotation.from_quat(
            self.reference["part_quat_wxyz"][:, column], scalar_first=True))
            for part, column in self.part_columns.items()}

    def load_seed(self, seed):
        if seed not in self.seeds:
            raise ValueError(f"Seed {seed} is not in this recording")
        identity = f"seed-{seed}"
        directory = self.path / identity
        result_path = directory / "result.json"
        result = (json.loads(result_path.read_text()) if result_path.is_file()
                  else self.run["episodes"].get(identity))
        layout = h2r_io.joint_layout(self.task["semantics"])
        widths = {"robot_q": sum(q.stop - q.start for q, _ in layout.values()),  # the robot's q layout
                  **{f"object_{part}_pose": 7 for part in self.parts}}
        raw, source = read_physical(directory)
        arrays = {"tick": raw.get("tick", np.array([], dtype=int)),
                  **{key: raw.get(key, np.empty((0, width))) for key, width in widths.items()}}
        ticks = arrays["tick"]
        count = len(ticks)
        if (ticks.shape != (count,) or (count and (not np.issubdtype(ticks.dtype, np.integer)
                or not np.array_equal(ticks, np.arange(count) * self.stride)
                or ticks[-1] > self.task["end_tick"]))):
            raise ValueError("Physical ticks must be a prefix of the recording grid")
        for key, width in widths.items():
            if arrays[key].shape != (count, width) or not np.isfinite(arrays[key]).all():
                raise ValueError(f"Invalid physical array: {key}")
        for part in self.parts:
            norms = np.linalg.norm(arrays[f"object_{part}_pose"][:, 3:], axis=1)
            if not np.allclose(norms, 1, rtol=0, atol=1e-4):
                raise ValueError(f"Invalid recorded body quaternion: {part}")
        arrays["time_s"] = ticks * self.task["dt_s"]
        if result and result["last_recorded_tick"] != (int(ticks[-1]) if count else None):
            raise ValueError("Episode result differs from its physical recording")
        return arrays, result, source

    def sample_reference(self, time_s):
        """Interpolate display references at the recorded physical time."""
        arrays = self.reference
        times = arrays["time_s"]
        t = float(np.clip(time_s, times[0], times[-1]))
        right = min(int(np.searchsorted(times, t, side="right")), len(times) - 1)
        left = max(0, right - 1)
        alpha = (t - times[left]) / (times[right] - times[left])

        def linear(values):
            return values[left] * (1 - alpha) + values[right] * alpha

        parts = {part: (linear(arrays["part_pos_m"][:, column]),
                        self.rotations[part](t).as_quat(scalar_first=True))
                 for part, column in self.part_columns.items()}
        hands = {side: linear(arrays[f"{side}_vertices_m"]) for side in self.task["hand_sides"]}
        return parts, hands, float(np.interp(t, times, self.source_frames))
