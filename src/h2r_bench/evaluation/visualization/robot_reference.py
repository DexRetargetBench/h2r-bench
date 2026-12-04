"""Read a method's robot-reference file (`h2r-robot-reference-v2`) as named joint arrays.

The format is method-neutral: any method can export its IK/retargeting trajectory to it, and the
bench reads it without that method's runtime. A reference directory contains:

    manifest.json
      format          "h2r-robot-reference-v2"
      task            {demo_id, robot_id} of the bound task
      frame           "benchmark_world"
      trajectory      {path: "<file>.npz" relative to the manifest, sha256}
      timestamps      array key: strictly increasing physical seconds from 0, covering the task
      components      {left_hand|right_hand: {q, joint_names, joint_units, validity (key or null)}};
                      q holds the component's joints in the robot's q layout (a pose_wxyz joint takes seven
                      columns, its world pose x, y, z, qw, qx, qy, qz)
      provenance      free-form method record (e.g. method, reference_id, retargeter)
    <file>.npz        the arrays named above
"""

import json
from pathlib import Path

import h2r_io
import numpy as np

from h2r_io.files import member as file_in_bundle, sha256
from h2r_io.robot import WIDTHS

from ..observations import interpolate_quaternion

FORMAT = "h2r-robot-reference-v2"


class RobotReference:
    def __init__(self, path, task, sides):
        try:
            self._load(path, task, sides)
        except (KeyError, TypeError, AttributeError) as error:
            raise ValueError(f"Malformed robot reference manifest ({FORMAT}): {error!r}") from error

    def _load(self, path, task, sides):
        if path is None:
            raise ValueError("Robot hand reference requires video.references.robot_hand.path")
        path = Path(path).expanduser().resolve()
        if path.is_dir():
            path /= "manifest.json"
        manifest = json.loads(path.read_text())
        if not isinstance(manifest, dict) or manifest.get("format") != FORMAT:
            raise ValueError(f"Unsupported robot reference; expected {FORMAT}: {path}")
        self.files = {str(path): sha256(path)}
        binding = manifest["task"]
        if (binding["demo_id"] != task["demo_id"] or binding["robot_id"] != task["robot_id"]
                or manifest["frame"] != "benchmark_world"):
            raise ValueError("Robot reference differs from the task's demo, robot or world frame")
        trajectory = file_in_bundle(path.parent, manifest["trajectory"]["path"])
        digest = manifest["trajectory"]["sha256"]
        if sha256(trajectory) != digest:
            raise ValueError("Robot reference trajectory hash changed")
        self.files[str(trajectory)] = digest
        with np.load(trajectory, allow_pickle=False) as saved:
            arrays = {k: saved[k] for k in saved.files}
        self.times = arrays[manifest["timestamps"]]
        end = task["end_tick"] * task["dt_s"]
        if (self.times.ndim != 1 or len(self.times) < 2 or not np.isfinite(self.times).all()
                or np.any(np.diff(self.times) <= 0) or self.times[0] > 1e-9 or self.times[-1] < end - 1e-9):
            raise ValueError("Robot reference timestamps must cover the task clock without extrapolation")
        names, units, values = [], [], []
        self.components, self.validity = {}, {}
        for component, info in manifest["components"].items():
            if component not in ("left_hand", "right_hand"):
                raise ValueError(f"Unsupported robot reference component: {component}")
            side = component.removesuffix("_hand")
            q = arrays[info["q"]]
            joints = info["joint_names"]
            width = sum(WIDTHS.get(unit, (1, 1))[0] for unit in info["joint_units"])
            if (not joints or len(info["joint_units"]) != len(joints) or q.shape != (len(self.times), width)
                    or not np.isfinite(q).all()):
                raise ValueError(f"Invalid robot reference joints: {component}")
            valid = arrays[info["validity"]] if info.get("validity") is not None else np.ones(len(self.times), bool)
            if valid.shape != self.times.shape or valid.dtype != np.bool_:
                raise ValueError(f"Invalid robot reference validity: {component}")
            self.components[side], self.validity[side] = joints, valid
            names.extend(joints)
            units.extend(info["joint_units"])
            values.append(q)
        self.names = task["semantics"]["joint_names"]
        if (len(set(names)) != len(names) or set(names) != set(self.names)
                or any(side not in self.components for side in sides)):
            raise ValueError("Robot reference must match the task joints and requested hand sides")
        if [units[names.index(name)] for name in self.names] != task["semantics"]["joint_units"]:
            raise ValueError("Robot reference joint units differ from the task")
        # The stored columns of each joint, then the task's q layout in joint order.
        stored = h2r_io.joint_layout({"joint_names": names, "joint_units": units})
        self.q = np.concatenate(values, axis=1)[:, np.concatenate([np.arange(stored[name][0].start, stored[name][0].stop)
                                                                   for name in self.names])]
        layout = h2r_io.joint_layout(task["semantics"])
        self.quaternions = [slice(q.start + 3, q.stop) for q, _ in layout.values() if q.stop - q.start == 7]
        for columns in self.quaternions:
            if not np.allclose(np.linalg.norm(self.q[:, columns], axis=1), 1, rtol=0, atol=1e-4):
                raise ValueError("Robot reference pose quaternions must have unit length")
        self.sides = sides
        self.provenance = {"kind": "method_ik", "format": FORMAT, "path": str(path), "files": self.files,
                           "method": manifest.get("provenance", {}),
                           "time_range_s": [float(self.times[0]), float(self.times[-1])],
                           "sampling": "linear named scalar joints and positions, spherical pose orientations, "
                                       "at physical time"}

    def sample(self, time_s):
        if time_s < self.times[0] - 1e-9 or time_s > self.times[-1] + 1e-9:
            raise ValueError("Robot reference cannot extrapolate outside its recorded time")
        t = np.clip(time_s, self.times[0], self.times[-1])
        right = min(int(np.searchsorted(self.times, t, side="left")), len(self.times) - 1)
        left = max(0, right - 1)
        if abs(self.times[right] - t) < 1e-9:
            left = right
        for side in self.sides:
            if not (self.validity[side][left] and self.validity[side][right]):
                raise ValueError(f"Invalid {side} robot reference at {time_s:g} s")
        if left == right:
            return self.q[left]
        alpha = (t - self.times[left]) / (self.times[right] - self.times[left])
        q = (1 - alpha) * self.q[left] + alpha * self.q[right]
        for columns in self.quaternions:
            q[columns] = interpolate_quaternion(self.q[left, columns], self.q[right, columns], alpha)
        return q
