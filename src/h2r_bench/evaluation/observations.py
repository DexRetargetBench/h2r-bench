"""Noisy/delayed generalized observations and their consistent body kinematics."""

from collections import deque

import numpy as np
from scipy.spatial.transform import Rotation

from h2r_io.robot import POSE_UNIT

from ..robots.model import joint_addresses
from .randomization import active
from .backends.physics_randomization import joint_groups


def _multiply(a, b):
    w1, v1, w2, v2 = a[0], a[1:], b[0], b[1:]
    return np.r_[w1 * w2 - v1 @ v2, w1 * v2 + w2 * v1 + np.cross(v1, v2)]


def interpolate_quaternion(a, b, fraction):
    """SciPy Slerp in closed form (wxyz): a * exp(fraction * log(a^-1 b)), shortest arc.

    Keeps SciPy's sign convention (the result follows ``a``) without building a
    Rotation/Slerp object for every lagged sample.
    """
    a = np.asarray(a, dtype=float) / np.linalg.norm(a)
    b = np.asarray(b, dtype=float) / np.linalg.norm(b)
    relative = _multiply(a * [1, -1, -1, -1], b)
    if relative[0] < 0:
        relative = -relative
    norm = np.linalg.norm(relative[1:])
    angle = 2 * np.arctan2(norm, relative[0])
    axis = relative[1:] / norm if norm > 0 else np.zeros(3)
    half = 0.5 * fraction * angle
    return _multiply(a, np.r_[np.cos(half), np.sin(half) * axis])


class Observations:
    def __init__(self, physics, sample, env_index):
        import mujoco

        self.physics, self.sample, self.env_index = physics, sample, env_index
        self.model = physics.model if physics.effective_models is None else physics.effective_models[env_index]
        self.data = mujoco.MjData(self.model)
        self.lags = sample.observation_lags()
        self.history = deque()
        self.cached_tick, self.cached = None, None
        self.qgroups, self.vgroups = {}, {}
        groups = joint_groups(physics.task)
        semantics = physics.task["semantics"]
        for group in ("hand", "wrist"):
            selected = {**semantics, "joint_names": [], "joint_units": []}
            for name, unit in zip(semantics["joint_names"], semantics["joint_units"]):
                if groups[name] == group:
                    selected["joint_names"].append(name)
                    selected["joint_units"].append(unit)
            self.qgroups[group], self.vgroups[group] = joint_addresses(self.model, selected)
        robot_q = set(physics.q_indices)
        robot_v = set(physics.dq_indices)
        self.qgroups["object"] = [i for i in range(self.model.nq) if i not in robot_q]
        self.vgroups["object"] = [i for i in range(self.model.nv) if i not in robot_v]
        self.roots = {name: int(self.model.joint(root["joint"]).qposadr[0])
                      for name, root in physics.task["object"]["roots"].items()}
        # Delayed observations interpolate every free-joint orientation (object roots and pose joints) on the sphere.
        self.quaternions = [*self.roots.values(), *(int(self.model.joint(name).qposadr[0]) for name, unit in
                                                     zip(semantics["joint_names"], semantics["joint_units"])
                                                     if unit == POSE_UNIT)]
        self.hand = [(int(self.model.joint(name).qposadr[0]), name) for name in physics.names if groups[name] == "hand"]
        self.object_joints = [(name, int(self.model.joint(name).qposadr[0]))
                              for name in physics.task["object"]["joints"].values()]
        self.bias = None
        if active(sample.dr, "observation_bias"):
            t = sample.terms["observation_bias"]
            fingers = [(index, sample.bias("finger", name, t["finger_joint_half_range_rad"]))
                       for index, name in self.hand]
            roots = []
            for name, index in self.roots.items():
                position = sample.bias("position", name, t["object_position_half_range_m"], 3)
                angle = sample.bias("orientation", name, t["object_orientation_half_range_rad"])
                rotation = Rotation.from_rotvec(sample.bias_axis(name) * angle)
                roots.append((index, position, rotation))
            joints = [(index, sample.bias("joint", name, t["object_joint_half_range_rad"]))
                      for name, index in self.object_joints]
            self.bias = fingers, roots, joints

    def _bias(self, q):
        """Episode-constant offsets: object pose and joints, and finger encoder zeros (see Samples.encoder_bias)."""
        if self.bias is None:
            return q
        fingers, roots, joints = self.bias
        for index, offset in fingers:
            q[index] += offset
        for index, position, bias_rotation in roots:
            q[index:index + 3] += position
            rotation = bias_rotation * Rotation.from_quat(q[index + np.array([4, 5, 6, 3])])
            q[index + 3:index + 7] = rotation.as_quat()[[3, 0, 1, 2]]
        for index, offset in joints:
            q[index] += offset
        return q

    def _noise(self, q, tick):
        if not active(self.sample.dr, "observation_noise"):
            return q
        t = self.sample.terms["observation_noise"]

        def noise(half, field, name, size=None):
            return self.sample.uniform([-half, half], "observation_noise", field, name, tick, size=size)

        for index, name in self.hand:
            q[index] += noise(t["finger_joint_half_range_rad"], "finger", name)
        for name, index in self.roots.items():
            q[index:index + 3] += noise(t["object_position_half_range_m"], "position", name, 3)
            axis = self.sample.rng("observation_noise", "axis", name, tick).normal(size=3)
            axis /= np.linalg.norm(axis)
            angle = noise(t["object_orientation_half_range_rad"], "orientation", name)
            rotation = Rotation.from_rotvec(axis * angle) * Rotation.from_quat(q[index + np.array([4, 5, 6, 3])])
            q[index + 3:index + 7] = rotation.as_quat()[[3, 0, 1, 2]]
        for name, index in self.object_joints:
            q[index] += noise(t["object_joint_half_range_rad"], "joint", name)
        return q

    def _at(self, time_s):
        if time_s <= self.history[0][0]:
            return self.history[0][1:]
        for left, right in zip(self.history, list(self.history)[1:]):
            if left[0] <= time_s <= right[0]:
                fraction = (time_s - left[0]) / (right[0] - left[0])
                q = left[1] + fraction * (right[1] - left[1])
                v = left[2] + fraction * (right[2] - left[2])
                for index in self.quaternions:
                    q[index + 3:index + 7] = interpolate_quaternion(left[1][index + 3:index + 7], right[1][index + 3:index + 7], fraction)
                return q, v
        return self.history[-1][1:]

    def frame(self, frame):
        import mujoco

        tick = frame["tick"]
        if tick == self.cached_tick:
            return self.cached
        q = self._bias(self._noise(self.physics.qpos[self.env_index].copy(), tick))
        v = self.physics.qvel[self.env_index].copy()
        now = frame["time_s"]
        self.history.append((now, q.copy(), v.copy()))
        for group, lag in self.lags.items():
            delayed_q, delayed_v = self._at(now - lag)
            q[self.qgroups[group]] = delayed_q[self.qgroups[group]]
            v[self.vgroups[group]] = delayed_v[self.vgroups[group]]
        while len(self.history) > 2 and self.history[1][0] < now - max(self.lags.values()):
            self.history.popleft()
        data, model = self.data, self.model
        data.qpos[:], data.qvel[:] = q, v
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        mujoco.mj_comVel(model, data)
        # Frames are encoded, never mutated: replace fields instead of deep copying records.
        result = {**frame, "bodies": dict(frame["bodies"])}
        result["robot_q"] = q[self.physics.q_indices].tolist()
        result["robot_dq"] = v[self.physics.dq_indices].tolist()
        result["object_q"] = q[self.physics.object_indices].tolist()
        result["object_dq"] = v[self.physics.object_vel_indices].tolist()
        for name in frame["bodies"]:
            body = model.body(name).id
            velocity = np.empty(6)
            mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_XBODY, body, velocity, 0)
            result["bodies"][name] = np.r_[data.xpos[body], data.xquat[body], velocity[3:], velocity[:3]].tolist()
        self.cached_tick, self.cached = tick, result
        return result
