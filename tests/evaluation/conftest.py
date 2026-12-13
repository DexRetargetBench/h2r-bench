"""Shared synthetic tasks, recordings and a deterministic backend for evaluation tests."""

import json

import numpy as np
import pytest

import h2r_io.demo
import h2r_io.robot
import h2r_io.task
from h2r_bench.evaluation.contacts import FULL_COVERAGE, SCHEMA
from h2r_io.files import write_json


class FakePhysics:
    """The PhysicsBatch interface Episodes uses, on a kinematic two-joint robot without contacts or DR."""

    names = ["wrist", "finger"]
    bodies = ["bottom", "top"]
    ctrl_range = np.array([[-1, 1], [-1, 1]])
    ctrl_limited = np.array([False, True])
    q_indices = np.array([0, 1])  # default_qpos holds only the robot.
    versions = {}
    compiled = {}
    contacts = None
    finger_forces = None
    disturbance = None
    samples = None

    def __init__(self, path, task, simulator, count, output, **options):
        self.count, self.steps = count, 0
        self.contact_reads = []  # Ticks whose snapshot decoded contacts.
        self.snapshots = []
        self.task = task
        self.dt = task["dt_s"]
        self.q = np.zeros((count, 2))
        self.force_events = [[] for _ in range(count)]

    def targets(self, value):
        return self.normalized_targets(self.target_input(value))

    def target_input(self, value):
        if set(value) != set(self.names):
            raise ValueError("Wrong joint set")
        return np.array([value[n] for n in self.names], dtype=float).astype(np.float32).astype(float)

    def normalized_targets(self, values):
        return np.array(values, dtype=float)

    def initialization(self, value, env_index=0):
        return self.targets(value)

    def configure_disturbance(self, samples, disturbance, hold_ticks):
        """The kinematic fake has no free objects to push; real worlds are tested in test_randomization."""

    def apply_forces(self, tick, done):
        pass

    def default_qpos(self):
        return np.zeros(2)

    def initialize(self, q):
        self.q = np.asarray(q)

    def effective_targets(self, targets):
        return np.where(self.ctrl_limited, np.clip(targets, -1, 1), targets)

    def step(self, targets):
        self.steps += 1
        self.q = self.q + self.effective_targets(targets) * 0.01

    def snapshot(self, *, bodies=(), forces=False, contacts=False):
        self.snapshots.append({"tick": self.steps, "bodies": tuple(bodies), "forces": forces, "contacts": contacts})
        if contacts:
            self.contact_reads.append(self.steps)
        state = {"robot_q": self.q.copy(), "robot_dq": np.zeros_like(self.q),
                 "physics_time_s": np.full(self.count, self.steps * self.dt),
                 "object_q": np.zeros((self.count, 1)), "object_dq": np.zeros((self.count, 1)),
                 "bodies": {name: np.tile([0., 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0], (self.count, 1))
                            for name in bodies}}
        if forces:
            state["actuator_force"] = np.ones_like(self.q)
        if contacts:
            state["contacts"] = [[] for _ in range(self.count)]
        return state

    def close(self):
        pass


@pytest.fixture
def physics_backend():
    return FakePhysics


@pytest.fixture
def task_view(tmp_path):
    """The evaluator's view of a task (evaluation.task.load_task) for the fake backend; no files behind it.

    The fake backend observes only the two object bodies, so the view declares no robot hands.
    """
    def make(**overrides):
        view = {"task_id": "task", "demo_id": "demo", "robot_id": "robot", "dataset": "fixture", "profile": "clip",
                "robot_name": "fixture", "hand_sides": ["right"],
                "semantics": {"arm": "fixture", "hand": "fixture", "joint_names": ["wrist", "finger"], "joint_units": ["m", "rad"],
                              "joint_groups": {"body": {"joints": ["wrist", "finger"], "control": "position"}},
                              "body_names": [], "hands": {}},
                "scene": "scene.xml", "demo": str(tmp_path / "demo"), "dt_s": 1 / 120, "end_tick": 8,
                "object": {"roots": {"bottom": {"body": "bottom", "joint": "bottom_free"}},
                           "parts": {"bottom": "bottom", "top": "top"}, "scoring_parts": ["bottom", "top"],
                           "surface_geoms": {"bottom": ["bottom_visual"], "top": ["top_visual"]},
                           "joints": {}, "reference_joint_keys": {}},
                "environment": {},
                "initialization": {"robot": "method_proposal", "velocity": "zero",
                                   "object_roots": {"bottom": [0, 0, 0, 1, 0, 0, 0]}, "object_joints": {}},
                "observation": {"bodies": ["bottom", "top"], "contacts": True, "contact_schema": SCHEMA,
                                "contact_coverage": FULL_COVERAGE, "quaternion": "wxyz",
                                "body_velocity": "world_at_body_origin"}}
        return {**view, **overrides}
    return make


@pytest.fixture
def start_request():
    """Build a valid start request for the fake backend's two joints."""
    return _start_request


def _start_request(task, ids, *, control_dt_s=1 / 30, bodies=(), contacts=False, pose=None):
    pose = {"wrist": 0, "finger": 0} if pose is None else pose
    return {"type": "start", "task_id": task["task_id"],
            "binding": {"demo_id": task["demo_id"], "robot_id": task["robot_id"],
                        "method": "fixture", "controller": "fixture"},
            "requirements": {"bodies": list(bodies), "contacts": contacts, "control_dt_s": control_dt_s},
            "initial_robot": {identity: pose for identity in ids}}


def write_task(root, *, scene, objects, part_order, arrays, semantics, timestep_s, reference_hz=30.,
               sides=("left", "right"), scoring_parts=None, source_frames=None, compiled=None, profile="clip"):
    """Seal a synthetic standalone task at `root`, as evaluation.task.load_task reads it.

    `scene` is the assembled MJCF, `objects` the demo's interaction objects and `arrays` its object
    reference (time_s, part_pos_m, part_quat_wxyz, joint_<name>_rad). Participating hands get
    placeholder surfaces unless `arrays` provides them. No simulator or dataset is needed.
    """
    demo, robot = root / "demo", root / "robot"
    frames = len(arrays["time_s"])
    unit = np.array([1., 0, 0, 0])
    arrays = {"source_time_s": np.asarray(arrays["time_s"], dtype=float), **arrays}
    for side in sides:
        for name, value in {"joints_m": np.zeros((frames, 21, 3)), "vertices_m": np.zeros((frames, 778, 3)),
                            "faces": np.array([[0, 1, 2]], dtype=np.int32),
                            "mano_quat": np.tile(unit, (frames, 16, 1)), "mano_trans": np.zeros((frames, 3)),
                            "mano_shape": np.zeros(10)}.items():
            arrays.setdefault(f"{side}_{name}", value)
    demo.mkdir(parents=True)
    np.savez(demo / "reference.npz", **arrays)
    left = np.arange(frames) if source_frames is None else np.asarray(source_frames)
    np.savez(demo / "sampling.npz", source_frame_left=left, source_frame_right=left + 1,
             source_weight=np.zeros(frames), source_frame=left)
    write_json(demo / "reference.json", {
        "dataset": "synthetic", "profile": profile, "task": {"hand_sides": list(sides)},
        "reference_hz": reference_hz, "duration_s": float(arrays["time_s"][-1]),
        "quaternion_convention": "wxyz-unit-continuous-v1", "mano": {"convention": "h2r-mano-v1"},
        "object_geometry": {"part_order": list(part_order)}, "sampling": {"endpoint_policy": "floor_uniform_v1"}})
    write_json(demo / "scene.json", {
        "interaction_objects": objects, "scoring_parts": list(scoring_parts or part_order),
        "environment": {"table": {"body": "world", "shape": "box", "collision_geoms": ["table"]}},
        "settings": {"timestep_s": timestep_s}})
    write_json(demo / "collisions.json", {"parameters": {"enabled": False}})
    h2r_io.demo.seal_demo(demo, input_key="synthetic")
    (robot / "assets").mkdir(parents=True)
    for name in ("robot.xml", "assets/robot.urdf", *(f"assets/{side}.urdf" for side in sides)):
        (robot / name).write_text("<robot/>")
    write_json(robot / "semantics.json", semantics)
    write_json(robot / "compiled.json", {})
    h2r_io.robot.seal_robot(robot, "test_hand", sides, input_key="synthetic", mjcf="robot.xml",
                            urdf="assets/robot.urdf", hand_urdfs={side: f"assets/{side}.urdf" for side in sides})
    (root / "scene.xml").write_text(scene)
    write_json(root / "compiled.json", compiled or {})
    h2r_io.task.seal_task(root, "demo", "robot", revision=1)
    return root


@pytest.fixture
def synthetic_task():
    return write_task


@pytest.fixture
def recording_paths(tmp_path, synthetic_task):
    """A three-tick task and its recorded run: one complete seed, one interrupted prefix, one rejected start."""
    from h2r_bench.evaluation.task import load_task

    task, run = tmp_path / "task", tmp_path / "run"
    run.mkdir()
    positions = np.zeros((2, 2, 3))
    positions[1] = 2
    quaternions = np.zeros((2, 2, 4))
    quaternions[:, :, 0] = 1
    quaternions[1, 0] = [np.sqrt(.5), 0, 0, np.sqrt(.5)]
    arrays = dict(time_s=np.array([0, .1]), part_pos_m=positions, part_quat_wxyz=quaternions)
    # A closed surface with the MANO vertex count, translated by one metre on each axis.
    ring = np.arange(776)
    angle = 2 * np.pi * ring / len(ring)
    vertices = .1 * np.vstack([np.column_stack([np.cos(angle), np.sin(angle), np.zeros_like(angle)]),
                               [0, 0, 1], [0, 0, -1]])
    following = np.roll(ring, -1)
    faces = np.vstack([np.column_stack([ring, following, np.full_like(ring, 776)]),
                       np.column_stack([following, ring, np.full_like(ring, 777)])])
    for side in ("left", "right"):
        arrays[f"{side}_vertices_m"] = np.stack([vertices, vertices + 1])
        arrays[f"{side}_faces"] = faces
    synthetic_task(task, scene='''<mujoco>
      <worldbody>
        <geom name="table" type="box" size="1 1 .05"/>
        <body name="hand" pos="2 0 0">
          <joint name="hand_x" type="slide" axis="1 0 0"/>
          <joint name="hand_z" type="slide" axis="0 0 1"/>
          <geom type="box" size=".01 .02 .03" contype="0" conaffinity="0"/>
        </body>
        <body name="object_bottom" pos="1 0 1">
          <freejoint name="object_bottom_free"/>
          <geom type="box" size=".1 .1 .1" contype="0" conaffinity="0"/>
          <body name="object_top">
            <geom type="box" size=".1 .1 .05" contype="0" conaffinity="0"/>
          </body>
        </body>
      </worldbody>
    </mujoco>''', objects={"bottom": {
        "root": {"part": "bottom", "body": "object_bottom", "joint": "object_bottom_free", "motion": "free"},
        "parts": {"bottom": "object_bottom", "top": "object_top"}, "joints": {}}},
        part_order=["top", "bottom"], arrays=arrays, reference_hz=10., timestep_s=.05, source_frames=[45, 46],
        semantics={"arm": "fixture", "hand": "fixture", "joint_names": ["hand_z", "hand_x"], "joint_units": ["m", "m"],
                   "body_names": ["hand"],
                   "hands": {"left": {}, "right": {}}})
    task_id = load_task(task)[1]["task_id"]
    result = {"reason": "target_end", "last_valid_tick": 2, "last_recorded_tick": 2}
    failed = {"reason": "invalid_initialization", "last_valid_tick": None, "last_recorded_tick": None}
    write_json(run / "run.json", {"format": "h2r-rollout-v2", "task_id": task_id,
        "task_path": "/unavailable/container/task", "simulator": "mujoco", "seeds": [11, 23, 31],
        "dt_s": .05, "end_tick": 2, "record_hz": 20, "record_stride_ticks": 1,
        "episodes": {"seed-11": result, "seed-23": None, "seed-31": failed}})
    for seed in (11, 23, 31):
        (run / f"seed-{seed}").mkdir()
    pose = np.zeros((3, 7))
    pose[:, 3] = 1
    pose[:, :3] = [[1, 2, 3], [2, 3, 4], [3, 4, 5]]
    recorded = dict(tick=np.arange(3), physics_time_s=np.arange(3) * .05,
                    robot_q=np.array([[0., 0.], [.1, .2], [.2, .4]]),
                    object_bottom_pose=pose, object_top_pose=pose.copy())
    np.savez(run / "seed-11/physical.npz", **recorded)
    lines = [json.dumps({key: value[i].tolist() for key, value in recorded.items()}) + "\n" for i in range(2)]
    (run / "seed-23/physical.jsonl").write_text("".join(lines) + '{"tick":')
    return run, task
