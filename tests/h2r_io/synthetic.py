"""Small synthetic packages written with the sealing functions; no simulator or dataset needed."""

import json

import numpy as np

import h2r_io.demo
import h2r_io.robot
import h2r_io.suite
import h2r_io.task


def write_demo(path, sides=("left", "right"), profile="clip"):
    """A box with a hinged lid on a table, four frames long."""
    frames = 4
    (path / "meshes").mkdir(parents=True)
    (path / "meshes/bottom_visual.obj").write_text("v 0 0 0\n")
    (path / "scene.xml").write_text('<mujoco><asset><mesh file="meshes/bottom_visual.obj"/></asset></mujoco>')
    unit = np.array([1., 0., 0., 0.])
    arrays = {"time_s": np.arange(frames) / 30., "source_time_s": np.arange(frames) / 30.,
              "part_pos_m": np.zeros((frames, 2, 3)), "part_quat_wxyz": np.tile(unit, (frames, 2, 1)),
              "joint_lid_rad": np.linspace(0., 1., frames)}
    for side in sides:
        arrays.update({f"{side}_joints_m": np.zeros((frames, 21, 3)), f"{side}_vertices_m": np.zeros((frames, 778, 3)),
                       f"{side}_faces": np.zeros((2, 3), dtype=np.int32), f"{side}_mano_quat": np.tile(unit, (frames, 16, 1)),
                       f"{side}_mano_trans": np.zeros((frames, 3)), f"{side}_mano_shape": np.zeros(10)})
    np.savez_compressed(path / "reference.npz", **arrays)
    (path / "reference.json").write_text(json.dumps({
        "dataset": "synthetic", "profile": profile, "task": {"hand_sides": list(sides)},
        "reference_hz": 30., "duration_s": (frames - 1) / 30., "mano": {"convention": "h2r-mano-v1"},
        "quaternion_convention": "wxyz-unit-continuous-v1",
        "object_geometry": {"part_order": ["bottom", "top"]}}))
    (path / "scene.json").write_text(json.dumps({
        "interaction_objects": {"box": {
            "root": {"part": "bottom", "body": "object_bottom", "joint": "object_bottom_free", "motion": "free"},
            "parts": {"bottom": "object_bottom", "top": "object_top"},
            "joints": {"lid": {"type": "hinge", "parent": "bottom", "child": "top", "axis": [0, 0, 1],
                               "mjcf_name": "object_lid", "reference_key": "joint_lid_rad"}}}},
        "scoring_parts": ["bottom", "top"], "environment": {"table": {"shape": "box"}},
        "settings": {"timestep_s": 1 / 300, "gravity_m_s2": [0., 0., -9.81]}}))
    h2r_io.demo.seal_demo(path, input_key=f"recipe of {profile}")
    return path


def write_robot(path, sides=("left", "right")):
    (path / "assets").mkdir(parents=True)
    for name in ("robot.xml", "assets/robot.urdf", *(f"assets/{side}.urdf" for side in sides)):
        (path / name).write_text("<robot/>")
    (path / "semantics.json").write_text(json.dumps({"hands": {side: {} for side in sides}, "joint_names": [], "joint_units": []}))
    (path / "compiled.json").write_text("{}")
    h2r_io.robot.seal_robot(path, "toy_hand", sides, input_key=f"recipe of {sides}", mjcf="robot.xml",
                            urdf="assets/robot.urdf", hand_urdfs={side: f"assets/{side}.urdf" for side in sides})
    return path


def write_task(path, demo, robot):
    """`demo` and `robot` are paths relative to the task directory."""
    path.mkdir(parents=True)
    (path / "scene.xml").write_text(
        f'<mujoco><asset><mesh file="{demo}/meshes/bottom_visual.obj"/><mesh file="{robot}/robot.xml"/></asset></mujoco>')
    (path / "compiled.json").write_text('{"robot": {}}')
    h2r_io.task.seal_task(path, demo, robot, revision=1)
    return path
