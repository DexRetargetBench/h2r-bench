import json
import shutil

import numpy as np
import pytest

import h2r_io
from h2r_io.demo import seal_demo
from h2r_io.files import content_hash
from h2r_io.task import seal_task

from synthetic import write_demo, write_robot, write_task


def test_suite_lists_tasks_in_order_and_loads_them(suite):
    loaded = h2r_io.load_suite(suite)
    assert [case.case_id for case in loaded.cases] == ["synthetic/clip_b/toy_hand", "synthetic/clip_a/toy_hand"]
    task = loaded.cases[0].load()
    assert (task.dataset, task.profile, task.hand_sides) == ("synthetic", "clip_b", ("left", "right"))
    assert task.robot.name == "toy_hand" and task.robot.hand_urdfs["left"].is_file()
    assert task.duration_s == pytest.approx(0.1) and task.timestep_s == pytest.approx(1 / 300)
    assert set(task.demo.hands) == {"left", "right"} and task.demo.hands["left"].joints_m.shape == (4, 21, 3)
    box = task.demo.objects["box"]
    assert box.root_joint == "object_bottom_free" and box.joints[0].position_rad[-1] == 1
    assert task.object_binding["joints"] == {"lid": "object_lid"}
    assert task.initial_object_state == {"object_roots": {"box": [0, 0, 0, 1, 0, 0, 0]}, "object_joints": {"lid": 0.0}}


def test_suite_identity_depends_on_tasks_and_order_only(suite):
    manifest = json.loads((suite / "suite.json").read_text())
    original = manifest["suite_id"]
    h2r_io.suite.seal_suite(suite, "toy", [case["task"] for case in manifest["cases"]], provenance={"host": "other"})
    assert h2r_io.load_suite(suite).suite_id == original
    h2r_io.suite.seal_suite(suite, "toy", [case["task"] for case in reversed(manifest["cases"])])
    assert h2r_io.load_suite(suite).suite_id != original


def test_exported_task_is_standalone_with_the_same_identity(suite, tmp_path):
    task = h2r_io.load_suite(suite).cases[0].load()
    exported = h2r_io.export_task(task, tmp_path / "standalone")
    shutil.rmtree(suite)
    loaded = h2r_io.load_task(exported)
    assert loaded.task_id == task.task_id and loaded.demo.path == exported / "demo"


def test_changed_files_and_scene_are_rejected(suite):
    first, second = h2r_io.load_suite(suite).cases
    demo = suite / "demos/synthetic/clip_b"
    (demo / "meshes/bottom_visual.obj").write_text("v 1 1 1\n")
    with pytest.raises(ValueError, match="Missing or changed file"):
        first.load()
    seal_demo(demo, input_key="another recipe")  # Another recipe is a different demo.
    with pytest.raises(ValueError, match="different demo"):
        first.load()
    scene = second.task / "scene.xml"
    scene.write_text(scene.read_text().replace("<asset>", '<option timestep="1"/><asset>'))
    with pytest.raises(ValueError, match="scene changed"):
        second.load()


def test_identity_names_the_recipe_and_the_files_stay_sealed(suite, tmp_path):
    """Two builds of one recipe differ in their files, as builds on two machines do, and are the same package."""
    first = h2r_io.load_suite(suite).cases[0]
    task_id, demo_id, robot_id = first.task_id, first.load().demo.demo_id, first.load().robot.robot_id
    demo, robot = suite / "demos/synthetic/clip_b", suite / "robots/toy_hand-left-right"
    (demo / "meshes/bottom_visual.obj").write_text("v 0 0 1e-9\n")
    seal_demo(demo, input_key="recipe of clip_b")
    (robot / "compiled.json").write_text('{"mass": 1.0000001}')
    h2r_io.robot.seal_robot(robot, "toy_hand", ("left", "right"), input_key="recipe of ('left', 'right')",
                            mjcf="robot.xml", urdf="assets/robot.urdf",
                            hand_urdfs={side: f"assets/{side}.urdf" for side in ("left", "right")})
    (first.task / "compiled.json").write_text('{"robot": {"mass": 1.0000001}}')
    seal_task(first.task, "../../../../demos/synthetic/clip_b", "../../../../robots/toy_hand-left-right", revision=1)
    task = first.load()
    assert (task.task_id, task.demo.demo_id, task.robot.robot_id) == (task_id, demo_id, robot_id)
    seal_task(first.task, "../../../../demos/synthetic/clip_b", "../../../../robots/toy_hand-left-right", revision=2)
    assert h2r_io.load_task(first.task).task_id != task_id  # Another assembly is a different task.
    (demo / "meshes/bottom_visual.obj").write_text("v 0 0 2e-9\n")  # A build is still sealed file by file.
    with pytest.raises(ValueError, match="Missing or changed file"):
        h2r_io.load_demo(demo)


def test_packages_of_the_earlier_formats_keep_their_content_identity(suite):
    """h2r-demo-v1, h2r-robot-v2 and h2r-task-v1 hashed their files into the id and are still read."""
    first = h2r_io.load_suite(suite).cases[0]
    demo, robot = suite / "demos/synthetic/clip_b", suite / "robots/toy_hand-left-right"
    for path, name, format in ((demo, "demo", "h2r-demo-v1"), (robot, "robot", "h2r-robot-v2")):
        manifest = {key: value for key, value in json.loads((path / f"{name}.json").read_text()).items()
                    if key not in (f"{name}_id", "input_key")} | {"format": format}
        manifest[f"{name}_id"] = content_hash(manifest)
        (path / f"{name}.json").write_text(json.dumps(manifest))
    manifest = json.loads((first.task / "task.json").read_text())
    manifest = {"format": "h2r-task-v1", "demo": {**manifest["demo"], "demo_id": h2r_io.load_demo(demo).demo_id},
                "robot": {**manifest["robot"], "robot_id": h2r_io.load_robot(robot).robot_id},
                "scene_sha256": manifest["scene_sha256"], "compiled_sha256": manifest["compiled_sha256"]}
    manifest["task_id"] = content_hash({"format": manifest["format"], "demo_id": manifest["demo"]["demo_id"],
                                        "robot_id": manifest["robot"]["robot_id"],
                                        "scene_sha256": manifest["scene_sha256"],
                                        "compiled_sha256": manifest["compiled_sha256"]})
    (first.task / "task.json").write_text(json.dumps(manifest))
    assert h2r_io.load_task(first.task).task_id == manifest["task_id"]
    assert h2r_io.load_task(h2r_io.export_task(first.task, suite / "standalone")).task_id == manifest["task_id"]
    (demo / "demo.json").write_text((demo / "demo.json").read_text().replace("h2r-demo-v1", "h2r-demo-v0"))
    with pytest.raises(ValueError, match="Expected h2r-demo-v2 or h2r-demo-v1"):
        h2r_io.load_demo(demo)


def test_scene_resources_must_be_sealed(tmp_path):
    write_demo(tmp_path / "task/demo")
    write_robot(tmp_path / "task/robot")
    (tmp_path / "task/scene.xml").write_text('<mujoco><asset><mesh file="demo/other.obj"/></asset></mujoco>')
    (tmp_path / "task/compiled.json").write_text("{}")
    seal_task(tmp_path / "task", "demo", "robot", revision=1)
    with pytest.raises(ValueError, match="Unsealed scene resource"):
        h2r_io.load_task(tmp_path / "task")


def test_references_must_stay_inside_the_task_or_suite(tmp_path):
    write_demo(tmp_path / "demo")
    write_robot(tmp_path / "robot")
    write_task(tmp_path / "task", "../demo", "../robot")
    with pytest.raises(ValueError, match="leaves its package"):
        h2r_io.load_task(tmp_path / "task")


def test_a_task_needs_a_robot_with_its_hands_and_may_carry_another(tmp_path):
    (tmp_path / "scene.xml").write_text("<mujoco/>")
    (tmp_path / "compiled.json").write_text("{}")
    write_demo(tmp_path / "demo")
    write_robot(tmp_path / "robot", sides=("right",))
    seal_task(tmp_path, "demo", "robot", revision=1)
    with pytest.raises(ValueError, match="do not include task hands"):
        h2r_io.load_task(tmp_path)
    # A robot packaged whole carries both hands for a one-hand task; the task's hands are the demo's.
    for path in ("demo", "robot"):
        shutil.rmtree(tmp_path / path)
    write_demo(tmp_path / "demo", sides=("right",))
    write_robot(tmp_path / "robot")
    seal_task(tmp_path, "demo", "robot", revision=1)
    task = h2r_io.load_task(tmp_path)
    assert task.hand_sides == ("right",) and set(task.demo.hands) == {"right"} and task.robot.hands == ("left", "right")


@pytest.mark.parametrize("change, message", [
    (lambda a: a.update(left_joints_m=a["right_joints_m"]), "non-participating left hand"),
    (lambda a: a.update(part_pos_m=a["part_pos_m"][:, :1]), "part_pos_m must have shape"),
    (lambda a: a.pop("joint_lid_rad"), "joint_lid_rad must have shape"),
    (lambda a: a.update(right_mano_trans=a["right_mano_trans"] + 1), "not the wrist position"),
    (lambda a: a.update(part_quat_wxyz=a["part_quat_wxyz"] * 2), "not unit"),
    (lambda a: a["part_quat_wxyz"].__setitem__(1, -a["part_quat_wxyz"][1]), "changes sign"),
    (lambda a: a.pop("time_s"), "time_s"),
    (lambda a: a.update(time_s=a["time_s"] * 2), "time grid"),
])
def test_demo_contract(tmp_path, change, message):
    demo = write_demo(tmp_path / "demo", sides=("right",))
    with np.load(demo / "reference.npz") as data:
        arrays = {name: data[name] for name in data.files}
    change(arrays)
    np.savez_compressed(demo / "reference.npz", **arrays)
    seal_demo(demo, input_key="recipe of clip")
    with pytest.raises(ValueError, match=message):
        h2r_io.load_demo(demo)


@pytest.mark.parametrize("change", [
    lambda m: [], lambda m: {**m, "format": None},
    lambda m: {key: value for key, value in m.items() if key != "demo"},
    lambda m: {**m, "demo": "demo"}, lambda m: {**m, "robot": {**m["robot"], "path": 1}},
    lambda m: {key: value for key, value in m.items() if key not in ("scene_sha256", "compiled_sha256", "task_id")},
])
def test_malformed_task_manifest_is_a_value_error(suite, change):
    path = h2r_io.load_suite(suite).cases[0].task / "task.json"
    path.write_text(json.dumps(change(json.loads(path.read_text()))))
    with pytest.raises(ValueError):
        h2r_io.load_task(path.parent)


@pytest.mark.parametrize("change", [
    lambda m: [], lambda m: {"format": m["format"]}, lambda m: {**m, "cases": [1]},
    lambda m: {**m, "cases": [{key: value for key, value in m["cases"][0].items() if key != "dataset"}]},
])
def test_malformed_suite_manifest_is_a_value_error(suite, change):
    path = suite / "suite.json"
    path.write_text(json.dumps(change(json.loads(path.read_text()))))
    with pytest.raises(ValueError):
        h2r_io.load_suite(suite)
