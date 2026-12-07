import json
import shutil

import numpy as np
from omegaconf import OmegaConf
import pytest

from h2r_bench.evaluation.task import load_task, prepare_task
from h2r_bench.preprocess.bundle import load_bundle
from h2r_bench.preprocess.pipeline import preprocess_human_demo
from h2r_bench.robots.model import compose_config, prepare_robot, verify_parameters

VERSION = "v0.4"  # Tests name one suite version explicitly.


def robot_package(output):
    return prepare_robot(OmegaConf.to_container(compose_config(VERSION, [f"output_root={output}"]), resolve=True))


def test_selected_window_owns_initial_state_and_task_integrity(demo_config, tmp_path):
    import mujoco

    demo_config["scene"]["timestep_s"] = 1 / 120
    prepared = load_bundle(preprocess_human_demo(demo_config))
    window = preprocess_human_demo(dict(demo_config, start=2, end=6))
    selected = load_bundle(window)
    path = prepare_task(window, robot_package(tmp_path / "robots"), tmp_path / "task")
    _, nominal = load_task(path)
    _, task = load_task(path, physics_hz=510)
    # The physics step is an evaluation setting: it changes the clock, never the task or its identity.
    assert (nominal["dt_s"], nominal["end_tick"]) == (1 / 120, 12)
    assert (task["dt_s"], task["end_tick"]) == (1 / 510, 51)
    assert task["end_tick"] * task["dt_s"] == pytest.approx(selected.reference["duration_s"])
    clock = ("dt_s", "end_tick")
    assert {k: v for k, v in task.items() if k not in clock} == {k: v for k, v in nominal.items() if k not in clock}
    with pytest.raises(ValueError, match="coincide with a physics tick"):
        load_task(path, physics_hz=45)  # 0.1 s is 4.5 such steps.
    # The sealed scene keeps the demo's nominal step; an override exists only in the evaluation runtime.
    assert mujoco.MjModel.from_xml_path(str(path / task["scene"])).opt.timestep == 1 / 120
    verify_parameters(json.loads((path / "compiled.json").read_text())["base_scene"], selected.scene["compiled"])
    np.testing.assert_array_equal(task["initialization"]["object_roots"]["bottom"], np.r_[
        selected.arrays["part_pos_m"][0, 0], selected.arrays["part_quat_wxyz"][0, 0],
    ])
    assert task["initialization"]["object_joints"]["hinge"] == selected.arrays["joint_hinge_rad"][0]
    assert selected.arrays["joint_hinge_rad"][0] != prepared.arrays["joint_hinge_rad"][0]
    with (path / "scene.xml").open("a") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="Task scene changed"):
        load_task(path)


def test_synthetic_task_views_follow_the_loaded_task_contract(recording_paths, task_view):
    _, loaded = load_task(recording_paths[1])
    synthetic = task_view()
    assert set(synthetic) == set(loaded)
    for section in ("object", "initialization", "observation"):
        assert set(synthetic[section]) == set(loaded[section])


def test_task_preparation_uses_sealed_scene_not_current_defaults(prepared, tmp_path, monkeypatch):
    import mujoco
    import xml.etree.ElementTree as ET
    from h2r_bench import config

    robot = robot_package(tmp_path / "robots")
    before_path = prepare_task(prepared.path, robot, tmp_path / "before")
    root = tmp_path / "suites"
    shutil.copytree(config.suite_version_directory(VERSION), root / VERSION)
    defaults = OmegaConf.load(root / VERSION / "physics/mujoco.yaml")
    defaults.iterations = 99
    defaults.contact.solref = [.1, 2.]
    OmegaConf.save(defaults, root / VERSION / "physics/mujoco.yaml")
    monkeypatch.setattr(config, "suites_directory", lambda: root)
    original = mujoco.MjSpec.to_xml

    def inferred_mesh_types(spec):
        xml = ET.fromstring(original(spec))
        for mesh in xml.findall("asset/mesh"):
            if mesh.get("file", "").endswith(".obj"):
                mesh.set("content_type", "model/obj")
        return ET.tostring(xml, encoding="unicode")

    # Cached compilation can add inferred content_type to serialized meshes.
    monkeypatch.setattr(mujoco.MjSpec, "to_xml", inferred_mesh_types)
    after_path = prepare_task(prepared.path, robot, tmp_path / "after")
    _, before = load_task(before_path)
    _, after = load_task(after_path)
    # The same demo and robot give the same task, wherever and whenever it is prepared.
    assert {**before, "demo": None} == {**after, "demo": None}
    assert (before_path / before["scene"]).read_bytes() == (after_path / after["scene"]).read_bytes()


def test_evaluation_model_must_match_the_sealed_task_except_for_its_physics_step(prepared, tmp_path):
    import mujoco
    from h2r_bench.evaluation.backends.unisim import _verify_model

    path = prepare_task(prepared.path, robot_package(tmp_path / "robots"), tmp_path / "task")
    _, task = load_task(path)
    model = mujoco.MjModel.from_xml_path(str(path / task["scene"]))
    _verify_model(model, path, task, discard_visual=False)
    # An evaluation step other than the nominal one is checked against the running model...
    _, faster = load_task(path, physics_hz=2 / task["dt_s"])
    with pytest.raises(ValueError, match="base_scene.options.timestep"):
        _verify_model(model, path, faster, discard_visual=False)
    model.opt.timestep = faster["dt_s"]
    _verify_model(model, path, faster, discard_visual=False)
    # ...while every other parameter must still be the sealed one.
    model.opt.iterations += 1
    with pytest.raises(ValueError, match="base_scene.options.iterations"):
        _verify_model(model, path, faster, discard_visual=False)
    model.opt.iterations -= 1
    # A different MuJoCo version is rejected even with matching flags.
    compiled_path = path / "compiled.json"
    saved = json.loads(compiled_path.read_text())
    saved["base_scene"]["mujoco_version"] = "3.7.0"
    compiled_path.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="base_scene.mujoco_version"):
        _verify_model(model, path, faster, discard_visual=False)
