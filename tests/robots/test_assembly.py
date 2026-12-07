import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from omegaconf import OmegaConf
import pytest

import h2r_io
from h2r_bench.evaluation.task import prepare_task
from h2r_bench.preprocess.pipeline import preprocess_human_demo
from h2r_bench.robots.assembly import assemble_scene
from h2r_bench.robots.model import actuated_joints, compose_config, prepare_robot, robot_names, verify_parameters

VERSION = "v0.4"  # Tests name one suite version explicitly.


def robot_config(output, *overrides):
    return OmegaConf.to_container(compose_config(VERSION, [f"output_root={output}", *overrides]), resolve=True)


def robot_package(output, *overrides):
    return prepare_robot(robot_config(output, *overrides))


@pytest.mark.parametrize("hands", [["left"], ["right"], ["left", "right"]], ids="-".join)
@pytest.mark.parametrize("robot_name", robot_names(VERSION))
def test_scene_preserves_robot_and_base_with_explicit_common_contact(demo_config, tmp_path, robot_name, hands):
    mujoco = pytest.importorskip("mujoco")
    demo_config["task"]["hand_sides"] = hands
    demo = preprocess_human_demo(demo_config)
    config = robot_config(
        tmp_path / "robots", f"robot={robot_name}", f"hands=[{','.join(hands)}]", "robot.physics.finger_joints.kp=3",
        "robot.physics.finger_joints.max_torque_nm=0.5", "robot.physics.finger_joints.actgravcomp=true",
        "robot.physics.contact_friction=[2.0,0.01,0.0002]")  # Unlike the scene's, to tell the two apart below.
    robot_path = prepare_robot(config)
    package = h2r_io.load_robot(robot_path)
    semantics, expected = package.semantics, package.compiled
    task = h2r_io.load_task(prepare_task(demo, robot_path, tmp_path / "task"))
    # Every v0.4 robot is packaged whole; the task's hands are the participating ones.
    assert (task.robot.name, list(task.robot.hands), list(task.hand_sides)) == (robot_name, ["left", "right"], hands)
    summary = task.compiled
    assert (summary["demo_id"], summary["robot_id"]) == (task.demo.demo_id, task.robot.robot_id)
    actuated = actuated_joints(semantics)  # A pose joint has its servo and reflected inertia instead.
    for name, joint in summary["robot"]["joints"].items():
        if name not in actuated:
            verify_parameters(joint, expected["joints"][name], name)
            continue
        for field in ("kp", "kv", "armature", "damping", "friction", "range", "forcerange", "joint_forcerange"):
            np.testing.assert_allclose(joint[field], expected["joints"][name][field], rtol=1e-5)
        assert joint["actgravcomp"] == expected["joints"][name]["actgravcomp"]
    assert summary["robot"]["meshes"] == expected["meshes"]
    model = mujoco.MjModel.from_xml_path(str(task.scene_xml))
    q, v = (sum(columns.stop - columns.start for columns in widths)
            for widths in zip(*h2r_io.joint_layout(semantics).values()))
    assert (model.nq, model.nv, model.nu) == (q + 8, v + 7, len(actuated))
    assert model.opt.timestep == task.demo.settings["timestep_s"]
    assert model.body_gravcomp[model.body("object_bottom").id] == 0
    # The base scene's contact settings other than friction replace those of every colliding robot
    # geom, and of no other; colliding robot geoms keep the robot package's own friction.
    contact = task.demo.settings["contact"]
    overrides = {key: contact[key] for key in ("condim", "solref", "solimp")}
    overrides.update(margin=contact["margin_m"], gap=contact["gap_m"])
    assert summary["robot_contact_overrides"] == overrides
    robot_friction = config["robot"]["physics"]["contact_friction"]
    assert robot_friction != contact["friction"]
    colliding = 0
    for key, geom in summary["robot"]["geoms"].items():
        if geom["contype"] or geom["conaffinity"]:
            colliding += 1
            assert geom["friction"] == pytest.approx(robot_friction)
            assert expected["geoms"][key]["friction"] == pytest.approx(robot_friction)
            assert {name: geom[name] for name in overrides} == pytest.approx(overrides)
        else:
            assert {name: geom[name] for name in overrides} == pytest.approx(
                {name: expected["geoms"][key][name] for name in overrides})
    assert colliding
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("reference_initial").id)
    for name in semantics.get("pose_servos", {}):  # The keyframe places each pose joint at its model zero.
        address = model.joint(name).qposadr[0]
        np.testing.assert_array_equal(data.qpos[address:address + 7], model.qpos0[address:address + 7])
    with pytest.raises(FileExistsError):
        prepare_task(demo, robot_path, task.path)
    with pytest.raises(ValueError, match="outside"):
        prepare_task(demo, robot_path, robot_path / "scene")
    assert h2r_io.load_task(task.path).task_id == task.task_id  # A refused output is left as it was.


def test_scene_resources_start_with_the_given_references(prepared, tmp_path):
    mujoco = pytest.importorskip("mujoco")
    demo = h2r_io.load_demo(prepared.path)
    robot = h2r_io.load_robot(robot_package(tmp_path / "robots"))
    # A task that shares its demo and robot, as inside a suite: only the two scene files are written.
    output = tmp_path / "suite/tasks/case"
    output.mkdir(parents=True)
    references = [Path(os.path.relpath(package.path, output)).as_posix() for package in (demo, robot)]
    assemble_scene(demo, robot, output, *references)
    assert sorted(path.name for path in output.iterdir()) == ["compiled.json", "scene.xml"]
    mujoco.MjModel.from_xml_path(str(output / "scene.xml"))  # The references resolve from the output directory.
    # The same pair as a standalone task, whose resources are all sealed, differs in those path prefixes only.
    standalone = h2r_io.load_task(prepare_task(demo.path, robot.path, tmp_path / "standalone"))
    text = (output / "scene.xml").read_text()
    for reference, embedded in zip(references, ("demo", "robot")):
        text = text.replace(f'file="{reference}/', f'file="{embedded}/')
    assert text == standalone.scene_xml.read_text()
    assert json.loads((output / "compiled.json").read_text()) == standalone.compiled


def test_full_inertia_survives_assembly_and_sensor_export(demo_config, tmp_path):
    mujoco = pytest.importorskip("mujoco")
    from h2r_bench.preprocess.scene import compiled_parameters
    from h2r_bench.robots.model import preserve_inertials

    # Off-diagonal cancellation makes six-digit principal-axis XML insufficient.
    source = Path(demo_config["input"]["artigrasp_root"]) / "box/box.urdf"
    tree = ET.parse(source)
    for inertial in tree.findall("link/inertial"):
        inertial.find("origin").set("rpy", "0 0 0")
        inertial.find("inertia").attrib.update(
            ixx="0.009727710344667859", iyy="0.012063873892350412",
            izz="0.011574589379771261", ixy="-0.0038906346275557353",
            ixz="-0.0000889445764669734", iyz="0.0004716027623836969")
    tree.write(source)
    base = h2r_io.load_demo(preprocess_human_demo(demo_config))
    assembled = prepare_task(base.path, robot_package(tmp_path / "robots"), tmp_path / "task")
    spec = mujoco.MjSpec.from_file(str(assembled / "scene.xml"))
    for mesh in spec.meshes:
        mesh.file = str((assembled / mesh.file).resolve())
    spec.compile()
    exported = ET.fromstring(spec.to_xml())
    preserve_inertials(ET.parse(assembled / "scene.xml").getroot(), exported)
    model = mujoco.MjModel.from_xml_string(ET.tostring(exported, encoding="unicode"))
    actual = compiled_parameters(model, base.scene["compiled"]["structure"])
    for part in ("bottom", "top"):
        np.testing.assert_allclose(actual["parts"][part]["inertia_kg_m2"],
                                   base.scene["compiled"]["parts"][part]["inertia_kg_m2"],
                                   rtol=1e-12, atol=1e-15)
