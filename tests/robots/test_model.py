import json

import numpy as np
from omegaconf import OmegaConf
import pytest

import h2r_io
from h2r_bench.config import suite_version_directory
from h2r_bench.robots.model import (
    actuator_map, compiled_parameters, compose_config, finger_regions, model_semantics, prepare_robot, robot_groups,
    validate_robot,
)
import h2r_bench.robots.model as model_module

VERSION = "v0.4"  # Tests name one suite version explicitly.

mujoco = pytest.importorskip("mujoco")
SOURCE = suite_version_directory(VERSION) / "robot" / "vw_free_sharpa_wave"
IDENTITY = {"arm": "vw_free", "hand": "sharpa_wave"}


def config(output, *overrides):
    return OmegaConf.to_container(compose_config(VERSION, [f"output_root={output}", *overrides]), resolve=True)


def loaded(path):
    """The verified package's semantics and compiled parameters."""
    package = h2r_io.load_robot(path)
    return package.semantics, package.compiled


@pytest.fixture(scope="module")
def prepared_robot(tmp_path_factory):
    return prepare_robot(config(tmp_path_factory.mktemp("robots")))


@pytest.fixture(scope="module")
def source():
    return mujoco.MjModel.from_xml_path(str(SOURCE / OmegaConf.load(SOURCE / "manifest.yaml").mjcf))


def test_a_rebuilt_robot_keeps_its_identity_unless_its_content_changes(tmp_path, monkeypatch):
    first = h2r_io.load_robot(prepare_robot(config(tmp_path)))
    monkeypatch.setattr(model_module, "version", lambda name: "another MuJoCo")  # Part of the build, not the recipe.
    second = h2r_io.load_robot(prepare_robot(config(tmp_path)))
    assert second.path != first.path and second.robot_id == first.robot_id
    monkeypatch.setattr(model_module, "version", lambda name: "a third MuJoCo")
    monkeypatch.setattr(model_module, "compiled_parameters", lambda *arguments: {
        **compiled_parameters(*arguments), "changed": 1.})
    with pytest.raises(ValueError, match="built before"):
        prepare_robot(config(tmp_path))
    monkeypatch.setattr(model_module, "REVISION", model_module.REVISION + 1)
    assert h2r_io.load_robot(prepare_robot(config(tmp_path))).robot_id != first.robot_id


def test_command_delays_are_optional_and_part_of_the_recipe(tmp_path, monkeypatch, prepared_robot):
    semantics = h2r_io.load_robot(prepared_robot).semantics
    assert "command_delay_s" not in semantics
    assert h2r_io.command_delays(semantics) == dict.fromkeys(semantics["joint_names"], 0)

    # Give a temporary copy of the free-wrist configuration a delay block.
    folder = tmp_path / "suites" / VERSION / "robot"
    folder.mkdir(parents=True)
    (folder / SOURCE.name).symlink_to(SOURCE)
    template = OmegaConf.load(SOURCE.with_suffix(".yaml"))
    template.physics.command_delay_s = {"arm": 0, "fingers": 0.01}
    OmegaConf.save(template, folder / f"{SOURCE.name}.yaml")
    monkeypatch.setattr("h2r_bench.config.suites_directory", lambda: tmp_path / "suites")
    first = h2r_io.load_robot(prepare_robot(config(tmp_path)))
    second = h2r_io.load_robot(prepare_robot(config(tmp_path, "robot.physics.command_delay_s.fingers=0.02")))
    assert first.robot_id != second.robot_id
    assert second.semantics["command_delay_s"] == {"arm": 0, "fingers": .02}
    assert h2r_io.command_delays(second.semantics) == {
        name: .02 if role["group"] == "fingers" else 0 for name, role in h2r_io.joint_roles(semantics).items()}
    for override in ("arm=0.1", "fingers=-1", "fingers=true", "fingers=.nan"):
        with pytest.raises(ValueError, match="command_delay_s"):
            validate_robot(config(tmp_path, f"robot.physics.command_delay_s.{override}")["robot"], VERSION)
    for block in ({"arm": 0}, {"arm": 0, "fingers": 0, "base": 1}):
        template.physics.command_delay_s = block
        OmegaConf.save(template, folder / f"{SOURCE.name}.yaml")
        with pytest.raises(ValueError, match="command_delay_s"):
            validate_robot(OmegaConf.to_container(template), VERSION)


@pytest.mark.parametrize("damping", [None, "kv=0", "dampratio=0"])
def test_finger_overrides_preserve_kv_and_apply_zero_false_and_dual_limits(tmp_path, source, damping):
    overrides = ["robot.physics.finger_joints." + item for item in
                 ("kp=3", "armature=0", "damping=0", "friction=0", "actgravcomp=false", "max_torque_nm=0.5")]
    if damping:
        overrides.append("robot.physics.finger_joints." + damping)
    semantics, compiled = loaded(prepare_robot(config(tmp_path, *overrides)))
    original = compiled_parameters(source, semantics)
    roles = h2r_io.joint_roles(semantics)
    for name in (n for n, role in roles.items() if role["group"] == "fingers"):
        joint = compiled["joints"][name]
        assert joint["kp"] == 3
        assert joint["kv"] == (0 if damping else original["joints"][name]["kv"])
        assert joint["damping"] == joint["friction"] == joint["armature"] == 0
        assert not joint["actgravcomp"]
        assert joint["force_limited"] and joint["joint_force_limited"]
        assert joint["forcerange"] == joint["joint_forcerange"] == [-.5, .5]


def test_source_values_restore_the_source_model(tmp_path, prepared_robot, source):
    """With the source's own carriage, hulls and limits, the package compiles to the source model."""
    carriage = source.body("left_wrist_carriage")
    path = prepare_robot(config(tmp_path,
        f"robot.physics.pose_servo.translation.mass={float(carriage.mass[0])}",
        f"robot.physics.pose_servo.rotation.inertia={float(carriage.inertia[0])}",
        "robot.physics.collision_mesh_simplification.enabled=false",
        "robot.physics.actuator_ctrl_limited=true",
        # Contact friction is always written; the source geoms carry MuJoCo's default.
        "robot.physics.contact_friction=[1.0,0.005,0.0001]"))
    semantics, compiled = loaded(path)
    assert semantics["joint_names"] == loaded(prepared_robot)[0]["joint_names"]
    assert compiled == compiled_parameters(source, semantics)


def test_existing_gravity_compensation_uses_joint_force_limit_when_routed(tmp_path):
    path = prepare_robot(config(tmp_path, "robot.physics.finger_joints.actgravcomp=true",
                                "robot.physics.finger_joints.max_torque_nm=0.001"))
    model = mujoco.MjModel.from_xml_path(str(path / "robot.xml"))
    data = mujoco.MjData(model)
    dof = int(model.joint("left_thumb_CMC_AA").dofadr[0])
    mujoco.mj_forward(model, data)
    assert data.qfrc_gravcomp[dof] > .001
    assert data.qfrc_actuator[dof] == pytest.approx(.001)
    assert data.qfrc_passive[dof] == pytest.approx(0)


@pytest.mark.parametrize("override", [
    "robot.name=unknown", "+robot.physics.finger_joints.typo=1",
    "robot.physics.finger_joints.kp=0", "robot.physics.finger_joints.kv=-1", "robot.physics.finger_joints.kp=.nan",
    "robot.physics.finger_joints.actgravcomp=0", "robot.physics.collision_mesh_simplification.maxhullvert=3",
    "robot.physics.pose_servo.rotation.inertia=-1", "robot.physics.pose_servo.translation.kp=0",
    "+robot.physics.pose_servo.translation.typo=1", "robot.hands.left.arm.joints=[typo]",
    "robot.hands.left.arm.control=velocity", "robot.hands.left.arm.control=position", "robot.hand_selection=by_task",
    "robot.physics.finger_joints.kv=0 robot.physics.finger_joints.dampratio=0",
])
def test_invalid_physics_and_changed_hand_definitions_are_rejected(tmp_path, override):
    with pytest.raises(ValueError):
        validate_robot(config(tmp_path, *override.split())["robot"], VERSION)


@pytest.mark.parametrize("change", [
    None, lambda arm: arm.__setitem__(0, "typo"), lambda arm: arm.__setitem__(0, "right_wrist_joint"),
    lambda arm: arm.__setitem__(0, "left_thumb_CMC_FE"), lambda arm: arm.append("left_thumb_CMC_FE"), list.pop,
])
def test_model_semantics_reject_a_wrong_arm_chain_and_a_model_with_other_hands(source, change):
    robot, hands = config("unused")["robot"], ["left", "right"]
    if change:
        change(robot["hands"]["left"]["arm"]["joints"])
    else:
        hands = ["right"]  # The bimanual source also holds the left hand.
    with pytest.raises(ValueError):
        model_semantics(source, robot, hands, IDENTITY)


@pytest.mark.parametrize("change, message", [
    (lambda robot: robot["hands"]["left"]["fingers"].__setitem__("control", "torque"), "control must be one of"),
    (lambda robot: robot["hands"]["left"]["fingers"].__setitem__("control", "pose"), "pose is implemented for"),
    (lambda robot: robot["hands"]["left"]["arm"].__setitem__("control", "none"), "not implemented"),
    (lambda robot: robot["hands"]["left"]["arm"].__setitem__("control", "velocity"), "for base only"),
    (lambda robot: robot["hands"]["left"]["arm"].pop("control"), "requires exactly these fields"),
    (lambda robot: robot["hands"]["left"]["arm"].__setitem__("joints", []), "distinct joint names"),
    (lambda robot: robot["hands"]["right"]["arm"]["joints"].append("left_wrist_joint"), "exactly one group"),
    (lambda robot: robot.__setitem__("body", {"joints": ["left_wrist_joint"], "control": "position"}), "exactly one group"),
    (lambda robot: robot.__setitem__("base", {"kind": "wheeled", "joints": ["b"], "control": "position"}),
     "kind must be one of"),
    (lambda robot: robot.__setitem__("base", {"kind": "floating", "joints": ["b"], "control": "none"}), "not implemented"),
    (lambda robot: robot["hands"].__setitem__("middle", robot["hands"]["left"]), "left and/or right"),
])
def test_joint_groups_name_each_joint_once_with_an_implemented_control(change, message):
    robot = config("unused")["robot"]
    assert set(robot_groups(robot)) == {"left.arm", "left.fingers", "right.arm", "right.fingers"}
    change(robot)
    with pytest.raises(ValueError, match=message):
        robot_groups(robot)


def test_model_semantics_reject_a_finger_outside_its_wrist_and_a_missing_finger(source):
    robot = config("unused")["robot"]
    fingers = robot["hands"]["left"]["fingers"]["joints"]
    fingers[0], robot["hands"]["right"]["fingers"]["joints"][0] = (robot["hands"]["right"]["fingers"]["joints"][0],
                                                                   fingers[0])
    with pytest.raises(ValueError, match="finger joints must be exactly"):
        model_semantics(source, robot, ["left", "right"], IDENTITY)


def test_output_directory_names_the_recipe_and_is_reused(tmp_path):
    first = prepare_robot(config(tmp_path))
    robot_id = h2r_io.load_robot(first).robot_id
    assert prepare_robot(config(tmp_path, "hands=[right,left]")) == first  # Hand order is not part of the recipe.
    other = prepare_robot(config(tmp_path, "robot.physics.pose_servo.translation.kp=400"))
    assert other.parent == first.parent and other != first
    assert h2r_io.load_robot(other).robot_id != robot_id
    # Neither reuse nor other recipes touch a sealed package, and no staging directory remains.
    assert h2r_io.load_robot(first).robot_id == robot_id
    assert sorted(first.parent.iterdir()) == sorted([first, other])
    manifest = json.loads((first / "robot.json").read_text())
    dependency = next(name for name in manifest["files"] if name.endswith(".STL"))
    with (first / dependency).open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="changed file"):
        h2r_io.load_robot(first)
    # A damaged package at the recipe's path is reported, neither reused nor rebuilt in place.
    with pytest.raises(ValueError, match="changed file"):
        prepare_robot(config(tmp_path))
    with pytest.raises(ValueError, match="outside"):
        prepare_robot(config(SOURCE / "output"))


def test_keypoint_map_names_twenty_bodies_below_each_wrist(prepared_robot):
    from h2r_bench.evaluation.specification import keypoint_binding

    semantics, _ = loaded(prepared_robot)
    model = mujoco.MjModel.from_xml_path(str(prepared_robot / "robot.xml"))
    hands = keypoint_binding(model, {"semantics": semantics}, semantics["hands"])["hands"]
    # With the wrist frame, 21 keypoints per hand: four distinct points per finger from the base to the tip.
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    for side in ("left", "right"):
        points = data.xpos[[model.body(name).id for name in hands[side]]].reshape(5, 4, 3)
        assert (np.linalg.norm(np.diff(points, axis=1), axis=-1) > .01).all()


def test_finger_regions_partition_each_selected_hand(prepared_robot, source):
    semantics, _ = loaded(prepared_robot)
    model = mujoco.MjModel.from_xml_path(str(prepared_robot / "robot.xml"))
    regions = finger_regions(model, "sharpa_wave", semantics["hands"])["regions"]
    assert [r["name"] for r in regions] == [f"{side}_{finger}" for side in ("left", "right")
                                           for finger in ("thumb", "index", "middle", "ring", "pinky")]
    # Fixed elastomer and fingertip bodies are assigned; contacts use the bodies that carry geometry.
    assert regions[1]["bodies"] == ["left_index_MCP_VL", "left_index_PP", "left_index_MP", "left_index_DP"]
    right = finger_regions(source, "sharpa_wave", {"right": semantics["hands"]["right"]})["regions"]
    assert [r["side"] for r in right] == ["right"] * 5
    assert finger_regions(model, "unmapped_hand", semantics["hands"]) is None


@pytest.mark.parametrize("change, message", [
    (lambda fingers: fingers["index"].remove("{side}_index_fingertip"), "outside every finger"),
    (lambda fingers: fingers["middle"].append("{side}_index_DP"), "belongs to both"),
    (lambda fingers: fingers["ring"].__setitem__(0, "{side}_ring_MCP"), "missing from the model"),
    (lambda fingers: fingers["pinky"].append("{side}_hand_C_MC"), "not below"),
])
def test_finger_map_must_partition_the_bodies_below_each_wrist(prepared_robot, tmp_path, monkeypatch, change, message):
    semantics, _ = loaded(prepared_robot)
    model = mujoco.MjModel.from_xml_path(str(prepared_robot / "robot.xml"))
    data = OmegaConf.to_container(OmegaConf.load(model_module.finger_map("sharpa_wave")))
    change(data["fingers"])
    (tmp_path / "evaluation/hands/sharpa_wave").mkdir(parents=True)
    OmegaConf.save(OmegaConf.create(data), tmp_path / "evaluation/hands/sharpa_wave/fingers.yaml")
    monkeypatch.setattr(model_module, "config_directory", lambda: tmp_path)
    with pytest.raises(ValueError, match=message):
        finger_regions(model, "sharpa_wave", semantics["hands"])



# A fixed pelvis with a leg on one branch and a torso, arm, palm and finger on the other.
LEGGED = """<mujoco>
  <worldbody>
    <body name="pelvis" pos="0 0 1">
      <geom type="sphere" size=".05"/>
      <body name="thigh"><joint name="leg" axis="0 1 0"/><geom type="sphere" size=".05"/></body>
      <body name="torso">
        <joint name="waist" axis="0 0 1"/><geom type="sphere" size=".05"/>
        <body name="upper_arm">
          <joint name="right_shoulder" axis="0 1 0"/><geom type="sphere" size=".05"/>
          <body name="right_palm" pos=".3 0 0">
            <geom type="sphere" size=".03"/>
            <body name="right_index_body"><joint name="right_index" axis="0 1 0"/><geom type="sphere" size=".02"/></body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position joint="leg" kp="10"/><position joint="waist" kp="10"/>
    <position joint="right_shoulder" kp="10"/><position joint="right_index" kp="1"/>
  </actuator>
</mujoco>"""


def _legged(body):
    return {"body": {"joints": body, "control": "position"}, "hands": {"right": {
        "wrist_body": "right_palm", "wrist_frame_in_body": [0, 0, 0, 1, 0, 0, 0],
        "arm": {"joints": ["right_shoulder"], "control": "position"},
        "fingers": {"joints": ["right_index"], "control": "position"}}}}


def test_body_joints_may_lie_off_every_wrist_chain():
    """A leg belongs to the body without lying on the wrist chain, which is the waist and then the arm."""
    model = mujoco.MjModel.from_xml_string(LEGGED)
    identity = {"arm": "legged", "hand": "one"}
    semantics = model_semantics(model, _legged(["leg", "waist"]), ["right"], identity)
    assert h2r_io.joint_roles(semantics) == {
        "leg": {"group": "body", "side": None, "control": "position"},
        "waist": {"group": "body", "side": None, "control": "position"},
        "right_shoulder": {"group": "arm", "side": "right", "control": "position"},
        "right_index": {"group": "fingers", "side": "right", "control": "position"}}
    with pytest.raises(ValueError, match="every robot joint exactly once"):  # The leg must belong to a group.
        model_semantics(model, _legged(["waist"]), ["right"], identity)


def test_servos_are_resolved_by_joint_name_not_by_order():
    model = mujoco.MjModel.from_xml_string(LEGGED)
    semantics = model_semantics(model, _legged(["leg", "waist"]), ["right"], {"arm": "legged", "hand": "one"})
    names = list(reversed(semantics["joint_names"]))
    mapping = actuator_map(model, names)
    assert list(mapping) == names
    for name, index in mapping.items():
        assert model.actuator_trnid[index, 0] == model.joint(name).id
