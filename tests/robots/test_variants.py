"""Verify every hand selection against the bimanual source model and the package files.

No robot of a supported suite version is packaged by task, so these tests use a copy of v0.2 in which
the virtual wrist is (hand_selection: by_task).
"""

from pathlib import Path
import xml.etree.ElementTree as ET

from omegaconf import OmegaConf
import pytest

import h2r_io
from h2r_bench.config import suite_version_directory
from h2r_bench.robots.model import compiled_parameters, compose_config, model_semantics, prepare_robot

VERSION = "v0.2"  # Tests name one suite version explicitly.

mujoco = pytest.importorskip("mujoco")

FINGERS = 22  # Finger joints per Sharpa Wave hand; each wrist adds one free joint.
URDF_WRIST = 6  # The URDFs expand the free wrist into three slides and three hinges.
SELECTIONS = (["left"], ["right"], ["left", "right"])
SOURCE = suite_version_directory(VERSION) / "robot" / "vw_free_sharpa_wave"
SOURCE_MJCF = SOURCE / OmegaConf.load(SOURCE / "manifest.yaml").mjcf


@pytest.fixture(scope="module", autouse=True)
def by_task_suites(tmp_path_factory):
    from suite_copies import by_task_suites

    with by_task_suites(tmp_path_factory.mktemp("suites")) as root:
        yield root


def configured_source(config):
    """The bimanual source model with the configured carriage, which prepare-robot writes."""
    servo = config["robot"]["physics"]["pose_servo"]
    spec = mujoco.MjSpec.from_file(str(SOURCE_MJCF))
    for side in ("left", "right"):
        carriage = spec.body(f"{side}_wrist_carriage")
        carriage.mass, carriage.inertia = servo["translation"]["mass"], [servo["rotation"]["inertia"]] * 3
    return spec.compile()


def selection(hands, output):
    return OmegaConf.to_container(compose_config(VERSION, [f"hands=[{','.join(hands)}]", f"output_root={output}"]), resolve=True)


@pytest.fixture(scope="module")
def output_root(tmp_path_factory, by_task_suites):
    # One root for the module: a selection requested by several tests is built once and then reused.
    return tmp_path_factory.mktemp("robots")


@pytest.fixture(scope="module", params=SELECTIONS, ids="-".join)
def variant(request, output_root):
    config = selection(request.param, output_root)
    path = prepare_robot(config)
    package = h2r_io.load_robot(path)
    return config, path, package.semantics, package.compiled


def test_model_shape_source_dynamics_and_resource_closure(variant, output_root):
    config, path, semantics, compiled = variant
    hands = config["hands"]
    assert path.parent == output_root / f"vw_free_sharpa_wave-{'-'.join(hands)}" and len(path.name) == 12
    package = h2r_io.load_robot(path)
    assert (package.name, package.hands) == ("vw_free_sharpa_wave", tuple(hands))
    model = mujoco.MjModel.from_xml_path(str(package.mjcf))
    n = len(hands)
    assert (model.njnt, model.nq, model.nv, model.nu) == ((1 + FINGERS) * n, (7 + FINGERS) * n, (6 + FINGERS) * n,
                                                        FINGERS * n)
    roles = h2r_io.joint_roles(semantics)
    arms = [name for name, role in roles.items() if role["group"] == "arm"]
    assert sum(role["group"] == "fingers" for role in roles.values()) == FINGERS * len(hands)
    assert len(arms) == len(hands) and semantics["joint_groups"] == {}
    assert (semantics["arm"], semantics["hand"]) == ("vw_free", "sharpa_wave")
    assert semantics["hands"] == {side: config["robot"]["hands"][side] for side in hands}
    # Read by name from the bimanual source, so a selection is compared with its own hands only.
    original = compiled_parameters(mujoco.MjModel.from_xml_path(str(SOURCE_MJCF)), semantics)
    assert compiled["geoms"].keys() == original["geoms"].keys()
    assert compiled["excluded_body_pairs"] == original["excluded_body_pairs"]
    # The package writes the configured carriage; MuJoCo 4 resolves a finger dampratio with the coupled inertia,
    # so a finger kv given by dampratio follows the carriage.
    reference = compiled_parameters(configured_source(config), semantics)
    assert compiled["bodies"] == reference["bodies"]
    for joint_name, joint in compiled["joints"].items():
        expected = dict(reference["joints"][joint_name])
        if "ctrl_limited" in expected:  # The configuration decides target clipping, not the source model.
            expected["ctrl_limited"] = config["robot"]["physics"]["actuator_ctrl_limited"]
        if len(hands) == 1 and "kv" in expected:
            # A dampratio gain is resolved in the smaller model; only its last bits may differ.
            expected["kv"] = pytest.approx(expected["kv"], rel=1e-12, abs=0)
        assert joint == expected
    assert model.nmesh == len(compiled["meshes"])  # No mesh of a removed hand is left unused.
    for mesh_name, mesh in compiled["meshes"].items():
        assert mesh["vertices"] == original["meshes"][mesh_name]["vertices"]
        assert mesh["hull_vertices"] is None or mesh["hull_vertices"] <= 64
    # The package names one URDF for all its hands and one per hand; no other model file is shipped.
    assert set(package.hand_urdfs) == set(hands)
    assert (package.urdf in package.hand_urdfs.values()) == (len(hands) == 1)
    assert sorted(path.rglob("*.urdf")) == sorted({package.urdf, *package.hand_urdfs.values()})
    assert not list((path / "assets").rglob("*.xml"))
    # Both formats retain local file references, and every shipped mesh is referenced.
    referenced = set()
    for file in (package.mjcf, package.urdf, *package.hand_urdfs.values()):
        for mesh in ET.parse(file).iter("mesh"):
            resource = mesh.get("file", mesh.get("filename"))
            assert not Path(resource).is_absolute()
            assert (file.parent / resource).resolve().is_relative_to(path)
            assert (file.parent / resource).is_file()
            referenced.add((file.parent / resource).resolve())
    assert {file for file in (path / "assets/sharpa_wave/meshes").rglob("*") if file.is_file()} == referenced


def test_bimanual_package_keeps_the_whole_source_model(output_root):
    config = selection(["left", "right"], output_root)
    path = prepare_robot(config)
    robot, semantics = config["robot"], h2r_io.load_robot(path).semantics
    source = configured_source(config)
    model = mujoco.MjModel.from_xml_path(str(path / "robot.xml"))
    for count in ("njnt", "nu", "nbody", "ngeom", "nmesh", "nexclude"):
        assert getattr(model, count) == getattr(source, count)
    # Joint, actuator and body names keep the source order; joint and actuator orders are independent.
    assert semantics == model_semantics(source, robot, ["left", "right"], {"arm": "vw_free", "hand": "sharpa_wave"})
    assert semantics["joint_names"] != semantics["actuator_joint_names"]


@pytest.mark.parametrize("side", ["left", "right"])
def test_single_hand_package_holds_exactly_that_hand(output_root, side):
    other = "left" if side == "right" else "right"
    one, both = (h2r_io.load_robot(prepare_robot(selection(hands, output_root))) for hands in ([side], ["left", "right"]))

    def own(names):
        # Every model prefixes the joints, actuators and bodies of a hand with its side.
        return [item for item in names if not item.startswith(other + "_")]

    hand = both.semantics["hands"][side]
    assert one.semantics["hands"] == {side: hand}
    # The bimanual names and order survive.
    for key in ("joint_names", "actuator_names", "actuator_joint_names", "body_names"):
        assert one.semantics[key] == own(both.semantics[key])
    for key in ("joint_order", "actuator_order"):
        assert one.compiled[key] == own(both.compiled[key])
    for key in ("bodies", "geoms"):  # Geoms are listed as <body>/<index>.
        assert one.compiled[key] == {item: both.compiled[key][item] for item in own(both.compiled[key])}
    excluded = [pair for pair in both.compiled["excluded_body_pairs"] if own(pair) == pair]
    assert one.compiled["excluded_body_pairs"] == excluded
    assert 0 < len(excluded) < len(both.compiled["excluded_body_pairs"])
    assert mujoco.MjModel.from_xml_path(str(one.mjcf)).nexclude == len(excluded)
    assert all(both.compiled["meshes"][mesh] == value for mesh, value in one.compiled["meshes"].items())
    # Only this hand's URDF is shipped, unchanged.
    assert one.urdf.read_bytes() == both.hand_urdfs[side].read_bytes()
    urdf = ET.parse(one.urdf).getroot()
    assert not [node.get("name") for tag in ("joint", "link") for node in urdf.iter(tag)
                if node.get("name").startswith(other + "_")]
    assert sum(joint.get("type") != "fixed" for joint in urdf.iter("joint")) == URDF_WRIST + len(hand["fingers"]["joints"])


@pytest.mark.parametrize("hands", [None, [], ["both"], ["right", "right"], "right"])
def test_invalid_hand_selection_is_rejected_before_writing(tmp_path, hands):
    value = selection(["right"], tmp_path)
    if hands is None:
        del value["hands"]
    else:
        value["hands"] = hands
    with pytest.raises(ValueError):
        prepare_robot(value)
    assert not list(tmp_path.iterdir())
