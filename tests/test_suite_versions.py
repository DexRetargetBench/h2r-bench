"""Every suite version directory stays complete and checkable without source data (docs/suites/README.md)."""

import re
import xml.etree.ElementTree as ET

from omegaconf import OmegaConf
import pytest

from h2r_bench.config import RELEASE, suite_version_directory, suite_version_sha256, suite_versions, suites_directory
from h2r_bench.preprocess.config import check_keys, compose_config, preprocess_directory
from h2r_bench.preprocess.datasets import NAMES
from h2r_bench.robots.model import compose_config as robot_config, robot_names, robot_source, validate_robot
from h2r_io.files import read_json

# Released versions whose configuration main can no longer compose; each rebuilds only on its tag (docs/suites/README.md).
REBUILD_ON_TAG_ONLY = set()
VERSIONS = suite_versions()


def test_set1_v0_5_adds_wuji_and_updates_solver_limit_and_five_table_heights():
    old, new = suite_version_directory("v0.4"), suite_version_directory("set1-v0.5")

    def files(root, *parts):
        return {path.relative_to(root).as_posix(): path.read_bytes() for part in parts
                for path in sorted((root / part).rglob("*")) if path.is_file()}

    shared = ("preprocess", "physics", "robot/vw_free_sharpa_wave")
    before, after = files(old, *shared), files(new, *shared)
    physics = OmegaConf.create(before.pop("physics/mujoco.yaml").decode())
    physics.iterations = 100
    assert OmegaConf.create(after.pop("physics/mujoco.yaml").decode()) == physics

    adjustments_mm = {
        "arctic/sequences/s10-phone_use_01_retake.yaml": 2.5,
        "hot3d/sequences/P0001_9b6feab7_seg017.yaml": -3.9,
        "hot3d/sequences/P0001_a9d6c83d_seg017.yaml": 0.9,
        "hot3d/sequences/P0010_086ff32a_seg002.yaml": 3.0,
        "hot3d/sequences/P0013_a2b36677_seg007.yaml": 2.9,
    }
    for sequence, delta in adjustments_mm.items():
        path = f"preprocess/{sequence}"
        original = OmegaConf.create(before.pop(path).decode())
        updated = OmegaConf.create(after.pop(path).decode())
        assert (updated.scene.table.height_m - original.scene.table.height_m) * 1000 == pytest.approx(delta)
        original.scene.table.height_m = updated.scene.table.height_m
        original.evidence.table.note = updated.evidence.table.note
        assert updated == original, path
    assert after == before
    assert (new / "robot/vw_free_sharpa_wave.yaml").read_bytes() == (old / "robot/vw_free_sharpa_wave.yaml").read_bytes()
    suite = OmegaConf.load(new / "suite/default.yaml")
    assert list(suite.robots) == ["vw_free_sharpa_wave", "vw_free_wuji_hand2_2"]
    assert dict(suite.datasets) == dict(OmegaConf.load(old / "suite/default.yaml").datasets)


@pytest.mark.parametrize("version", [v for v in VERSIONS if (suite_version_directory(v) / RELEASE).is_file()])
def test_released_versions_keep_their_recorded_content(version):
    release = read_json(suite_version_directory(version) / RELEASE)
    assert release["suite_version"] == version
    assert suite_version_sha256(version) == release["suite_version_sha256"], f"suites/{version} changed after release"


@pytest.mark.parametrize("version", VERSIONS)
def test_robot_models_pin_every_file_they_use(version):
    meshes = (suites_directory() / "_meshes").resolve()
    assert robot_names(version)
    for name in robot_names(version):
        source, manifest = robot_source(version, name)  # Checks every pinned file's SHA-256.
        assert {p.name for p in source.iterdir()} == {*manifest["files_sha256"], "manifest.yaml"}
        for model in [manifest["mjcf"], manifest["urdf"], *manifest["hand_urdfs"].values()]:
            references = re.findall(r'\bfile(?:name)?="([^"]+)"', (source / model).read_text())
            assert references, model
            for reference in references:
                path = (source / reference).resolve()
                assert path.is_relative_to(meshes), f"{name}/{model}: {reference} is outside suites/_meshes"
                assert path.relative_to(meshes).as_posix() in manifest["shared_files_sha256"], reference


@pytest.mark.parametrize("version", [v for v in VERSIONS if v not in REBUILD_ON_TAG_ONLY])
def test_each_hand_uses_its_own_side_meshes(version):
    """A geom of a left_/right_ body uses a mesh of that side's folder or one byte-identical to it."""
    for name in robot_names(version):
        source, manifest = robot_source(version, name)
        root = ET.parse(source / manifest["mjcf"]).getroot()
        files = {mesh.get("name"): (source / mesh.get("file")).resolve() for mesh in root.iter("mesh")}
        checked = _check_side_meshes(root.find("worldbody"), None, files, f"{version} {name}")
        assert checked, f"{version} {name}: no mesh geoms on left_/right_ bodies"


def _check_side_meshes(body, side, files, label):
    """Check the mesh geoms of a body subtree against their side; return how many were checked."""
    side = next((s for s in ("left", "right") if body.get("name", "").startswith(f"{s}_")), side)
    other = {"left": "right", "right": "left"}.get(side)
    checked = 0
    for geom in body.findall("geom"):
        path = files.get(geom.get("mesh"))
        if path is None or other is None:
            continue
        checked += 1
        if path.parent.name == other:
            counterpart = path.parent.parent / side / path.name
            assert counterpart.is_file() and counterpart.read_bytes() == path.read_bytes(), (
                f"{label}: {body.get('name')} uses {other}/{path.name}")
    return checked + sum(_check_side_meshes(child, side, files, label) for child in body.findall("body"))


@pytest.mark.parametrize("version", [v for v in VERSIONS if v not in REBUILD_ON_TAG_ONLY])
def test_every_sequence_configuration_composes_and_validates_without_source_data(version):
    root = preprocess_directory(version)
    datasets = [d for d in NAMES if (root / d / "sequences.yaml").is_file()]
    assert datasets
    for dataset in datasets:
        for path in sorted((root / dataset / "sequences").rglob("*.yaml")):
            profile = path.relative_to(root / dataset / "sequences").with_suffix("").as_posix()
            config = OmegaConf.to_container(
                compose_config(version, [f"+{dataset}/sequences@_global_={profile}"]), resolve=True)
            try:
                check_keys(config)
            except ValueError as error:
                raise AssertionError(f"{version} {dataset}/{profile}: {error}") from None


@pytest.mark.parametrize("version", [v for v in VERSIONS if v not in REBUILD_ON_TAG_ONLY])
def test_every_robot_configuration_validates(version):
    for name in robot_names(version):
        robot = OmegaConf.to_container(robot_config(version, [f"robot={name}"]).robot, resolve=True)
        validate_robot(robot, version)


def test_a_version_is_named_explicitly():
    for version in (None, "missing"):
        with pytest.raises(ValueError, match=r"Available: "):
            suite_version_directory(version)
    assert "_meshes" not in VERSIONS
