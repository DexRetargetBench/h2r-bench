"""DexterHand: left-hand-only sessions, source-origin MANO rotation, -Z up and generated primitives."""

import json
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
import pytest
from scipy.spatial.transform import Rotation

from h2r_bench.preprocess.config import preprocess_directory
from h2r_bench.preprocess import collision_geometry as collision_module
from h2r_io.files import sha256
from h2r_bench.preprocess.bundle import load_bundle
from h2r_bench.preprocess.config import check_keys, compose_config
from h2r_bench.preprocess.dexterhand import assets, dataset
from h2r_bench.preprocess.pipeline import preprocess_human_demo

VERSION = "v0.4"  # Tests name one suite version explicitly.

trimesh = pytest.importorskip("trimesh")
REST_WRIST = np.array([.01, .02, .03])


def write_session(root, session="Cuboid_00", count=12, starts=(0,), size=(.15, .04, .04), **changes):
    """A 60 Hz release and its 20 Hz source with the official keys; the hand turns about source X."""
    root.mkdir(parents=True, exist_ok=True)
    t = np.arange(count)
    arrays = dict(hand_translations=np.c_[t * .001, np.full(count, .1), np.full(count, -.2)],
                  hand_orientations_axis_angle=np.c_[t * .05, np.zeros(count), np.zeros(count)],
                  hand_poses=np.zeros((count, 45)), hand_shapes=np.tile(np.arange(10) * .1, (count, 1)),
                  object_translations=np.c_[np.zeros(count), np.full(count, .05), np.full(count, -.25)],
                  object_orientations_quat_xyzw=np.tile([0., 0., 0., 1.], (count, 1)))
    arrays.update(changes)
    kind = session.rsplit("_", 1)[0]
    for fps, n, segment in ((60, count, list(starts)), (20, count // 3, [s // 3 for s in starts])):
        meta = dict(mocap_session_name=session, index_init_frame=segment, fps=fps, object_class=kind,
                    object_size=list(size), invalid_point_value=np.array([-1000.] * 3))
        np.savez(root / f"{session}-fps_{fps}.npz", metadata=np.array(meta, dtype=object),
                 **{k: v[:n] for k, v in arrays.items()})
    return root / f"{session}-fps_60.npz"


@pytest.fixture
def dexter_config(tmp_path, monkeypatch, synthetic_mano):
    from h2r_io import mano as common
    monkeypatch.setattr(common, "rest_wrist", lambda *_args, **_options: REST_WRIST)
    config = OmegaConf.to_container(compose_config(VERSION, [
        "+dexterhand/sequences@_global_=Cuboid_00_16200", "start=0", "end=12",
        f"input.dexterhand_root={tmp_path / 'dexterhand'}", f"input.mano_root={tmp_path / 'mano'}",
        f"output_root={tmp_path / 'outputs'}", f"collision_cache={tmp_path / 'collision'}",
    ]), resolve=True)
    source = write_session(tmp_path / "dexterhand")
    (tmp_path / "mano").mkdir()
    for side in ("LEFT", "RIGHT"):
        (tmp_path / "mano" / f"MANO_{side}.pkl").write_bytes(b"synthetic model; decoder injected")
    config["physical"]["bodies"]["cuboid"]["source_mesh_sha256"] = sha256(source)
    config["scene"]["table"].update(height_m=-.5, center_xy_m=[0., 0.], size_xy_m=[1., 1.])

    def collision(mesh, settings, cache, destination, name):
        mesh.convex_hull.export(destination / f"{name}_collision.obj")
        return [f"meshes/{name}_collision.obj"]
    monkeypatch.setattr(collision_module, "build_collision", collision)
    return config


def test_left_hand_rotates_about_the_source_origin_and_minus_z_becomes_up(dexter_config):
    root = Path(dexter_config["input"]["dexterhand_root"])
    dexter_config.update(start=3, end=9)
    reference, arrays = dataset.read_sequence(root, dexter_config, Path(dexter_config["input"]["mano_root"]))
    assert reference["mano"]["sides"] == ["left"] and not any(k.startswith("right_") for k in arrays)
    assert reference["frame_convention"]["native_20hz_frame_range"] == [1, 3]
    np.testing.assert_allclose(arrays["source_time_s"], np.arange(3, 9) / 60)
    np.testing.assert_allclose(arrays["time_s"], np.arange(6) / 60)
    flip = np.diag([1., -1., -1.])
    np.testing.assert_allclose(arrays["part_pos_m"][:, 0], np.tile([0., -.05, .25], (6, 1)))
    hand = Rotation.from_rotvec(np.c_[np.arange(3, 9) * .05, np.zeros((6, 2))])
    # Official: world = R v + t with v from the zero-orientation hand, whose wrist is the rest wrist.
    wrist = hand.apply(REST_WRIST) + np.c_[np.arange(3, 9) * .001, np.full(6, .1), np.full(6, -.2)]
    np.testing.assert_allclose(arrays["left_mano_trans"], wrist @ flip.T)
    expected = (Rotation.from_matrix(flip) * hand).as_quat(scalar_first=True)
    np.testing.assert_allclose(np.abs(np.sum(arrays["left_mano_quat"][:, 0] * expected, axis=-1)), 1, atol=1e-12)
    object_up = Rotation.from_quat(arrays["part_quat_wxyz"][:, 0], scalar_first=True).apply([0, 0, 1])
    np.testing.assert_allclose(object_up, np.tile([0, 0, -1], (6, 1)), atol=1e-12)


@pytest.mark.parametrize("change, message", [
    (dict(starts=(0, 6)), "sequence boundary"),
    (dict(object_translations=np.r_[np.full((1, 3), -1000.), np.zeros((11, 3))]), "object is missing"),
    (dict(hand_shapes=np.r_[np.zeros((6, 10)), np.ones((6, 10))]), "hand shape changes"),
    (dict(size=(.15, .04, .05)), "Configured primitive differs"),
])
def test_windows_with_boundaries_missing_objects_or_other_geometry_are_rejected(dexter_config, change, message):
    root = Path(dexter_config["input"]["dexterhand_root"])
    write_session(root, **change)
    with pytest.raises(ValueError, match=message):
        dataset.read_sequence(root, dexter_config, Path(dexter_config["input"]["mano_root"]))


def test_the_60hz_release_must_triple_the_20hz_source(dexter_config):
    root = Path(dexter_config["input"]["dexterhand_root"])
    with np.load(root / "Cuboid_00-fps_20.npz", allow_pickle=True) as data:
        arrays = {key: data[key] for key in data.files}
    np.savez(root / "Cuboid_00-fps_20.npz", **{k: v if k == "metadata" else v[:3] for k, v in arrays.items()})
    with pytest.raises(ValueError, match="frame 3k"):
        dataset.read_sequence(root, dexter_config, Path(dexter_config["input"]["mano_root"]))


@pytest.mark.parametrize("kind, size, volume", [
    ("Cuboid", [.15, .04, .04], .15 * .04 * .04),
    ("Cylinder", [.055, .16], np.pi * .0275**2 * .16),
    ("Plate", [.1, .01], np.pi * .05**2 * .01),
    ("Prism", [.05, .16], np.sqrt(3) / 4 * .05**2 * .16),
    ("Ring", [.1, .08, .04], np.pi * (.05**2 - .04**2) * .04),
])
def test_primitives_are_closed_solids_with_the_official_axes(kind, size, volume):
    mesh = assets.primitive(kind, size)
    assert mesh.is_volume
    np.testing.assert_allclose(mesh.volume, volume, rtol=2e-3)
    np.testing.assert_allclose(mesh.center_mass, 0, atol=1e-12)
    if kind != "Cuboid":  # The axis of revolution or extrusion is local Y.
        np.testing.assert_allclose(mesh.bounds[:, 1], [-size[-1] / 2, size[-1] / 2])
    if kind == "Prism":  # Official vertex angles 2*pi*i/3 + pi/6 + pi put one vertex on +Z.
        radius = size[0] / np.sqrt(3)
        np.testing.assert_allclose(mesh.bounds[:, 2], [-radius / 2, radius])
        np.testing.assert_allclose(mesh.bounds[:, 0], [-size[0] / 2, size[0] / 2])
    if kind == "Ring":
        rho = np.hypot(mesh.vertices[:, 0], mesh.vertices[:, 2])
        np.testing.assert_allclose(sorted(set(np.round(rho, 9))), [.04, .05])


def test_physical_bundle_holds_only_the_left_hand(dexter_config):
    bundle = load_bundle(preprocess_human_demo(dexter_config))
    assert bundle.reference["task"]["hand_sides"] == ["left"]
    assert bundle.reference["object_geometry"]["part_order"] == ["cuboid"]
    assert not any(name.startswith("right_") for name in bundle.arrays)
    np.testing.assert_allclose(bundle.arrays["left_joints_m"][:, 0], bundle.arrays["left_mano_trans"], atol=1e-6)
    assert json.loads((bundle.path / "readiness.json").read_text())["ready"]
    visual = trimesh.load_mesh(bundle.path / "meshes/cuboid_visual.obj", process=False)
    np.testing.assert_allclose(visual.extents, [.15, .04, .04])
    dexter_config["task"]["hand_sides"] = ["left", "right"]
    with pytest.raises(ValueError, match="not all recorded by the source"):
        preprocess_human_demo(dexter_config)


def test_included_profiles_have_nominal_physics_matching_their_primitive():
    root = preprocess_directory(VERSION) / "dexterhand"
    for profile in OmegaConf.load(root / "sequences.yaml").included:
        config = OmegaConf.to_container(compose_config(VERSION, [f"+dexterhand/sequences@_global_={profile}"]), resolve=True)
        check_keys(config)
        # The window starts on a 20 Hz source frame named by the profile.
        assert profile == f"{config['sequence']}_{config['start']}" and config["start"] % 3 == 0
        (name, body), = config["physical"]["bodies"].items()
        assert config["physical"]["roots"] == config["physical"]["scoring_parts"] == [name]
        assert body["source_id"] == config["sequence"]
        mesh = assets.primitive(config["primitive"]["object_class"], config["primitive"]["size_m"])
        np.testing.assert_allclose(body["com_m"], mesh.center_mass, atol=1e-12)
        np.testing.assert_allclose(body["inertia_kg_m2"], mesh.moment_inertia * body["mass_kg"] / mesh.volume,
                                   rtol=1e-6, atol=1e-12)
