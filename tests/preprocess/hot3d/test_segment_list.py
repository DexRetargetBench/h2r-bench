"""Profiles of a HOT3D segment list and the segment reader, on a copy of the version and a synthetic recording."""

import csv
import json
import shutil

import numpy as np
from omegaconf import OmegaConf
import pytest

trimesh = pytest.importorskip("trimesh")

from scipy.spatial.transform import Rotation

import h2r_bench.config
from h2r_bench.preprocess.config import check_keys, configuration_history, profile_config, segment_config
from h2r_bench.preprocess.hot3d import dataset
from h2r_io.files import sha256

VERSION = "segments-test"  # a copy of the released v0.4 with segment lists enabled
COUNT, OFFSET = 20, np.array([0.08, 0.0, 0.0])
WRIST_TURN = Rotation.from_euler("z", np.linspace(0, 120, COUNT)[:, None], degrees=True)


@pytest.fixture
def version(tmp_path, monkeypatch):
    """A copy of v0.4 as VERSION, whose HOT3D defaults allow segments and whose objects include the box `10`."""
    root = tmp_path / "suites"
    shutil.copytree(h2r_bench.config.suites_directory() / "v0.4", root / VERSION)
    defaults = root / VERSION / "preprocess" / "hot3d" / "hot3d_defaults.yaml"
    defaults.write_text(defaults.read_text().replace("reference_only: false\n", "reference_only: false\nsegment: null\n", 1))
    (root / "_meshes").symlink_to(h2r_bench.config.suites_directory() / "_meshes")
    monkeypatch.setattr(h2r_bench.config, "suites_directory", lambda: root)
    return root / VERSION / "preprocess" / "hot3d"


@pytest.fixture
def source(tmp_path, monkeypatch, synthetic_mano):
    """A recording with the left hand turning and carrying box `10`, and box `11` at rest.

    The left hand misses frames 5-7 and box 10 frames 10-12; the right hand is never recorded.
    """
    root = tmp_path / "hot3d"
    rec = root / "aria/P0001_test"
    rec.mkdir(parents=True)
    (root / "assets").mkdir()
    for uid in ("10", "11"):
        trimesh.creation.box([0.1, 0.1, 0.1]).export(root / f"assets/{uid}.glb")
    stamps = 50_000_000_000_000 + np.arange(COUNT) * 33_333_333
    wrist = np.stack([np.linspace(0, 0.3, COUNT), np.zeros(COUNT), np.full(COUNT, 0.2)], 1)
    meta = dict(version=4, have_hand_object_pose_gt=True, headset="Aria", recording_name="P0001_test",
                participant_id="P0001", object_uids=["10", "11"], object_names=["box", "cube"])
    (rec / "metadata.json").write_text(json.dumps(meta))
    with (rec / "mano_hand_pose_trajectory.jsonl").open("w") as f:
        for i, t in enumerate(stamps):
            hands = {} if 5 <= i < 8 else {"0": {"q": WRIST_TURN[i].as_quat(scalar_first=True).tolist(),
                                                  "t": wrist[i].tolist()}}
            f.write(json.dumps(dict(timestamp_ns=int(t), hand_poses=hands)) + "\n")
    held = wrist + WRIST_TURN.apply(OFFSET)
    with (rec / "dynamic_objects.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["object_uid", "timestamp[ns]", *[f"t_wo_{a}[m]" for a in "xyz"], *[f"q_wo_{a}" for a in "wxyz"]])
        for i, t in enumerate(stamps):
            if not 10 <= i < 13:
                writer.writerow(["10", int(t), *held[i], *WRIST_TURN[i].as_quat(scalar_first=True)])
            writer.writerow(["11", int(t), 0.5, 0.0, 0.05, 1, 0, 0, 0])
    (rec / "headset_trajectory.csv").write_text("t_wo_x[m],t_wo_y[m],t_wo_z[m]\n0,0,1\n")

    def params(frames, *_args):
        quat = np.zeros((len(frames), 16, 4))
        quat[:, :] = [1.0, 0, 0, 0]
        quat[:, 0] = [f["q"] for f in frames]
        return dict(quat=quat, trans=np.array([f["t"] for f in frames]), shape=np.zeros(10))

    monkeypatch.setattr(dataset, "parameters", params)
    return root, held


def fragment(root, interpolated):
    stamps = 50_000_000_000_000 + np.arange(COUNT) * 33_333_333
    rec = root / "aria/P0001_test"
    profile = "P0001_test_c00002_box"
    return {"profile": profile, "sequence": profile, "subject": "P0001", "object_profile": ["10"],
            "start": 0, "end": COUNT, "task": {"hand_sides": ["left"]},
            "segment": {"list": "segments", "objects": {"box": "10"}, "environment": ["11"],
                        "interpolated": interpolated, "max_interpolated_frames": 15, "contact_range": [2, 18]},
            "selection": {"variant": "segment_v1", "clip_id": profile, "recording": "P0001_test", "device": "aria",
                          "native_range": [0, COUNT], "timestamp_bounds_ns": [int(stamps[0]), int(stamps[-1])],
                          "source_to_benchmark": np.eye(4).tolist(),
                          "source_checksums": {n: sha256(rec / n) for n in dataset.SOURCE_FILES}},
            "physical": {"bodies": {"box": {"source_id": "10"}}, "roots": ["box"], "joints": {},
                         "scoring_parts": ["box"], "excluded_source_ids": ["11"],
                         "validation": {"max_fk_position_m": 0.01, "max_fk_rotation_deg": 1.0,
                                        "max_table_penetration_m": 0.02}},
            "scene": {"table": {"height_m": 0.0, "center_xy_m": [0.5, 0.0], "size_xy_m": [0.1, 0.1]}, "supports": {}}}


def write_object_profile(directory, root, uid):
    body = dict(source_id=uid, mass_kg=0.1, com_m=[0, 0, 0], inertia_kg_m2=np.diag([1e-4] * 3).tolist(),
                provenance="benchmark_nominal", basis="Synthetic test box",
                source_mesh_sha256=sha256(root / f"assets/{uid}.glb"))
    (directory / "objects" / f"{uid}.yaml").write_text(
        "# @package _global_\n" + OmegaConf.to_yaml({"physical": {"bodies": {"target": body}}}))


SPANS = {"left": [[5, 8]], "10": [[10, 13]]}


def test_a_listed_profile_composes_with_its_object_physics(version, source):
    root, _ = source
    write_object_profile(version, root, "10")
    records = [{"profile": "P0001_test_c00002_box", "status": "included", "reason": None,
                "config": fragment(root, SPANS)},
               {"profile": "P0001_test_c00050_cube", "status": "excluded", "reason": "objects_static", "config": None}]
    (version / "segments").mkdir(exist_ok=True)  # replaces the authored list of the copy
    (version / "segments" / "segments.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    config = OmegaConf.to_container(profile_config(VERSION, "hot3d", "P0001_test_c00002_box"), resolve=True)
    assert config["physical"]["bodies"]["box"]["mass_kg"] == 0.1 and config["segment"]["objects"] == {"box": "10"}
    check_keys(config)
    history = configuration_history(config)
    assert history["fields"]["physical.bodies.box.mass_kg"][-1]["layer"] == "object"
    assert history["config_files"][-1]["file"] == "hot3d/segments/segments.jsonl#P0001_test_c00002_box"
    with pytest.raises(ValueError, match="not included: objects_static"):
        profile_config(VERSION, "hot3d", "P0001_test_c00050_cube")


def test_the_reader_interpolates_the_listed_gaps_and_carries_held_objects_with_the_wrist(version, source):
    root, held = source
    write_object_profile(version, root, "10")
    config = OmegaConf.to_container(segment_config(VERSION, "hot3d", fragment(root, SPANS)), resolve=True)
    reference, arrays = dataset.read_sequence(root, config, root)
    assert reference["mano"]["sides"] == ["left"] and "right_mano_quat" not in arrays
    assert reference["object_geometry"]["part_order"] == ["10", "11"]
    assert np.allclose(arrays["part_pos_m"][:, 0], held, atol=1e-9)  # exact: the box is rigid in the hand
    rot = Rotation.from_quat(arrays["part_quat_wxyz"][:, 0], scalar_first=True)
    assert np.allclose((rot * WRIST_TURN.inv()).magnitude(), 0, atol=1e-9)
    assert np.allclose(arrays["left_mano_trans"][5:8, 0], np.linspace(0, 0.3, COUNT)[5:8])
    config["segment"]["interpolated"] = {"left": [[5, 8]]}
    with pytest.raises(ValueError, match="Missing samples of 10 differ"):
        dataset.read_sequence(root, config, root)


def test_the_bodies_of_a_listed_profile_may_come_back_in_any_order():
    from h2r_bench.preprocess.config import object_profiles

    config = {"dataset": "hot3d", "profile": "P", "segment": {"list": "segments"}, "object_profile": ["2", "1"],
              "physical": {"bodies": {"apple": {"source_id": "1"}, "box": {"source_id": "2"}}}}
    assert object_profiles(config) == ["2", "1"]
    config["object_profile"] = ["2"]
    with pytest.raises(ValueError, match="must list the segment's bodies"):
        object_profiles(config)


def test_a_segment_is_configured_in_the_key_order_of_its_list(version, source):
    """Authoring builds from the fragment in memory, the suite from the sorted list: both must give one package."""
    root, _ = source
    write_object_profile(version, root, "10")

    def reversed_order(value):
        if isinstance(value, dict):
            return {key: reversed_order(value[key]) for key in reversed(list(value))}
        return [reversed_order(item) for item in value] if isinstance(value, list) else value

    authored = reversed_order(fragment(root, SPANS))
    listed = json.loads(json.dumps(authored, sort_keys=True))
    configs = [OmegaConf.to_container(segment_config(VERSION, "hot3d", f), resolve=True) for f in (authored, listed)]
    assert json.dumps(configs[0]) == json.dumps(configs[1])
