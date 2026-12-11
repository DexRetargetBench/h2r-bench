"""HOI4D: per-frame camera poses move hand and object into the first camera frame; hand gaps are listed spans."""

import json
import pickle

import numpy as np
import pytest

from h2r_bench.preprocess.hoi4d import dataset
from h2r_bench.preprocess.quality import VALIDITY_DEFAULTS

SEQUENCE = "ZY20210800001/H1/C12/N26/S165/s01/T1"


def write_mesh(root):
    import trimesh

    folder = root / "HOI4D_CAD_Model_for_release" / "rigid" / "Kettle"
    folder.mkdir(parents=True)
    trimesh.creation.box([0.1, 0.1, 0.1]).export(folder / "026.obj")


def write_sequence(root, missing=(), padded=False):
    write_mesh(root)
    annotations = root / "HOI4D_annotations" / SEQUENCE
    (annotations / "objpose").mkdir(parents=True)
    (annotations / "3Dseg").mkdir()
    blocks = []
    for i in range(dataset.FRAMES):
        camera = np.eye(4)
        camera[0, 3] = 0.01 * i  # the camera moves along x
        blocks.append(f"{i} {i} {i + 1}\n" + "\n".join(" ".join(f"{x:.8f}" for x in row) for row in camera))
        name = f"{i:05d}.json" if padded else f"{i}.json"
        (annotations / "objpose" / name).write_text(json.dumps({"dataList": [{
            "center": {"x": 0.0, "y": 0.0, "z": 0.5}, "rotation": {"x": 0.0, "y": 0.0, "z": 0.0}}]}))
    (annotations / "3Dseg" / "output.log").write_text("\n".join(blocks) + "\n")
    hands = root / "Hand_pose" / "handpose_right_hand" / SEQUENCE
    hands.mkdir(parents=True)
    for i in range(dataset.FRAMES):
        if i not in missing:
            with (hands / f"{i}.pickle").open("wb") as stream:
                pickle.dump({"poseCoeff": np.zeros(48), "beta": np.zeros(10), "trans": np.array([0.0, 0.1, 0.4])}, stream)


def config(start, end, interpolated=None):
    return {"sequence": SEQUENCE, "start": start, "end": end, "object_profile": ["Kettle_026"],
            "source_to_benchmark": np.eye(4).tolist(), "quality": {"validity": VALIDITY_DEFAULTS},
            "segment": {"interpolated": interpolated or {}, "max_interpolated_frames": 7},
            "rest_fixing": {"enabled": False}}


@pytest.mark.parametrize("padded", [False, True])
def test_hand_and_object_are_moved_by_each_frames_camera(tmp_path, synthetic_mano, padded):
    write_sequence(tmp_path, padded=padded)
    reference, arrays = dataset.read_sequence(tmp_path, config(10, 13), tmp_path)
    np.testing.assert_allclose(arrays["part_pos_m"][:, 0], [[0.10, 0, 0.5], [0.11, 0, 0.5], [0.12, 0, 0.5]], atol=1e-9)
    np.testing.assert_allclose(arrays["right_mano_trans"][:, 0], [0.10, 0.11, 0.12], atol=1e-9)
    np.testing.assert_allclose(arrays["time_s"], np.arange(3) / 15)
    assert reference["mano"]["sides"] == ["right"]


def test_hand_gaps_must_be_the_listed_spans(tmp_path, synthetic_mano):
    write_sequence(tmp_path, missing=(11, 12))
    with pytest.raises(ValueError, match="interpolated spans"):
        dataset.read_sequence(tmp_path, config(10, 14), tmp_path)
    _, arrays = dataset.read_sequence(tmp_path, config(10, 14, {"right": [[11, 13]]}), tmp_path)
    np.testing.assert_allclose(arrays["right_mano_trans"][:, 0], [0.10, 0.11, 0.12, 0.13], atol=1e-9)


def test_a_resting_object_is_held_still_with_its_frame():
    count = 20
    pos = np.zeros((count, 3))
    pos[:, 2] = 0.5 + 0.004 * np.sin(np.arange(count))  # annotation wobble at rest
    pos[12:, 0] = np.linspace(0, 0.2, 8)                 # then carried away
    quat = np.tile([1.0, 0, 0, 0], (count, 1))
    joints = np.full((count, 21, 3), 1.0)                # the hand is far ...
    joints[12:] = pos[12:, None]                         # ... until it holds the object
    points = np.array([[0.0, 0, 0], [0.05, 0, 0]])
    settings = {"enabled": True, "contact_distance_m": 0.03, "min_rest_s": 0.2, "ramp_s": 0.0}
    corrections, rests = dataset.rest_corrections(pos, quat, joints, points, settings)
    assert rests == [(0, 12)]
    held = np.einsum("nij,nj->ni", corrections[:12, :3, :3], pos[:12]) + corrections[:12, :3, 3]
    np.testing.assert_allclose(held, np.broadcast_to(np.median(pos[:12], axis=0), held.shape), atol=1e-12)
    np.testing.assert_allclose(corrections[12:], np.broadcast_to(np.eye(4), (8, 4, 4)))
