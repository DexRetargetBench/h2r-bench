"""HOI4D: per-frame camera poses move hand and object into the first camera frame; hand gaps are listed spans."""

import json
import pickle

import numpy as np
import pytest

from h2r_bench.preprocess.hoi4d import dataset
from h2r_bench.preprocess.quality import VALIDITY_DEFAULTS

SEQUENCE = "ZY20210800001/H1/C12/N26/S165/s01/T1"


def write_sequence(root, missing=(), padded=False):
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
            "segment": {"interpolated": interpolated or {}, "max_interpolated_frames": 7}}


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
