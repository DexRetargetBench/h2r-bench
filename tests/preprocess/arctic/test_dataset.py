from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from h2r_bench.preprocess.arctic.dataset import object_part_poses, read_sequence

SEQUENCE = {"subject": "s01", "sequence": "scissors_use_01"}


@pytest.fixture
def raw(tmp_path, synthetic_mano):
    seq = tmp_path / "raw_seqs" / "s01"
    seq.mkdir(parents=True)
    obj = np.zeros((5, 7))
    obj[:, 0] = np.arange(5) / 10
    obj[:, 4:] = np.arange(15).reshape(5, 3) * 1000
    np.save(seq / "scissors_use_01.object.npy", obj)
    hand = dict(rot=np.zeros((5, 3)), pose=np.zeros((5, 45)),
                trans=np.ones((5, 3)), shape=np.zeros(10), fitting_err=np.zeros(5))
    np.save(seq / "scissors_use_01.mano.npy", dict(left=hand, right=hand))
    assets = tmp_path / "meta" / "object_vtemplates" / "scissors"
    assets.mkdir(parents=True)
    for name in ("bottom.obj", "top.obj", "object_params.json"):
        (assets / name).write_text("source fixture\n")
    return tmp_path


def test_crop_units_and_physical_clock(raw):
    manifest, data = read_sequence(raw, {**SEQUENCE, "start": 1, "end": 4}, raw)
    np.testing.assert_array_equal(data["source_frame"], [1, 2, 3])
    np.testing.assert_allclose(data["time_s"], [0, 1/30, 2/30])
    np.testing.assert_allclose(data["source_time_s"], [1/30, 2/30, 3/30])
    np.testing.assert_allclose(data["part_pos_m"][0], [[3, 4, 5], [3, 4, 5]])
    np.testing.assert_allclose(data["left_mano_trans"], 1)
    np.testing.assert_allclose(data["right_mano_trans"], 1)
    assert manifest["duration_s"] == pytest.approx(2/30)


def test_nonfinite_geometry_is_rejected(raw):
    path = raw / "raw_seqs/s01/scissors_use_01.object.npy"
    obj = np.load(path)
    obj[2, 4] = np.nan
    np.save(path, obj)
    with pytest.raises(ValueError, match="Non-finite"):
        read_sequence(raw, {**SEQUENCE, "start": 1, "end": 4}, raw)


def test_hinge_composes_in_object_frame():
    # Root +90 degrees about X sends local +Y to world +Z.
    root = np.array([[np.sqrt(.5), np.sqrt(.5), 0, 0]])
    pos, quat = object_part_poses(np.array([[1., 2., 3.]]), root, np.array([np.pi/2]))
    bottom = Rotation.from_quat(quat[0, 0], scalar_first=True).apply([1., 0., 0.])
    top = Rotation.from_quat(quat[0, 1], scalar_first=True).apply([1., 0., 0.])
    np.testing.assert_allclose(bottom, [1, 0, 0], atol=1e-12)
    np.testing.assert_allclose(top, [0, 0, -1], atol=1e-12)
    np.testing.assert_allclose(pos[0], [[1, 2, 3], [1, 2, 3]])


def test_full_turn_axis_angles_become_continuous_quaternions(demo_config):
    from h2r_bench.preprocess.bundle import load_bundle
    from h2r_bench.preprocess.pipeline import preprocess_human_demo

    path = Path(demo_config["input"]["arctic_root"]) / "raw_seqs/s01/box_use_01.object.npy"
    objects = np.load(path)
    objects[:, 3] = [0, 2 * np.pi, 0, 2 * np.pi, 0, 2 * np.pi]
    np.save(path, objects)
    bundle = load_bundle(preprocess_human_demo(demo_config))
    np.testing.assert_allclose(bundle.arrays["part_quat_wxyz"][:, 0, 0], 1)
