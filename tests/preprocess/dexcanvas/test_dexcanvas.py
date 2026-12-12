"""DexCanvas: a trajectory is one row group, found through the manifest; the hand frame turns into MANO's."""

import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

from h2r_bench.preprocess.dexcanvas import dataset


def write_shard(root, frames=6, rate=200.0):
    times = (np.arange(frames) / rate).tolist()
    hand_rotation = np.tile([0.0, 0.0, 0.3], (frames, 1))
    pose = np.zeros((frames, 48))
    pose[:, 5] = 0.2  # first finger joint about z
    rows = []
    for index in (1, 2):
        rows.append({"trajectory_id": f"traj_{index:08d}", "frame_rate_hz": rate, "timestamps_s": times,
                     "hands": [{"side": "right", "mano_shape": [0.0] * 10,
                                "global_position_world_m": [[0.1, 0.2, 0.3 + 0.01 * i] for i in range(frames)],
                                "global_rotation_world_rotvec_rad": hand_rotation.tolist(),
                                "mano_pose_rotvec_rad": pose.tolist()}],
                     "objects": [{"category": "banana", "position_world_m": [[0.0, 0.0, 0.02]] * frames,
                                  "rotation_world_rotvec_rad": [[0.0, 0.0, 0.1]] * frames}]})
    (root / "data").mkdir(parents=True)
    with pq.ParquetWriter(root / "data" / "train-00000.parquet", pa.Table.from_pylist(rows[:1]).schema) as writer:
        for row in rows:  # one row group per trajectory
            writer.write_table(pa.Table.from_pylist([row]))
    (root / "data" / "manifest.json").write_text(json.dumps({"shards": [
        {"path": "data/train-00000.parquet", "row_start": 0, "row_end_exclusive": 2}]}))


def test_a_trajectory_is_read_with_the_mano_wrist_frame(tmp_path):
    write_shard(tmp_path)
    reference, arrays = dataset.read_sequence(tmp_path, {"trajectory": "traj_00000002", "start": 1, "end": 5})
    assert reference["source_frame_range"] == [1, 5] and reference["object_geometry"]["part_order"] == ["banana"]
    np.testing.assert_allclose(arrays["time_s"], np.arange(4) / 200)
    np.testing.assert_allclose(arrays["right_mano_trans"][0], [0.1, 0.2, 0.31])
    wrist = Rotation.from_quat(arrays["right_mano_quat"][0, 0], scalar_first=True)
    expected = Rotation.from_rotvec([0, 0, 0.3]) * Rotation.from_matrix(dataset.HAND_TO_MANO)
    assert (wrist.inv() * expected).magnitude() < 1e-9
    finger = Rotation.from_quat(arrays["right_mano_quat"][0, 1], scalar_first=True)
    np.testing.assert_allclose(finger.as_rotvec(), [0, 0, 0.2], atol=1e-12)


def test_a_trajectory_must_be_in_its_row_group(tmp_path):
    write_shard(tmp_path)
    with pytest.raises(ValueError, match="not in the manifest"):
        dataset.locate(tmp_path, "traj_00000003")


def test_a_trajectory_keeps_its_own_clock(tmp_path):
    write_shard(tmp_path, rate=120.0)
    reference, arrays = dataset.read_sequence(tmp_path, {"trajectory": "traj_00000001", "start": 0, "end": 3})
    assert reference["source_hz"] == 120.0
    np.testing.assert_allclose(arrays["time_s"], np.arange(3) / 120)
