"""Read a DexCanvas trajectory: one Parquet row group of `data/train-*.parquet`, found through `data/manifest.json`.

DexCanvas trajectories are rollouts of a physics simulation that reproduces motion capture, not the capture
itself. The right hand's MANO parameters are a world position of the wrist, a world rotation vector of the hand
frame, 48 axis-angle values (zero wrist, then the 15 finger joints, flat mean pose) and the shape. The MANO
wrist frame is the hand frame turned by `HAND_TO_MANO`. The world is z-up, in metres; a trajectory runs on a
uniform clock of its own rate (200 or 120 Hz).
"""

import json
from pathlib import Path
import re

import numpy as np
from scipy.spatial.transform import Rotation

from h2r_io.files import sha256

from ..bundle import frame_window
from ..mano import metadata as mano_metadata

RATES_HZ = (200.0, 120.0)
DATASET_REVISION = "0dac88e7d1d11cea34077ed6d4991fa2b3aae6ed"
HAND_TO_MANO = np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])  # 180 deg about (0, 1, 1)


def locate(root, trajectory):
    """(shard path, row group) of a trajectory id `traj_<8 digits>`."""
    found = re.fullmatch(r"traj_(\d{8})", str(trajectory))
    if not found:
        raise ValueError(f"Invalid DexCanvas trajectory id: {trajectory}")
    row = int(found.group(1)) - 1  # ids count from 1 in inventory order
    for shard in json.loads((Path(root) / "data" / "manifest.json").read_text())["shards"]:
        if shard["row_start"] <= row < shard["row_end_exclusive"]:
            return Path(root) / shard["path"], row - shard["row_start"]
    raise ValueError(f"DexCanvas trajectory not in the manifest: {trajectory}")


def read_trajectory(root, trajectory):
    """Every frame of a trajectory: MANO arrays of the right hand and the pose of its one object."""
    import pyarrow.parquet as pq

    path, group = locate(root, trajectory)
    row = pq.ParquetFile(path).read_row_group(group, columns=["trajectory_id", "frame_rate_hz", "timestamps_s",
                                                                "hands", "objects"]).to_pylist()[0]
    if row["trajectory_id"] != trajectory:
        raise ValueError(f"{path} row group {group} holds {row['trajectory_id']}, not {trajectory}")
    times, rate = np.asarray(row["timestamps_s"], dtype=float), float(row["frame_rate_hz"])
    if rate not in RATES_HZ or not np.allclose(times, np.arange(len(times)) / rate, rtol=0, atol=1e-9):
        raise ValueError(f"DexCanvas trajectory {trajectory} is not on a uniform clock of a known rate")
    if [h["side"] for h in row["hands"]] != ["right"] or len(row["objects"]) != 1:
        raise ValueError(f"DexCanvas trajectory {trajectory} needs one right hand and one object")
    hand, obj = row["hands"][0], row["objects"][0]
    pose = np.asarray(hand["mano_pose_rotvec_rad"], dtype=float)
    if pose.shape != (len(times), 48) or np.abs(pose[:, :3]).max() > 1e-9:
        raise ValueError(f"DexCanvas trajectory {trajectory}: expected 48 pose values with a zero wrist")
    return {"path": path, "times": times, "rate_hz": rate, "category": obj["category"],
            "shape": np.asarray(hand["mano_shape"], dtype=float),
            "wrist": np.asarray(hand["global_position_world_m"], dtype=float),
            "hand_rotation": np.asarray(hand["global_rotation_world_rotvec_rad"], dtype=float),
            "fingers": pose[:, 3:].reshape(-1, 15, 3),
            "object_pos": np.asarray(obj["position_world_m"], dtype=float),
            "object_rotation": np.asarray(obj["rotation_world_rotvec_rad"], dtype=float)}


def mano(raw):
    """Common-convention rotations (N, 16, 4) of the right hand: the MANO wrist frame, then the finger joints."""
    wrist = Rotation.from_rotvec(raw["hand_rotation"]) * Rotation.from_matrix(HAND_TO_MANO)
    fingers = Rotation.from_rotvec(raw["fingers"].reshape(-1, 3)).as_quat(scalar_first=True).reshape(-1, 15, 4)
    return np.concatenate([wrist.as_quat(scalar_first=True)[:, None], fingers], axis=1)


def read_sequence(root, config, mano_dir=None):
    raw = read_trajectory(root, config["trajectory"])
    count, rate = len(raw["times"]), raw["rate_hz"]
    start, end = frame_window(config["start"], config["end"], count)
    ids = np.arange(start, end)
    window = slice(start, end)
    arrays = {"source_frame": ids, "source_time_s": ids / rate, "time_s": (ids - start) / rate,
              "part_pos_m": raw["object_pos"][window, None],
              "part_quat_wxyz": Rotation.from_rotvec(raw["object_rotation"][window]).as_quat(scalar_first=True)[:, None],
              "right_mano_quat": mano(raw)[window], "right_mano_trans": raw["wrist"][window],
              "right_mano_shape": raw["shape"]}
    category = raw["category"]
    reference = {"format": "h2r-dexcanvas-source-v1", "dataset": "dexcanvas", "dataset_revision": DATASET_REVISION,
                 "subject": None, "sequence": config["trajectory"], "object": category, "status": "reference_only",
                 "source_frame_range": [start, end], "source_frame_count": count, "stop_exclusive": True,
                 "source_hz": rate, "reference_hz": rate, "speed": 1.0,
                 "duration_s": float(arrays["time_s"][-1]),
                 "coordinates": {"units": "metres", "quaternion": "wxyz", "source_up": "+z", "benchmark_up": "+z",
                                 "source_to_benchmark": np.eye(4).tolist(), "benchmark_to_source": np.eye(4).tolist()},
                 "mano": mano_metadata(sides=["right"], source="Hand-frame rotation vector, 45 axis-angle finger "
                                                                "values with a flat mean; wrist position"),
                 "object_geometry": {"part_order": [category], "source_ids": {category: category}, "mesh_unit_to_m": 1.0},
                 "inputs": {"trajectory": {"path": str(raw["path"].resolve()), "sha256": sha256(raw["path"])}},
                 "evaluation": None}
    return reference, arrays
