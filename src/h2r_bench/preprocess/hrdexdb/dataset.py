"""Read an HRDexDB human sequence: per-frame MANO fits of the right hand and the v2 object poses.

A frame's MANO fit (`human/<object>/<sequence>/hand/mano_params/<frame>.json`) holds rotation matrices of the
wrist and the 15 finger joints (flat mean pose), the shape and the smplx translation, in the capture frame; its
`joints` (OpenPose order) are what MANO gives for them. The object pose of the same frame is `frame_<i>` of
`object_6d_pose_v2/human/<object>_<sequence>.npz`. The capture frame is not aligned with gravity: a
configuration gives `source_to_benchmark`.
"""

import json
from pathlib import Path
import re

import numpy as np
from scipy.spatial.transform import Rotation

from h2r_io.files import content_hash, sha256

from ..bundle import frame_window
from ..mano import metadata as mano_metadata, to_common

SOURCE_HZ = 30.0
DATASET_REVISION = "cf972925eab6645202b53e79385ea5ce84c787a6"


def sequence_paths(root, name, sequence):
    """The MANO directory and the object pose file of one human sequence."""
    if not re.fullmatch(r"[a-z0-9_]+", str(name)) or not re.fullmatch(r"\d+", str(sequence)):
        raise ValueError("Invalid HRDexDB object or sequence")
    root = Path(root)
    return (root / "human" / name / str(sequence) / "hand" / "mano_params",
            root / "object_6d_pose_v2" / "human" / f"{name}_{sequence}.npz")


def read_raw(root, name, sequence):
    """Every frame of a sequence: MANO (quat (N, 16, 4) local wxyz, transl (N, 3), shape), object poses (N, 4, 4)."""
    hand, poses = sequence_paths(root, name, sequence)
    files = sorted(hand.glob("*.json"))
    if not files or [int(p.stem) for p in files] != list(range(len(files))):
        raise ValueError(f"HRDexDB MANO frames are missing or not contiguous: {hand}")
    with np.load(poses, allow_pickle=False) as values:
        keys = sorted(values.files, key=lambda k: int(k.split("_")[1]))
        if keys != [f"frame_{i}" for i in range(len(keys))]:
            raise ValueError(f"HRDexDB object poses are not contiguous: {poses}")
        objects = np.stack([values[k] for k in keys]).astype(float)
    count = min(len(files), len(objects))
    rows = [json.loads(p.read_text()) for p in files[:count]]
    orient = np.array([r["global_orient"] for r in rows], dtype=float).reshape(count, 1, 3, 3)
    fingers = np.array([r["hand_pose"] for r in rows], dtype=float).reshape(count, 15, 3, 3)
    quat = Rotation.from_matrix(np.concatenate([orient, fingers], 1).reshape(-1, 3, 3)).as_quat(scalar_first=True)
    shapes = np.array([np.reshape(r["betas"], 10) for r in rows], dtype=float)
    trans = np.array([np.reshape(r["transl"], 3) for r in rows], dtype=float)
    return {"files": files[:count], "pose_file": poses, "frame_count": (len(files), len(objects)),
            "quat": quat.reshape(count, 16, 4), "trans": trans, "shapes": shapes, "objects": objects[:count]}


def read_sequence(root, config, mano_dir):
    name, sequence = config["object_name"], config["sequence"]
    raw = read_raw(root, name, sequence)
    count = len(raw["trans"])
    start, end = frame_window(config["start"], config["end"], count)
    validity = config["quality"]["validity"]
    shapes = raw["shapes"][start:end]
    if not np.allclose(shapes, shapes[0], rtol=0, atol=validity["mano_shape_atol"]):
        raise ValueError("Time-varying MANO shape is not supported")
    poses = raw["objects"][start:end]
    if (not np.isfinite(poses).all() or not np.allclose(poses[:, 3], [0, 0, 0, 1], rtol=0,
                                                         atol=validity["transform_bottom_row_atol"])
            or not np.allclose(poses[:, :3, :3].swapaxes(-1, -2) @ poses[:, :3, :3], np.eye(3), rtol=0,
                               atol=validity["rotation_matrix_atol"])):
        raise ValueError("Invalid HRDexDB object poses")
    transform = np.asarray(config["source_to_benchmark"], dtype=float)
    if (transform.shape != (4, 4) or not np.allclose(transform[3], [0, 0, 0, 1])
            or not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-8)
            or not np.isclose(np.linalg.det(transform[:3, :3]), 1)):
        raise ValueError("Invalid source-to-benchmark rigid transform")
    rotation = Rotation.from_matrix(transform[:3, :3]) * Rotation.from_matrix(poses[:, :3, :3])
    ids = np.arange(start, end)
    arrays = {"source_frame": ids, "source_time_s": ids / SOURCE_HZ, "time_s": (ids - start) / SOURCE_HZ,
              "part_pos_m": (poses[:, :3, 3] @ transform[:3, :3].T + transform[:3, 3])[:, None],
              "part_quat_wxyz": rotation.as_quat(scalar_first=True)[:, None]}
    quat, trans = to_common(mano_dir, "right", raw["quat"][start:end], raw["trans"][start:end], shapes[0],
                            translation="smplx", transform=transform)
    arrays.update(right_mano_quat=quat, right_mano_trans=trans, right_mano_shape=shapes[0])
    # One entry for the per-frame MANO files of the window: the hash of their names and hashes.
    frames = {p.name: sha256(p) for p in raw["files"][start:end]}
    inputs = {"mano_params": {"path": str(raw["files"][start].parent.resolve()), "sha256": content_hash(frames)}}
    inputs["object_poses"] = {"path": str(raw["pose_file"].resolve()), "sha256": sha256(raw["pose_file"])}
    reference = {"format": "h2r-hrdexdb-source-v1", "dataset": "hrdexdb", "dataset_revision": DATASET_REVISION,
                 "subject": None, "sequence": f"{name}/{sequence}", "object": name, "status": "reference_only",
                 "source_frame_range": [start, end], "source_frame_count": count, "stop_exclusive": True,
                 "source_hz": SOURCE_HZ, "reference_hz": SOURCE_HZ, "speed": 1.0,
                 "duration_s": float(arrays["time_s"][-1]),
                 "coordinates": {"units": "metres", "quaternion": "wxyz", "source_up": "not gravity aligned",
                                 "benchmark_up": "+z", "source_to_benchmark": transform.tolist(),
                                 "benchmark_to_source": np.linalg.inv(transform).tolist()},
                 "mano": mano_metadata(sides=["right"],
                                       source="Rotation matrices of 16 joints with a flat mean; smplx transl"),
                 "object_geometry": {"part_order": [name], "source_ids": {name: name}, "mesh_unit_to_m": 1.0},
                 "inputs": inputs, "evaluation": None}
    return reference, arrays
