"""TACO 30 Hz poses, with explicit instance roles and no frame dropping."""

from pathlib import Path
import pickle
import re

import numpy as np
from scipy.spatial.transform import Rotation

from h2r_io.files import sha256

from ..bundle import frame_window
from ..mano import metadata as mano_metadata

DATASET_REVISION = "fa8ed8b4cf5d46949b90ef852128811a2854066a"
INSTRUCTIONS_REVISION = "fd3b5a6b39565ca6935a91d35d5e91dde03c5142"
SOURCE_HZ = 30.0


def read_sequence(root, config, mano_dir=None):
    root = Path(root)
    triplet, sequence = config["triplet"], config["sequence"]
    if (not isinstance(triplet, str) or not re.fullmatch(r"\([a-z -]+, [a-z -]+, [a-z -]+\)", triplet)
            or not isinstance(sequence, str) or not re.fullmatch(r"\d{8}_\d{3}", sequence)):
        raise ValueError("Invalid TACO triplet or sequence")
    inputs, objects, poses = {}, [], []
    directory, hands = (root / name / triplet / sequence for name in ("Object_Poses", "Hand_Poses"))
    for path in (directory, hands):
        if not path.is_dir():
            raise ValueError(f"TACO sequence directory not found under H2R_TACO_ROOT: {path}")
    files = sorted(directory.glob("*.npy"))
    if len(files) != 2:
        raise ValueError(f"Expected exactly two TACO object pose files in {directory}")
    for role in ("tool", "target"):
        candidates = [p for p in files if re.fullmatch(rf"{role}_\d{{3}}\.npy", p.name)]
        if len(candidates) != 1:
            raise ValueError(f"Expected one TACO {role} pose")
        path = candidates[0]
        objects.append(path.stem)  # Role distinguishes two instances using the same mesh.
        poses.append(np.load(path, allow_pickle=False).astype(float))
        inputs[path.stem] = dict(path=str(path.resolve()), sha256=sha256(path))
    if poses[0].shape != poses[1].shape:
        raise ValueError("TACO object frame counts differ")
    poses = np.stack(poses, axis=1)
    validity = config["quality"]["validity"]
    if (poses.ndim != 4 or poses.shape[2:] != (4, 4) or not np.isfinite(poses).all()
            or not np.allclose(poses[..., 3, :], [0, 0, 0, 1], rtol=0, atol=validity["transform_bottom_row_atol"])
            or not np.allclose(poses[..., :3, :3].swapaxes(-1, -2) @ poses[..., :3, :3], np.eye(3), rtol=0, atol=validity["rotation_matrix_atol"])
            or not np.allclose(np.linalg.det(poses[..., :3, :3]), 1, rtol=0, atol=validity["rotation_matrix_atol"])):
        raise ValueError("Invalid TACO source rigid transforms")
    count = len(poses)
    start, end = frame_window(config["start"], config["end"], count)
    ids = np.arange(start, end, dtype=np.int64)
    arrays = dict(source_frame=ids, source_time_s=ids/SOURCE_HZ, time_s=(ids-start)/SOURCE_HZ,
                  part_pos_m=poses[start:end, :, :3, 3],
                  part_quat_wxyz=Rotation.from_matrix(poses[start:end, :, :3, :3].reshape(-1, 3, 3)).as_quat(scalar_first=True).reshape(end-start, 2, 4))
    for side in ("left", "right"):
        values = {}
        for suffix in ("hand", "hand_shape"):
            path = hands / f"{side}_{suffix}.pkl"
            with path.open("rb") as stream:
                values[suffix] = pickle.load(stream)  # Trusted official dataset pickles only.
            inputs[f"{side}_{suffix}"] = dict(path=str(path.resolve()), sha256=sha256(path))
        hand = values["hand"]
        keys = sorted(hand)
        expected = [f"{i:05d}" for i in range(1, count+1)]
        if keys != expected:
            raise ValueError(f"Missing or misaligned TACO {side} hand frames")
        pose = np.stack([np.asarray(hand[k]["hand_pose"]) for k in keys[start:end]]).astype(float)
        trans = np.stack([np.asarray(hand[k]["hand_trans"]) for k in keys[start:end]]).astype(float)
        shape = np.asarray(values["hand_shape"]["hand_shape"], dtype=float).reshape(-1)
        if (pose.shape != (end-start, 48) or trans.shape != (end-start, 3) or shape.shape != (10,)
                or not all(np.isfinite(a).all() for a in (pose, trans, shape))):
            raise ValueError(f"Invalid TACO {side} MANO parameters")
        # TACO's bundled manopth defaults to flat_hand_mean=True (unlike some upstream versions). With
        # wrist translations and an identity world transform, these are already the common parameters.
        arrays.update({f"{side}_mano_quat": Rotation.from_rotvec(pose.reshape(-1, 3)).as_quat(scalar_first=True).reshape(-1, 16, 4),
                       f"{side}_mano_trans": trans, f"{side}_mano_shape": shape})
    reference = dict(format="h2r-taco-source-v1", dataset="taco", dataset_revision=DATASET_REVISION,
        subject="v1", sequence=sequence, triplet=triplet, object="scene", status="reference_only",
        source_frame_range=[start, end], source_frame_count=count, stop_exclusive=True,
        source_hz=SOURCE_HZ, reference_hz=SOURCE_HZ, speed=1., duration_s=float(arrays["time_s"][-1]),
        frame_convention=dict(object_array="zero based", hand_key="five-digit, one based: source_frame + 1",
                              clock_basis=f"Official visualization.py at {INSTRUCTIONS_REVISION}: 30 fps"),
        coordinates=dict(units="metres", quaternion="wxyz", source_up="+z", benchmark_up="+z",
                         source_to_benchmark=np.eye(4).tolist(), benchmark_to_source=np.eye(4).tolist()),
        mano=mano_metadata(source="48 axis-angle coefficients with a flat mean; wrist translation"),
        object_geometry=dict(part_order=objects, source_ids={o:o for o in objects}, mesh_unit_to_m=.01,
                             mesh_ids={o:o.rsplit('_',1)[1] for o in objects}),
        inputs=inputs, evaluation=None)
    return reference, arrays
