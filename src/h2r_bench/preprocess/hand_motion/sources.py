"""Hand-only source access. No object assets, selected profiles, or robot state."""

import json
from pathlib import Path
import pickle

import numpy as np
from scipy.spatial.transform import Rotation


def discover(dataset, root):
    root = Path(root)
    patterns = dict(arctic="raw_seqs/*/*.mano.npy", oakink2="anno_preview/*.pkl",
                    taco="Hand_Poses/*/*", hot3d="*/recording_*")
    paths = sorted(root.glob(patterns[dataset]))
    if dataset == "hot3d":
        paths = sorted(p.parent for device in ("aria", "quest3")
                       for p in (root / device).glob("*/metadata.json"))
    return [p for p in paths if p.is_dir() == (dataset in {"taco", "hot3d"})]


def source_files(dataset, path):
    if dataset in {"arctic", "oakink2"}:
        return [path]
    if dataset == "hot3d":
        return [path / "metadata.json", path / "mano_hand_pose_trajectory.jsonl"]
    return [path / f"{side}_{kind}.pkl" for side in ("left", "right") for kind in ("hand", "hand_shape")]


def _pickle(path):
    with path.open("rb") as stream:
        return pickle.load(stream)  # Trusted, locally provisioned source annotations only.


def _rows(rows, shape):
    """A bad/missing hand frame must not invalidate the other hand or recording."""
    result = np.full((len(rows), *shape), np.nan, dtype=np.float64)
    for i, row in enumerate(rows):
        try:
            value = np.asarray(row, dtype=np.float64)
            if value.shape == shape:
                result[i] = value
        except (TypeError, ValueError):
            pass
    return result


def read_hands(dataset, path, mano_dir, *, sides=("left", "right")):
    """Yield side, source ids, relative seconds, absolute MANO parameters, stamps.

    Params contain quat[N,16,4], trans[N,3], shape[N,10]. Invalid rows retain
    NaNs for common segmentation. Geometry decoding happens later in chunks.
    """
    if dataset == "arctic":
        from .. import mano
        raw = np.load(path, allow_pickle=True).item()
        for side in sides:
            hand = raw.get(side, {})
            count = len(hand.get("rot", []))
            if not count:
                continue
            ids = np.arange(count, dtype=np.int64)
            rot = _rows(hand.get("rot", []), (3,))
            pose = _rows(hand.get("pose", [None]*count), (45,))
            if len(pose) != count:
                raise ValueError(f"{side}: inconsistent annotation lengths")
            angles = np.concatenate([rot, pose + mano.hand_mean(mano_dir, side)], axis=1)
            quat = np.full((count, 16, 4), np.nan)
            valid = np.isfinite(angles).all(axis=1)
            if valid.any():
                quat[valid] = Rotation.from_rotvec(angles[valid].reshape(-1, 3)).as_quat(scalar_first=True).reshape(-1, 16, 4)
            shape = np.asarray(hand.get("shape", np.full(10, np.nan)))
            if shape.shape == (10,):
                shape = np.broadcast_to(shape, (count, 10)).copy()
            yield side, ids, ids/30., dict(quat=quat, trans=_rows(hand.get("trans", [None]*count), (3,)),
                                         shape=_rows(shape, (10,))), None
    elif dataset == "oakink2":
        raw = _pickle(path)
        ids = np.asarray(raw["mocap_frame_id_list"], dtype=np.int64)
        for side in sides:
            prefix = {"left": "lh", "right": "rh"}[side]
            params = {}
            for key, field, shape in (("quat", "pose_coeffs", (16, 4)), ("trans", "tsl", (3,)), ("shape", "betas", (10,))):
                rows = []
                for fid in ids:
                    value = raw["raw_mano"].get(int(fid), {}).get(prefix + "__" + field)
                    rows.append(value[0] if value is not None and len(value) else None)
                params[key] = _rows(rows, shape)
            yield side, ids, (ids-ids[0])/120., params, None
    elif dataset == "taco":
        for side in sides:
            hand_path = path / f"{side}_hand.pkl"
            if not hand_path.exists():
                continue
            raw = _pickle(hand_path)
            keys = sorted(raw)
            if not keys:
                continue
            if any(len(k) != 5 or not k.isdigit() or int(k) < 1 for k in keys):
                raise ValueError("TACO hand keys must be five-digit one-based frames")
            ids = np.asarray([int(k)-1 for k in keys], dtype=np.int64)
            angles = _rows([raw[k].get("hand_pose") for k in keys], (48,))
            quat = np.full((len(ids), 16, 4), np.nan)
            valid = np.isfinite(angles).all(axis=1)
            if valid.any():
                quat[valid] = Rotation.from_rotvec(angles[valid].reshape(-1, 3)).as_quat(scalar_first=True).reshape(-1, 16, 4)
            shape = np.asarray(_pickle(path / f"{side}_hand_shape.pkl")["hand_shape"]).reshape(-1)
            yield side, ids, (ids-ids[0])/30., dict(quat=quat,
                trans=_rows([raw[k].get("hand_trans") for k in keys], (3,)),
                shape=np.broadcast_to(shape, (len(ids), 10)).copy()), None
    else:
        from ..hot3d.mano import pca_model
        meta = json.loads((path / "metadata.json").read_text())
        if meta.get("version") != 4 or meta.get("have_hand_object_pose_gt") is not True:
            return
        rows, conflicts = {}, set()
        with (path / "mano_hand_pose_trajectory.jsonl").open() as stream:
            for line in stream:
                row = json.loads(line)
                stamp = int(row["timestamp_ns"])
                if stamp in rows and rows[stamp] != row["hand_poses"]:
                    conflicts.add(stamp)
                rows.setdefault(stamp, row["hand_poses"])
        stamps = np.asarray(sorted(rows), dtype=np.int64)
        if not len(stamps):
            return
        for side in sides:
            key = {"left": "0", "right": "1"}[side]
            hand = pca_model(str(mano_dir), side)
            frames = [rows[int(t)].get(key, {}) if t not in conflicts else {} for t in stamps]
            pose = _rows([f.get("pose") for f in frames], (15,))
            angles = pose @ hand.hand_components.numpy() + hand.hand_mean.numpy()
            quat = np.full((len(stamps), 16, 4), np.nan)
            valid = np.isfinite(angles).all(axis=1)
            if valid.any():
                quat[valid, 1:] = Rotation.from_rotvec(angles[valid].reshape(-1, 3)).as_quat(scalar_first=True).reshape(-1, 15, 4)
            quat[:, 0] = _rows([f.get("wrist_xform", {}).get("q_wxyz") for f in frames], (4,))
            yield side, np.arange(len(stamps), dtype=np.int64), (stamps-stamps[0])*1e-9, dict(quat=quat,
                trans=_rows([f.get("wrist_xform", {}).get("t_xyz") for f in frames], (3,)),
                shape=_rows([f.get("betas") for f in frames], (10,))), stamps
