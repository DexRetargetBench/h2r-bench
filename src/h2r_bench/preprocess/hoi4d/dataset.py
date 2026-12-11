"""Read a HOI4D sequence: the right hand's MANO fits and the rigid object's poses, 15 fps.

Both are given per frame in that frame's camera frame; `3Dseg/output.log` (Open3D trajectory) holds each frame's
camera-to-world transform, the world being the first camera frame, which is not aligned with gravity. The reader
moves hand and object into that world and then by the configured `source_to_benchmark`. The hand is fitted on a
subset of frames; a segment lists the spans it interpolates (`segment.interpolated`), each at most
`segment.max_interpolated_frames` long. MANO: 48 axis-angle values with a flat mean, smplx-style translation.

The object poses are annotated frame by frame, so an object at rest wobbles in the world by millimetres. With
`rest_fixing.enabled`, every frame in which no hand joint is near the object, for at least `min_rest_s`, is moved
as a whole (hand and object) so that the object keeps its rest pose (median position, mean rotation of that rest);
the correction fades out over `ramp_s` around each rest. The corrections are recorded with the reference.
"""

import json
from pathlib import Path
import pickle
import re

import numpy as np
from scipy.spatial.transform import Rotation

from h2r_io.files import content_hash, sha256

from ..bundle import frame_window
from ..hot3d.dataset import fill_hand, gaps
from ..mano import metadata as mano_metadata, to_common

SOURCE_HZ = 15.0
FRAMES = 300


def sequence_path(sequence):
    if not re.fullmatch(r"ZY\d{11}/H\d+/C\d+/N\d+/S\d+/s\d+/T\d+", str(sequence)):
        raise ValueError(f"Invalid HOI4D sequence: {sequence}")
    return Path(sequence)


def camera_to_world(root, sequence):
    """(300, 4, 4) camera-to-world transforms of `3Dseg/output.log`."""
    path = Path(root) / "HOI4D_annotations" / sequence_path(sequence) / "3Dseg" / "output.log"
    lines = [line.split() for line in path.read_text().splitlines() if line.strip()]
    if len(lines) != 5 * FRAMES:
        raise ValueError(f"Expected {FRAMES} camera poses in {path}")
    mats = np.array([[[float(x) for x in lines[5 * i + k]] for k in range(1, 5)] for i in range(FRAMES)])
    if not np.allclose(mats[:, 3], [0, 0, 0, 1]) or not np.allclose(mats[:, :3, :3] @ mats[:, :3, :3].swapaxes(1, 2),
                                                                     np.eye(3), atol=1e-4):
        raise ValueError(f"Invalid camera trajectory: {path}")
    return mats, path


def read_raw(root, sequence):
    """Every frame in the capture world: hand MANO (quat (300, 16, 4), wrist (300, 3), shape, present) and object pose."""
    root, seq = Path(root), sequence_path(sequence)
    cameras, log = camera_to_world(root, sequence)
    hand_dir = root / "Hand_pose" / "handpose_right_hand" / seq
    present = np.array([(hand_dir / f"{i}.pickle").is_file() for i in range(FRAMES)])
    if not present.any():
        raise ValueError(f"No right hand poses: {hand_dir}")
    quat, trans, shapes, files = np.tile([1.0, 0, 0, 0], (FRAMES, 16, 1)), np.zeros((FRAMES, 3)), [], {}
    for i in np.flatnonzero(present):
        path = hand_dir / f"{i}.pickle"
        with path.open("rb") as stream:
            values = pickle.load(stream)  # trusted official dataset pickles only
        quat[i] = Rotation.from_rotvec(np.asarray(values["poseCoeff"], float).reshape(16, 3)).as_quat(scalar_first=True)
        trans[i] = np.asarray(values["trans"], float).reshape(3)
        shapes.append(np.asarray(values["beta"], float).reshape(10))
        files[path.name] = sha256(path)
    pose_dir = root / "HOI4D_annotations" / seq / "objpose"
    pos, rot, poses = np.zeros((FRAMES, 3)), [], {}
    for i in range(FRAMES):
        path = pose_dir / f"{i}.json"
        if not path.is_file():  # some sequences name their frames with five digits
            path = pose_dir / f"{i:05d}.json"
        (entry,) = json.loads(path.read_text())["dataList"]
        pos[i] = [entry["center"][a] for a in "xyz"]
        rot.append([entry["rotation"][a] for a in "xyz"])
        poses[path.name] = sha256(path)
    rotation = Rotation.from_matrix(cameras[:, :3, :3]) * Rotation.from_euler("XYZ", rot)
    return {"cameras": cameras, "present": present, "quat": quat, "trans": trans, "shapes": np.array(shapes),
            "object_pos": np.einsum("nij,nj->ni", cameras[:, :3, :3], pos) + cameras[:, :3, 3],
            "object_quat": rotation.as_quat(scalar_first=True),
            "inputs": {"camera_trajectory": {"path": str(log), "sha256": sha256(log)},
                       "hand_poses": {"path": str(hand_dir), "sha256": content_hash(files)},
                       "object_poses": {"path": str(pose_dir), "sha256": content_hash(poses)}}}


def world_hand(raw, mano_dir, frames):
    """Wrist rotations and positions (common convention) of `frames` in the capture world."""
    quat, trans = to_common(mano_dir, "right", raw["quat"][frames], raw["trans"][frames], raw["shapes"][0],
                            translation="smplx")
    cameras = raw["cameras"][frames]
    wrist = Rotation.from_matrix(cameras[:, :3, :3]) * Rotation.from_quat(quat[:, 0], scalar_first=True)
    quat[:, 0] = wrist.as_quat(scalar_first=True)
    return quat, np.einsum("nij,nj->ni", cameras[:, :3, :3], trans) + cameras[:, :3, 3]


def rest_corrections(object_pos, object_quat, joints, points, settings):
    """Per-frame rigid corrections (N, 4, 4) that hold the object at its rest poses, and the rests [start, end)."""
    count = len(object_pos)
    corrections = np.tile(np.eye(4), (count, 1, 1))
    if not settings["enabled"]:
        return corrections, []
    rotation = Rotation.from_quat(object_quat, scalar_first=True)
    surface = np.stack([rotation[i].apply(points) + object_pos[i] for i in range(count)])  # (N, P, 3)
    distance = np.array([np.linalg.norm(joints[i][:, None] - surface[i][None], axis=-1).min() for i in range(count)])
    untouched = distance > settings["contact_distance_m"]
    minimum = max(1, int(round(settings["min_rest_s"] * SOURCE_HZ)))
    rests = [(a, b) for a, b in _runs(untouched) if b - a >= minimum]
    ramp = int(round(settings["ramp_s"] * SOURCE_HZ))
    weight = np.zeros(count)
    target = np.full(count, -1)
    for k, (a, b) in enumerate(rests):
        for i in range(max(0, a - ramp), min(count, b + ramp)):
            w = 1.0 if a <= i < b else 1.0 - (a - i if i < a else i - b + 1) / (ramp + 1)
            if w > weight[i]:
                weight[i], target[i] = w, k
    for k, (a, b) in enumerate(rests):
        rest_pos = np.median(object_pos[a:b], axis=0)
        rest_rot = rotation[a:b].mean()
        for i in np.flatnonzero(target == k):
            turn = rest_rot * rotation[i].inv()
            full = np.eye(4)
            full[:3, :3] = turn.as_matrix()
            full[:3, 3] = rest_pos - turn.apply(object_pos[i])
            # The fraction `weight` of the full correction.
            partial = np.eye(4)
            partial[:3, :3] = Rotation.from_rotvec(turn.as_rotvec() * weight[i]).as_matrix()
            partial[:3, 3] = full[:3, 3] * weight[i]
            corrections[i] = partial
    return corrections, rests


def _runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[0, np.asarray(mask, bool).astype(np.int8), 0]))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2])]


def world_sequence(raw, mano_dir, points, settings):
    """Hand and object in the capture world over the frames between the first and last hand fit, rests held.

    Returns frames, hand rotations (N, 16, 4), wrist positions, object positions and rotations, and a record of
    the rest corrections.
    """
    from h2r_io import mano as common

    present = raw["present"]
    first, last = np.flatnonzero(present)[[0, -1]]
    frames = np.arange(first, last + 1)
    quat, wrist = world_hand(raw, mano_dir, frames)
    fill_hand(quat, wrist, present[frames])
    joints = common.decode(mano_dir, "right", quat, wrist, raw["shapes"][0])["joints_m"]
    pos, rot = raw["object_pos"][frames], raw["object_quat"][frames]
    corrections, rests = rest_corrections(pos, rot, joints, points, settings)
    turn = Rotation.from_matrix(corrections[:, :3, :3])
    quat[:, 0] = (turn * Rotation.from_quat(quat[:, 0], scalar_first=True)).as_quat(scalar_first=True)
    wrist = np.einsum("nij,nj->ni", corrections[:, :3, :3], wrist) + corrections[:, :3, 3]
    pos = np.einsum("nij,nj->ni", corrections[:, :3, :3], pos) + corrections[:, :3, 3]
    rot = (turn * Rotation.from_quat(rot, scalar_first=True)).as_quat(scalar_first=True)
    shift = np.linalg.norm(corrections[:, :3, 3], axis=1)
    angle = np.degrees(turn.magnitude())
    record = {"settings": dict(settings), "rests": [[int(first + a), int(first + b)] for a, b in rests],
              "max_translation_m": float(shift.max()), "max_rotation_deg": float(angle.max())}
    return frames, quat, wrist, pos, rot, record


def object_points(root, source_id, count=3000):
    """Points of the object's mesh (its vertices, evenly thinned) for the hand distance of `rest_corrections`."""
    from .assets import load_mesh, mesh_path

    vertices = np.asarray(load_mesh(mesh_path(root, source_id)).vertices)
    return vertices[np.linspace(0, len(vertices) - 1, min(count, len(vertices))).astype(int)]


def read_sequence(root, config, mano_dir):
    raw = read_raw(root, config["sequence"])
    start, end = frame_window(config["start"], config["end"], FRAMES)
    segment = config["segment"]
    ok = raw["present"][start:end]
    missing = [[start + a, start + b] for a, b in gaps(ok)]
    if (not ok[0] or not ok[-1] or missing != segment["interpolated"].get("right", [])
            or any(b - a > segment["max_interpolated_frames"] for a, b in missing)):
        raise ValueError("Missing hand poses differ from the segment's interpolated spans")
    shapes = raw["shapes"]
    if not np.allclose(shapes, shapes[0], rtol=0, atol=config["quality"]["validity"]["mano_shape_atol"]):
        raise ValueError("Time-varying MANO shape is not supported")
    source_id = config["object_profile"][0]
    span, quat, wrist, pos, rot, fixing = world_sequence(raw, mano_dir, object_points(root, source_id),
                                                         config["rest_fixing"])
    window = slice(start - span[0], end - span[0])
    quat, wrist, pos, rot = quat[window], wrist[window], pos[window], rot[window]
    transform = np.asarray(config["source_to_benchmark"], dtype=float)
    if (transform.shape != (4, 4) or not np.allclose(transform[3], [0, 0, 0, 1])
            or not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-8)
            or not np.isclose(np.linalg.det(transform[:3, :3]), 1)):
        raise ValueError("Invalid source-to-benchmark rigid transform")
    turn = Rotation.from_matrix(transform[:3, :3])
    quat[:, 0] = (turn * Rotation.from_quat(quat[:, 0], scalar_first=True)).as_quat(scalar_first=True)
    frames = np.arange(start, end)
    arrays = {"source_frame": frames, "source_time_s": frames / SOURCE_HZ, "time_s": (frames - start) / SOURCE_HZ,
              "part_pos_m": (pos @ transform[:3, :3].T + transform[:3, 3])[:, None],
              "part_quat_wxyz": (turn * Rotation.from_quat(rot, scalar_first=True)).as_quat(scalar_first=True)[:, None],
              "right_mano_quat": quat, "right_mano_trans": wrist @ transform[:3, :3].T + transform[:3, 3],
              "right_mano_shape": shapes[0]}
    reference = {"format": "h2r-hoi4d-source-v1", "dataset": "hoi4d", "subject": config["sequence"].split("/")[0],
                 "sequence": config["sequence"], "object": source_id, "status": "reference_only",
                 "source_frame_range": [start, end], "source_frame_count": FRAMES, "stop_exclusive": True,
                 "source_hz": SOURCE_HZ, "reference_hz": SOURCE_HZ, "speed": 1.0,
                 "duration_s": float(arrays["time_s"][-1]),
                 "coordinates": {"units": "metres", "quaternion": "wxyz", "source_up": "not gravity aligned",
                                 "benchmark_up": "+z", "source_to_benchmark": transform.tolist(),
                                 "benchmark_to_source": np.linalg.inv(transform).tolist(),
                                 "source_frame": "first camera frame; per-frame camera poses from 3Dseg/output.log"},
                 "rest_fixing": fixing,
                 "mano": mano_metadata(sides=["right"], source="48 axis-angle values with a flat mean, smplx-style "
                                                                "translation, in each frame's camera frame"),
                 "object_geometry": {"part_order": [source_id], "source_ids": {source_id: source_id},
                                     "mesh_unit_to_m": 1.0},
                 "inputs": raw["inputs"], "evaluation": None}
    return reference, arrays
