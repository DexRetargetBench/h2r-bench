"""Read fixed HOT3D windows without dropping samples or changing their clock."""

import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from h2r_io.files import sha256

from ..bundle import frame_window
from ..resample import source_times
from ..mano import metadata as mano_metadata, to_common
from .mano import parameters

MAX_GAP_NS = 50_000_000  # the longest step of the source clock that resampling accepts
SOURCE_FILES = ("metadata.json", "mano_hand_pose_trajectory.jsonl", "dynamic_objects.csv", "headset_trajectory.csv")


def recording_path(root, device, recording):
    if device not in {"aria", "quest3"} or Path(recording).name != recording or recording in {"", ".", ".."}:
        raise ValueError("Invalid HOT3D recording identity")
    return Path(root) / device / recording


def read_recording(path):
    """Candidate IDs precede availability filtering; the first stream sample wins."""
    meta = json.loads((path / "metadata.json").read_text())
    if meta.get("version") != 4 or meta.get("have_hand_object_pose_gt") is not True:
        raise ValueError("Expected HOT3D v4 with public hand/object GT")
    hands, objects = {}, {}
    with (path / "mano_hand_pose_trajectory.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            hands.setdefault(int(row["timestamp_ns"]), row["hand_poses"])
    with (path / "dynamic_objects.csv").open() as stream:
        for row in csv.DictReader(stream):
            objects.setdefault(int(row["timestamp[ns]"]), {})[row["object_uid"]] = row
    stamps = []
    for stamp in sorted(hands):
        if not stamps or stamp - stamps[-1] >= 10_000_000:
            stamps.append(stamp)
    if len(stamps) < 2:
        raise ValueError("Recording has fewer than two candidate timestamps")
    return meta, hands, objects, np.asarray(stamps, dtype=np.int64)


def read_sequence(root, config, mano_dir):
    if config.get("segment"):
        return read_segment(root, config, mano_dir)
    selected = config["selection"]
    path = recording_path(root, selected["device"], selected["recording"])
    inputs = {name: {"path": str(path / name), "sha256": sha256(path / name)} for name in SOURCE_FILES}
    if {n: v["sha256"] for n, v in inputs.items()} != selected["source_checksums"]:
        raise ValueError("HOT3D source files differ from the fixed selection")
    meta, hands, objects, stamps = read_recording(path)
    if meta["headset"].lower() != selected["device"] or meta["recording_name"] != selected["recording"]:
        raise ValueError("Recording metadata differs from selection")
    count = len(stamps)
    start, end = frame_window(config["start"], config["end"], count)
    if [start, end] != selected["native_range"]:
        raise ValueError("Use the fixed HOT3D profile window; author a separate selection to crop")
    ts = stamps[start:end]
    if [int(ts[0]), int(ts[-1])] != selected["timestamp_bounds_ns"]:
        raise ValueError("Selected timestamps differ from the frozen window")
    ids = list(map(str, meta["object_uids"]))
    if len(set(ids)) != len(ids) or selected["target_uid"] not in ids:
        raise ValueError("Invalid HOT3D object identities")
    for t in ts:
        if not {"0", "1"} <= hands[int(t)].keys() or not set(ids) <= objects.get(int(t), {}).keys():
            raise ValueError(f"Incomplete source sample at timestamp {t}; no frames are dropped")
    transform = np.asarray(selected["source_to_benchmark"], dtype=float)
    if (transform.shape != (4, 4) or not np.isfinite(transform).all()
            or not np.allclose(transform[3], [0, 0, 0, 1])
            or not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-8)
            or not np.isclose(np.linalg.det(transform[:3, :3]), 1)):
        raise ValueError("Invalid source-to-benchmark rigid transform")
    rows = [[objects[int(t)][uid] for uid in ids] for t in ts]
    pos = np.array([[[float(r[f"t_wo_{a}[m]"]) for a in "xyz"] for r in frame] for frame in rows])
    quat = np.array([[[float(r[f"q_wo_{a}"]) for a in "wxyz"] for r in frame] for frame in rows])
    if not np.isfinite(pos).all() or not np.isfinite(quat).all() or not np.allclose(np.linalg.norm(quat, axis=-1), 1, rtol=0, atol=1e-5):
        raise ValueError("Invalid source object poses")
    rot = Rotation.from_matrix(transform[:3, :3]) * Rotation.from_quat(quat.reshape(-1, 4), scalar_first=True)
    arrays = dict(source_frame=np.arange(start, end), part_pos_m=pos @ transform[:3, :3].T + transform[:3, 3],
                  part_quat_wxyz=rot.as_quat(scalar_first=True).reshape(len(ts), len(ids), 4))
    for side, key in (("left", "0"), ("right", "1")):
        hand = parameters([hands[int(t)][key] for t in ts], mano_dir, side, config["quality"]["validity"]["mano_shape_atol"])
        hand["quat"], hand["trans"] = to_common(mano_dir, side, hand["quat"], hand["trans"], hand["shape"],
                                                translation="smplx", transform=transform,
                                                left_shapedirs_x_mirrored=True)
        arrays.update({f"{side}_mano_{k}": v for k, v in hand.items()})
    masks = sorted((path / "masks").glob("*.csv"))
    inputs.update({f"mask_{p.stem}": {"path": str(p), "sha256": sha256(p)} for p in masks})
    reference = dict(format="h2r-hot3d-source-v1", dataset="hot3d", dataset_revision=meta["version"],
        subject=meta["participant_id"], sequence=config["sequence"], object="scene", status="reference_only",
        source_frame_range=[start, end], source_frame_count=count, stop_exclusive=True,
        source_hz=30., reference_hz=30., speed=1., selection=selected,
        source_clock=dict(kind="timestamp_ns", origin_ns=int(stamps[0]), timestamps_ns=ts.tolist(), max_gap_ns=MAX_GAP_NS),
        coordinates=dict(units="metres", quaternion="wxyz", source_up="+y" if meta["headset"] == "Quest3" else "+z",
                         benchmark_up="+z", source_to_benchmark=transform.tolist(), benchmark_to_source=np.linalg.inv(transform).tolist()),
        mano=mano_metadata(left_shapedirs_x_mirrored=True,
                           source="15 PCA coefficients with a non-flat mean; smplx transl"),
        object_geometry=dict(part_order=ids, source_ids={u: u for u in ids}, mesh_unit_to_m=1.),
        masks=dict(files=[p.name for p in masks], usage="Source provenance only; image masks do not define physical validity"),
        inputs=inputs, evaluation=None)
    arrays["source_time_s"] = source_times(reference, arrays["source_frame"])
    arrays["time_s"] = arrays["source_time_s"] - arrays["source_time_s"][0]
    reference["duration_s"] = float(arrays["time_s"][-1])
    return reference, arrays


def runs(mask):
    """[start, end) runs of True."""
    edges = np.flatnonzero(np.diff(np.r_[0, np.asarray(mask, bool).astype(np.int8), 0]))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2])]


def gaps(present):
    """[start, end) runs of missing samples."""
    return runs(~np.asarray(present, bool))


def _slerp(r0, r1, weights):
    from scipy.spatial.transform import Slerp

    return Slerp([0.0, 1.0], Rotation.concatenate([r0, r1]))(weights)


def fill_hand(quat, trans, present):
    """Fill missing MANO frames in place: joint rotations by slerp, the translation linearly.

    Every gap must have a sample on both sides.
    """
    for a, b in gaps(present):
        w = (np.arange(a, b) - a + 1) / (b - a + 1)
        trans[a:b] = (1 - w)[:, None] * trans[a - 1] + w[:, None] * trans[b]
        for joint in range(quat.shape[1]):
            rot = Rotation.from_quat(quat[[a - 1, b], joint], scalar_first=True)
            quat[a:b, joint] = _slerp(rot[0], rot[1], w).as_quat(scalar_first=True)


def fill_object(pos, rot, present, carriers):
    """Positions and wxyz quaternions with the missing frames filled; every gap has a sample on both sides.

    `carriers` are hands (wrist positions, wrist rotations, presence): an object with a carrier present on
    both sides of a gap moves with the nearest one's wrist; otherwise it is interpolated in the world frame.
    """
    quat = rot.as_quat(scalar_first=True)
    for a, b in gaps(present):
        w = (np.arange(a, b) - a + 1) / (b - a + 1)
        held = [c for c in carriers if c[2][a - 1] and c[2][b]]
        if held:
            wp, wr, _ = min(held, key=lambda c: np.linalg.norm(c[0][a - 1] - pos[a - 1]))
            ends = [a - 1, b]
            rel_p = [wr[i].inv().apply(pos[i] - wp[i]) for i in ends]
            rel_r = [wr[i].inv() * rot[i] for i in ends]
            inner = _slerp(rel_r[0], rel_r[1], w)
            for k, i in enumerate(range(a, b)):
                pos[i] = wr[i].apply((1 - w[k]) * rel_p[0] + w[k] * rel_p[1]) + wp[i]
                quat[i] = (wr[i] * inner[k]).as_quat(scalar_first=True)
        else:
            pos[a:b] = (1 - w)[:, None] * pos[a - 1] + w[:, None] * pos[b]
            quat[a:b] = _slerp(rot[a - 1], rot[b], w).as_quat(scalar_first=True)
    return pos, quat


def read_segment(root, config, mano_dir):
    """An automatically selected segment: its hands and objects, with the recorded gaps interpolated.

    `config.segment` names the task objects (body name -> uid), the environment objects kept as support
    candidates, and every interpolated span ([start, end) source frames per stream); the samples missing
    in the window must be exactly these spans.
    """
    selected, segment = config["selection"], config["segment"]
    path = recording_path(root, selected["device"], selected["recording"])
    inputs = {name: {"path": str(path / name), "sha256": sha256(path / name)} for name in SOURCE_FILES}
    if {n: v["sha256"] for n, v in inputs.items()} != selected["source_checksums"]:
        raise ValueError("HOT3D source files differ from the segment")
    meta, hands, objects, stamps = read_recording(path)
    if meta["headset"].lower() != selected["device"] or meta["recording_name"] != selected["recording"]:
        raise ValueError("Recording metadata differs from the segment")
    count = len(stamps)
    start, end = frame_window(config["start"], config["end"], count)
    if [start, end] != selected["native_range"]:
        raise ValueError("The segment window differs from its native range")
    ts = stamps[start:end]
    if [int(ts[0]), int(ts[-1])] != selected["timestamp_bounds_ns"]:
        raise ValueError("Segment timestamps differ from the recording")
    sides = list(config["task"]["hand_sides"])
    task_ids = list(segment["objects"].values())
    ids = task_ids + list(segment["environment"])
    if len(set(ids)) != len(ids) or not set(ids) <= set(map(str, meta["object_uids"])):
        raise ValueError("Invalid HOT3D object identities in the segment")
    keys = {"left": "0", "right": "1"}
    present = {side: np.array([keys[side] in hands[int(t)] for t in ts]) for side in sides}
    present.update({uid: np.array([uid in objects.get(int(t), {}) for t in ts]) for uid in ids})
    limit = segment["max_interpolated_frames"]
    for stream, ok in present.items():
        missing = [[start + a, start + b] for a, b in gaps(ok)]
        if not ok[0] or not ok[-1] or any(b - a > limit for a, b in missing):
            raise ValueError(f"{stream} misses samples at the window ends or longer than the interpolation limit")
        if missing != segment["interpolated"].get(stream, []):
            raise ValueError(f"Missing samples of {stream} differ from the segment's interpolated spans")
    transform = np.asarray(selected["source_to_benchmark"], dtype=float)
    if (transform.shape != (4, 4) or not np.isfinite(transform).all()
            or not np.allclose(transform[3], [0, 0, 0, 1])
            or not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-8)
            or not np.isclose(np.linalg.det(transform[:3, :3]), 1)):
        raise ValueError("Invalid source-to-benchmark rigid transform")
    arrays, carriers = {"source_frame": np.arange(start, end)}, []
    for side in sides:
        ok = present[side]
        hand = parameters([hands[int(t)][keys[side]] for t in ts[ok]], mano_dir, side,
                          config["quality"]["validity"]["mano_shape_atol"])
        quat, trans = np.empty((len(ts), 16, 4)), np.empty((len(ts), 3))
        quat[ok], trans[ok] = hand["quat"], hand["trans"]
        fill_hand(quat, trans, ok)
        wrist_quat, wrist = to_common(mano_dir, side, quat, trans, hand["shape"], translation="smplx",
                                      left_shapedirs_x_mirrored=True)
        carriers.append((wrist, Rotation.from_quat(wrist_quat[:, 0], scalar_first=True), ok))
        quat, trans = to_common(mano_dir, side, quat, trans, hand["shape"], translation="smplx", transform=transform,
                                left_shapedirs_x_mirrored=True)
        arrays.update({f"{side}_mano_quat": quat, f"{side}_mano_trans": trans, f"{side}_mano_shape": hand["shape"]})
    pos, quat = np.empty((len(ts), len(ids), 3)), np.empty((len(ts), len(ids), 4))
    for j, uid in enumerate(ids):
        ok = present[uid]
        p, q = np.zeros((len(ts), 3)), np.tile([1.0, 0, 0, 0], (len(ts), 1))
        for i in np.flatnonzero(ok):
            row = objects[int(ts[i])][uid]
            p[i] = [float(row[f"t_wo_{a}[m]"]) for a in "xyz"]
            q[i] = [float(row[f"q_wo_{a}"]) for a in "wxyz"]
        if not np.allclose(np.linalg.norm(q[ok], axis=1), 1, rtol=0, atol=1e-5) or not np.isfinite(p[ok]).all():
            raise ValueError("Invalid source object poses")
        pos[:, j], quat[:, j] = fill_object(p, Rotation.from_quat(q, scalar_first=True), ok,
                                             carriers if uid in task_ids else [])
    rot = Rotation.from_matrix(transform[:3, :3]) * Rotation.from_quat(quat.reshape(-1, 4), scalar_first=True)
    arrays.update(part_pos_m=pos @ transform[:3, :3].T + transform[:3, 3],
                  part_quat_wxyz=rot.as_quat(scalar_first=True).reshape(len(ts), len(ids), 4))
    masks = sorted((path / "masks").glob("*.csv"))
    inputs.update({f"mask_{p.stem}": {"path": str(p), "sha256": sha256(p)} for p in masks})
    reference = dict(format="h2r-hot3d-source-v1", dataset="hot3d", dataset_revision=meta["version"],
        subject=meta["participant_id"], sequence=config["sequence"], object="scene", status="reference_only",
        source_frame_range=[start, end], source_frame_count=count, stop_exclusive=True,
        source_hz=30., reference_hz=30., speed=1., selection={**selected, "segment": segment},
        source_clock=dict(kind="timestamp_ns", origin_ns=int(stamps[0]), timestamps_ns=ts.tolist(), max_gap_ns=MAX_GAP_NS),
        coordinates=dict(units="metres", quaternion="wxyz", source_up="+y" if meta["headset"] == "Quest3" else "+z",
                         benchmark_up="+z", source_to_benchmark=transform.tolist(), benchmark_to_source=np.linalg.inv(transform).tolist()),
        mano=mano_metadata(left_shapedirs_x_mirrored=True, sides=sides,
                           source="15 PCA coefficients with a non-flat mean; smplx transl"),
        object_geometry=dict(part_order=ids, source_ids={u: u for u in ids}, mesh_unit_to_m=1.),
        masks=dict(files=[p.name for p in masks], usage="Source provenance only; image masks do not define physical validity"),
        inputs=inputs, evaluation=None)
    arrays["source_time_s"] = source_times(reference, arrays["source_frame"])
    arrays["time_s"] = arrays["source_time_s"] - arrays["source_time_s"][0]
    reference["duration_s"] = float(arrays["time_s"][-1])
    return reference, arrays
