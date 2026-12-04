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
        source_clock=dict(kind="timestamp_ns", origin_ns=int(stamps[0]), timestamps_ns=ts.tolist(), max_gap_ns=50_000_000),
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
