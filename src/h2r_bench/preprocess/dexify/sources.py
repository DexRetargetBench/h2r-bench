"""Dexify clip ids -> source sequences, and the source motion a clip is matched against.

`parse(row)` names the source of a clip (a dict that the segment list copies into the task configuration).
`load(dataset, source, root, mano_dir)` reads the whole source sequence, in which the clip is searched:
times (N,) in seconds, the source frame of each sample (`frames`), MANO joints (N, 21, 3) of both hands and
object poses per source id, all in the dataset coordinates the bench's reader produces (its
`source_to_benchmark` applied).
"""

from pathlib import Path
import re

import numpy as np

from h2r_io import mano as common

from ..quality import VALIDITY_DEFAULTS

# Dexify dataset name -> bench dataset adapter.
DATASETS = {"TACO": "taco", "OakInk2": "oakink2", "HOT3D": "hot3d", "HRDexDB": "hrdexdb", "DexCanvas": "dexcanvas",
            "HOI4D": "hoi4d"}
# Datasets whose recording frame is not aligned with gravity: a segment takes the matched transform as its
# source_to_benchmark, so that its task frame is Dexify's.
REGISTERED = {"HRDexDB", "HOI4D"}


def parse(row):
    """The source of a clip as configuration fields of the bench's reader, plus its source object id."""
    dataset, clip, object_id = row["dataset"], row["clip_id"], row["object_id"]
    if dataset == "TACO":
        found = re.fullmatch(r"taco_([a-z_-]+?)__([a-z_-]+?)__([a-z_-]+)_(\d{8}_\d{3})(?:__([lr])obj)?", clip)
        if not found or not re.fullmatch(r"taco_\d{3}", object_id):
            raise ValueError(f"Unexpected TACO clip id: {clip}")
        action, tool, target, sequence, holder = found.groups()
        triplet = "(" + ", ".join(name.replace("_", " ") for name in (action, tool, target)) + ")"
        return {"triplet": triplet, "sequence": sequence, "mesh_id": object_id.split("_")[1], "holder": holder}
    if dataset == "OakInk2":
        found = re.fullmatch(r"(scene_\w+?\+\+seq__\w+?__[\d-]+)__st(\d+)(__x)?(?:__([lr])obj)?", clip)
        if not found:
            raise ValueError(f"Unexpected OakInk2 clip id: {clip}")
        stem, stage, _, holder = found.groups()
        source_id, _, scale = object_id.partition("@s")
        return {"seq_key": stem.replace("++", "/"), "stage_index": int(stage), "source_id": source_id,
                "scale": float(scale) if scale else 1.0, "holder": holder}
    if dataset == "HOT3D":
        found = re.fullmatch(r"hot3d1?_(P\d{4}_[0-9a-f]{8})_seg(\d{3})", clip)
        if not found or not re.fullmatch(r"hot3d_\d+", object_id):
            raise ValueError(f"Unexpected HOT3D clip id: {clip}")
        return {"recording": found.group(1), "source_id": object_id.split("_", 1)[1]}
    if dataset == "DexCanvas":
        found = re.fullmatch(r"dc_dc_([a-z0-9]+)_(traj_\d{8})", clip)
        if not found or object_id != f"dc_{found.group(1)}":
            raise ValueError(f"Unexpected DexCanvas clip id: {clip}")
        return {"trajectory": found.group(2), "source_id": found.group(1)}
    if dataset == "HOI4D":
        found = re.fullmatch(r"(ZY\d{11})_(H\d+)_(C\d+)_(N\d+)_(S\d+)_(s\d+)_(T\d+)", clip)
        named = re.fullmatch(r"hoi4d_([A-Za-z]+)_(\d{3})", object_id)
        if not found or not named:
            raise ValueError(f"Unexpected HOI4D clip id: {clip}")
        return {"sequence": "/".join(found.groups()), "source_id": f"{named.group(1)}_{named.group(2)}"}
    if dataset == "HRDexDB":
        found = re.fullmatch(r"hrh_hrdex_([a-z0-9_]+)_(\d+)", clip)
        if not found or object_id != f"hrh_{found.group(1)}":
            raise ValueError(f"Unexpected HRDexDB clip id: {clip}")
        return {"object_name": found.group(1), "sequence": found.group(2), "source_id": found.group(1)}
    raise ValueError(f"No source reader for Dexify dataset {dataset}")


def _joints(mano_dir, arrays, sides):
    return {side: common.decode(mano_dir, side, arrays[f"{side}_mano_quat"], arrays[f"{side}_mano_trans"],
                                arrays[f"{side}_mano_shape"])["joints_m"] for side in sides}


def sequence_key(dataset, source):
    """The source sequence a clip lies in; clips of one sequence are matched against one load."""
    return {"TACO": lambda: (source["triplet"], source["sequence"]), "OakInk2": lambda: source["seq_key"],
            "HOT3D": lambda: source["recording"],
            "HRDexDB": lambda: (source["object_name"], source["sequence"]),
            "DexCanvas": lambda: source["trajectory"], "HOI4D": lambda: source["sequence"]}[dataset]()


def load(dataset, source, root, mano_dir, options=None):
    """The whole source sequence of a clip, both hands (see the module docstring)."""
    mano_dir = Path(mano_dir)
    if dataset == "TACO":
        from ..taco.dataset import SOURCE_HZ, read_sequence

        config = {"triplet": source["triplet"], "sequence": source["sequence"], "start": 0, "end": None,
                  "quality": {"validity": VALIDITY_DEFAULTS}}
        reference, arrays = read_sequence(root, config, mano_dir)
        times = np.arange(reference["source_frame_count"]) / SOURCE_HZ
    elif dataset == "OakInk2":
        from ..oakink2.dataset import SOURCE_HZ, read_sequence

        reference, arrays = read_sequence(root, source["seq_key"], 0, None)
        times = np.arange(reference["source_frame_count"]) / SOURCE_HZ
    elif dataset == "HOT3D":
        return _hot3d(root, source, mano_dir)
    elif dataset == "HRDexDB":
        return _hrdexdb(root, source, mano_dir)
    elif dataset == "DexCanvas":
        return _dexcanvas(root, source, mano_dir)
    elif dataset == "HOI4D":
        return _hoi4d(root, source, mano_dir, (options or {}).get("rest_fixing"))
    else:
        raise ValueError(f"No source reader for Dexify dataset {dataset}")
    names = reference["object_geometry"]["part_order"]
    return {"times": times, "frames": np.arange(len(times)), "joints": _joints(mano_dir, arrays, ("left", "right")),
            "objects": {name: (arrays["part_pos_m"][:, j], arrays["part_quat_wxyz"][:, j]) for j, name in enumerate(names)}}


def object_candidates(dataset, source, stream):
    """The source ids that the clip's Dexify object may be (TACO's tool and target can share a mesh)."""
    if dataset == "TACO":
        return [name for name in stream["objects"] if name.endswith("_" + source["mesh_id"])]
    return [source["source_id"]] if source["source_id"] in stream["objects"] else []


def hot3d_device(root, recording):
    devices = [d for d in ("aria", "quest3") if (Path(root) / d / recording).is_dir()]
    if len(devices) != 1:
        raise ValueError(f"HOT3D recording not found once under aria/ or quest3/: {recording}")
    return devices[0]


def hot3d_transform(device):
    from ..hot3d.segment_list import QUEST3_UP

    return QUEST3_UP if device == "quest3" else np.eye(4)


def _hot3d(root, source, mano_dir):
    """A HOT3D recording on the timeline Dexify's clips were cut from (FlashDexRetarget's HOT3D reader).

    That timeline keeps only the frames with both hands and every object, at a nominal 30 Hz, so a clip may
    skip missing data. `frames` maps it back to the recording's frames; `present` (per hand and object, over
    the recording) tells where the bench's reader interpolates. Dexify decodes the left hand without mirrored
    shape directions; the joints here follow it, for matching only.
    """
    from scipy.spatial.transform import Rotation

    from ..hot3d.dataset import read_recording
    from ..hot3d.mano import parameters
    from ..mano import to_common

    device = hot3d_device(root, source["recording"])
    transform = hot3d_transform(device)
    meta, hands, objects, stamps = read_recording(Path(root) / device / source["recording"])
    uids = [str(u) for u in meta["object_uids"]]
    present = {side: np.array([key in hands[int(t)] for t in stamps]) for side, key in (("left", "0"), ("right", "1"))}
    present.update({uid: np.array([uid in objects.get(int(t), {}) for t in stamps]) for uid in uids})
    frames = np.flatnonzero(np.all(list(present.values()), axis=0))
    joints = {}
    for side, key in (("left", "0"), ("right", "1")):
        hand = parameters([hands[int(stamps[i])][key] for i in frames], mano_dir, side)
        quat, trans = to_common(mano_dir, side, hand["quat"], hand["trans"], hand["shape"], translation="smplx",
                                transform=transform)
        joints[side] = common.decode(mano_dir, side, quat, trans, hand["shape"])["joints_m"]
    poses = {}
    for uid in uids:
        rows = [objects[int(stamps[i])][uid] for i in frames]
        pos = np.array([[float(r[f"t_wo_{a}[m]"]) for a in "xyz"] for r in rows]).reshape(-1, 3)
        quat = np.array([[float(r[f"q_wo_{a}"]) for a in "wxyz"] for r in rows]).reshape(-1, 4)
        turn = Rotation.from_matrix(transform[:3, :3]) * Rotation.from_quat(quat, scalar_first=True)
        poses[uid] = (pos @ transform[:3, :3].T + transform[:3, 3], turn.as_quat(scalar_first=True))
    return {"times": np.arange(len(frames)) / 30.0, "frames": frames, "joints": joints, "objects": poses,
            "present": present, "device": device, "stamps": stamps,
            "names": dict(zip(uids, meta.get("object_names", uids)))}


def _hrdexdb(root, source, mano_dir):
    """A human sequence in its capture frame (`dataset.read_raw`)."""
    from scipy.spatial.transform import Rotation

    from ..hrdexdb.dataset import SOURCE_HZ, read_raw
    from ..mano import to_common

    raw = read_raw(root, source["object_name"], source["sequence"])
    quat, trans = to_common(mano_dir, "right", raw["quat"], raw["trans"], raw["shapes"][0], translation="smplx")
    poses = raw["objects"]
    rotation = Rotation.from_matrix(poses[:, :3, :3]).as_quat(scalar_first=True)
    times = np.arange(len(trans)) / SOURCE_HZ
    return {"times": times, "frames": np.arange(len(trans)),
            "joints": {"right": common.decode(mano_dir, "right", quat, trans, raw["shapes"][0])["joints_m"]},
            "objects": {source["source_id"]: (poses[:, :3, 3], rotation)}}


def _dexcanvas(root, source, mano_dir):
    """One trajectory in DexCanvas's world (`dataset.read_trajectory`)."""
    from scipy.spatial.transform import Rotation

    from ..dexcanvas.dataset import mano, read_trajectory

    raw = read_trajectory(root, source["trajectory"])
    if raw["category"] != source["source_id"]:
        raise ValueError(f"DexCanvas trajectory {source['trajectory']} holds {raw['category']}")
    times = np.arange(len(raw["times"])) / raw["rate_hz"]
    rotation = Rotation.from_rotvec(raw["object_rotation"]).as_quat(scalar_first=True)
    return {"times": times, "frames": np.arange(len(times)),
            "joints": {"right": common.decode(mano_dir, "right", mano(raw), raw["wrist"], raw["shape"])["joints_m"]},
            "objects": {raw["category"]: (raw["object_pos"], rotation)}}


def _hoi4d(root, source, mano_dir, rest_fixing=None):
    """A sequence in its capture world (`dataset.world_sequence`), between its first and last hand fit."""
    from ..hoi4d.dataset import FRAMES, SOURCE_HZ, object_points, read_raw, world_sequence

    raw = read_raw(root, source["sequence"])
    settings = rest_fixing or {"enabled": False}
    span, quat, wrist, pos, rot, _ = world_sequence(raw, mano_dir, object_points(root, source["source_id"]), settings)
    joints = np.full((FRAMES, 21, 3), np.nan)
    joints[span] = common.decode(mano_dir, "right", quat, wrist, raw["shapes"][0])["joints_m"]
    object_pos, object_quat = np.full((FRAMES, 3), np.nan), np.tile([1.0, 0, 0, 0], (FRAMES, 1))
    object_pos[span], object_quat[span] = pos, rot
    return {"times": np.arange(FRAMES) / SOURCE_HZ, "frames": np.arange(FRAMES), "joints": {"right": joints},
            "present": {"right": raw["present"]}, "objects": {source["source_id"]: (object_pos, object_quat)}}
