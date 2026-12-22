"""From a Dexify clip to its source: which sequence it lies in, and that sequence's motion.

`parse(row)` reads a clip id into its source: `key` names the sequence (clips of one sequence share one load),
`source_id` the clip's object in the source, and `config` the fields the bench's reader needs.
`load(dataset, source, root, mano_dir)` reads the whole sequence: `times` (N,) in seconds, `frames` (the source
frame of each sample), MANO `joints` (N, 21, 3) per hand and `objects` poses per source id, in the coordinates
of the bench's reader.
"""

from pathlib import Path
import re

import numpy as np
from scipy.spatial.transform import Rotation

from h2r_io import mano as common

from ..quality import VALIDITY_DEFAULTS

# Dexify dataset name -> bench dataset adapter.
DATASETS = {"TACO": "taco", "OakInk2": "oakink2", "HOT3D": "hot3d", "HRDexDB": "hrdexdb", "DexCanvas": "dexcanvas"}
# Datasets whose recording frame is not level: a segment takes the matched transform as its source_to_benchmark,
# so that its task frame is Dexify's.
REGISTERED = {"HRDexDB"}


def parse(row):
    """The source of a clip: {key, source_id or mesh_id, config}."""
    dataset, clip, object_id = row["dataset"], row["clip_id"], row["object_id"]
    parsers = {"TACO": _parse_taco, "OakInk2": _parse_oakink2, "HOT3D": _parse_hot3d, "HRDexDB": _parse_hrdexdb,
               "DexCanvas": _parse_dexcanvas}
    if dataset not in parsers:
        raise ValueError(f"No source reader for Dexify dataset {dataset}")
    source = parsers[dataset](clip, object_id)
    if source is None:
        raise ValueError(f"Unexpected {dataset} clip id: {clip}")
    return source


def _parse_taco(clip, object_id):
    found = re.fullmatch(r"taco_([a-z_-]+?)__([a-z_-]+?)__([a-z_-]+)_(\d{8}_\d{3})(?:__[lr]obj)?", clip)
    if not found or not re.fullmatch(r"taco_\d{3}", object_id):
        return None
    *names, sequence = found.groups()
    triplet = "(" + ", ".join(name.replace("_", " ") for name in names) + ")"
    # The mesh id names the object; whether it is the tool or the target is found by matching.
    return {"key": (triplet, sequence), "mesh_id": object_id.split("_")[1],
            "config": {"triplet": triplet, "sequence": sequence}}


def _parse_oakink2(clip, object_id):
    found = re.fullmatch(r"(scene_\w+?\+\+seq__\w+?__[\d-]+)__st\d+(?:__x)?(?:__[lr]obj)?", clip)
    if not found:
        return None
    seq_key = found.group(1).replace("++", "/")
    source_id, _, scale = object_id.partition("@s")  # Dexify scaled some objects: <id>@s<scale>
    config = {"seq_key": seq_key}
    if scale:
        config["object_scales"] = {source_id: float(scale)}
    return {"key": seq_key, "source_id": source_id, "config": config}


def _parse_hot3d(clip, object_id):
    found = re.fullmatch(r"hot3d1?_((P\d{4})_[0-9a-f]{8})_seg\d{3}", clip)
    if not found or not re.fullmatch(r"hot3d_\d+", object_id):
        return None
    recording, subject = found.groups()
    return {"key": recording, "source_id": object_id.split("_", 1)[1],
            "config": {"sequence": clip, "subject": subject}}


def _parse_hrdexdb(clip, object_id):
    found = re.fullmatch(r"hrh_hrdex_([a-z0-9_]+)_(\d+)", clip)
    if not found or object_id != f"hrh_{found.group(1)}":
        return None
    name, sequence = found.groups()
    return {"key": (name, sequence), "source_id": name, "config": {"object_name": name, "sequence": sequence}}


def _parse_dexcanvas(clip, object_id):
    found = re.fullmatch(r"dc_dc_([a-z0-9]+)_(traj_\d{8})", clip)
    if not found or object_id != f"dc_{found.group(1)}":
        return None
    category, trajectory = found.groups()
    return {"key": trajectory, "source_id": category, "config": {"trajectory": trajectory}}


def load(dataset, source, root, mano_dir):
    """The whole source sequence of a clip (see the module docstring)."""
    loaders = {"TACO": _load_taco, "OakInk2": _load_oakink2, "HOT3D": _load_hot3d, "HRDexDB": _load_hrdexdb,
               "DexCanvas": _load_dexcanvas}
    return loaders[dataset](Path(root), source, Path(mano_dir))


def object_candidates(source, stream):
    """The source ids the clip's object may be: TACO's tool and target may share a mesh."""
    if "mesh_id" in source:
        return [name for name in stream["objects"] if name.endswith("_" + source["mesh_id"])]
    return [source["source_id"]] if source["source_id"] in stream["objects"] else []


def _from_reader(reference, arrays, mano_dir, rate):
    """The stream of a reader's output: both hands and every object, one sample per source frame."""
    names = reference["object_geometry"]["part_order"]
    joints = {side: common.decode(mano_dir, side, arrays[f"{side}_mano_quat"], arrays[f"{side}_mano_trans"],
                                  arrays[f"{side}_mano_shape"])["joints_m"] for side in ("left", "right")}
    count = reference["source_frame_count"]
    return {"times": np.arange(count) / rate, "frames": np.arange(count), "joints": joints,
            "objects": {name: (arrays["part_pos_m"][:, j], arrays["part_quat_wxyz"][:, j])
                        for j, name in enumerate(names)}}


def _load_taco(root, source, mano_dir):
    from ..taco.dataset import SOURCE_HZ, read_sequence

    config = {**source["config"], "start": 0, "end": None, "quality": {"validity": VALIDITY_DEFAULTS}}
    return _from_reader(*read_sequence(root, config, mano_dir), mano_dir, SOURCE_HZ)


def _load_oakink2(root, source, mano_dir):
    from ..oakink2.dataset import SOURCE_HZ, read_sequence

    return _from_reader(*read_sequence(root, source["config"]["seq_key"], 0, None), mano_dir, SOURCE_HZ)


def hot3d_device(root, recording):
    devices = [d for d in ("aria", "quest3") if (Path(root) / d / recording).is_dir()]
    if len(devices) != 1:
        raise ValueError(f"HOT3D recording not found once under aria/ or quest3/: {recording}")
    return devices[0]


def hot3d_transform(device):
    from ..hot3d.segment_list import QUEST3_UP

    return QUEST3_UP if device == "quest3" else np.eye(4)


def _load_hot3d(root, source, mano_dir):
    """A HOT3D recording on the timeline Dexify's clips were cut from (FlashDexRetarget's HOT3D reader).

    That timeline keeps only the frames with both hands and every object, at a nominal 30 Hz, so a clip may skip
    missing data; `frames` maps it back to the recording, and `present` (per hand and object, over the recording)
    tells where the bench's reader interpolates. Dexify decodes the left hand without mirrored shape directions,
    and so do the joints here, which serve matching only.
    """
    from h2r_io.files import sha256

    from ..hot3d.dataset import SOURCE_FILES, read_recording
    from ..hot3d.mano import parameters
    from ..mano import to_common

    recording = source["key"]
    device = hot3d_device(root, recording)
    transform = hot3d_transform(device)
    path = root / device / recording
    meta, hands, objects, stamps = read_recording(path)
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
            "names": dict(zip(uids, meta.get("object_names", uids))),
            "checksums": {name: sha256(path / name) for name in SOURCE_FILES}}


def _load_hrdexdb(root, source, mano_dir):
    """A human sequence in its capture frame."""
    from ..hrdexdb.dataset import SOURCE_HZ, read_raw
    from ..mano import to_common

    raw = read_raw(root, source["config"]["object_name"], source["config"]["sequence"])
    quat, trans = to_common(mano_dir, "right", raw["quat"], raw["trans"], raw["shapes"][0], translation="smplx")
    poses = raw["objects"]
    return {"times": np.arange(len(trans)) / SOURCE_HZ, "frames": np.arange(len(trans)),
            "joints": {"right": common.decode(mano_dir, "right", quat, trans, raw["shapes"][0])["joints_m"]},
            "objects": {source["source_id"]: (poses[:, :3, 3],
                                              Rotation.from_matrix(poses[:, :3, :3]).as_quat(scalar_first=True))}}


def _load_dexcanvas(root, source, mano_dir):
    """One trajectory in DexCanvas's world."""
    from ..dexcanvas.dataset import mano, read_trajectory

    raw = read_trajectory(root, source["config"]["trajectory"])
    if raw["category"] != source["source_id"]:
        raise ValueError(f"DexCanvas trajectory {source['config']['trajectory']} holds {raw['category']}")
    count = len(raw["times"])
    return {"times": np.arange(count) / raw["rate_hz"], "frames": np.arange(count),
            "joints": {"right": common.decode(mano_dir, "right", mano(raw), raw["wrist"], raw["shape"])["joints_m"]},
            "objects": {raw["category"]: (raw["object_pos"],
                                          Rotation.from_rotvec(raw["object_rotation"]).as_quat(scalar_first=True))}}
