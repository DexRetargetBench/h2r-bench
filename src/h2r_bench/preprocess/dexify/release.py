"""Read the pinned Dexify release (metadata, human references and support disks)."""

import csv
from pathlib import Path

import numpy as np

REPOSITORY = "sanbens/Dexify"
REVISION = "ed0f452974f4ed066696aff155d473505dc81b79"
HAND = "xhand"  # the robot folder whose clips are used; its reference is the human motion of those clips
SIDES = ("left", "right")
# Dexify joint names -> index among the 21 MANO joints of h2r_io.mano (16 model joints, then the fingertips).
JOINTS = {"index_proximal": 1, "index_intermediate": 2, "index_distal": 3,
          "middle_proximal": 4, "middle_intermediate": 5, "middle_distal": 6,
          "pinky_proximal": 7, "pinky_intermediate": 8, "pinky_distal": 9,
          "ring_proximal": 10, "ring_intermediate": 11, "ring_distal": 12,
          "thumb_proximal": 13, "thumb_intermediate": 14, "thumb_distal": 15,
          "thumb_tip": 16, "index_tip": 17, "middle_tip": 18, "ring_tip": 19, "pinky_tip": 20}


def metadata(root):
    """The clip table: one dict per clip, in file order."""
    with (Path(root) / HAND / "metadata.csv").open(newline="") as stream:
        return list(csv.DictReader(stream))


def objects(root):
    """object_id -> row of objects/objects.csv (mass_kg, convex_parts, clips)."""
    with (Path(root) / "objects" / "objects.csv").open(newline="") as stream:
        return {row["object_id"]: row for row in csv.DictReader(stream)}


def hands(row):
    """The participating hands of a clip, in the bench's order."""
    value = row["hands"]
    return list(SIDES) if value == "both" else [value] if value in SIDES else _invalid("hands", value)


def _invalid(field, value):
    raise ValueError(f"Unknown Dexify {field}: {value}")


def reference(root, dataset, clip):
    """The 60 Hz human reference of one clip in Dexify's world (+z up).

    Returns {"fps", "joints": {side: (T, 21, 3) in MANO joint order, wrist first}, "object_pos", "object_quat"};
    a hand absent from the file is absent here.
    """
    import h5py

    with h5py.File(Path(root) / HAND / "reference" / f"{dataset}.h5", "r") as file:
        names = [n.decode() if isinstance(n, bytes) else str(n) for n in file.attrs["joint_names"]]
        group = file[clip]
        count, fps = int(group.attrs["num_frames"]), float(group.attrs["fps"])
        out = {"fps": fps, "joints": {}, "object_pos": group["object_pos"][()].astype(float),
               "object_quat": group["object_quat"][()].astype(float)}
        for side in SIDES:
            if side not in group:
                continue
            joints = np.full((count, 21, 3), np.nan)
            joints[:, 0] = group[side]["wrist_pos"][()]
            joints[:, [JOINTS[n] for n in names]] = group[side]["joints"][()]
            out["joints"][side] = joints
    if np.isnan(np.concatenate(list(out["joints"].values()))).any() or len(out["object_pos"]) != count:
        raise ValueError(f"Incomplete Dexify reference: {clip}")
    return out


def support_disks(root, dataset, clip):
    """(n, 5) support cylinders of one clip in Dexify's world: x, y, top z, radius, thickness."""
    import h5py

    with h5py.File(Path(root) / HAND / "data" / f"{dataset}.h5", "r") as file:
        disks = file[clip]["support_disks"][()].astype(float)
    if disks.ndim != 2 or disks.shape[1] != 5 or not len(disks) or not np.isfinite(disks).all():
        raise ValueError(f"Invalid Dexify support disks: {clip}")
    return disks
