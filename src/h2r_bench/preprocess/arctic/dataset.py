"""ARCTIC source decoding, without method-specific retargeting."""

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .. import mano
from h2r_io.files import sha256

from ..bundle import frame_window

ARCTIC_REVISION = "49f3eb4b7f01663172576357bb3d95695d7a7689"
ARCTIC_SOURCE = f"https://github.com/zc-alexfan/arctic/blob/{ARCTIC_REVISION}"
SOURCE_HZ = 30  # An integer: the RGB tools compare it with the encoded frame rate.
PARTS = ("bottom", "top")


def object_part_poses(root_pos: np.ndarray, root_quat: np.ndarray,
                      articulation: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Bottom root and top pose: ARCTIC rotates top about canonical -Z at origin."""
    root = Rotation.from_quat(root_quat, scalar_first=True)
    hinge = Rotation.from_rotvec(articulation[:, None] * np.array([0., 0., -1.]))
    return np.stack((root_pos, root_pos), axis=1), np.stack(
        (root_quat, (root * hinge).as_quat(scalar_first=True)), axis=1)


def source_files(root: Path, subject: str, sequence: str) -> dict:
    base = root / "raw_seqs" / subject
    return {"object_motion": base / f"{sequence}.object.npy", "human_motion": base / f"{sequence}.mano.npy",
            "object_parameters": root / "meta/object_vtemplates" / sequence.split("_")[0] / "object_params.json"}


def read_sequence(root: Path, config: dict, mano_dir: Path) -> tuple[dict, dict]:
    """The configured source window: both object parts and both hands on the 30 Hz source clock."""
    subject, sequence = config["subject"], config["sequence"]
    if any(Path(value).name != value or value in ("", ".", "..") for value in (subject, sequence)):
        raise ValueError("Subject and sequence must be individual names")
    files = source_files(root, subject, sequence)
    objects = np.load(files["object_motion"], allow_pickle=False)
    if objects.ndim != 2 or objects.shape[1] != 7:
        raise ValueError(f"Unexpected object shape: {objects.shape}")
    start, stop = frame_window(config["start"], config["end"], len(objects))
    # ARCTIC distributes MANO parameter dicts as trusted pickle-backed .npy files.
    hands = np.load(files["human_motion"], allow_pickle=True).item()
    frames = np.arange(start, stop)
    cropped = objects[start:stop]
    pos, quat = object_part_poses(cropped[:, 4:7] / 1000., Rotation.from_rotvec(cropped[:, 1:4]).as_quat(scalar_first=True),
                                  cropped[:, 0])
    arrays = {"source_frame": frames, "source_time_s": frames / SOURCE_HZ, "time_s": (frames - start) / SOURCE_HZ,
              "part_pos_m": pos, "part_quat_wxyz": quat}
    for side in mano.SIDES:
        hand = hands[side]
        for key, shape in (("rot", (len(objects), 3)), ("pose", (len(objects), 45)), ("trans", (len(objects), 3))):
            if np.asarray(hand[key]).shape != shape:
                raise ValueError(f"{side}.{key} must have shape {shape}")
        shape = np.asarray(hand["shape"], dtype=float).reshape(-1, 10)
        if not np.allclose(shape, shape[0], rtol=0, atol=1e-6):
            raise ValueError(f"Time-varying {side} MANO shape is not supported")
        # ARCTIC poses exclude the mean hand pose and use smplx transl in the unchanged world frame.
        angles = np.concatenate([np.asarray(hand["rot"])[start:stop],
                                 np.asarray(hand["pose"])[start:stop] + mano.hand_mean(mano_dir, side)], axis=1)
        rotations = Rotation.from_rotvec(angles.reshape(-1, 3)).as_quat(scalar_first=True).reshape(-1, 16, 4)
        rotations, trans = mano.to_common(mano_dir, side, rotations, np.asarray(hand["trans"])[start:stop],
                                          shape[0], translation="smplx")
        arrays.update({f"{side}_mano_quat": rotations, f"{side}_mano_trans": trans, f"{side}_mano_shape": shape[0]})
    for key, values in arrays.items():
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite source geometry in {key}; no frames were dropped")
    reference = {
        "format": "h2r-arctic-source-v1", "dataset": "arctic", "dataset_revision": ARCTIC_REVISION,
        "status": "reference_only", "subject": subject, "sequence": sequence, "object": "scene",
        "source_frame_range": [start, stop], "stop_exclusive": True, "source_frame_count": len(objects),
        "source_hz": float(SOURCE_HZ), "reference_hz": float(SOURCE_HZ), "duration_s": float(arrays["time_s"][-1]), "speed": 1.0,
        "time_basis": {"source": f"{ARCTIC_SOURCE}/common/viewer.py",
                       "mocap_source": f"{ARCTIC_SOURCE}/scripts_data/mocap_viewer.py",
                       "kind": "dataset_authors_30hz_playback_convention", "per_frame_timestamps_available": False},
        "coordinates": {"units": "metres", "quaternion": "wxyz", "source_up": "+z", "benchmark_up": "+z",
                        "source_to_benchmark": np.eye(4).tolist(), "benchmark_to_source": np.eye(4).tolist()},
        "mano": mano.metadata(source=f"axis-angle poses without the mean hand pose; smplx transl "
                                     f"({ARCTIC_SOURCE}/common/body_models.py)"),
        "object_geometry": {"part_order": list(PARTS), "source_ids": {part: part for part in PARTS},
                            "mesh_unit_to_m": 0.001, "articulated_object": sequence.split("_")[0],
                            "source": f"{ARCTIC_SOURCE}/common/object_tensors.py"},
        "inputs": {name: {"path": str(path), "sha256": sha256(path)} for name, path in files.items()},
        "evaluation": None,
    }
    return reference, arrays
