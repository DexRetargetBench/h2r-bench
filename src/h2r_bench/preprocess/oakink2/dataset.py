"""Read trusted OakInk2 annotation pickles without image or toolkit dependencies."""

import json
from pathlib import Path
import pickle

import numpy as np
from scipy.spatial.transform import Rotation

from h2r_io.files import sha256

from ..bundle import frame_window
from ..mano import metadata as mano_metadata, to_common

SOURCE_HZ = 120
DATASET_REVISION = "21705616140d726607027e70d58b7837f442ffd8"


def sequence_stem(seq_key):
    parts = seq_key.split("/")
    if len(parts) != 2 or any(p in {"", ".", ".."} or "++" in p or "\\" in p for p in parts):
        raise ValueError("seq_key must be the original scene/sequence key")
    return "++".join(parts)


def annotation_path(root, seq_key):
    return Path(root) / "anno_preview" / (sequence_stem(seq_key) + ".pkl")


def program_metadata(root, seq_key):
    stem = sequence_stem(seq_key)
    paths = [Path(root) / "program/task_target.json"]
    paths += [Path(root) / "program" / folder / (stem + ".json")
              for folder in ("program_info", "desc_info", "pdg", "initial_condition_info")]
    metadata, inputs = {}, {}
    for path in paths:
        if path.is_file():
            value = json.loads(path.read_text())
            key = "task_target" if path.name == "task_target.json" else path.parent.name
            metadata[key] = value[seq_key] if key == "task_target" else value
            inputs[key] = {"path": str(path.resolve()), "sha256": sha256(path)}
    return metadata, inputs


# The same proper rotation maps hands and all object world poses to the benchmark frame (+z up).
WORLD_ROTATION = np.array([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]])


def read_sequence(root, seq_key, start=0, stop=None, *, validity=None):
    from ..quality import VALIDITY_DEFAULTS
    validity = validity or VALIDITY_DEFAULTS
    path = annotation_path(root, seq_key)
    with path.open("rb") as stream:
        raw = pickle.load(stream)  # Official, locally verified dataset; never untrusted user uploads.
    ids = np.asarray(raw["mocap_frame_id_list"])
    if ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer) or not (np.diff(ids) == 1).all():
        raise ValueError("Missing/non-integer MoCap frames; no gaps are filled")
    start, stop = frame_window(start, stop, len(ids))
    frame_ids = ids[start:stop]
    objects = raw["obj_list"]
    if not objects or len(set(objects)) != len(objects) or set(objects) != set(raw["obj_transf"]):
        raise ValueError("Invalid or incomplete scene object list")
    poses = np.stack([np.stack([raw["obj_transf"][obj][int(i)] for obj in objects]) for i in frame_ids])
    if (poses.shape != (len(frame_ids), len(objects), 4, 4) or not np.isfinite(poses).all()
            or not np.allclose(poses[..., 3, :], [0, 0, 0, 1], rtol=0, atol=validity["transform_bottom_row_atol"])
            or not np.allclose(np.swapaxes(poses[..., :3, :3], -1, -2) @ poses[..., :3, :3], np.eye(3), rtol=0, atol=validity["rotation_matrix_atol"])
            or not np.allclose(np.linalg.det(poses[..., :3, :3]), 1, rtol=0, atol=validity["rotation_matrix_atol"])):
        raise ValueError("Invalid source rigid transforms")
    rotations = WORLD_ROTATION @ poses[..., :3, :3]
    arrays = {"source_frame": frame_ids, "source_time_s": frame_ids / SOURCE_HZ,
              "time_s": (frame_ids - frame_ids[0]) / SOURCE_HZ,
              "part_pos_m": poses[..., :3, 3] @ WORLD_ROTATION.T,
              "part_quat_wxyz": Rotation.from_matrix(rotations.reshape(-1, 3, 3)).as_quat(scalar_first=True).reshape(len(frame_ids), -1, 4)}
    for side, prefix in (("left", "lh"), ("right", "rh")):
        for key, field, shape in (("quat", "pose_coeffs", (16, 4)), ("trans", "tsl", (3,)), ("shape", "betas", (10,))):
            values = np.stack([np.asarray(raw["raw_mano"][int(i)][prefix + "__" + field])[0] for i in frame_ids])
            if values.shape != (len(frame_ids), *shape) or not np.isfinite(values).all():
                raise ValueError(f"Missing/invalid {side} MANO {key}")
            if key == "quat" and not np.allclose(np.linalg.norm(values, axis=-1), 1, rtol=0, atol=validity["quaternion_norm_atol"]):
                raise ValueError("Invalid MANO quaternion norm")
            if key == "shape":
                if not np.allclose(values, values[0], rtol=0, atol=validity["mano_shape_atol"]):
                    raise ValueError("Time-varying MANO shape is not supported")
                values = values[0]
            arrays[f"{side}_mano_{key}"] = values
    metadata, inputs = program_metadata(root, seq_key)
    inputs["annotation"] = {"path": str(path.resolve()), "sha256": sha256(path)}
    transform = np.eye(4)
    transform[:3, :3] = WORLD_ROTATION
    for side in ("left", "right"):
        arrays[f"{side}_mano_quat"], arrays[f"{side}_mano_trans"] = to_common(
            None, side, arrays[f"{side}_mano_quat"], arrays[f"{side}_mano_trans"],
            arrays[f"{side}_mano_shape"], translation="wrist", transform=transform)
    reference = {"format": "h2r-oakink2-source-v1", "dataset": "oakink2", "seq_key": seq_key,
                 "dataset_revision": DATASET_REVISION, "status": "reference_only",
                 "subject": seq_key.split('/')[0], "sequence": seq_key.split('/')[1],
                 "object": "scene", "source_frame_range": [start, stop], "source_frame_count": len(ids),
                 "stop_exclusive": True, "source_hz": SOURCE_HZ, "reference_hz": SOURCE_HZ,
                 "duration_s": float(arrays["time_s"][-1]), "speed": 1.0,
                 "coordinates": {"units": "metres", "quaternion": "wxyz", "source_up": "+y",
                                 "benchmark_up": "+z", "source_to_benchmark": transform.tolist(),
                                 "benchmark_to_source": np.linalg.inv(transform).tolist()},
                 "mano": mano_metadata(source="16 wxyz rotations with a flat mean; wrist translation"),
                 "object_geometry": {"part_order": list(objects), "mesh_unit_to_m": 1.0,
                                     "source_ids": {obj: obj for obj in objects}},
                 "program": metadata, "inputs": inputs, "evaluation": None}
    return reference, arrays
