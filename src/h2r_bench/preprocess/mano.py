"""Bring dataset MANO parameters to the common convention and decode them once.

The convention is specified in docs/formats.md and implemented by h2r_io.mano: benchmark-frame
absolute rotations, the wrist position as translation, and one fingertip definition.
"""

import numpy as np
from scipy.spatial.transform import Rotation

from h2r_io import mano as common

from h2r_io.files import sha256

SIDES = ("left", "right")


def hand_mean(model_dir, side):
    """Mean finger pose (45,) that non-flat datasets add to their pose parameters."""
    import smplx

    with common.legacy_mano_pickle():
        model = smplx.MANO(str(model_dir), is_rhand=side == "right", use_pca=False,
                           flat_hand_mean=False, create_transl=False)
    return model.hand_mean.detach().cpu().numpy().copy()


def to_common(model_dir, side, quat, trans, shape, *, translation, transform=None,
              left_shapedirs_x_mirrored=False):
    """Absolute rotations (N, 16, 4) and a dataset translation (N, 3) in the common convention.

    `translation` names the dataset's meaning of `trans`: "wrist" (the wrist position) or
    "smplx" (smplx `transl`, which the unposed wrist joint offsets). `transform` is the 4x4
    source-to-benchmark rigid transform.
    """
    transform = np.eye(4) if transform is None else np.asarray(transform, dtype=float)
    rotation, offset = transform[:3, :3], transform[:3, 3]
    if translation == "smplx":
        trans = trans + common.rest_wrist(model_dir, side, shape,
                                          left_shapedirs_x_mirrored=left_shapedirs_x_mirrored)
    elif translation != "wrist":
        raise ValueError(f"Unknown MANO translation convention: {translation}")
    quat = np.array(quat, dtype=float)
    wrist = Rotation.from_matrix(rotation) * Rotation.from_quat(quat[:, 0], scalar_first=True)
    quat[:, 0] = wrist.as_quat(scalar_first=True)
    return quat, trans @ rotation.T + offset


def metadata(*, left_shapedirs_x_mirrored=False, source, sides=SIDES):
    """The `mano` block of a reference; `source` describes the dataset's native parameters.

    `sides` are the hands the source records; a single-hand dataset has no arrays for the other.
    """
    if not sides or len(set(sides)) != len(sides) or not set(sides) <= set(SIDES):
        raise ValueError("MANO sides must be unique left/right values")
    return {"convention": common.CONVENTION, "sides": [side for side in SIDES if side in sides],
            "tip_vertex_ids": list(common.TIP_VERTEX_IDS),
            "left_shapedirs_x_mirrored": left_shapedirs_x_mirrored,
            "joint_order": "MANO 16 + thumb/index/middle/ring/little tips", "source": source}


def decode_reference(reference, arrays, model_dir):
    """Decode hand geometry only after all motion parameters have reached their output grid."""
    mirrored = reference["mano"]["left_shapedirs_x_mirrored"]
    for side in reference["mano"]["sides"]:
        geometry = common.decode(model_dir, side, arrays[f"{side}_mano_quat"], arrays[f"{side}_mano_trans"],
                                 arrays[f"{side}_mano_shape"], left_shapedirs_x_mirrored=mirrored)
        arrays.update({f"{side}_{name}": value for name, value in geometry.items()})
    # A new dictionary: the source reference shares the original and stays undecoded.
    reference["mano"] = {**reference["mano"], "assets": [
        {"name": f"MANO_{side}.pkl", "sha256": sha256(model_dir / f"MANO_{side}.pkl")} for side in ("LEFT", "RIGHT")]}
