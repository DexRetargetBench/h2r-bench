"""HOT3D PCA poses become absolute local rotations; translation stays smplx transl here."""

from functools import lru_cache

import numpy as np
from scipy.spatial.transform import Rotation

from h2r_io.mano import legacy_mano_pickle


@lru_cache(maxsize=2)
def pca_model(model_dir, side):
    """MANO with its PCA basis and mean pose, used only to expand the source coefficients."""
    import smplx

    with legacy_mano_pickle():
        return smplx.MANO(str(model_dir), is_rhand=side == "right", use_pca=True,
                          num_pca_comps=15, flat_hand_mean=False, create_transl=False).eval()


def parameters(frames, model_dir, side, shape_atol=1e-6):
    """Expand PCA before interpolating rotations, adding the MANO mean once."""
    hand = pca_model(str(model_dir), side)
    pose = np.asarray([f["pose"] for f in frames], dtype=float)
    shape = np.asarray([f["betas"] for f in frames], dtype=float)
    wrist = np.asarray([f["wrist_xform"]["q_wxyz"] for f in frames], dtype=float)
    trans = np.asarray([f["wrist_xform"]["t_xyz"] for f in frames], dtype=float)
    if (pose.shape != (len(frames), 15) or shape.shape != (len(frames), 10)
            or wrist.shape != (len(frames), 4) or trans.shape != (len(frames), 3)
            or not all(np.isfinite(a).all() for a in (pose, shape, wrist, trans))
            or not np.allclose(np.linalg.norm(wrist, axis=1), 1, rtol=0, atol=1e-5)
            or not np.allclose(shape, shape[0], rtol=0, atol=shape_atol)):
        raise ValueError(f"Invalid or time-varying {side} MANO parameters")
    angles = pose @ hand.hand_components.numpy() + hand.hand_mean.numpy()
    fingers = Rotation.from_rotvec(angles.reshape(-1, 3)).as_quat(scalar_first=True)
    return dict(quat=np.concatenate([wrist[:, None], fingers.reshape(-1, 15, 4)], axis=1),
                trans=trans, shape=shape[0])
