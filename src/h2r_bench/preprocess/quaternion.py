"""Unit, sign-continuous wxyz rotations for exported task references."""

import numpy as np


CONVENTION = "wxyz-unit-continuous-v1"
FIELDS = ("part_quat_wxyz", "left_mano_quat", "right_mano_quat")
NORM_ATOL = 1e-5


def unit_quaternions(values, name):
    """Validate source rotations before correcting floating-point norm error."""
    q = np.asarray(values, dtype=float)
    if q.ndim < 2 or q.shape[-1] != 4 or len(q) == 0:
        raise ValueError(f"Invalid quaternion shape: {name}; expected (T, ..., 4)")
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    if not np.isfinite(q).all() or not np.allclose(norm, 1, rtol=0, atol=NORM_ATOL):
        raise ValueError(f"Invalid unit quaternion: {name}")
    return q / norm


def continuous_quaternions(values, name="quaternion"):
    """Choose signs independently for each time series without changing SO(3)."""
    q = unit_quaternions(values, name)
    # Canonical signs also make exact orthogonal ties independent of source signs.
    largest = np.take_along_axis(q, np.abs(q).argmax(axis=-1)[..., None], axis=-1)
    q *= np.where(largest < 0, -1, 1)
    for i in range(1, len(q)):
        dot = np.sum(q[i - 1] * q[i], axis=-1, keepdims=True)
        q[i] *= np.where(dot < 0, -1, 1)
    return q


def normalize_reference(reference, arrays):
    """Replace exported rotation arrays and declare their convention in place.

    Array storage is never mutated, so source/audit copies retain original data.
    """
    for name in FIELDS:
        if name in arrays:
            arrays[name] = continuous_quaternions(arrays[name], name)
    reference["quaternion_convention"] = CONVENTION


def validate_reference(reference, arrays):
    """Check declared output conventions; legacy references remain read-only."""
    if "quaternion_convention" not in reference:
        return
    if reference["quaternion_convention"] != CONVENTION:
        raise ValueError("Unsupported reference quaternion convention")
    for name in FIELDS:
        if name not in arrays:
            continue
        q = unit_quaternions(arrays[name], name)
        if "time_s" in arrays and len(q) != len(arrays["time_s"]):
            raise ValueError(f"Quaternion time axis differs from reference: {name}")
        if np.any(np.sum(q[1:] * q[:-1], axis=-1) < -1e-7):
            raise ValueError(f"Discontinuous quaternion signs: {name}")
