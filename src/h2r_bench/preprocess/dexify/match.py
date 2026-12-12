"""Find a Dexify clip in its source sequence: a start time and one rigid transform.

The clip's hand joints are compared with the source MANO joints at every candidate start time; each candidate
gets its best rigid fit (Kabsch) over all frames and joints, and the residual decides. Fingertips are left out:
Dexify places them differently from the MANO tip vertices of h2r_io.mano.
"""

import numpy as np
from scipy.spatial.transform import Rotation

FIT_JOINTS = tuple(range(16))  # the MANO model joints, wrist first


def kabsch(source, target):
    """Rigid fits target ~ source @ R.T + t of point sets (B, N, 3); returns R (B, 3, 3), t (B, 3), RMS (B,)."""
    sc, tc = source.mean(1, keepdims=True), target.mean(1, keepdims=True)
    h = np.einsum("bni,bnj->bij", source - sc, target - tc)
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.transpose(0, 2, 1) @ u.transpose(0, 2, 1)))
    fix = np.tile(np.eye(3), (len(h), 1, 1))
    fix[:, 2, 2] = d
    rotation = vt.transpose(0, 2, 1) @ fix @ u.transpose(0, 2, 1)
    translation = tc[:, 0] - np.einsum("bij,bj->bi", rotation, sc[:, 0])
    fitted = np.einsum("bij,bnj->bni", rotation, source) + translation[:, None]
    return rotation, translation, np.sqrt(((fitted - target) ** 2).sum(-1).mean(1))


def interpolate(times, values, query):
    """Linear interpolation of values (N, ...) at query times (Q,); NaN outside the samples or next to a NaN."""
    index = np.searchsorted(times, query, side="right") - 1
    inside = (index >= 0) & (query <= times[-1])
    index = np.clip(index, 0, len(times) - 2)
    span = times[index + 1] - times[index]
    weight = np.clip((query - times[index]) / span, 0.0, 1.0).reshape(-1, *([1] * (values.ndim - 1)))
    out = values[index] * (1 - weight) + values[index + 1] * weight
    out[~inside] = np.nan
    return out


def _residuals(times, points, reference, hz, starts, chunk=256):
    """Fit RMS for every candidate start; NaN where the source misses a sample of the window."""
    offsets = np.arange(len(reference)) / hz
    out = np.full(len(starts), np.nan)
    for lo in range(0, len(starts), chunk):
        batch = starts[lo:lo + chunk]
        sampled = interpolate(times, points, (batch[:, None] + offsets).reshape(-1))
        sampled = sampled.reshape(len(batch), -1, 3)
        complete = np.isfinite(sampled).all((1, 2))
        if complete.any():
            target = np.broadcast_to(reference.reshape(1, -1, 3), (int(complete.sum()), reference.size // 3, 3))
            out[lo:lo + chunk][complete] = kabsch(sampled[complete], target)[2]
    return out


def match(times, points, reference, hz, lo, hi, *, separation_s=0.5, coarse_frames=60):
    """The start time in [lo, hi] at which the reference (M, K, 3) at `hz` best fits the source.

    `times` (N,) and `points` (N, K, 3) are the source samples (NaN where missing). The search runs over source
    sample spacing with a subsampled reference first, then refines around the best start on the full reference.
    Returns start_s, rms_m, transform (4x4, reference <- source), and the best other local minimum at least
    `separation_s` away (second_start_s, second_rms_m) to flag repetitive motion.
    """
    duration = (len(reference) - 1) / hz
    step = float(np.median(np.diff(times)))
    starts = np.arange(lo, hi - duration + 1e-9, step)
    if not len(starts):
        raise ValueError("The search range is shorter than the clip")
    stride = max(1, len(reference) // coarse_frames)
    rows = np.arange(0, len(reference), stride)
    coarse = _residuals(times, points, reference[rows], hz / stride, starts)
    if not np.isfinite(coarse).any():
        raise ValueError("No complete source window of the clip's length")
    best = int(np.nanargmin(coarse))
    minima = [i for i in range(len(starts)) if np.isfinite(coarse[i])
              and all(not np.isfinite(coarse[j]) or coarse[i] <= coarse[j] for j in (i - 1, i + 1) if 0 <= j < len(starts))
              and abs(starts[i] - starts[best]) >= separation_s]
    second = min(minima, key=lambda i: coarse[i]) if minima else None
    center, width = starts[best], step
    for _ in range(3):  # each round narrows the interval tenfold
        fine = np.linspace(center - width, center + width, 21)
        residual = _residuals(times, points, reference, hz, fine)
        center, width = fine[int(np.nanargmin(residual))], width / 10
    sampled = interpolate(times, points, center + np.arange(len(reference)) / hz)
    rotation, translation, rms = kabsch(sampled.reshape(1, -1, 3), reference.reshape(1, -1, 3))
    transform = np.eye(4)
    transform[:3, :3], transform[:3, 3] = rotation[0], translation[0]
    result = {"start_s": float(center), "duration_s": float(duration), "rms_m": float(rms[0]),
              "transform": transform, "second_start_s": None, "second_rms_m": None}
    if second is not None:
        result.update(second_start_s=float(starts[second]),
                      second_rms_m=float(_residuals(times, points, reference, hz, starts[[second]])[0]))
    return result


def object_errors(transform, times, pos, quat, start, hz, reference_pos, reference_quat):
    """How well the source object, moved by `transform`, follows the reference object over the matched window.

    The object frames of the two may differ by a constant local transform, which is fitted first. Returns the
    position RMS, the largest rotation from the mean relative rotation, and the local offset.
    """
    from scipy.spatial.transform import Slerp

    query = start + np.arange(len(reference_pos)) / hz
    position = interpolate(times, pos, query)
    ok = np.isfinite(pos).all(1)
    if not np.isfinite(position).all():
        return {"object_rms_m": None, "object_max_m": None, "object_rotation_max_deg": None, "object_offset_m": None}
    turn = Slerp(times[ok], Rotation.from_quat(quat[ok], scalar_first=True))(np.clip(query, times[ok][0], times[ok][-1]))
    rotation = Rotation.from_matrix(transform[:3, :3]) * turn
    world = position @ transform[:3, :3].T + transform[:3, 3]
    matrices = rotation.as_matrix()
    offset = np.linalg.lstsq(matrices.reshape(-1, 3), (reference_pos - world).reshape(-1), rcond=None)[0]
    error = np.linalg.norm(world + rotation.apply(offset) - reference_pos, axis=1)
    relative = rotation.inv() * Rotation.from_quat(reference_quat, scalar_first=True)
    spread = (relative.mean().inv() * relative).magnitude()
    return {"object_rms_m": float(np.sqrt(np.mean(error ** 2))), "object_max_m": float(error.max()),
            "object_rotation_max_deg": float(np.degrees(spread.max())), "object_offset_m": offset.tolist()}
