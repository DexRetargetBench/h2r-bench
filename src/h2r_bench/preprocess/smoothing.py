"""Gaussian/SO(3) smoothing within source pose boundaries, independent of warnings."""

import numpy as np
from scipy.spatial.transform import Rotation

from .quality import channels, difference, REASONS


def smoothing_channels(arrays, objects):
    """Hand processing is retained independently of object quality diagnostics."""
    yield from channels(arrays, objects)
    for side in ("left", "right"):
        if f"{side}_mano_trans" not in arrays:
            continue  # A single-hand source (DexterHand) has no parameters for the other hand.
        yield f"hand:{side}:translation", arrays[f"{side}_mano_trans"], False
        for j in range(16):
            yield f"hand:{side}:rotation:{j}", arrays[f"{side}_mano_quat"][:, j], True


def smooth_channel(values, time, state, edges, sigma, truncate, max_angle):
    n = len(time)
    out = values.copy()
    spans = np.column_stack((np.arange(n), np.arange(1, n+1)))
    failed = np.zeros(n, bool)
    if sigma == 0:
        return out, spans, failed
    rotation = values.shape[-1] == 4
    rot = Rotation.from_quat(values, scalar_first=True) if rotation else None
    # Bad samples and every suspect edge split the smoothing domain.
    cuts = np.r_[True, (edges != 0) | (state[:-1] != 0) | (state[1:] != 0)]
    groups = np.cumsum(cuts)
    for i in range(n):
        if state[i] != 0:
            continue
        lo, hi = np.searchsorted(time, [time[i] - truncate*sigma, time[i] + truncate*sigma], side="left")
        hi = min(n, hi+1)
        indices = np.arange(lo, hi)
        indices = indices[(groups[indices] == groups[i]) & (np.abs(time[indices]-time[i]) <= truncate*sigma + 1e-12)]
        weights = np.exp(-0.5 * ((time[indices]-time[i]) / sigma)**2)
        weights /= weights.sum()
        if rotation:
            quats = rot[indices].as_quat()
            span = 2*np.arccos(np.clip(np.abs(quats @ quats.T).min(), 0, 1))
            if np.rad2deg(span) > max_angle:
                failed[i] = True
                continue
            mean = rot[i]
            for _ in range(30):
                delta = np.sum((mean.inv() * rot[indices]).as_rotvec() * weights[:, None], axis=0)
                if np.linalg.norm(delta) < 1e-10:
                    break
                mean = mean * Rotation.from_rotvec(delta)
            else:
                failed[i] = True
                continue
            out[i] = mean.as_quat(scalar_first=True)
        else:
            out[i] = np.sum(values[indices] * weights[:, None], axis=0)
        spans[i] = [indices[0], indices[-1]+1]
    return out, spans, failed


def smooth(arrays, objects, quality, cfg):
    for key in ("truncate_sigma", "max_rotation_window_deg"):
        if not np.isfinite(cfg[key]) or cfg[key] <= 0:
            raise ValueError(f"smoothing.{key} must be positive and finite")
    for group in ("object", "hand", "validation"):
        if any(not np.isfinite(v) or v < 0 for v in cfg[group].values()):
            raise ValueError(f"Invalid smoothing.{group} parameters")
    guard = cfg["source_guard"]
    for key in ("translation_step_m", "rotation_step_deg"):
        if not np.isfinite(guard[key]) or guard[key] <= 0:
            raise ValueError(f"Invalid smoothing.source_guard.{key}")
    if type(guard["split_on_derivative_warning"]) is not bool:
        raise ValueError("split_on_derivative_warning requires a boolean")
    result = {k: v.copy() for k, v in arrays.items()}
    dependencies, summaries = [], []
    targets = list(smoothing_channels(result, objects))
    states, edges = [], []
    for j, (name, source, rotation) in enumerate(smoothing_channels(arrays, objects)):
        is_object = name.startswith("object:")
        reviewed = ((quality["source_reason"][:, j] & REASONS["reviewed"]) != 0
                    if is_object else np.zeros(len(source), bool))
        states.append(reviewed & (quality["source_state"][:, j] != 0)
                      if is_object else reviewed.copy())
        limit = guard["rotation_step_deg" if rotation else "translation_step_m"]
        boundary = np.linalg.norm(difference(source, rotation), axis=1) > limit
        boundary |= reviewed[:-1] != reviewed[1:]
        if is_object and guard["split_on_derivative_warning"]:
            boundary |= quality["source_edge_reason"][:, j] != 0
        edges.append(boundary)
    # A rigid pose's translation and orientation share its segmentation boundary.
    pairs = [(2*i, 2*i+1) for i in range(len(objects))]
    hands = sum(f"{side}_mano_trans" in arrays for side in ("left", "right"))
    pairs += [(2*len(objects)+17*i, 2*len(objects)+17*i+1) for i in range(hands)]
    for a, b in pairs:
        states[a] = states[b] = states[a] | states[b]
        edges[a] = edges[b] = edges[a] | edges[b]
    for j, (name, source, rotation) in enumerate(smoothing_channels(arrays, objects)):
        if name.startswith("object:"):
            sigma = cfg["object"]["rotation_sigma_s" if rotation else "translation_sigma_s"]
        else:
            key = "wrist_translation_sigma_s" if not rotation else (
                "global_rotation_sigma_s" if name.endswith(":0") else "joint_rotation_sigma_s")
            sigma = cfg["hand"][key]
        out, spans, failed = smooth_channel(source, arrays["source_time_s"], states[j],
            edges[j], sigma if cfg["enabled"] else 0,
            cfg["truncate_sigma"], cfg["max_rotation_window_deg"])
        targets[j][1][:] = out
        if not name.startswith("object:"):
            continue
        dependencies.append(spans)
        quality["source_state"][failed, j] = np.maximum(quality["source_state"][failed, j], 1)
        quality["source_reason"][failed, j] |= REASONS["smoothing_failed"]
        quality["source_edge_reason"][failed[:-1] | failed[1:], j] |= REASONS["smoothing_failed"]
        change = (np.rad2deg((Rotation.from_quat(source, scalar_first=True).inv() *
                             Rotation.from_quat(out, scalar_first=True)).magnitude()) if rotation
                  else np.linalg.norm(out-source, axis=1))
        limit = cfg["validation"]["max_rotation_change_deg" if rotation else "max_translation_change_m"]
        summaries.append({"channel": name, "max_change": float(change.max()),
                          "p95_change": float(np.quantile(change, .95)),
                          "unit": "deg" if rotation else "m", "within_budget": bool(change.max() <= limit),
                          "failed_frames": int(failed.sum())})
    return result, np.stack(dependencies, axis=1), {"parameters": cfg, "channels": summaries}
