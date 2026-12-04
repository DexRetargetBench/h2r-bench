"""Source diagnostics and independent final pose/velocity reliability; no repair."""

import numpy as np
from scipy.ndimage import median_filter
from scipy.spatial.transform import Rotation

STATES = {"reliable": 0, "suspect": 1, "unreliable": 2, "unknown": 3}
REASONS = {"step": 1, "speed": 2, "acceleration": 4, "local_residual": 8,
           "isolated_spike": 16, "relocation": 32, "reviewed": 64,
           "smoothing_failed": 128}


def channels(arrays, objects):
    """Yield only object channels for source motion quality checks."""
    for i, obj in enumerate(objects):
        yield f"object:{obj}:translation", arrays["part_pos_m"][:, i], False
        yield f"object:{obj}:rotation", arrays["part_quat_wxyz"][:, i], True


def difference(values, rotation):
    if rotation:
        r = Rotation.from_quat(values, scalar_first=True)
        return np.rad2deg((r[1:] * r[:-1].inv()).as_rotvec())
    return np.diff(values, axis=0)


def detect_channel(values, time, rotation, cfg, window_s, multiplier):
    n = len(time)
    state, reason = np.zeros(n, np.uint8), np.zeros(n, np.uint16)
    delta = difference(values, rotation)
    dt = np.diff(time)
    speed = delta / dt[:, None]
    step = np.linalg.norm(delta, axis=1)
    edge = (step > cfg["max_step"]).astype(np.uint16) * REASONS["step"]
    edge |= (np.linalg.norm(speed, axis=1) > cfg["max_speed"]).astype(np.uint16) * REASONS["speed"]
    acceleration, residual = np.zeros(1), np.zeros(1)
    if n > 2:
        acceleration = np.linalg.norm(np.diff(speed, axis=0), axis=1) / ((dt[1:] + dt[:-1]) / 2)
        # A midpoint prediction residual also catches single-frame spikes at low speeds.
        residual = np.linalg.norm(delta[1:] - delta[:-1], axis=1) / 2
        width = max(3, int(round(window_s / np.median(dt))) | 1)
        median = median_filter(residual, size=width, mode="nearest")
        mad = median_filter(np.abs(residual - median), size=width, mode="nearest")
        unusual = (residual > cfg["residual_floor"]) & (residual > median + multiplier * np.maximum(1.4826 * mad, 1e-8))
        reason[1:-1] |= (acceleration > cfg["max_acceleration"]).astype(np.uint16) * REASONS["acceleration"]
        reason[1:-1] |= unusual.astype(np.uint16) * REASONS["local_residual"]
        state[reason != 0] = STATES["suspect"]
    handled = np.zeros(n - 1, bool)
    for i in range(1, n - 1):
        if not edge[i-1] or not edge[i]:
            continue
        return_distance = np.linalg.norm(difference(values[[i-1, i+1]], rotation)[0])
        if return_distance < 0.25 * min(step[i-1], step[i]):
            state[i] = STATES["unreliable"]
            reason[i] |= REASONS["isolated_spike"] | edge[i-1] | edge[i]
            handled[i-1:i+1] = True
    for i in np.flatnonzero((edge != 0) & ~handled):
        # A lasting jump cannot be attributed to just one sample without external evidence.
        state[i] = max(state[i], STATES["suspect"])
        reason[i] |= edge[i]
        state[i+1:] = STATES["unknown"]
        reason[i+1:] |= REASONS["relocation"]
    edge |= reason[:-1] | reason[1:]
    measurements = {"max_step": float(step.max()), "max_speed": float(np.linalg.norm(speed, axis=1).max()),
                    "max_acceleration": float(acceleration.max()), "max_local_residual": float(residual.max()),
                    "worst_edge_index": int(np.argmax(step))}
    return state, reason, edge, measurements


def validate_config(cfg):
    for key in ("window_s", "mad_multiplier"):
        if not np.isfinite(cfg[key]) or cfg[key] <= 0:
            raise ValueError(f"quality.{key} must be positive and finite")
    for kind in ("translation", "rotation"):
        for key, value in cfg[kind].items():
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"quality.{kind}.{key} must be positive and finite")


def detect(arrays, objects, cfg):
    cfg = cfg.get("source_audit", cfg)
    validate_config(cfg)
    streams = list(channels(arrays, objects))
    columns = [detect_channel(v, arrays["source_time_s"], rot, cfg["rotation" if rot else "translation"],
                              cfg["window_s"], cfg["mad_multiplier"]) for _, v, rot in streams]
    data = {name: np.stack([c[i] for c in columns], axis=1)
            for i, name in enumerate(("source_state", "source_reason", "source_edge_reason"))}
    data.update(source_frame=arrays["source_frame"].copy(), source_time_s=arrays["source_time_s"].copy())
    names = [name for name, _, _ in streams]
    data["automatic_state"] = data["source_state"].copy()
    data["automatic_reason"] = data["source_reason"].copy()
    for review in cfg["reviews"]:
        if (set(review) != {"channel", "start_frame", "end_frame", "state", "reason"}
                or review["channel"] not in names or review["state"] not in STATES or not review["reason"]
                or any(type(review[k]) is not int or review[k] < 0 for k in ("start_frame", "end_frame"))):
            raise ValueError("Invalid quality review; use channel, source-frame interval, state and reason")
        mask = (data["source_frame"] >= review["start_frame"]) & (data["source_frame"] < review["end_frame"])
        if not mask.any() or review["end_frame"] <= review["start_frame"]:
            raise ValueError("Quality review does not intersect the selected source window")
        j = names.index(review["channel"])
        data["source_state"][mask, j] = STATES[review["state"]]
        data["source_reason"][mask, j] |= REASONS["reviewed"]
        if review["state"] == "reliable":
            data["source_edge_reason"][mask[:-1] & mask[1:], j] = 0
    report = {"format": "h2r-reference-quality-v1", "channels": names, "states": STATES, "reasons": REASONS,
              "parameters": cfg, "rotation_units": "degrees", "events": events(data, names),
              "measurements": [{"channel": name, **c[3], "worst_edge_source_frames":
                  data["source_frame"][c[3]["worst_edge_index"]:c[3]["worst_edge_index"]+2].tolist()}
                  for name, c in zip(names, columns)]}
    return data, report


def events(data, names):
    result = []
    for j, name in enumerate(names):
        state, reason = data["source_state"][:, j], data["source_reason"][:, j]
        boundaries = np.r_[0, np.flatnonzero((np.diff(state) != 0) | (np.diff(reason) != 0)) + 1, len(state)]
        for start, end in zip(boundaries[:-1], boundaries[1:]):
            if state[start] != 0:
                result.append({"channel": name, "start_frame": int(data["source_frame"][start]),
                               "end_frame": int(data["source_frame"][end-1]) + 1,
                               "state": int(state[start]), "reason": int(reason[start])})
    return result


def resample_quality(data, output_time, dependencies):
    """Propagate actual contributors and separately preserve anomalies between output samples."""
    time = data["source_time_s"]
    state, reason = data["source_state"], data["source_reason"]
    n, c = len(output_time), state.shape[1]
    out_state, out_reason = np.zeros((n, c), np.uint8), np.zeros((n, c), np.uint16)
    ranges = np.zeros((n, c, 2), np.int64)
    for k, t in enumerate(output_time):
        right = min(int(np.searchsorted(time, t, side="left")), len(time)-1)
        left = max(0, right-1)
        # Offset clocks can place an exact hit a few ulps after the source time.
        # Do not inherit a neighbor's label from a numerically zero weight.
        if np.isclose(time[left], t, rtol=0, atol=1e-10):
            indices = [left]
        elif np.isclose(time[right], t, rtol=0, atol=1e-10):
            indices = [right]
        else:
            indices = [left, right]
        for j in range(c):
            lo, hi = int(dependencies[indices, j, 0].min()), int(dependencies[indices, j, 1].max())
            ranges[k, j] = [lo, hi]
            out_state[k, j] = state[lo:hi, j].max()
            out_reason[k, j] = np.bitwise_or.reduce(reason[lo:hi, j])
            if len(indices) > 1 and data["source_edge_reason"][indices[0], j]:
                out_state[k, j] = max(out_state[k, j], STATES["suspect"])
                out_reason[k, j] |= data["source_edge_reason"][indices[0], j]
    interval = np.zeros((max(0, n-1), c), np.uint16)
    for k, (a, b) in enumerate(zip(output_time[:-1], output_time[1:])):
        edges = (time[:-1] < b - 1e-10) & (time[1:] > a + 1e-10)
        if edges.any():
            interval[k] = np.bitwise_or.reduce(data["source_edge_reason"][edges], axis=0)
    return dict(output_state=out_state, output_reason=out_reason, output_interval_reason=interval,
                output_source_ranges=ranges, output_time_s=np.asarray(output_time))


OUTPUT_REASONS = {"invalid_pose": 1, "invalid_dependency": 2, "invalid_time": 4,
                  "insufficient_samples": 8, "position_residual": 16,
                  "orientation_residual": 32, "linear_velocity_residual": 64,
                  "angular_velocity_residual": 128}
VALIDITY_DEFAULTS = dict(quaternion_norm_atol=1e-5, rotation_matrix_atol=1e-4,
                         transform_bottom_row_atol=1e-6, mano_shape_atol=1e-6)


def validate_output_config(cfg):
    for key, value in cfg["validity"].items():
        if key not in VALIDITY_DEFAULTS or not np.isfinite(value) or value <= 0:
            raise ValueError(f"Invalid quality.validity.{key}")
    expected = {"pose": {"max_position_residual_m", "max_orientation_residual_rad"},
                "velocity": {"max_linear_residual_m_s", "max_angular_residual_rad_s"}}
    for entry in [cfg["output"], *cfg["output"]["overrides"].values()]:
        if not isinstance(entry, dict) or not set(entry) <= {*expected, "overrides"}:
            raise ValueError("Invalid quality.output override")
        for layer, keys in expected.items():
            for key, value in entry.get(layer, {}).items():
                if key not in keys or not np.isfinite(value) or value <= 0:
                    raise ValueError(f"Invalid quality.output.{layer}.{key}")
    if any(type(v) is not bool for v in cfg["admission"].values()):
        raise ValueError("quality.admission requires booleans")


def quaternion_valid(values, atol):
    return np.isfinite(values).all(-1) & np.isclose(np.linalg.norm(values, axis=-1), 1, rtol=0, atol=atol)


def prediction_samples(length):
    """Target and two predictors; boundary prediction never uses the target."""
    indices = np.full((length, 3), -1, np.int64)
    modes = np.full(length, "insufficient_samples", dtype="U20")
    if length >= 3:
        for k in range(length):
            a, b = (1, 2) if k == 0 else ((length-3, length-2) if k == length-1 else (k-1, k+1))
            indices[k] = [k, a, b]
            modes[k] = "one_sided" if k in (0, length-1) else "centered"
    return indices, modes


def output_entities(arrays, objects, validity):
    """Only exported objects participate in output reliability and admission."""
    n = len(arrays["time_s"])
    for j, obj in enumerate(objects):
        yield f"object:{obj}", arrays["part_pos_m"][:, j], arrays["part_quat_wxyz"][:, j], np.ones(n, bool)


def entity_quality(time, position, quaternion, structure_valid, cfg, validity):
    """Compute independent residual layers, retaining NaN for unavailable metrics."""
    n, m = len(time), max(0, len(time)-1)
    has_position = position is not None
    valid = structure_valid & quaternion_valid(quaternion, validity["quaternion_norm_atol"])
    if has_position:
        valid &= np.isfinite(position).all(-1)
    safe_quat = quaternion.copy()
    safe_quat[~valid] = [1, 0, 0, 0]
    rotation = Rotation.from_quat(safe_quat, scalar_first=True)
    pose_indices, pose_mode = prediction_samples(n)
    interval_indices, velocity_mode = prediction_samples(m)
    result = dict(pose_valid=valid, pose_reason=np.zeros(n, np.uint16),
                  pose_metrics_valid=np.zeros(n, bool), position_residual_m=np.full(n, np.nan),
                  orientation_residual_rad=np.full(n, np.nan),
                  linear_velocity_m_s=np.full((m, 3), np.nan), angular_velocity_rad_s=np.full((m, 3), np.nan),
                  interval_velocity_valid=np.zeros(m, bool), interval_velocity_metrics_valid=np.zeros(m, bool),
                  interval_velocity_reason=np.zeros(m, np.uint16),
                  linear_velocity_residual_m_s=np.full(m, np.nan), angular_velocity_residual_rad_s=np.full(m, np.nan))
    dt = np.diff(time)
    time_edges = np.isfinite(time[:-1]) & np.isfinite(time[1:]) & (dt > 0)
    interval_valid = valid[:-1] & valid[1:] & time_edges
    result["interval_velocity_valid"] = interval_valid
    if interval_valid.any():
        j = np.flatnonzero(interval_valid)
        if has_position:
            result["linear_velocity_m_s"][j] = (position[j+1]-position[j])/dt[j, None]
        result["angular_velocity_rad_s"][j] = (rotation[j+1]*rotation[j].inv()).as_rotvec()/dt[j, None]
    tau = (time[:-1]+time[1:])/2
    for k, (_, a, b) in enumerate(pose_indices):
        reason = 0 if valid[k] else OUTPUT_REASONS["invalid_pose"]
        if a < 0:
            result["pose_reason"][k] = reason | OUTPUT_REASONS["insufficient_samples"]
            continue
        deps = sorted([k, a, b])
        if not valid[deps].all():
            reason |= OUTPUT_REASONS["invalid_dependency"]
        if not np.isfinite(time[deps]).all() or not (np.diff(time[deps]) > 0).all():
            reason |= OUTPUT_REASONS["invalid_time"]
        if reason:
            result["pose_reason"][k] = reason
            continue
        u = (time[k]-time[a])/(time[b]-time[a])
        predicted = Rotation.from_rotvec(u*(rotation[b]*rotation[a].inv()).as_rotvec())*rotation[a]
        angle = float((predicted.inv()*rotation[k]).magnitude())
        result["orientation_residual_rad"][k] = angle
        result["pose_metrics_valid"][k] = True
        if angle > cfg["pose"]["max_orientation_residual_rad"]:
            reason |= OUTPUT_REASONS["orientation_residual"]
        if has_position:
            residual = np.linalg.norm(position[k]-((1-u)*position[a]+u*position[b]))
            result["position_residual_m"][k] = residual
            if residual > cfg["pose"]["max_position_residual_m"]:
                reason |= OUTPUT_REASONS["position_residual"]
        result["pose_reason"][k] = reason
    for k, (_, a, b) in enumerate(interval_indices):
        if a < 0:
            result["interval_velocity_reason"][k] = OUTPUT_REASONS["insufficient_samples"]
            continue
        deps = np.unique(np.r_[[k, a, b], np.array([k, a, b])+1])
        reason = 0
        if not valid[deps].all():
            reason |= OUTPUT_REASONS["invalid_dependency"]
        if not np.isfinite(time[deps]).all() or not (np.diff(time[deps]) > 0).all():
            reason |= OUTPUT_REASONS["invalid_time"]
        if reason:
            result["interval_velocity_reason"][k] = reason
            continue
        u = (tau[k]-tau[a])/(tau[b]-tau[a])
        result["interval_velocity_metrics_valid"][k] = True
        for kind, unit, limit in (("linear", "m_s", "max_linear_residual_m_s"),
                                  ("angular", "rad_s", "max_angular_residual_rad_s")):
            if kind == "linear" and not has_position:
                continue
            values = result[f"{kind}_velocity_{unit}"]
            residual = np.linalg.norm(values[k]-((1-u)*values[a]+u*values[b]))
            result[f"{kind}_velocity_residual_{unit}"][k] = residual
            if residual > cfg["velocity"][limit]:
                reason |= OUTPUT_REASONS[f"{kind}_velocity_residual"]
        result["interval_velocity_reason"][k] = reason
    result["pose_reliable"] = result["pose_metrics_valid"] & (result["pose_reason"] == 0)
    interval = result["interval_velocity_metrics_valid"] & (result["interval_velocity_reason"] == 0)
    result["interval_velocity_reliable"] = interval
    velocity = np.zeros(n, bool)
    if m:
        velocity[0], velocity[-1] = interval[0], interval[-1]
        velocity[1:-1] = interval[:-1] & interval[1:]
    result["velocity_reliable"] = velocity
    result["position_applicable"] = np.full(n, has_position)
    result["linear_velocity_applicable"] = np.full(m, has_position)
    return result


def detect_output(arrays, objects, cfg, history=None):
    validate_output_config(cfg)
    time = np.asarray(arrays["time_s"], float)
    entities = list(output_entities(arrays, objects, cfg["validity"]))
    names = [e[0] for e in entities]
    if not set(cfg["output"]["overrides"]) <= set(names):
        raise ValueError("Quality overrides must name exported entity IDs")
    columns, thresholds, sources = [], {}, {}
    history = history or {}
    for name, pos, quat, valid in entities:
        override = cfg["output"]["overrides"].get(name, {})
        effective = {layer: {**cfg["output"][layer], **override.get(layer, {})} for layer in ("pose", "velocity")}
        sources[name] = {}
        for layer in ("pose", "velocity"):
            for key in effective[layer]:
                base_path = f"quality.output.{layer}.{key}"
                entity_path = f"quality.output.overrides.{name}.{layer}.{key}"
                base_source = history.get(base_path, [])
                entity_source = history.get(entity_path, [])
                specific = key in override.get(layer, {})
                # Explicit runtime defaults take precedence over authored entity overrides.
                if (base_source and base_source[-1]["layer"] == "runtime_override" and
                        not (entity_source and entity_source[-1]["layer"] == "runtime_override")):
                    effective[layer][key] = cfg["output"][layer][key]
                    specific = False
                sources[name][key] = {"field": entity_path if specific else base_path,
                                      "history": entity_source if specific else base_source}
        thresholds[name] = effective
        columns.append(entity_quality(time, pos, quat, valid, effective, cfg["validity"]))
    data = {key: np.stack([c[key] for c in columns], axis=1) for key in columns[0]}
    data["frame_pose_reliable"] = data["pose_reliable"].all(1)
    data["frame_velocity_reliable"] = data["velocity_reliable"].all(1)
    pose_indices, pose_mode = prediction_samples(len(time))
    velocity_indices, velocity_mode = prediction_samples(max(0, len(time)-1))
    deps = np.full((len(velocity_indices), 4), -1, np.int64)
    for j, indices in enumerate(velocity_indices):
        if indices[0] >= 0:
            deps[j] = np.unique(np.r_[indices, indices+1])
    data.update(pose_prediction_mode=pose_mode, pose_dependency_indices=np.sort(pose_indices, axis=1),
                interval_velocity_prediction_mode=velocity_mode, interval_velocity_dependency_indices=deps,
                output_time_s=time, interval_time_s=(time[:-1]+time[1:])/2)
    report = {"format": "h2r-reference-quality-v2", "entity_ids": names, "summary_entity_ids": names,
              "scope": "object motion only; hands excluded from quality checks",
              "reliability": {"true": "reliable", "false": "unreliable"}, "output_reasons": OUTPUT_REASONS,
              "thresholds": thresholds, "parameters": cfg, "threshold_sources": sources,
              "time_s": time.tolist(), "interval_time_s": data["interval_time_s"].tolist(),
              "coordinates": "objects: benchmark world",
              "method": "leave-one-out linear/SO(3) prediction; one-sided endpoints; interval finite differences",
              "velocity_frame_mapping": "first/last interval at endpoints; adjacent interval AND elsewhere",
              "arrays": {k: {"shape": list(v.shape), "dtype": str(v.dtype)} for k, v in data.items()},
              "units": {"position_residual_m": "m", "orientation_residual_rad": "rad",
                        "linear_velocity_m_s": "m/s", "angular_velocity_rad_s": "rad/s",
                        "linear_velocity_residual_m_s": "m/s", "angular_velocity_residual_rad_s": "rad/s"}}
    return data, report
