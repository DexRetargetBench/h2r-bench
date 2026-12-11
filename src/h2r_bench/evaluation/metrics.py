"""Common metrics from executed positions on one uniform time grid.

Internal units are metres, radians and seconds. No simulator velocities, targets,
time warping, nearest-neighbour matching or implicit smoothing enter this module.
"""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation


UNITS = {
    "object_position_error_cm": "cm", "object_orientation_error_deg": "degree",
    "articulation_joint_error_deg": "degree", "surface_position_error_cm": "cm",
    "surface_velocity_error_m_s": "m/s", "add_auc_10_pct": "%",
    "success_rate_pct": "%", "max_success_rate_pct": "%", "object_mean_success_rate_pct": "%",
    "mean_success_rate_pct": "%", "wrist_translation_jerk_m_s3": "m/s^3",
    "wrist_rotation_jerk_rad_s3": "rad/s^3", "finger_joint_jerk_rad_s3": "rad/s^3",
    "hand_keypoint_jerk_m_s3": "m/s^3",
    "wrist_translation_acceleration_m_s2": "m/s^2",
    "wrist_rotation_acceleration_rad_s2": "rad/s^2", "finger_joint_acceleration_rad_s2": "rad/s^2",
    "hand_keypoint_acceleration_m_s2": "m/s^2",
    "contact_chattering_rate_200ms": "1/(finger*s)",
    "contact_coverage_pct": "%", "contact_force_fluctuation_per_s": "1/s", "grip_force_to_weight": "1",
    "human_fingertip_error_cm": "cm", "human_wrist_position_error_cm": "cm",
    "human_wrist_orientation_error_deg": "degree", "synthesis_time_ratio": "s/s",
}
# One Cartesian acceleration and jerk of the whole hand, from the world positions of its keypoints (wrist frame
# and finger points).
KEYPOINT_ACCELERATION = "hand_keypoint_acceleration_m_s2"
KEYPOINT_JERK = "hand_keypoint_jerk_m_s3"
ACCELERATION = ("wrist_translation_acceleration_m_s2", "wrist_rotation_acceleration_rad_s2",
                "finger_joint_acceleration_rad_s2", KEYPOINT_ACCELERATION)
JERK = ("wrist_translation_jerk_m_s3", "wrist_rotation_jerk_rad_s3", "finger_joint_jerk_rad_s3", KEYPOINT_JERK)
# The rate of events shorter than the protocol's upper duration cutoff (ms).
CCR = {200: "contact_chattering_rate_200ms"}
# Contact metrics from the per-finger force trace; coverage and grip force give the others their context.
CONTACT = (*CCR.values(), "contact_coverage_pct", "contact_force_fluctuation_per_s", "grip_force_to_weight")
# Distances of the robot hand from the human hand under the bench's correspondence (fingertips, wrist position, wrist
# orientation), and the configuration keys of their thresholds in the hand success rules.
HUMAN_HAND = ("human_fingertip_error_cm", "human_wrist_position_error_cm", "human_wrist_orientation_error_deg")
HAND_THRESHOLDS = ("fingertip_threshold_m", "wrist_position_threshold_m", "wrist_orientation_threshold_deg")
# The success rates: at every frame SR-Obj-Max (`success_rate_pct`, objects) and SR-Max (objects and hands); over task
# averages SR-Obj-Mean (objects) and SR-Mean (objects and hands).
SUCCESS_RATES = ("success_rate_pct", "max_success_rate_pct", "object_mean_success_rate_pct", "mean_success_rate_pct")
# Coverage and grip force describe how much contact there was, and a method may rightly deviate from the human hand:
# these are neither better nor worse.
DIRECTIONS = {"add_auc_10_pct": "higher", **{name: "higher" for name in SUCCESS_RATES},
              "contact_coverage_pct": "none", "grip_force_to_weight": "none", **{name: "none" for name in HUMAN_HAND}}


def metric(name, value=None, status="valid", **counts):
    if value is not None and not np.isfinite(value):
        value, status = None, "numerical_error"
    if "n_samples" in counts:
        counts["n_expected_samples"] = counts["n_samples"]
        if value is None:
            counts["n_samples"] = 0
    return {"value": None if value is None else float(value), "unit": UNITS[name],
            "direction": DIRECTIONS.get(name, "lower"),
            "status": status, "n_valid": int(value is not None), **counts}


def pose_valid(pose, tolerance):
    norm = np.linalg.norm(pose[..., 3:7], axis=-1)
    return np.isfinite(pose).all(axis=-1) & (norm > 0) & (np.abs(norm - 1) <= tolerance)


def matrices(quaternions):
    shape = quaternions.shape[:-1]
    return Rotation.from_quat(quaternions.reshape(-1, 4), scalar_first=True).as_matrix().reshape(*shape, 3, 3)


def transform_pose(pose, local):
    """A fixed measurement frame attached to a body; supports batched poses."""
    r = Rotation.from_quat(pose[..., 3:], scalar_first=True)
    local = np.asarray(local, dtype=float)
    return np.concatenate((pose[..., :3] + r.apply(local[:3]),
                           (r * Rotation.from_quat(local[3:], scalar_first=True)).as_quat(scalar_first=True)), axis=-1)


@dataclass(frozen=True)
class PreparedReference:
    poses: np.ndarray
    joints: np.ndarray
    points: np.ndarray
    surface_points: np.ndarray


def prepare_reference(reference, reference_joints, points, *, config):
    reference, reference_joints, points = (
        np.array(x, dtype=np.float64, copy=True) for x in (reference, reference_joints, points))
    atol = config["validation"]["quaternion_norm_atol"]
    if not (pose_valid(reference, atol).all() and np.isfinite(reference_joints).all()
            and np.isfinite(points).all()):
        raise ValueError("Invalid common reference or surface points")
    surface_points = np.empty((*reference.shape[:-1], points.shape[1], 3), dtype=np.float64)
    for start in range(0, len(reference), 256):
        stop = min(start + 256, len(reference))
        target = reference[start:stop]
        surface_points[start:stop] = (
            np.einsum("tbij,bkj->tbki", matrices(target[..., 3:]), points) + target[..., None, :3])
    cached = PreparedReference(reference, reference_joints, points, surface_points)
    for value in cached.__dict__.values():
        value.setflags(write=False)
    return cached


def wrist_derivatives(pose, dt, order):
    translation = np.diff(pose[:, :3], n=order, axis=0) / dt**order
    r = Rotation.from_quat(pose[:, 3:], scalar_first=True)
    omega = (r[1:] * r[:-1].inv()).as_rotvec() / dt
    rotation = np.diff(omega, n=order - 1, axis=0) / dt**(order - 1)
    return translation, rotation


def hand_motion_scores(wrists, fingers, keypoints, t, dt, atol, continuous):
    """Per-hand RMS acceleration and jerk, averaged over hands.

    keypoints maps a hand to world positions [T,K,3]; their acceleration and jerk are the RMS over time and
    keypoints of the vector norm. A hand without keypoints leaves those metrics unavailable.
    """
    hands = sorted(wrists.keys() | fingers.keys())
    scores = {}
    for order, names in ((2, ACCELERATION), (3, JERK)):
        samples = max(t - order, 0)
        missing_status = ("incomplete_or_invalid" if not continuous else
                          "insufficient_frames" if not samples else "unavailable")
        per_hand = {name: {} for name in names}
        for side in hands:
            pose, q, points = wrists.get(side), fingers.get(side), keypoints.get(side)
            n_joints = np.shape(q)[1] if np.ndim(q) == 2 else 0
            n_keypoints = np.shape(points)[1] if np.ndim(points) == 3 else 0
            values = [None] * len(names)
            if continuous and samples:
                if np.shape(pose) == (t, 7) and pose_valid(np.asarray(pose), atol).all():
                    derivatives = wrist_derivatives(np.asarray(pose), dt, order)
                    values[:2] = [np.sqrt(np.mean(np.sum(v**2, axis=1))) for v in derivatives]
                if n_joints and len(q) == t and np.isfinite(q).all():
                    derivative = np.diff(q, n=order, axis=0) / dt**order
                    values[2] = np.sqrt(np.mean(derivative**2))
                if n_keypoints and np.shape(points) == (t, n_keypoints, 3) and np.isfinite(points).all():
                    derivative = np.diff(points, n=order, axis=0) / dt**order
                    values[3] = np.sqrt(np.mean(np.sum(derivative**2, axis=-1)))
            for name, value in zip(names, values):
                counts = {"n_keypoints": n_keypoints} if name == names[3] else {"n_joints": n_joints}
                per_hand[name][side] = metric(name, value, "valid" if value is not None else missing_status,
                                              n_samples=samples, **counts)
        for name in names:
            values = [v["value"] for v in per_hand[name].values()]
            value = np.mean(values) if values and None not in values else None
            scores[name] = metric(name, value, "valid" if value is not None else missing_status,
                                  n_samples=samples, n_hands=len(hands), hands=per_hand[name])
    return scores


def human_hand_errors(human, continuous):
    """Per-frame distances of each robot hand from the human hand under the bench's correspondence.

    human maps a hand to {"robot": (wrist positions [T,3], wrist rotations [T,3,3], fingertips [T,5,3]) or None,
    "reference": (MANO wrist positions [T,3], MANO wrist quaternions wxyz [T,4], MANO fingertips [T,5,3]),
    "mano_axes": (3,3) MANO wrist axes in the wrist measurement frame}. Returns, per hand, the fingertip distance
    averaged over the fingertips (m), the wrist distance (m) and the wrist rotation angle (degrees), each [T]; None
    for a hand that was not measured or a rollout that is not complete.
    """
    errors = {}
    for side, hand in sorted(human.items()):
        errors[side] = None
        if continuous and hand["robot"] is not None:
            position, rotation, tips = (np.asarray(x, dtype=float) for x in hand["robot"])
            reference_position, reference_quaternion, reference_tips = (np.asarray(x, dtype=float)
                                                                        for x in hand["reference"])
            mano = rotation @ np.asarray(hand["mano_axes"], dtype=float)
            relative = Rotation.from_matrix(matrices(reference_quaternion).transpose(0, 2, 1) @ mano)
            errors[side] = (np.linalg.norm(tips - reference_tips, axis=-1).mean(axis=-1),
                            np.linalg.norm(position - reference_position, axis=-1),
                            np.degrees(relative.magnitude()))
    return errors


def human_hand_scores(errors, t, continuous):
    """Mean distances of each robot hand from the human hand over all frames (human_hand_errors), averaged over
    hands. Without a correspondence (no hands) the metrics are unavailable."""
    per_hand = {name: {} for name in HUMAN_HAND}
    status = "incomplete_or_invalid" if not continuous else "unavailable"
    for side, frames in errors.items():
        for name, scale, values in zip(HUMAN_HAND, (100, 100, 1), frames or (None,) * 3):
            value = None if values is None else scale * values.mean()
            per_hand[name][side] = metric(name, value, "valid" if value is not None else status, n_frames=t)
    scores = {}
    for name in HUMAN_HAND:
        values = [v["value"] for v in per_hand[name].values()]
        value = np.mean(values) if values and None not in values else None
        scores[name] = metric(name, value, "valid" if value is not None else status, n_frames=t,
                              n_hands=len(values), hands=per_hand[name])
    return scores


def hands_within(errors, rule, statistic):
    """Whether every hand's fingertip, wrist position and wrist orientation errors, reduced over time by statistic
    (np.max or np.mean), are within a rule's thresholds."""
    return all(frames is not None and all(statistic(values) <= rule[key] for values, key in zip(frames, HAND_THRESHOLDS))
               for frames in errors.values())


def extra_success(config, continuous, success, object_errors, errors):
    """SR-Max, SR-Obj-Mean and SR-Mean of one trajectory: True, False, or None when unavailable.

    object_errors are the per-frame errors judged by SR-Obj-Max (each object's surface distance [T,O], each part's
    rotation [T,B] and each hinge's angle [T,J]); errors are the hands' distances from the human hand
    (human_hand_errors). A rule missing from the configuration (a specification sealed before it), or a robot hand
    without a correspondence for the hand rules, leaves the rate unavailable.
    """
    rules = {name: config.get(name) for name in ("max_success", "object_mean_success", "mean_success")}
    object_mean = None
    if rules["object_mean_success"] is not None:
        rule = rules["object_mean_success"]
        if rule["position_metric"] != "object_surface_mean":
            raise ValueError(f"Unsupported object_mean_success.position_metric: {rule['position_metric']}")
        limits = (rule["position_threshold_m"], np.deg2rad(rule["orientation_threshold_deg"]),
                  np.deg2rad(rule["joint_threshold_deg"]))
        object_mean = bool(continuous and all((e.mean(axis=0) <= limit).all() for e, limit in zip(object_errors, limits)))
    hand_max = hand_mean = None
    if errors and rules["max_success"] is not None:
        hand_max = bool(success and hands_within(errors, rules["max_success"], np.max))
    if errors and rules["mean_success"] is not None and object_mean is not None:
        hand_mean = bool(object_mean and hands_within(errors, rules["mean_success"], np.mean))
    return hand_max, object_mean, hand_mean


def contact_states(forces, force_on, force_off):
    """[intervals, fingers] on/off states with hysteresis, starting off and never smoothed in time.

    A finger switches on at or above force_on, off at or below force_off and otherwise keeps its state.
    """
    forces = np.asarray(forces, dtype=float)
    switch_on, switch_off = forces >= force_on, forces <= force_off
    rows = np.arange(len(forces))[:, None]
    last = np.maximum.accumulate(np.where(switch_on | switch_off, rows, -1), axis=0)
    return (last >= 0) & np.take_along_axis(switch_on, np.maximum(last, 0), axis=0)


def runs(state):
    change = np.flatnonzero(state[1:] != state[:-1]) + 1
    return np.r_[0, change], np.r_[change, len(state)]


def absorb_short_runs(state, minimum):
    """Fill internal off-runs shorter than `minimum` intervals, then clear internal on-runs shorter than it.

    The physical contact model makes and breaks contact within a few milliseconds (micrometre
    separations); such runs are absorbed into the surrounding state rather than counted. The first
    and last runs are kept: they have one observed boundary and are never events. Returns the
    absorbed state and the number of runs absorbed.
    """
    state, absorbed = np.asarray(state, dtype=bool).copy(), 0
    for value in (False, True):
        starts, stops = runs(state)
        for start, stop in zip(starts[1:-1], stops[1:-1]):
            if state[start] == value and stop - start < minimum:
                state[start:stop] = not value
                absorbed += 1
    return state, absorbed


def internal_runs(state):
    """Start, stop (exclusive) and value of the runs of a 1-D state, without the first and last run.

    The first and last runs have only one observed boundary.
    """
    starts, stops = runs(state)
    return starts[1:-1], stops[1:-1], state[starts[1:-1]].astype(bool)


def contact_metrics(forces, dt, config, regions, frame_ticks, weight_n):
    """Contact metrics of a complete trace; forces [intervals, fingers] in N, one row per physics solve.

    - CCR: after absorbing runs shorter than `min_duration_frames` metric frames, an internal on-run
      (brief touch) or off-run (brief dropout) shorter than a cutoff is one event. Runs are counted in
      solve intervals against the strict cutoff, also when it falls between ticks. Every selected finger
      is in the denominator: CCR = events / (fingers × duration).
    - Coverage: share of the task with at least one finger on (absorbed states).
    - Force fluctuation: per finger, the mean force of each metric frame (its impulse per frame, which
      millisecond contact breaks barely change); over consecutive frames where the finger is loaded
      (both means >= force_on_n), mean |ΔF|/Δt divided by the mean loaded force, pooled over fingers (1/s).
    - Grip force: summed frame-mean force of all fingers, over frames with a loaded finger, divided by the
      nominal weight of the free target parts; not applicable without free target mass.
    """
    forces = np.asarray(forces, dtype=float)
    n, k = forces.shape
    on_force = config["force_on_n"]
    minimum = frame_ticks * config["min_duration_frames"]
    raw = contact_states(forces, on_force, config["force_off_n"])
    absorbed = [absorb_short_runs(raw[:, c], minimum) for c in range(k)]
    state = np.column_stack([a for a, _ in absorbed]) if n else raw
    cutoffs = {}
    for ms in config["durations_ms"]:
        limit = ms / 1000 / dt
        # A cutoff on a tick boundary is that tick count; floating-point division must not move it.
        cutoffs[ms] = float(round(limit)) if np.isclose(limit, round(limit), rtol=0, atol=1e-9) else limit
    duration = n * dt
    events, fingers = [], {}
    counts = {ms: [0, 0] for ms in cutoffs}  # brief touches, brief dropouts
    for column, name in enumerate(regions):
        starts, stops, on = internal_runs(state[:, column])
        lengths = stops - starts
        fingers[name] = {"coverage_pct": float(100 * state[:, column].mean()) if n else 0.0,
                         "absorbed_runs": absorbed[column][1]}
        for ms, limit in cutoffs.items():
            brief = lengths < limit
            touches, dropouts = int((brief & on).sum()), int((brief & ~on).sum())
            fingers[name][f"{ms}ms"] = {"brief_touches": touches, "brief_dropouts": dropouts}
            counts[ms][0] += touches
            counts[ms][1] += dropouts
        longest = max(cutoffs.values())
        for start, stop, value in zip(starts, stops, on):
            if stop - start < longest:
                events.append({"finger": name, "type": "brief_touch" if value else "brief_dropout",
                               "start_tick": int(start), "stop_tick": int(stop),
                               "duration_ms": float(1000 * (stop - start) * dt),
                               "cutoffs_ms": [ms for ms, limit in cutoffs.items() if stop - start < limit]})
    coverage = float(100 * state.any(axis=1).mean()) if n else 0.0
    touched = bool(state.any())
    common = {"n_fingers": k, "n_intervals": n, "duration_s": duration}
    scores = {}
    for ms, name in CCR.items():
        touches, dropouts = counts[ms]
        scores[name] = metric(name, (touches + dropouts) / (k * duration) if touched else None,
                              "valid" if touched else "no_contact", **common,
                              n_brief_touches=touches, n_brief_dropouts=dropouts)
    scores["contact_coverage_pct"] = metric("contact_coverage_pct", coverage, **common)
    frames = n // frame_ticks
    mean = forces[:frames * frame_ticks].reshape(frames, frame_ticks, k).mean(axis=1)
    loaded = (mean[1:] >= on_force) & (mean[:-1] >= on_force)
    pairs = int(loaded.sum())
    fluctuation = None
    if pairs:
        change = np.abs(np.diff(mean, axis=0))[loaded].mean() / (frame_ticks * dt)
        fluctuation = change / (0.5 * (mean[1:] + mean[:-1]))[loaded].mean()
    scores["contact_force_fluctuation_per_s"] = metric(
        "contact_force_fluctuation_per_s", fluctuation, "valid" if pairs else "no_contact", **common,
        frame_s=frame_ticks * dt, n_loaded_frame_pairs=pairs)
    held = (mean >= on_force).any(axis=1)
    grip = (mean[held].sum(axis=1).mean() / weight_n) if held.any() and weight_n else None
    scores["grip_force_to_weight"] = metric(
        "grip_force_to_weight", grip, "valid" if grip is not None else "not_applicable" if not weight_n else "no_contact",
        **common, n_loaded_frames=int(held.sum()), target_weight_n=weight_n,
        mean_grip_force_n=float(mean[held].sum(axis=1).mean()) if held.any() else None)
    return scores, {"fingers": fingers, "events": events, "n_on_intervals": int(state.any(axis=1).sum()),
                    "min_duration_ticks": minimum}


def unavailable_contact(status, reason=None, **counts):
    return {name: {**metric(name, status=status, **counts), "reason": reason} for name in CONTACT}


def evaluate(poses, reference, joints, reference_joints, points, *, dt, config,
             complete, objects, wrists=None, fingers=None, keypoints=None, human=None, prepared_reference=None):
    """Return per-trajectory metrics and frame arrays; missing poses may be NaN.

    poses/reference: [T,B,7], joints: [T,J], points: [B,K,3]. objects lists, per object (a free
    root with the parts articulated to it), the columns of its parts; together they hold each
    part once, and position success is judged per object. wrists and
    fingers contain every expected hand, mapping to arrays or None if unavailable;
    keypoints maps the hands that have them to world positions [T,K,3].
    human holds the robot and human hands under the bench's correspondence (human_hand_errors); empty without one.
    complete describes the full physical recording, not just the sampled grid.
    prepared_reference reuses the arrays returned by prepare_reference.
    """
    poses, reference, joints, reference_joints, points = (
        np.asarray(x, dtype=np.float64) for x in (poses, reference, joints, reference_joints, points))
    if prepared_reference is not None:
        reference = prepared_reference.poses
        reference_joints = prepared_reference.joints
        points = prepared_reference.points
    t, b, _ = reference.shape
    if (t < 1 or b < 1 or poses.shape != reference.shape or reference.shape[-1] != 7
            or joints.shape != reference_joints.shape or joints.shape[0] != t
            or points.ndim != 3 or points.shape[0] != b or points.shape[2] != 3
            or points.shape[1] < 1 or dt <= 0 or not np.isfinite(dt)):
        raise ValueError("Invalid metric array shapes or time interval")
    atol = config["validation"]["quaternion_norm_atol"]
    if prepared_reference is None and not (
            pose_valid(reference, atol).all() and np.isfinite(reference_joints).all()
            and np.isfinite(points).all()):
        raise ValueError("Invalid common reference or surface points")
    valid = pose_valid(poses, atol)
    frame_valid = valid.all(axis=1)
    epos, erot = np.full((t, b), np.inf), np.full((t, b), np.inf)
    if valid.any():
        epos[valid] = np.linalg.norm(poses[valid, :3] - reference[valid, :3], axis=-1)
        r = Rotation.from_quat(poses[valid, 3:], scalar_first=True)
        rr = Rotation.from_quat(reference[valid, 3:], scalar_first=True)
        erot[valid] = (rr.inv() * r).magnitude()
    ejoint = np.abs(joints - reference_joints)
    ejoint[~np.isfinite(ejoint)] = np.inf
    # Compute corresponding points in bounded chunks, carrying the last frame.
    d, part_d = np.full(t, np.inf), np.full((t, b), np.inf)
    velocity_error = np.full(max(t - 1, 0), np.inf)
    previous = None
    for start in range(0, t, 256):
        stop = min(start + 256, t)
        actual = poses[start:stop].copy()
        actual[~valid[start:stop]] = [0, 0, 0, 1, 0, 0, 0]
        target = reference[start:stop]
        x = np.einsum("tbij,bkj->tbki", matrices(actual[..., 3:]), points) + actual[..., None, :3]
        xr = (np.einsum("tbij,bkj->tbki", matrices(target[..., 3:]), points) + target[..., None, :3]
              if prepared_reference is None else prepared_reference.surface_points[start:stop])
        delta = x - xr
        distance = np.linalg.norm(delta, axis=-1)
        good = frame_valid[start:stop]
        d[start:stop] = np.where(good, distance.mean(axis=(1, 2)), np.inf)
        part_d[start:stop] = np.where(valid[start:stop], distance.mean(axis=2), np.inf)
        # diff(x - x_ref) is exactly the vector difference of both velocities.
        sequence = delta if previous is None else np.concatenate((previous[None], delta))
        first = start if previous is None else start - 1
        speed = np.linalg.norm(np.diff(sequence, axis=0) / dt, axis=-1).mean(axis=(1, 2))
        intervals = frame_valid[first:stop - 1] & frame_valid[first + 1:stop]
        velocity_error[first:stop - 1] = np.where(intervals, speed, np.inf)
        previous = delta[-1]
    auc = np.maximum(1 - d / config["add_auc"]["max_distance_m"], 0)
    continuous = bool(complete and frame_valid.all() and np.isfinite(joints).all())
    thresholds = config["success"]
    if thresholds["position_metric"] != "object_surface_mean":
        raise ValueError(f"Unsupported success.position_metric: {thresholds['position_metric']}")
    if objects is None or sorted(i for columns in objects for i in columns) != list(range(b)) or not all(objects):
        raise ValueError("Objects must hold every scored part exactly once")
    # Every object within the threshold on its own. Parts have equal point counts, so this is the mean over all
    # points of the object.
    object_d = np.stack([part_d[:, list(columns)].mean(axis=1) for columns in objects], axis=1)
    checks = (("surface_position", object_d, thresholds["position_threshold_m"]),
              ("orientation", erot, np.deg2rad(thresholds["orientation_threshold_deg"])),
              ("joint", ejoint, np.deg2rad(thresholds["joint_threshold_deg"])))
    passes = np.logical_and.reduce([(error <= limit).all(axis=1) for _, error, limit in checks])
    success = bool(continuous and passes.all())
    errors = human_hand_errors(human or {}, continuous)
    max_success, object_mean_success, mean_success = extra_success(config, continuous, success, (object_d, erot, ejoint),
                                                                   errors)
    scores = {}
    for name, values, scale in (
        ("object_position_error_cm", epos, 100),
        ("object_orientation_error_deg", erot, 180 / np.pi),
        ("articulation_joint_error_deg", ejoint, 180 / np.pi),
        ("surface_position_error_cm", d, 100),
        ("surface_velocity_error_m_s", velocity_error, 1),
    ):
        status = "valid" if continuous else "incomplete_or_invalid"
        if not values.size:
            status = "not_applicable" if name == "articulation_joint_error_deg" else "insufficient_frames"
        scores[name] = metric(name, scale * values.mean() if status == "valid" else None, status,
                              n_samples=int(values.size), n_frames=t, n_bodies=b, n_joints=joints.shape[1],
                              n_points_per_body=points.shape[1] if name.startswith("surface_") else 0)
    scores["add_auc_10_pct"] = metric("add_auc_10_pct", 100 * auc.mean(), n_frames=t,
                                     n_valid_frames=int(frame_valid.sum()))
    scores["success_rate_pct"] = metric("success_rate_pct", 100 * success, n_frames=t)
    for name, passed in (("max_success_rate_pct", max_success), ("object_mean_success_rate_pct", object_mean_success),
                         ("mean_success_rate_pct", mean_success)):
        scores[name] = (metric(name, status="unavailable", n_frames=t) if passed is None
                        else metric(name, 100 * passed, n_frames=t))
    scores.update(hand_motion_scores(wrists or {}, fingers or {}, keypoints or {}, t, dt, atol, continuous))
    scores.update(human_hand_scores(errors, t, continuous))
    scores["synthesis_time_ratio"] = metric("synthesis_time_ratio", status="deferred")
    violation = None
    bad = np.flatnonzero(~passes)
    if len(bad):
        i = int(bad[0])
        for kind, error, limit in checks:
            columns = np.flatnonzero(error[i] > limit)
            if len(columns):
                col = int(columns[0])
                violation = {"frame": i, "kind": kind, "column": col,
                             "error": float(error[i, col]) if np.isfinite(error[i, col]) else None}
                break
    frames = {"position_error_m": epos, "orientation_error_rad": erot, "joint_error_rad": ejoint,
              "surface_error_m": d, "part_surface_error_m": part_d, "surface_velocity_error_m_s": velocity_error,
              "auc_contribution": auc, "object_valid": valid, "tracking_pass": passes,
              "object_surface_error_m": object_d}
    return {"metrics": scores, "success": success, "max_success": max_success, "object_mean_success": object_mean_success,
            "mean_success": mean_success, "complete_valid_rollout": continuous,
            "first_violation": violation, "auc_valid_frames": int(frame_valid.sum()), "n_frames": t}, frames
