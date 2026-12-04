"""One physical-time grid for every dataset; no filtering or extrapolation."""

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .bundle import static_array


def source_times(reference, ids):
    """Reconstruct the sealed source clock, including irregular HOT3D samples."""
    clock = reference.get("source_clock")
    if clock is None:
        return ids / reference["source_hz"]
    if clock.get("kind") != "timestamp_ns":
        raise ValueError("Unknown source clock")
    stamps = np.asarray(clock["timestamps_ns"])
    origin, gap = clock["origin_ns"], clock["max_gap_ns"]
    if (len(ids) < 2 or stamps.shape != ids.shape or not np.issubdtype(stamps.dtype, np.integer)
            or type(origin) is not int or origin < 0 or type(gap) is not int or gap <= 0
            or stamps[0] < origin or not (np.diff(stamps) > 0).all()
            or (np.diff(stamps) > gap).any()):
        raise ValueError("Invalid or discontinuous source timestamps")
    if not np.array_equal(ids, np.arange(*reference["source_frame_range"])):
        raise ValueError("Timestamp frame IDs must identify the native source window")
    return (stamps - origin).astype(float) * 1e-9


def time_grid(source_time, frequency_hz):
    source_time = np.asarray(source_time, dtype=float)
    if (source_time.ndim != 1 or len(source_time) < 2 or not np.isfinite(source_time).all()
            or not (np.diff(source_time) > 0).all()):
        raise ValueError("Source times must be finite and strictly increasing")
    if not np.isfinite(frequency_hz) or frequency_hz <= 0:
        raise ValueError("sampling.frequency_hz must be positive and finite")
    duration = float(source_time[-1] - source_time[0])
    steps = duration * frequency_hz
    if np.isclose(steps, round(steps), rtol=0, atol=1e-10):
        steps = round(steps)
    time = np.arange(int(np.floor(steps)) + 1) / frequency_hz
    if len(time) < 2:
        raise ValueError("Source window must yield at least two output frames")
    query = np.minimum(source_time[0] + time, source_time[-1])
    right = np.searchsorted(source_time, query, side="right").clip(1, len(source_time) - 1)
    left = right - 1
    weight = (query - source_time[left]) / (source_time[right] - source_time[left])
    return time, query, left, right, weight


def rotations(values, source_time, query):
    """Interpolate each wxyz rotation, including all 16 MANO joints, on SO(3)."""
    flat = values.reshape(len(values), -1, 4)
    out = [Slerp(source_time, Rotation.from_quat(flat[:, column], scalar_first=True))(query).as_quat(scalar_first=True)
           for column in range(flat.shape[1])]
    return np.stack(out, axis=1).reshape((len(query), *values.shape[1:]))


def resample(reference, arrays, frequency_hz):
    source_time = arrays["source_time_s"]
    if reference.get("source_clock") is not None:
        expected = source_times(reference, arrays["source_frame"])
        if not np.allclose(source_time, expected, rtol=0, atol=1e-12):
            raise ValueError("Source time differs from sealed timestamps")
    time, query, left, right, weight = time_grid(source_time, frequency_hz)
    result = {}
    for name, values in arrays.items():
        if name in {"time_s", "source_time_s", "source_frame"}:
            continue
        if name.endswith(("_vertices_m", "_joints_m")):
            raise ValueError("Resample MANO parameters before decoding geometry")
        if static_array(name, values):
            result[name] = values.copy()
        elif name.endswith(("_quat_wxyz", "_mano_quat")):
            result[name] = rotations(values, source_time, query)
        else:
            w = weight.reshape((-1,) + (1,) * (values.ndim - 1))
            result[name] = values[left] * (1 - w) + values[right] * w
    ids = arrays["source_frame"]
    result.update(time_s=time, source_time_s=query,
                  source_frame_left=ids[left], source_frame_right=ids[right], source_weight=weight)
    duration = float(source_time[-1] - source_time[0])
    ref = dict(reference, format="h2r-reference-v2", reference_hz=float(frequency_hz),
               source_hz=reference.get("source_hz", reference["reference_hz"]), duration_s=float(time[-1]),
               sampling={"endpoint_policy": "floor_uniform_v1", "interpolation": "linear_and_so3",
                         "source_start_time_s": float(source_time[0]),
                         "source_duration_s": duration, "output_duration_s": float(time[-1]),
                         "omitted_tail_s": max(0., duration - float(time[-1])),
                         "source_frame_ids": ids.tolist()})
    return ref, result


def validate_sampling(reference, arrays):
    """Check the sealed mapping, including nonzero source IDs and omitted tails."""
    sampling = reference["sampling"]
    ids = np.asarray(sampling["source_frame_ids"])
    if ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer) or not (np.diff(ids) == 1).all():
        raise ValueError("Missing/non-integer source frame IDs")
    source_hz = reference["source_hz"]
    if source_hz <= 0 or not np.isfinite(source_hz) or reference["speed"] != 1:
        raise ValueError("Invalid source clock or playback speed")
    source_time = source_times(reference, ids)
    time, query, left, right, weight = time_grid(source_time, reference["reference_hz"])
    expected = dict(time_s=time, source_time_s=query, source_frame_left=ids[left],
                    source_frame_right=ids[right], source_weight=weight)
    for key, value in expected.items():
        if key not in arrays or arrays[key].shape != value.shape or not np.allclose(arrays[key], value, rtol=0, atol=1e-10):
            raise ValueError(f"Reference sampling mapping changed: {key}")
    duration = float(source_time[-1] - source_time[0])
    for key, value in {"source_start_time_s": source_time[0], "source_duration_s": duration,
                       "output_duration_s": time[-1], "omitted_tail_s": max(0., duration - time[-1])}.items():
        if not np.isclose(sampling[key], value, rtol=0, atol=1e-10):
            raise ValueError(f"Reference sampling metadata changed: {key}")
    start, end = reference["source_frame_range"]
    if (len(ids) != end - start or sampling["endpoint_policy"] != "floor_uniform_v1"
            or sampling["interpolation"] != "linear_and_so3"
            or not np.isclose(reference["duration_s"], time[-1], atol=1e-12, rtol=0)):
        raise ValueError("Invalid reference sampling domain")
    for key, value in arrays.items():
        if not static_array(key, value) and len(value) != len(time):
            raise ValueError(f"Reference arrays must share the output grid: {key}")
