"""Compact array archives for evaluation records.

An archive is an ``.npz`` file. A float array of shape ``(T, ...)`` is stored as float32 with each quantity's
time series contiguous and the bytes regrouped by significance (all first bytes, then all second bytes, ...)
before deflating; ``__packed__`` keeps the original shapes. Integer and string arrays, scalars and the arrays
named in ``exact`` are stored unchanged. Slowly varying series such as joint states and targets compress about
twice as well this way as plain float32.
"""

import json
from pathlib import Path

import numpy as np

PACKED = "__packed__"


def _pack(value):
    count = int(np.prod(value.shape[1:], dtype=np.int64))
    series = value.astype(np.float32).reshape(value.shape[0], count).T  # (series, time)
    return np.ascontiguousarray(np.ascontiguousarray(series).view(np.uint8).reshape(-1, 4).T)


def _unpack(stored, shape):
    count = int(np.prod(shape[1:], dtype=np.int64))
    values = np.ascontiguousarray(stored.T).view(np.float32).reshape(count, shape[0])
    return np.ascontiguousarray(values.T).reshape(shape)


def write_arrays(path, arrays, exact=()):
    """Write `arrays` (name -> array) to the archive `path`, atomically."""
    path = Path(path)
    stored, packed = {}, {}
    for name, value in arrays.items():
        value = np.asarray(value)
        if value.dtype.kind == "f" and value.ndim >= 1 and name not in exact:
            stored[name], packed[name] = _pack(value), list(value.shape)
        else:
            stored[name] = value
    if PACKED in stored:
        raise ValueError(f"{PACKED} is a reserved array name")
    stored[PACKED] = np.frombuffer(json.dumps(packed).encode(), dtype=np.uint8)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, **stored)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def read_arrays(path):
    """The arrays of an archive written by `write_arrays` (packed ones as float32), or of a plain ``.npz``."""
    data = np.load(path, allow_pickle=False)
    if not isinstance(data, np.lib.npyio.NpzFile):
        raise ValueError(f"{Path(path).name} must be an NPZ archive")
    with data:
        arrays = {name: data[name] for name in data.files}
    packed = json.loads(arrays.pop(PACKED).tobytes()) if PACKED in arrays else {}
    for name, shape in packed.items():
        arrays[name] = _unpack(arrays[name], shape)
    return arrays
