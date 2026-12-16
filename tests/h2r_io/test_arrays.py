"""Compact array archives keep every value of a record at float32 and every other array exactly."""

import numpy as np
import pytest

from h2r_io.arrays import read_arrays, write_arrays


def test_arrays_round_trip_at_float32(tmp_path):
    rng = np.random.default_rng(0)
    arrays = {
        "tick": np.arange(5, dtype=np.int64),
        "physics_time_s": np.arange(5) / 300,
        "robot_q": np.cumsum(rng.normal(size=(5, 58)), 0),
        "pose": rng.normal(size=(5, 2, 7)),
        "empty": np.zeros((0, 3)),
        "series": np.array([1.0, np.nan, np.inf, -0.0, 3.25]),
        "names": np.array(["a", "bb"]),
        "dt_s": np.float64(1 / 300),
    }
    path = tmp_path / "record.npz"
    write_arrays(path, arrays, exact=("physics_time_s",))
    read = read_arrays(path)
    assert set(read) == set(arrays)
    for name in ("tick", "physics_time_s", "names", "dt_s"):
        assert read[name].dtype == arrays[name].dtype and np.array_equal(read[name], arrays[name])
    for name in ("robot_q", "pose", "empty", "series"):
        assert read[name].dtype == np.float32 and read[name].shape == arrays[name].shape
        assert np.array_equal(read[name], arrays[name].astype(np.float32), equal_nan=True)
    # A plain archive reads as it is.
    np.savez(tmp_path / "plain.npz", x=arrays["robot_q"])
    assert np.array_equal(read_arrays(tmp_path / "plain.npz")["x"], arrays["robot_q"])
    np.save(tmp_path / "array.npy", arrays["robot_q"])
    with pytest.raises(ValueError, match="must be an NPZ archive"):
        read_arrays(tmp_path / "array.npy")
