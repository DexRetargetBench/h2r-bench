import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from h2r_bench.preprocess.resample import resample, validate_sampling, time_grid


def source(count=1272, first=19):
    ids = np.arange(first, first + count)
    time = ids / 120
    quat = Rotation.from_euler("z", (time - time[0])[:, None] * .2).as_quat(scalar_first=True)
    ref = {"source_frame_range": [7, 7 + count], "source_hz": 120, "reference_hz": 120, "speed": 1.}
    arrays = {"source_frame": ids, "time_s": time-time[0], "source_time_s": time,
              "part_pos_m": np.stack([time, time*2, time*3], axis=-1)[:, None],
              "part_quat_wxyz": quat[:, None], "left_mano_quat": np.repeat(quat[:, None], 16, axis=1),
              "left_mano_shape": np.zeros(10)}
    return ref, arrays


def test_tail_and_interpolation_provenance():
    ref, arrays = source()
    result, out = resample(ref, arrays, 30)
    assert len(out["time_s"]) == 318
    assert result["duration_s"] == 317/30
    assert result["sampling"]["omitted_tail_s"] == pytest.approx(.025)
    assert "source_frame" not in out
    validate_sampling(result, out)
    out["source_weight"][2] = .3
    with pytest.raises(ValueError, match="mapping"):
        validate_sampling(result, out)


@pytest.mark.parametrize("frequency", [50, 240])
def test_noninteger_ratios_and_all_mano_rotations(frequency):
    ref, arrays = source(121)
    result, out = resample(ref, arrays, frequency)
    validate_sampling(result, out)
    np.testing.assert_allclose(np.diff(out["time_s"]), 1/frequency, atol=1e-15)
    np.testing.assert_allclose(out["part_pos_m"][:,0,0], out["source_time_s"])
    expected = Rotation.from_euler("z", out["time_s"][:, None] * .2)
    for j in range(16):
        actual = Rotation.from_quat(out["left_mano_quat"][:, j], scalar_first=True)
        np.testing.assert_allclose((actual.inv()*expected).magnitude(), 0, atol=1e-14)
    assert out["left_mano_shape"].shape == (10,)
    assert np.any((out["source_weight"] > .1) & (out["source_weight"] < .9))


def test_aligned_float_endpoint_and_short_window():
    assert len(time_grid(np.arange(1433)/120,30)[0]) == 359
    with pytest.raises(ValueError, match="at least two output"):
        time_grid([10,10+1/120],30)
    with pytest.raises(ValueError, match="strictly increasing"):
        time_grid([1,0],30)
