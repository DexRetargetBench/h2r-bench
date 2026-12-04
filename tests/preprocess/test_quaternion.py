"""Representation invariance and sealed quaternion-output contracts."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from h2r_bench.preprocess.quaternion import (
    CONVENTION, FIELDS, continuous_quaternions, normalize_reference, validate_reference,
)


def test_sign_invariance_across_pi_multiple_streams():
    q = Rotation.from_euler("z", [[150], [170], [190], [210]], degrees=True).as_quat(scalar_first=True)
    source = np.broadcast_to(q[:, None, None], (4, 2, 16, 4)).copy()
    source[1::2, 0, ::2] *= -1
    source[::2, 1] *= -1
    original = source.copy()
    out = continuous_quaternions(source)
    np.testing.assert_array_equal(source, original)
    assert np.all(np.sum(out[1:] * out[:-1], axis=-1) >= 0)
    np.testing.assert_allclose(np.abs(np.sum(out * source, axis=-1)), 1)  # Same rotations, signs only.
    np.testing.assert_allclose(continuous_quaternions(-source), out)
    np.testing.assert_allclose(continuous_quaternions(out), out, atol=1e-15)


def test_exact_orthogonal_ties_are_deterministic():
    source = np.array([[1., 0, 0, 0], [0, -1, 0, 0], [-1, 0, 0, 0]])
    np.testing.assert_array_equal(continuous_quaternions(source), np.abs(source))
    np.testing.assert_array_equal(continuous_quaternions(-source), np.abs(source))


@pytest.mark.parametrize("bad", [np.zeros((2, 4)), np.full((2, 4), np.nan), np.ones((2, 3)), np.empty((0, 4))])
def test_invalid_source_cannot_be_normalized_into_valid_data(bad):
    with pytest.raises(ValueError, match="quaternion"):
        continuous_quaternions(bad)


def test_normalization_updates_metadata_without_mutating_source_storage():
    source = np.array([[1., 0, 0, 0], [-1, 0, 0, 0], [1, 0, 0, 0]])
    arrays = {name: source[:, None] for name in FIELDS}
    arrays.update(time_s=np.arange(3), other_four_columns=source)
    reference = {}
    normalize_reference(reference, arrays)
    assert reference["quaternion_convention"] == CONVENTION
    validate_reference(reference, arrays)
    for name in FIELDS:
        np.testing.assert_allclose(arrays[name][..., 0], 1)
    np.testing.assert_array_equal(arrays["other_four_columns"], source)
    assert source[1, 0] == -1
