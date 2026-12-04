import pickle

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from h2r_bench.preprocess.oakink2.dataset import WORLD_ROTATION, read_sequence, sequence_stem


def test_source_clock_world_transform_and_complete_hands(oak_source):
    ref, a = read_sequence(oak_source[0], "scene/seq", 1, 9)
    assert ref["source_hz"] == 120
    assert ref["source_frame_range"] == [1, 9]
    np.testing.assert_array_equal(a["source_frame"], np.arange(18, 26))
    np.testing.assert_allclose(a["part_pos_m"][0, 0], [.1, -.3, .35])
    np.testing.assert_allclose(Rotation.from_quat(a["part_quat_wxyz"][0, 0], scalar_first=True).as_matrix(),
                               WORLD_ROTATION, atol=1e-15)
    assert a["left_mano_quat"].shape == (8, 16, 4)
    assert a["right_mano_shape"].shape == (10,)
    assert ref["object_geometry"]["part_order"] == ["target", "context"]


@pytest.mark.parametrize("fault", ["gap", "hand", "pose", "shape"])
def test_invalid_source_is_not_repaired(oak_source, fault):
    root, path, raw = oak_source
    if fault == "gap": raw["mocap_frame_id_list"].pop(3)
    if fault == "hand": del raw["raw_mano"][18]["lh__tsl"]
    if fault == "pose": raw["obj_transf"]["target"][18][0, 0] = 2
    if fault == "shape": raw["raw_mano"][18]["lh__betas"][0, 0] = 1
    path.write_bytes(pickle.dumps(raw))
    with pytest.raises((ValueError, KeyError)):
        read_sequence(root, "scene/seq")


@pytest.mark.parametrize("key", ["../x", "scene++x/seq"])
def test_reject_ambiguous_keys(key):
    with pytest.raises(ValueError):
        sequence_stem(key)
