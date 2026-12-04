"""Task coordinates: the whole scene moves along z so the table top sits at the common height above a floor."""

import json

import numpy as np
import pytest

from h2r_bench.preprocess.bundle import load_bundle
from h2r_bench.preprocess.pipeline import preprocess_human_demo


def test_placement_moves_the_whole_scene_by_one_z_offset_and_adds_the_floor(demo_config, tmp_path):
    # The v0.1 scene settings: a common table top and a floor.
    assert demo_config["scene"]["floor"] and demo_config["scene"]["table"]["top_height_m"] == 0.75
    placed = load_bundle(preprocess_human_demo(demo_config))
    # The dataset frame: no common table top and no floor.
    dataset_config = {**demo_config, "output_root": str(tmp_path / "dataset-frame")}
    dataset_config["scene"] = {**demo_config["scene"], "floor": False,
                               "table": {**demo_config["scene"]["table"], "top_height_m": None}}
    original = load_bundle(preprocess_human_demo(dataset_config))
    offset = 0.75 - demo_config["scene"]["table"]["height_m"]
    scene = json.loads((placed.path / "scene.json").read_text())
    assert scene["recipe"]["scene_offset_m"] == pytest.approx(offset)
    assert "scene_offset_m" not in json.loads((original.path / "scene.json").read_text())["recipe"]
    environment = scene["environment"]
    assert environment["table"]["pos_m"][2] + environment["table"]["size_m"][2] / 2 == pytest.approx(0.75)
    assert environment["floor"]["shape"] == "plane" and environment["floor"]["contact_role"] == "environment"
    for key in ("part_pos_m", "left_mano_trans", "right_mano_trans", "left_joints_m"):
        shift = placed.arrays[key] - original.arrays[key]
        np.testing.assert_allclose(shift[..., :2], 0, atol=1e-12)
        np.testing.assert_allclose(shift[..., 2], offset, atol=1e-6)
    np.testing.assert_array_equal(placed.arrays["part_quat_wxyz"], original.arrays["part_quat_wxyz"])


def test_a_floor_needs_the_common_table_height(demo_config):
    from h2r_bench.preprocess.placement import scene_offset

    config = {**demo_config, "scene": {**demo_config["scene"], "floor": True,
                                       "table": {**demo_config["scene"]["table"], "top_height_m": None}}}
    with pytest.raises(ValueError, match="top_height_m"):
        scene_offset(config)
