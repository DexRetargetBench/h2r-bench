"""Task coordinates: the whole scene moves along z so the table top sits at the common height above a floor."""

import json

import numpy as np
import pytest

from h2r_bench.preprocess.bundle import load_bundle
from h2r_bench.preprocess.pipeline import preprocess_human_demo


def test_placement_moves_the_whole_scene_by_one_z_offset_and_adds_the_floor(demo_config, tmp_path):
    # The v0.4 scene settings: a common table top and a floor.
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


def test_a_placement_turns_the_scene_about_the_vertical_and_moves_the_table_center():
    from scipy.spatial.transform import Rotation

    from h2r_bench.preprocess.placement import place, scene_turn

    table = {"center_xy_m": [0.2, 0.1], "size_xy_m": [1.0, 0.6], "height_m": 0.0, "thickness_m": 0.02,
             "top_height_m": 0.75}
    support = {"pos_m": [0.3, 0.1, 0.05], "quat_wxyz": [1.0, 0.0, 0.0, 0.0], "size_m": [0.1, 0.1, 0.1], "basis": "b"}
    config = {"scene": {"table": table, "supports": {"box": support},
                        "placement": {"table_center_xy_m": [0.5, 0.0], "yaw_deg": -90}}}
    wrist = Rotation.from_euler("x", 30, degrees=True).as_quat(scalar_first=True)
    arrays = {"part_pos_m": np.array([[[0.2, 0.4, 0.1]]]), "part_quat_wxyz": np.array([[[1.0, 0.0, 0.0, 0.0]]]),
              "left_mano_trans": np.array([[0.2, 0.1, 0.2]]), "left_mano_quat": np.array([[wrist, wrist]])}
    placed, moved, _ = place(config, arrays, None, 0.75, scene_turn(config))
    # -90 degrees about z: (x, y) -> (y, -x) about the table center, which lands at (0.5, 0).
    np.testing.assert_allclose(moved["part_pos_m"][0, 0], [0.8, 0.0, 0.85], atol=1e-12)
    np.testing.assert_allclose(moved["left_mano_trans"][0], [0.5, 0.0, 0.95], atol=1e-12)
    np.testing.assert_allclose(placed["scene"]["supports"]["box"]["pos_m"], [0.5, -0.1, 0.8], atol=1e-12)
    assert placed["scene"]["table"]["center_xy_m"] == [0.5, 0.0]
    assert placed["scene"]["table"]["size_xy_m"] == [0.6, 1.0]
    spin = Rotation.from_euler("z", -90, degrees=True)
    np.testing.assert_allclose(moved["part_quat_wxyz"][0, 0], spin.as_quat(scalar_first=True), atol=1e-12)
    # Only the wrist rotation turns; finger rotations are relative to their parents.
    turned = (spin * Rotation.from_quat(wrist, scalar_first=True)).as_quat(scalar_first=True)
    np.testing.assert_allclose(moved["left_mano_quat"][0], [turned, wrist], atol=1e-12)
    np.testing.assert_array_equal(arrays["part_pos_m"][0, 0], [0.2, 0.4, 0.1])  # The inputs are unchanged.
    # Any other turn keeps the box's sides and turns it about its center.
    turned_config = {"scene": {**config["scene"], "placement": {"table_center_xy_m": [0, 0], "yaw_deg": 120}}}
    placed, _, _ = place(turned_config, arrays, None, 0.75, scene_turn(turned_config))
    assert placed["scene"]["table"]["size_xy_m"] == [1.0, 0.6] and placed["scene"]["table"]["yaw_deg"] == -60
    with pytest.raises(ValueError, match="yaw_deg"):
        scene_turn({"scene": {**config["scene"], "placement": {"table_center_xy_m": [0, 0], "yaw_deg": None}}})


def test_table_yaw_in_the_demo_frame_combines_with_placement():
    from h2r_bench.preprocess.placement import place, scene_turn

    # The HOT3D puzzle has a rectangular table aligned with the stand after placement.
    table = {"center_xy_m": [0.0, 0.0], "size_xy_m": [0.6, 0.4], "height_m": 0.0,
             "top_height_m": 0.75, "thickness_m": 0.02, "yaw_deg": 95}
    config = {"scene": {"table": table, "placement": {"yaw_deg": -95, "table_center_xy_m": [0.5, 0.0]}}}
    placed, _, _ = place(config, {}, None, 0.75, scene_turn(config))
    assert placed["scene"]["table"].get("yaw_deg", 0) == 0
    assert placed["scene"]["table"]["size_xy_m"] == [0.6, 0.4]
    assert table["yaw_deg"] == 95
