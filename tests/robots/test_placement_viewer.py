"""view-placement: what saving a moved robot writes, and where."""

import numpy as np
import pytest

from h2r_bench.preprocess.placement import scene_turn
from h2r_bench.robots.placement_viewer import placement_after, sequence_path, write_placement


def task_point(point, placement, dataset_center, table_height):
    """A dataset point in task coordinates under a sequence placement (preprocess/placement.py)."""
    config = {"scene": {"table": {"center_xy_m": dataset_center, "top_height_m": placement["top_height_m"]},
                        "placement": {key: placement[key] for key in ("yaw_deg", "table_center_xy_m")}}}
    turn = scene_turn(config)
    angle = np.radians(turn["yaw_deg"])
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    return np.r_[rotation @ point[:2] + turn["shift_xy_m"], point[2] + placement["top_height_m"] - table_height]


def test_the_saved_placement_shows_the_scene_as_the_moved_robot_saw_it():
    placement = {"yaw_deg": -90, "table_center_xy_m": [0.0, 0.0], "top_height_m": 0.75}
    base = {"x": 0.12, "y": -0.07, "z": 0.05, "yaw": 25.0}
    saved = placement_after(placement, base)
    assert saved["yaw_deg"] == -115 and saved["top_height_m"] == 0.7
    center, height = [0.162, 0.001], 0.0
    angle = np.radians(base["yaw"])
    inverse = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
    for point in ([0.3, -0.2, 0.05], [-0.1, 0.4, 0.2]):
        before = task_point(np.array(point), placement, center, height)
        # The same point seen from the moved robot: undo the robot's move.
        seen = np.r_[inverse @ (before[:2] - [base["x"], base["y"]]), before[2] - base["z"]]
        np.testing.assert_allclose(task_point(np.array(point), saved, center, height), seen, atol=2e-4)
    assert placement_after(placement, {"x": 0.0, "y": 0.0, "z": 0.0, "yaw": 0.0}) == placement
    assert placement_after(placement, {"x": 0.0, "y": 0.0, "z": 0.0, "yaw": 100.0})["yaw_deg"] == 170


def test_saving_changes_only_the_placement_of_the_sequence(tmp_path):
    path = tmp_path / "sequence.yaml"
    path.write_text("# @package _global_\ndefaults:\n- /oakink2/oakink2_defaults@_global_\n- _self_\nprofile: p\n"
                    "scene:\n  table:\n    center_xy_m:\n    - 0.1\n    - 0.2\n    height_m: 0.0\n"
                    "  placement:\n    yaw_deg: -90\nevidence:\n  note: kept\n")
    write_placement(path, {"yaw_deg": -105, "table_center_xy_m": [0.01, 0.02], "top_height_m": 0.7})
    assert path.read_text() == (
        "# @package _global_\ndefaults:\n- /oakink2/oakink2_defaults@_global_\n- _self_\nprofile: p\n"
        "scene:\n  table:\n    center_xy_m:\n    - 0.1\n    - 0.2\n    height_m: 0.0\n    top_height_m: 0.7\n"
        "  placement:\n    yaw_deg: -105\n    table_center_xy_m:\n    - 0.01\n    - 0.02\nevidence:\n  note: kept\n")


def test_a_released_version_is_not_saved_to():
    with pytest.raises(ValueError, match="released"):
        sequence_path("v0.4", "oakink2", "scene_01__A003++seq__72bb97aefd7eff0c878f__2023-04-16-10-40-36__st00")
