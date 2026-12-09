"""Support boxes of automatically selected HOT3D segments, on synthetic recordings (no source data)."""

from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
import pytest

trimesh = pytest.importorskip("trimesh")

from scipy.spatial.transform import Rotation

from h2r_bench.preprocess.hot3d.segments import Recording, Rules
from h2r_bench.preprocess.hot3d.support_planes import (fit_to_hands, inside_box, min_rectangle, support_boxes,
                                                       table_below, table_in)

RULES = Rules(**OmegaConf.to_container(OmegaConf.load(Path(__file__).parent / "segment_rules.yaml")))
SURFACE = (0.7, 0.002)  # support.min_upward_normal, support.max_penetration_m of the version
COUNT = 150
CUBE = trimesh.creation.box([0.1, 0.1, 0.1])  # bottom 0.05 below its center


def recording(tracks):
    """Objects with positions (COUNT, 3), identity rotations and data on every frame."""
    uids = list(tracks)
    return Recording("aria", "R", np.arange(COUNT) * 33_333_333, 30.0, [(0, COUNT)], uids, {u: u for u in uids},
                     {u: np.ones(COUNT, bool) for u in uids}, {}, {u: np.asarray(p, float) for u, p in tracks.items()},
                     {u: Rotation.identity(COUNT) for u in uids}, [])


def placed_twice():
    """At rest at (0, 0) on z=0, carried in an arc, then at rest at (0.5, 0) on z=0.16."""
    pos = np.zeros((COUNT, 3))
    pos[:40] = [0, 0, 0.05]
    w = np.linspace(0, 1, 40)
    pos[40:80] = np.stack([0.5 * w, 0 * w, 0.05 + 0.16 * w + 0.4 * np.sin(np.pi * w)], 1)
    pos[80:] = [0.5, 0, 0.21]
    return pos


def test_min_rectangle_and_table_of_a_turned_rectangle():
    turn = Rotation.from_euler("z", 30, degrees=True).as_matrix()[:2, :2]
    corners = np.array([[-0.2, -0.05], [0.2, -0.05], [0.2, 0.05], [-0.2, 0.05]]) @ turn.T + [1.0, 2.0]
    points = np.concatenate([corners, np.random.default_rng(0).uniform(-0.04, 0.04, (50, 2)) @ turn.T + [1.0, 2.0]])
    centre, size, yaw = min_rectangle(points)
    assert np.allclose(centre, [1, 2]) and np.allclose(sorted(size), [0.1, 0.4])
    assert np.isclose(np.degrees(yaw) % 90, 30)
    box = {"pos_m": [1.0, 2.0, -0.01], "size_m": [*size, 0.02], "yaw": yaw, "top_m": 0.0}
    table = table_in(box)
    half = np.array(table["size_xy_m"]) / 2
    square = [[1 + x * half[0], 2 + y * half[1], -0.01] for x in (-1, 1) for y in (-1, 1)]
    assert inside_box(np.array(square), {**box, "size_m": [s + 1e-9 for s in box["size_m"]]}).all()  # the table fits


def untouched(*uids):
    return {u: np.zeros(COUNT, bool) for u in uids}


def carried(touched_frames):
    """`a` touched on the frames in which it is carried."""
    touched = np.zeros(COUNT, bool)
    touched[touched_frames] = True
    return {"a": touched}


def boxes_of(pos, touched, objects=("a",), environment=(), meshes=None, lo=0):
    meshes = meshes or {"a": CUBE}
    return support_boxes(recording({"a": pos} if not isinstance(pos, dict) else pos), list(objects), list(environment),
                         lo, COUNT, np.eye(4), meshes, RULES, SURFACE, touched)


def test_a_box_under_each_place_the_object_rests_and_none_along_its_carried_path():
    boxes, reason = boxes_of(placed_twice(), carried(np.r_[35:85]))
    assert reason is None and len(boxes) == 2
    first, second = boxes.values()
    assert first["top_m"] == pytest.approx(0) and second["top_m"] == pytest.approx(0.16)
    assert np.allclose(first["pos_m"][:2], [0, 0]) and np.allclose(second["pos_m"][:2], [0.5, 0])
    assert np.allclose(sorted(first["size_m"][:2]), 0.1 + 2 * RULES.support_margin_m)


def test_an_object_held_still_in_the_air_gets_no_box_there():
    pos = placed_twice()
    pos[55:75] = pos[55]  # held still at the top of its arc for 0.67 s
    boxes, _ = boxes_of(pos, carried(np.r_[35:85]))
    assert sorted(round(b["top_m"], 3) for b in boxes.values()) == [0.0, 0.16]


def test_an_object_in_the_hand_at_the_start_takes_the_table_where_it_is_put_down():
    boxes, reason = boxes_of(placed_twice(), carried(np.r_[0:85]), lo=0)
    (box,) = boxes.values()
    assert reason is None and box["top_m"] == pytest.approx(0.16)


def test_an_object_on_a_recorded_plate_gets_no_box_and_the_table_goes_under_the_plate():
    plate = trimesh.creation.box([0.3, 0.3, 0.02])
    tracks = {"a": np.tile([0, 0, 0.07], (COUNT, 1)), "plate": np.tile([0, 0, 0.01], (COUNT, 1))}
    boxes, reason = boxes_of(tracks, untouched("a"), environment=["plate"], meshes={"a": CUBE, "plate": plate})
    (box,) = boxes.values()
    assert reason is None and box["object"] == "plate" and box["top_m"] == pytest.approx(0)
    assert np.allclose(sorted(box["size_m"][:2]), 0.3 + 2 * RULES.support_margin_m)


def test_fingers_under_an_edge_shrink_the_box_and_a_hand_under_the_center_of_mass_fails():
    def boxes():
        return boxes_of(placed_twice(), carried(np.r_[35:85]))[0]

    hands = np.full((COUNT, 3, 3), 5.0)
    hands[30] = [[0.04, 0.0, -0.01], [0.045, 0.02, -0.01], [0.0, 0.0, -0.003]]  # fingertips under the +x edge;
    fitted = boxes()                                                                  # a shallow touch is tolerated
    assert fit_to_hands(fitted, hands, RULES, 0) is None
    box = fitted["support_0"]
    c, s = abs(np.cos(box["yaw"])), abs(np.sin(box["yaw"]))
    edge = box["pos_m"][0] + (c * box["size_m"][0] + s * box["size_m"][1]) / 2  # the box's largest x
    assert edge < 0.04 and edge > RULES.support_com_margin_m  # cut before the fingers, past the center of mass
    assert not inside_box(hands[30, :2], {**box, "pos_m": [*box["pos_m"][:2], box["pos_m"][2] - 0.005]}).any()
    assert all(type(v) is float for v in box["pos_m"] + box["size_m"])  # plain numbers for the configuration
    hands[31, 0] = [0.0, 0.0, -0.01]  # under the center of mass
    assert fit_to_hands(boxes(), hands, RULES, 0).startswith("support_collides_with_hand: a hand enters support_0")


def test_an_object_moving_before_the_first_contact_is_detected():
    from h2r_bench.preprocess.hot3d.segment_list import moves_before_contact

    pos = placed_twice()
    assert not moves_before_contact(recording({"a": pos}), ["a"], 0, 38, RULES)  # at rest until the hand comes
    assert moves_before_contact(recording({"a": pos}), ["a"], 30, 60, RULES)  # already lifted at frame 40


def test_an_object_held_throughout_has_no_support_and_a_table_below_everything():
    pos = placed_twice()[40:80]  # only the carried part
    pos = np.concatenate([pos, np.repeat(pos[-1:], COUNT - len(pos), axis=0)])
    pos[40:] += [0, 0, 0.1]  # kept in the air
    boxes, reason = boxes_of(pos, carried(np.r_[0:COUNT]))
    assert boxes is None and reason == "no_support_plane"
    hands = np.full((COUNT, 2, 3), 0.2)
    hands[5, 0] = [0.0, 0.0, -0.03]  # the lowest point
    table = table_below(recording({"a": pos}), ["a"], 0, COUNT, np.eye(4), {"a": CUBE}, hands, RULES)
    assert table["height_m"] == pytest.approx(-0.03 - RULES.held_table_clearance_m)
    assert np.allclose(table["center_xy_m"], pos[0, :2])
