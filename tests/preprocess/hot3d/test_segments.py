"""The HOT3D segment selection rules on a synthetic recording (no source data)."""

from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
import pytest

pytest.importorskip("trimesh")

from scipy.spatial.transform import Rotation

from h2r_bench.preprocess.hot3d.segments import Recording, Rules, bridge, select

COUNT, RADIUS = 150, 0.05


class Ball:
    """A sphere of radius RADIUS about the object origin."""

    radius = RADIUS
    points = np.random.default_rng(0).normal(size=(400, 3))
    points = RADIUS * points / np.linalg.norm(points, axis=1, keepdims=True)

    def distance(self, local, limit):
        d = np.abs(np.linalg.norm(local, axis=1) - RADIUS)
        return np.where(d <= limit, d, np.inf)


def recording(objects, touches, hover=(0, 0), move=0.05):
    """Resting objects; `touches` maps an object to the frames a right fingertip of its own touches it.

    The first touched object is approached from -x, the second from +x, so that each tip touches one object.
    `hover` frames before the first and after the last touch the tip stays 3 cm from the surface.
    A touched object slides `move` along +y during its touches.
    """
    present = {"left": np.zeros(COUNT, bool), "right": np.ones(COUNT, bool)}
    tips = {"left": np.full((COUNT, 5, 3), np.nan), "right": np.full((COUNT, 5, 3), 5.0)}
    pos, rot = {}, {}
    for uid, place in objects.items():
        pos[uid] = np.tile(place, (COUNT, 1)).astype(float)
        rot[uid] = Rotation.identity(COUNT)
        present[uid] = np.ones(COUNT, bool)
    for uid, frames in touches.items():
        pos[uid][frames, 1] += np.linspace(0, move, len(frames))
        pos[uid][frames[-1] + 1:, 1] += move
    for tip, (uid, frames) in enumerate(touches.items()):
        side = (-1) ** (tip + 1)
        tips["right"][frames, tip] = pos[uid][frames] + [side * (RADIUS + 0.01), 0, 0]
        near = np.r_[frames[0] - hover[0]:frames[0], frames[-1] + 1:frames[-1] + 1 + hover[1]]
        tips["right"][near, tip] = pos[uid][near] + [side * (RADIUS + 0.03), 0, 0]
    return Recording("aria", "R", np.arange(COUNT) * 33_333_333, 30.0, [(0, COUNT)], list(objects),
                     {u: u for u in objects}, present, tips, pos, rot, [])


# Contact 2 cm; extension to 5 cm, at most 0.3 s (9 frames).
RULES = Rules(**OmegaConf.to_container(OmegaConf.load(Path(__file__).parent / "segment_rules.yaml")))


def kept(result):
    return [t for t in result["tasks"] if t["status"] == "kept"]


def test_bridge_fills_only_inner_short_gaps():
    mask = np.array([0, 1, 0, 0, 1, 0, 0, 0, 1, 0], bool)
    assert bridge(mask, 3).astype(int).tolist() == [0, 1, 1, 1, 1, 0, 0, 0, 1, 0]


def test_extension_reaches_the_frame_where_the_hand_is_away():
    frames = np.r_[40:60, 70:90]  # a 10-frame (0.33 s) gap is bridged
    (task,) = kept(select(recording({"a": [0, 0, 0]}, {"a": frames}, hover=(6, 6)), {"a": Ball()}, RULES))
    assert task["contact_range"] == [40, 90] and task["range"] == [33, 97]
    assert task["starts_clear"] and task["ends_clear"]
    assert task["hands"] == ["right"]


def test_extension_is_capped():
    (task,) = kept(select(recording({"a": [0, 0, 0]}, {"a": np.r_[40:90]}, hover=(20, 0)), {"a": Ball()}, RULES))
    assert task["range"] == [31, 91] and not task["starts_clear"] and task["ends_clear"]


def test_short_contact_is_not_a_task():
    result = select(recording({"a": [0, 0, 0]}, {"a": np.r_[40:65]}), {"a": Ball()}, RULES)
    assert result["tasks"] == [] and result["short_contacts"] == 1


LIMIT = round(30 * RULES.max_interpolated_gap_s)  # longest interpolated gap, frames


def test_missing_data_is_interpolated_or_truncates_the_extension():
    rec = recording({"a": [0, 0, 0]}, {"a": np.r_[40:90]}, hover=(8, 0))
    rec.present["a"][60:60 + LIMIT - 1] = False  # interpolated; the contact gap it leaves is bridged
    rec.present["a"][37 - LIMIT - 2:37] = False  # too long, in the extension: it starts after the gap
    (task,) = kept(select(rec, {"a": Ball()}, RULES))
    assert task["range"] == [37, 91] and task["interpolated_frames"]["a"] == LIMIT - 1


def test_long_missing_data_of_a_second_hand_drops_the_task():
    rec = recording({"a": [0, 0, 0]}, {"a": np.r_[40:90]})
    rec.present["left"][:] = True
    rec.tips["left"][:] = 5.0
    rec.tips["left"][40:90, 0] = [0, -(RADIUS + 0.01), 0]  # both hands hold a
    rec.present["left"][55:55 + LIMIT + 1] = False  # the right hand keeps the contact span; the left hand misses
    (task,) = select(rec, {"a": Ball()}, RULES)["tasks"]
    assert task["status"] == "dropped" and task["missing_streams"] == ["left"]


def test_touching_objects_form_one_task_and_untouched_objects_stay_out():
    shapes = {u: Ball() for u in "abcd"}
    touches = {"a": np.r_[40:90], "b": np.r_[50:100]}
    scene = {"a": [0, 0, 0], "b": [2 * RADIUS + 0.005, 0, 0], "c": [0, 0, -2 * RADIUS - 0.005], "d": [1, 0, 0]}
    (task,) = kept(select(recording(scene, touches), shapes, RULES))
    assert task["objects"] == ["a", "b"] and task["contact_range"] == [40, 100] and "supports" not in task
    scene["b"] = [0.5, 0, 0]  # apart: two tasks
    tasks = kept(select(recording(scene, touches), shapes, RULES))
    assert [t["objects"] for t in tasks] == [["a"], ["b"]]


def test_a_task_whose_objects_stay_still_is_excluded():
    rec = recording({"a": [0, 0, 0]}, {"a": np.r_[40:90]}, move=0.01)
    (task,) = select(rec, {"a": Ball()}, RULES)["tasks"]
    assert task["status"] == "dropped" and task["reason"] == "objects_static"
    rec.rot["a"] = Rotation.from_euler("z", np.r_[np.zeros(40), np.linspace(0, 40, 50), np.full(COUNT - 90, 40.0)][:, None],
                                       degrees=True)  # turned in place
    (task,) = kept(select(rec, {"a": Ball()}, RULES))
    assert task["max_object_rotation_deg"] > 30


def test_a_task_without_lead_starts_where_every_stream_has_data():
    rec = recording({"a": [0, 0, 0]}, {"a": np.r_[40:90]})
    rec.present["a"][20:40] = False  # too long before the contact: no lead
    rec.present["left"][:] = True
    rec.tips["left"][:] = 5.0
    rec.tips["left"][45:90, 0] = [0, -(RADIUS + 0.01), 0]  # the second hand joins later ...
    rec.present["left"][40:43] = False  # ... and misses the first contact frames
    (task,) = kept(select(rec, {"a": Ball()}, RULES))
    assert task["contact_range"][0] == 40 and task["range"][0] == 43 and task["hands"] == ["left", "right"]
