import json
import pickle

import numpy as np
import pytest

from h2r_bench.preprocess.hand_motion.export import geometric_segments, segments
from h2r_bench.preprocess.hand_motion.sources import discover, read_hands


def parameters(count):
    q = np.zeros((count, 16, 4)); q[..., 0] = 1
    return dict(quat=q, trans=np.zeros((count, 3)), shape=np.zeros((count, 10)))


def test_source_gaps_missing_hands_and_shape_changes_split_without_filling():
    ids = np.array([0, 1, 2, 4, 5, 6, 7, 8])
    values = parameters(len(ids))
    values['quat'][1] = np.nan
    values['shape'][5:] = 1
    intervals, invalid, edges = segments(ids, ids/30, values)
    assert intervals == [(0, 1), (2, 3), (3, 5), (5, 8)]
    assert invalid == [1]
    assert edges == [2, 4]


def test_hot3d_timestamp_clock_keeps_subnanosecond_float_conversion_out_of_source():
    ids = np.arange(4)
    stamps = np.array([1_700_000_000_000_000_001, 1_700_000_000_033_333_334,
                       1_700_000_000_066_666_667, 1_700_000_000_133_333_334], dtype=np.int64)
    intervals, invalid, edges = segments(ids, (stamps-stamps[0])*1e-9, parameters(4), nanosecond_clock=True)
    assert intervals == [(0, 3), (3, 4)]
    assert not invalid and edges == [2]


def test_motion_quality_breaks_only_fast_large_jumps():
    points = np.zeros((4, 21, 3))
    points[2:, :, 0] = .4
    q = np.tile([1., 0, 0, 0], (4, 1))
    assert geometric_segments(points, q, np.arange(4)/60)[1] == [1]
    assert geometric_segments(points, q, np.arange(4))[1] == []


def test_oakink_hand_reader_needs_no_objects_or_included_profiles(tmp_path):
    directory = tmp_path/'anno_preview'; directory.mkdir()
    values = parameters(4)
    raw = dict(mocap_frame_id_list=[10, 11, 13, 14], raw_mano={})
    for i in raw['mocap_frame_id_list']:
        raw['raw_mano'][i] = {'rh__pose_coeffs': values['quat'][0:1], 'rh__tsl': [[0, 0, 0]], 'rh__betas': np.zeros((1, 10))}
    path = directory/'scene++sequence.pkl'
    path.write_bytes(pickle.dumps(raw))
    assert discover('oakink2', tmp_path) == [path]
    hands = list(read_hands('oakink2', path, tmp_path))
    assert np.isnan(hands[0][3]['quat']).all()
    assert hands[1][1].tolist() == [10, 11, 13, 14]
    assert segments(*hands[1][1:4])[0] == [(0, 2), (2, 4)]


def test_taco_frames_are_one_based_and_do_not_depend_on_objects(tmp_path):
    path = tmp_path/'Hand_Poses'/'(dust, roller, plate)'/'20231019_176'
    path.mkdir(parents=True)
    (path/'right_hand.pkl').write_bytes(pickle.dumps({k: dict(hand_pose=np.zeros(48), hand_trans=np.zeros(3)) for k in ['00001', '00003']}))
    (path/'right_hand_shape.pkl').write_bytes(pickle.dumps(dict(hand_shape=np.zeros(10))))
    hands = list(read_hands('taco', path, tmp_path))
    assert len(hands) == 1
    assert hands[0][0] == 'right' and hands[0][1].tolist() == [0, 2]
    assert discover('taco', tmp_path) == [path]


def test_arctic_all_invalid_side_keeps_other_hand(tmp_path, monkeypatch):
    from h2r_bench.preprocess import mano
    monkeypatch.setattr(mano, 'hand_mean', lambda *args: np.zeros(45))
    raw = {s: dict(rot=np.zeros((4, 3)), pose=np.zeros((4, 45)),
                   trans=np.zeros((4, 3)), shape=np.zeros(10)) for s in ('left', 'right')}
    raw['left']['rot'][:] = np.nan
    path = tmp_path/'recording.mano.npy'
    np.save(path, raw)
    hands = list(read_hands('arctic', path, tmp_path))
    assert np.isnan(hands[0][3]['quat']).all()
    assert np.isfinite(hands[1][3]['quat']).all()


def taco_corpus(tmp_path, monkeypatch, frames, failure=None):
    """Export one TACO recording with both hands; `failure` breaks only the left hand."""
    from types import SimpleNamespace
    from h2r_bench.preprocess.hand_motion import export as hand_motion

    source = tmp_path / "Hand_Poses/activity/recording"
    source.mkdir(parents=True)
    mano = tmp_path / "mano"
    mano.mkdir()
    for side in ("left", "right"):
        (mano / f"MANO_{side.upper()}.pkl").write_bytes(b"fixture")
        poses = {f"{i:05d}": dict(hand_pose=np.zeros(48), hand_trans=np.zeros(3)) for i in range(1, frames+1)}
        (source / f"{side}_hand.pkl").write_bytes(pickle.dumps(poses))
        (source / f"{side}_hand_shape.pkl").write_bytes(pickle.dumps(dict(hand_shape=np.zeros(10))))
    if failure == "missing_shape":
        (source / "left_hand_shape.pkl").unlink()
    elif failure == "corrupt_pickle":
        (source / "left_hand.pkl").write_bytes(b"broken pickle")

    def decode(dataset, mano, side, params):
        if side == "left" and failure == "decode_error":
            raise ValueError("Invalid left geometry")
        return np.zeros((len(params["quat"]), 21, 3))

    monkeypatch.setattr(hand_motion, "decode", decode)
    output = tmp_path / "corpus"
    result = hand_motion.export(SimpleNamespace(
        output=output, mano_root=mano, datasets=["taco"], taco_root=tmp_path, expected_recordings=None,
        limit_recordings=None, allow_incomplete=failure is not None))
    return result, output


@pytest.mark.parametrize("failure", ["missing_shape", "corrupt_pickle", "decode_error"])
def test_corpus_retains_valid_side_when_opposite_hand_fails(tmp_path, monkeypatch, failure):
    result, output = taco_corpus(tmp_path, monkeypatch, 30, failure)
    assert result["clip_count"] == 1 and result["partial"]
    clip = json.loads((output / "clips.jsonl").read_text())
    assert clip["source_side"] == "right" and clip["num_samples"] == 30
    assert "left" in json.loads((output / "inventory.jsonl").read_text())["side_errors"]


@pytest.mark.parametrize("count", [1, 3])
def test_corpus_preserves_short_valid_clips(tmp_path, monkeypatch, count):
    result, output = taco_corpus(tmp_path, monkeypatch, count)
    assert result["inventory_complete"] and result["clip_count"] == 2
    for line in (output / "clips.jsonl").read_text().splitlines():
        clip = json.loads(line)
        assert clip["num_samples"] == count and clip["duration_s"] == pytest.approx((count-1)/30)
        with np.load(output / clip["path"]) as arrays:
            np.testing.assert_array_equal(arrays["source_frame"], np.arange(count))
            np.testing.assert_allclose(arrays["time_s"], np.arange(count)/30)
    assert "too_short" not in (output / "quality.jsonl").read_text()
