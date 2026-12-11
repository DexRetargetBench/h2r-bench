import copy

import numpy as np
from omegaconf import OmegaConf
import pytest
from scipy.spatial.transform import Rotation

from h2r_bench.evaluation.aggregate import (ACTION_QUALITY, across_seeds, paired_motion, summarize_metrics,
                                            summarize_trajectories)
from h2r_bench.evaluation.metrics import (ACCELERATION, CCR, CONTACT, HUMAN_HAND, JERK, KEYPOINT_ACCELERATION,
                                         KEYPOINT_JERK, SUCCESS_RATES, UNITS, contact_metrics, contact_states, evaluate,
                                         human_hand_errors, human_hand_scores, metric,
                                         prepare_reference, unavailable_contact,
                                         wrist_derivatives)
from h2r_bench.evaluation.specification import compose_config, sample_surface, validate_config


@pytest.fixture
def cfg():
    return OmegaConf.to_container(compose_config().metrics, resolve=True)


def poses(t=5, b=2):
    result = np.zeros((t, b, 7))
    result[..., 3] = 1
    return result


def score(cfg, actual=None, target=None, *, joints=None, ref_joints=None, complete=True, **kwargs):
    actual = poses() if actual is None else actual
    target = poses(len(actual), actual.shape[1]) if target is None else target
    joints = np.empty((len(actual), 0)) if joints is None else joints
    ref_joints = np.zeros_like(joints) if ref_joints is None else ref_joints
    # Unless a test groups them, every part is an object of its own.
    kwargs.setdefault("objects", [[i] for i in range(actual.shape[1])])
    result = evaluate(actual, target, joints, ref_joints, np.zeros((actual.shape[1], 2, 3)),
                      dt=1 / 30, config=cfg, complete=complete, **kwargs)
    # Scoring always adds the contact metrics; without a force trace they are unavailable.
    result[0]["metrics"].update(unavailable_contact("unavailable", "not_measured"))
    return result


def value(result, name):
    return result[0]["metrics"][name]["value"]


def test_exact_and_body_weighting_auc_order(cfg):
    r = score(cfg)
    assert r[0]["success"] and value(r, "add_auc_10_pct") == 100
    assert r[0]["metrics"]["articulation_joint_error_deg"]["status"] == "not_applicable"
    p = poses()
    p[:, 1, 0] = .2
    r = score(cfg, p)
    assert value(r, "object_position_error_cm") == pytest.approx(10)
    assert value(r, "add_auc_10_pct") == pytest.approx(0)
    p = poses(2, 1)
    p[1, 0, 0] = .2
    assert value(score(cfg, p), "add_auc_10_pct") == pytest.approx(50)


def test_so3_sign_pi_and_limited_joint_does_not_wrap(cfg):
    p = poses()
    p[..., 3:] = Rotation.from_rotvec([0, 0, np.pi]).as_quat(scalar_first=True)
    p[::2, :, 3:] *= -1
    r = score(cfg, p, joints=np.full((5, 2), 2 * np.pi))
    assert value(r, "object_orientation_error_deg") == pytest.approx(180)
    assert value(r, "articulation_joint_error_deg") == pytest.approx(360)
    assert not r[0]["success"]


def test_vector_velocity_and_no_position_error_derivative(cfg):
    target, p = poses(), poses()
    target[:, :, 0] = np.arange(5)[:, None] / 30
    p[:] = target
    p[:, :, 0] += .03
    assert value(score(cfg, p, target), "surface_velocity_error_m_s") == pytest.approx(0, abs=1e-14)
    p[:, :, 0] = -target[:, :, 0]
    assert value(score(cfg, p, target), "surface_velocity_error_m_s") == pytest.approx(2)


def test_success_every_frame_joint_and_inclusive_boundary(cfg):
    p = poses()
    p[:, :, 0] = .05
    assert score(cfg, p)[0]["success"]
    p[2, 1, 0] = .050001
    r = score(cfg, p)
    assert not r[0]["success"] and r[0]["first_violation"]["frame"] == 2
    assert r[0]["first_violation"]["kind"] == "surface_position"
    assert r[0]["first_violation"]["column"] == 1
    assert value(r, "object_position_error_cm") is not None
    j = np.zeros((5, 2))
    threshold = cfg["success"]["joint_threshold_deg"]
    j[-1, 1] = np.deg2rad(threshold)
    assert score(cfg, joints=j)[0]["success"]
    j[-1, 1] = np.deg2rad(threshold + .001)
    assert not score(cfg, joints=j)[0]["success"]
    p = poses()
    p[-1, 1, 3:] = Rotation.from_rotvec([0, 0, np.deg2rad(30.001)]).as_quat(scalar_first=True)
    r = score(cfg, p)
    assert not r[0]["success"]
    assert r[0]["first_violation"]["kind"] == "orientation"
    assert r[0]["first_violation"]["column"] == 1


def test_surface_success_judges_each_object_and_averages_its_parts_and_points_but_not_time(cfg):
    p = poses(5, 3)
    p[:, 2, 0] = .09
    # Parts 0 and 1 are one hinged object, part 2 moves on its own. The mean over all parts is 3 cm,
    # but that object is 9 cm away: accurate tracking of another object does not hide it.
    r = score(cfg, p, objects=[[0, 1], [2]])
    assert not r[0]["success"]
    assert r[0]["first_violation"] == {"frame": 0, "kind": "surface_position", "column": 1, "error": pytest.approx(.09)}
    np.testing.assert_allclose(r[1]["surface_error_m"], .03)
    np.testing.assert_allclose(r[1]["part_surface_error_m"], np.tile([0, 0, .09], (5, 1)))
    np.testing.assert_allclose(r[1]["object_surface_error_m"], np.tile([0, .09], (5, 1)))
    assert value(r, "surface_position_error_cm") == pytest.approx(3)
    # The parts of one object are averaged: its hinge is judged by its own angle.
    p[:] = poses(5, 3)
    p[:, 1, 0] = .09
    r = score(cfg, p, objects=[[0, 1], [2]])
    assert r[0]["success"]
    np.testing.assert_allclose(r[1]["object_surface_error_m"], np.tile([.045, 0], (5, 1)))
    assert not score(cfg, p)[0]["success"]  # The same motion of an independent object fails.
    for bad in (None, [[0, 1]], [[0, 1], [1, 2]], [[0, 1, 2], []]):
        with pytest.raises(ValueError, match="[Oo]bjects"):
            score(cfg, p, objects=bad)
    # Points of one part are averaged: two points 2 cm and 7 cm away pass at the 5 cm threshold.
    actual, target = poses(1, 1), poses(1, 1)
    actual[..., 3:] = Rotation.from_rotvec([0, 0, np.deg2rad(20)]).as_quat(scalar_first=True)
    lever = np.array([.02, .07]) / (2 * np.sin(np.deg2rad(10)))
    points = np.stack((lever, np.zeros(2), np.zeros(2)), axis=-1)[None]
    report, frames = evaluate(actual, target, np.empty((1, 0)), np.empty((1, 0)), points,
                              dt=1/30, config=cfg, complete=True, objects=[[0]])
    assert report["success"] and frames["object_surface_error_m"][0, 0] == pytest.approx(.045)
    # Time is not averaged: one late frame fails the trajectory.
    p = poses()
    p[-1, 0, 0] = .06
    r = score(cfg, p)
    assert not r[0]["success"] and r[0]["first_violation"]["frame"] == 4
    assert value(r, "surface_position_error_cm") == pytest.approx(.6)


def test_surface_success_uses_corresponding_distances_before_averaging(cfg):
    actual, target = poses(1, 1), poses(1, 1)
    actual[..., 3:] = Rotation.from_rotvec([0, 0, np.deg2rad(20)]).as_quat(scalar_first=True)
    points = np.array([[[-.2, 0, 0], [.2, 0, 0]]])
    report, frames = evaluate(actual, target, np.empty((1, 0)), np.empty((1, 0)), points,
                             dt=1/30, config=cfg, complete=True, objects=[[0]])
    # Opposite residual vectors cancel, but their distances are each about 6.95 cm.
    assert value((report, frames), "object_position_error_cm") == 0
    assert frames["surface_error_m"][0] == pytest.approx(.4 * np.sin(np.deg2rad(10)))
    assert not report["success"] and report["first_violation"]["kind"] == "surface_position"


def test_missing_frames_zero_auc_full_denominator_no_prefix_mae(cfg):
    p = poses()
    p[2:, 1] = np.nan
    r = score(cfg, p, complete=False)
    assert value(r, "add_auc_10_pct") == 40
    assert not r[0]["success"]
    assert value(r, "surface_position_error_cm") is None
    assert r[0]["auc_valid_frames"] == 2
    assert value(score(cfg, np.full_like(p, np.nan), complete=False), "add_auc_10_pct") == 0


def test_polynomial_jerk_world_rotation_and_equal_hands(cfg):
    t = np.arange(8) / 30
    p = poses(8, 1)[:, 0]
    p[:, :3] = t[:, None]**3 * [1, 2, 2]
    axis = np.array([1, 2, 3]) / np.sqrt(14)
    base = Rotation.from_euler("xyz", [.6, -.4, 1.3])
    p[:, 3:] = (Rotation.from_rotvec(t[:, None]**3 * axis) * base).as_quat(scalar_first=True)
    jt, jr = wrist_derivatives(p, 1 / 30, 3)
    np.testing.assert_allclose(jt, np.tile([6, 12, 12], (5, 1)), atol=1e-9)
    np.testing.assert_allclose(jr, np.tile(6 * axis, (5, 1)), atol=1e-9)
    stationary = poses(8, 1)[:, 0]
    hands = dict(wrists={"left": p, "right": stationary},
                 fingers={"left": t[:, None]**3 * [1, 2], "right": np.zeros((8, 8))})
    r = score(cfg, poses(8), **hands)
    assert value(r, JERK[0]) == pytest.approx(9)
    assert value(r, JERK[1]) == pytest.approx(3)
    assert value(r, JERK[2]) == pytest.approx(np.sqrt((36 + 144) / 2) / 2)
    assert r[0]["metrics"][JERK[0]]["n_samples"] == 5
    # Without keypoints the hand has no keypoint jerk; with them it is the RMS of the jerk vector norms.
    assert r[0]["metrics"][KEYPOINT_JERK]["status"] == "unavailable"
    moving = np.stack((p[:, :3], np.zeros((8, 3))), axis=1)  # Jerk norms 18 and 0.
    k = score(cfg, poses(8), **hands, keypoints={"left": moving, "right": np.zeros((8, 3, 3))})[0]["metrics"]
    assert k[KEYPOINT_JERK]["hands"]["left"]["value"] == pytest.approx(np.sqrt(18**2 / 2))
    assert k[KEYPOINT_JERK]["hands"]["left"]["n_keypoints"] == 2 and k[KEYPOINT_JERK]["n_samples"] == 5
    assert k[KEYPOINT_JERK]["value"] == pytest.approx(np.sqrt(18**2 / 2) / 2)
    assert {name: k[name] for name in JERK[:3]} == {name: r[0]["metrics"][name] for name in JERK[:3]}
    one = score(cfg, poses(8), **hands, keypoints={"left": moving})[0]["metrics"][KEYPOINT_JERK]
    assert one["value"] is None and one["hands"]["left"]["value"] == pytest.approx(np.sqrt(18**2 / 2))
    short = score(cfg, poses(3), wrists={"right": stationary[:3]}, fingers={"right": np.zeros((3, 2))})
    assert short[0]["metrics"][JERK[0]]["status"] == "insufficient_frames"


def test_acceleration_three_frame_quadratic_motion(cfg):
    t2 = (np.arange(3)[:, None] / 30)**2
    wrist = poses(3, 1)[:, 0]
    wrist[:, :3] = t2 * [1, 2, 2]
    base = Rotation.from_euler("xyz", [.6, -.4, 1.3])
    wrist[:, 3:] = (Rotation.from_rotvec(t2 * [0, 0, 2]) * base).as_quat(scalar_first=True)
    wrist[1, 3:] *= -1  # The same orientation with the opposite quaternion sign.
    stationary = poses(3, 1)[:, 0]
    finger = t2 * [1, 2]
    wrists = {"left": wrist, "right": stationary}
    fingers = {"left": finger, "right": np.zeros((3, 8))}
    row = score(cfg, poses(3), wrists=wrists, fingers=fingers)[0]
    for name, expected in zip(ACCELERATION, (6, 4, np.sqrt(10))):
        m = row["metrics"][name]
        assert m["n_samples"] == 1 and m["hands"]["left"]["value"] == pytest.approx(expected)
        assert m["value"] == pytest.approx(expected / 2)
    for name in JERK:
        assert row["metrics"][name]["status"] == "insufficient_frames"
    short = score(cfg, poses(2), wrists={"left": wrist[:2]}, fingers={"left": finger[:2]})[0]
    for name in ACCELERATION:
        assert short["metrics"][name]["status"] == "insufficient_frames"
    wrists["right"] = None
    missing = score(cfg, poses(3), wrists=wrists, fingers=fingers)[0]
    assert missing["metrics"][ACCELERATION[0]]["value"] is None
    assert missing["metrics"][ACCELERATION[0]]["hands"]["left"]["value"] == pytest.approx(6)
    assert missing["metrics"][ACCELERATION[2]] == row["metrics"][ACCELERATION[2]]
    # Without keypoints the hand has no keypoint acceleration; with them it is the RMS of the acceleration norms.
    assert row["metrics"][KEYPOINT_ACCELERATION]["status"] == "unavailable"
    moving = np.stack((wrist[:, :3], np.zeros((3, 3))), axis=1)  # Acceleration norms 6 and 0.
    wrists["right"] = stationary
    k = score(cfg, poses(3), wrists=wrists, fingers=fingers,
              keypoints={"left": moving, "right": np.zeros((3, 3, 3))})[0]["metrics"]
    m = k[KEYPOINT_ACCELERATION]
    assert m["hands"]["left"]["value"] == pytest.approx(np.sqrt(6**2 / 2)) and m["unit"] == "m/s^2"
    assert m["hands"]["left"]["n_keypoints"] == 2 and m["n_samples"] == 1
    assert m["value"] == pytest.approx(np.sqrt(6**2 / 2) / 2)
    assert {name: k[name] for name in ACCELERATION[:3]} == {name: row["metrics"][name] for name in ACCELERATION[:3]}


def test_surface_chunk_boundary_and_correspondence(cfg):
    p = poses(520, 1)
    p[:, 0, 0] = np.arange(520) / 30
    r = score(cfg, p)
    np.testing.assert_allclose(r[1]["surface_velocity_error_m_s"], 1, atol=1e-12)
    assert len(r[1]["surface_velocity_error_m_s"]) == 519
    q = poses(5, 1)
    q[..., 3:] = Rotation.from_rotvec([0, 0, np.pi]).as_quat(scalar_first=True)
    out, _ = evaluate(q, poses(5, 1), np.empty((5, 0)), np.empty((5, 0)), np.array([[[1., 0, 0]]]),
                      dt=1/30, config=cfg, complete=True, objects=[[0]])
    assert out["metrics"]["surface_position_error_cm"]["value"] == pytest.approx(200)


@pytest.mark.parametrize("invalidate", [False, True])
def test_prepared_reference_is_exactly_equivalent_and_isolated(cfg, invalidate):
    reference = poses(520, 2)
    coordinates = np.arange(520 * 2 * 3, dtype=np.float64).reshape(520, 2, 3) / 1000
    reference[..., :3] = coordinates
    reference[..., 3:] = Rotation.from_rotvec(coordinates).as_quat(scalar_first=True)
    actual = reference.copy()
    actual[..., 0] += np.linspace(0, .08, 520)[:, None]
    joints = np.linspace(-.2, .2, 520 * 2).reshape(520, 2)
    reference_joints = -.5 * joints
    points = np.arange(18, dtype=np.float64).reshape(2, 3, 3) / 100
    if invalidate:
        actual[[255, 256, 511], 1] = np.nan
        joints[256, 1] = np.nan
    arguments = (actual, reference, joints, reference_joints, points)
    keywords = dict(dt=1 / 30, config=cfg, complete=not invalidate, objects=[[0], [1]])
    expected = evaluate(*arguments, **keywords)
    prepared = prepare_reference(reference, reference_joints, points, config=cfg)
    cached = evaluate(*arguments, **keywords, prepared_reference=prepared)
    assert cached[0] == expected[0]
    for name in expected[1]:
        np.testing.assert_array_equal(cached[1][name], expected[1][name])
    assert all(not value.flags.writeable for value in prepared.__dict__.values())
    with pytest.raises(ValueError):
        prepared.points[0, 0, 0] = 0

    reference[:] = np.nan
    reference_joints[:] = np.nan
    points[:] = np.nan
    isolated = evaluate(*arguments, **keywords, prepared_reference=prepared)
    assert isolated[0] == expected[0]
    for name in expected[1]:
        np.testing.assert_array_equal(isolated[1][name], expected[1][name])


def test_sampling_determinism_and_config_validation(cfg):
    v = np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 0]])
    faces = np.array([[0, 1, 2], [0, 3, 3]])
    a, meta = sample_surface(v, faces, cfg["surface"], "body")
    b, _ = sample_surface(v, faces, cfg["surface"], "body")
    assert a.shape == (128, 3) and meta["zero_area_faces"] == 1
    np.testing.assert_array_equal(a, b)
    assert (a >= 0).all() and (a.sum(axis=1) <= 1).all()
    assert len(np.unique(a, axis=0)) == 128
    with pytest.raises(ValueError, match="zero area"):
        sample_surface(v, faces[1:], cfg["surface"], "body")
    for key, item in [("eval_hz", 0), ("typo", 3), ("filter", {"type": "smooth"})]:
        c = copy.deepcopy(cfg)
        c[key] = item
        with pytest.raises(ValueError):
            validate_config(c)
    # The SR position rule is explicit, never a default.
    assert cfg["success"]["position_metric"] == "object_surface_mean"
    for mode in ("surface_mean", "body_origin", "rms", None):
        cfg["success"]["position_metric"] = mode
        with pytest.raises(ValueError, match="position_metric"):
            validate_config(cfg)
    del cfg["success"]["position_metric"]
    with pytest.raises(ValueError, match="missing"):
        validate_config(cfg)


def test_macro_then_seed_aggregation_and_shared_success(cfg):
    rows = []
    for x, length in [(0., 5), (.04, 40)]:
        p = poses(length)
        p[..., 0] = x
        rows.append(score(cfg, p)[0])
    summary = summarize_metrics(rows)
    assert summary["object_position_error_cm"]["value"] == pytest.approx(2)
    assert summary["add_auc_10_all_pct"]["value"] == pytest.approx(80)
    assert summary["add_auc_10_success_pct"]["value"] == pytest.approx(80)
    assert summary["articulation_joint_error_deg"]["n_eligible"] == 0
    seed0 = {"seed": 0, "metrics": summarize_metrics(rows[:1])}
    seed1 = {"seed": 1, "metrics": summary}
    across = across_seeds([seed0, seed1])
    assert across["object_position_error_cm"]["mean"] == pytest.approx(1)
    assert across["object_position_error_cm"]["std"] == pytest.approx(np.sqrt(2))
    for name in ("add_auc_10_all_pct", "add_auc_10_success_pct"):
        assert across[name]["mean"] == pytest.approx(90)
        assert across[name]["std"] == pytest.approx(np.sqrt(200))
    pair = []
    for method in ("a", "b"):
        for i, row in enumerate(rows):
            r = copy.deepcopy(row)
            r.update(method=method, case_id=str(i), seed=1)
            r["complete_valid_rollout"] = method == "a" or i == 0
            r["success"] = False  # Pairing reads complete rollouts, not success.
            for name in JERK:
                r["metrics"][name].update(value=float(i + 1), status="valid")
            pair.append(r)
    result = paired_motion(pair, ["a", "b"], JERK, "missing_jerk_cases")
    assert result["per_seed"][0]["common_cases"] == ["0"]
    assert result["per_seed"][0]["population"] == "complete_rollout"
    assert result["summary"][JERK[0]]["a"]["mean"] == 1


def test_dual_auc_and_other_quality_with_complete_failures_partial_and_missing_trajectories(cfg):
    rows = []
    for offset, length, amplitude, joint_angle, complete in [
        (.01, 5, 1., 0., True), (.03, 40, 3., 0., True),
        (.001, 8, 100., np.deg2rad(40), True), (0., 8, 200., 0., False),
        (np.nan, 8, 300., 0., False),
    ]:
        p = poses(length)
        p[..., 0] = offset
        if offset == 0 and not complete:
            p[length // 2:] = np.nan
        t = np.arange(length) / 30
        wrist = poses(length, 1)[:, 0]
        wrist[:, 0] = amplitude * t**3
        rows.append(score(cfg, p, joints=np.full((length, 1), joint_angle), complete=complete,
                          wrists={"right": wrist}, fingers={"right": amplitude * t[:, None]**3})[0])
    assert [r["success"] for r in rows] == [True, True, False, False, False]
    # The complete failure has better positional tracking, but fails the hinge criterion.
    assert rows[2]["metrics"]["add_auc_10_pct"]["value"] == pytest.approx(99)
    assert rows[3]["metrics"]["add_auc_10_pct"]["value"] == pytest.approx(50)
    assert rows[4]["metrics"]["add_auc_10_pct"]["value"] == 0
    summary = summarize_metrics(rows)
    for name in ("object_position_error_cm", "surface_position_error_cm"):
        assert summary[name]["value"] == pytest.approx(2)
    assert summary["add_auc_10_all_pct"]["value"] == pytest.approx(61.8)
    assert summary["add_auc_10_success_pct"]["value"] == pytest.approx(80)
    assert "add_auc_10_pct" not in summary
    all_auc = summary["add_auc_10_all_pct"]
    assert all_auc["population"] == "all_expected" and all_auc["direction"] == "higher"
    assert (all_auc["n_expected"], all_auc["n_excluded_failed"], all_auc["n_valid"]) == (5, 0, 5)
    assert summary["articulation_joint_error_deg"]["value"] == 0
    assert summary["object_orientation_error_deg"]["value"] == 0
    assert summary["surface_velocity_error_m_s"]["value"] == pytest.approx(0)
    # Action Quality averages the two successes and the complete failure (jerk 6, 18 and 600); the partial and
    # missing trajectories did not run to the end.
    for name in (JERK[0], JERK[2]):
        assert summary[name]["value"] == pytest.approx(208)
        assert summary[name]["hands"]["right"]["value"] == pytest.approx(208)
    for name in summary:
        if name in {*SUCCESS_RATES, "add_auc_10_all_pct"}:
            continue
        m = summary[name]
        # Rows scored without a force trace or hand keypoints have no such metrics; they stay unavailable, not zero.
        if name in ACTION_QUALITY or name in HUMAN_HAND:
            assert m["population"] == "complete_rollout"
            valid = 0 if name in CONTACT or name in HUMAN_HAND or name in {KEYPOINT_ACCELERATION, KEYPOINT_JERK} else 3
            assert (m["n_expected"], m["n_excluded_failed"], m["n_excluded_incomplete"], m["n_eligible"],
                    m["n_valid"], m["n_invalid"]) == (5, 0, 2, 3, valid, 3 - valid)
        else:
            assert m["population"] == "sr_success"
            assert (m["n_expected"], m["n_excluded_failed"], m["n_excluded_incomplete"], m["n_eligible"],
                    m["n_valid"], m["n_invalid"]) == (5, 3, 0, 2, 2, 0)
    sr = summary["success_rate_pct"]
    assert sr["value"] == 40 and sr["n_valid"] == 5 and sr["n_excluded_failed"] == 0
    assert sr["population"] == "all_expected"


def test_articulation_without_joints_is_not_applicable_at_every_level(cfg):
    """A task without object joints has no articulation error; that is not missing coverage."""
    rigid = score(cfg)[0]  # Successful, no joints.
    seeds = [{"seed": s, "metrics": summarize_metrics([rigid, rigid])} for s in (0, 1)]
    per_seed = seeds[0]["metrics"]["articulation_joint_error_deg"]
    assert (per_seed["status"], per_seed["value"], per_seed["n_not_applicable"]) == ("not_applicable", None, 2)
    across = across_seeds(seeds)["articulation_joint_error_deg"]
    assert (across["status"], across["mean"], across["n_seeds_not_applicable"]) == ("not_applicable", None, 2)
    assert across["n_seeds_excluded_no_success"] == 0
    # With a jointed task in the same rows, the metric applies: its failure is not "not applicable".
    joints = np.zeros((5, 1))
    hinged = score(cfg, joints=joints, ref_joints=joints + 1.)[0]
    assert not hinged["success"]
    mixed = summarize_metrics([rigid, hinged])["articulation_joint_error_deg"]
    assert mixed["status"] == "no_successful_trajectories" and mixed["n_not_applicable"] == 1


def test_no_success_has_no_quality_mean_and_does_not_zero_fill_other_seeds(cfg):
    p = poses()
    p[..., 0] = .06
    failure = score(cfg, p, wrists={"right": poses(5, 1)[:, 0]})[0]
    failed = summarize_metrics([failure])
    for name, m in failed.items():
        if name in {*SUCCESS_RATES, "add_auc_10_all_pct", "articulation_joint_error_deg"} or name in ACTION_QUALITY:
            continue
        if name in HUMAN_HAND:
            # Measured on complete rollouts, successful or not; this row has no correspondence.
            assert m["population"] == "complete_rollout" and m["n_excluded_failed"] == 0 and m["status"] == "unavailable"
            continue
        assert m["value"] is None and m["status"] == "no_successful_trajectories"
        assert m["n_excluded_failed"] == 1 and m["n_eligible"] == m["n_valid"] == m["n_invalid"] == 0
    # This task has no object joints: the articulation error does not apply, success or not.
    assert failed["articulation_joint_error_deg"]["status"] == "not_applicable"
    # The failure ran to the end, so its motion is measured.
    assert failure["complete_valid_rollout"]
    assert failed[JERK[0]]["status"] == "valid" and failed[JERK[0]]["n_excluded_incomplete"] == 0
    assert failed[JERK[0]]["hands"]["right"]["n_valid"] == 1
    # A trajectory cut short has no motion measurement; a seed with only such trajectories is excluded and counted.
    short = summarize_metrics([score(cfg, p, complete=False)[0]])[JERK[0]]
    assert (short["value"], short["status"], short["n_excluded_incomplete"]) == (None, "no_complete_rollouts", 1)
    jerk = across_seeds([{"seed": 0, "metrics": summarize_metrics([score(cfg, p, complete=False)[0]])},
                         {"seed": 1, "metrics": failed}])[JERK[0]]
    assert (jerk["n_seeds_excluded_no_complete"], jerk["n_seeds_valid"], jerk["status"]) == (1, 1, "valid")
    only_short = across_seeds([{"seed": 0, "metrics": summarize_metrics([score(cfg, p, complete=False)[0]])}])
    assert only_short[JERK[0]]["status"] == "no_complete_rollouts" and only_short[JERK[0]]["mean"] is None
    assert failed["success_rate_pct"]["value"] == 0
    empty = across_seeds([{"seed": 0, "metrics": failed}])
    assert empty["add_auc_10_success_pct"]["mean"] is None
    assert empty["add_auc_10_success_pct"]["status"] == "no_successful_trajectories"
    assert failed["add_auc_10_all_pct"]["value"] == pytest.approx(40)
    assert empty["add_auc_10_all_pct"]["mean"] == pytest.approx(40)
    assert empty["add_auc_10_all_pct"]["status"] == "valid"
    assert empty["success_rate_pct"]["mean"] == 0
    passed = summarize_metrics([score(cfg)[0]])
    mixed = across_seeds([{"seed": 0, "metrics": failed}, {"seed": 1, "metrics": passed}])
    auc = mixed["add_auc_10_success_pct"]
    assert auc["mean"] == 100 and auc["std"] is None and auc["status"] == "valid"
    assert (auc["n_seeds_expected"], auc["n_seeds_eligible"], auc["n_seeds_valid"], auc["n_seeds_excluded_no_success"]) == (2, 1, 1, 1)
    assert auc["per_seed_counts"][0]["n_excluded_failed"] == 1
    all_auc = mixed["add_auc_10_all_pct"]
    assert all_auc["mean"] == pytest.approx(70) and all_auc["std"] == pytest.approx(np.sqrt(1800))
    assert all_auc["n_seeds_eligible"] == all_auc["n_seeds_valid"] == 2
    assert all_auc["n_seeds_excluded_no_success"] == 0
    assert mixed["success_rate_pct"]["mean"] == 50


def test_all_auc_rejects_incomplete_score_coverage_instead_of_shrinking_denominator(cfg):
    good = score(cfg)[0]
    broken = copy.deepcopy(good)
    broken['metrics']['add_auc_10_pct'].update(value=None, status='numerical_error')
    summary = summarize_metrics([good, broken])
    auc = summary['add_auc_10_all_pct']
    assert auc['value'] is None and auc['status'] == 'incomplete_coverage'
    assert (auc['n_expected'], auc['n_valid'], auc['n_invalid']) == (2, 1, 1)
    across = across_seeds([{'seed': 0, 'metrics': summarize_metrics([good])},
                           {'seed': 1, 'metrics': summary}])['add_auc_10_all_pct']
    assert across['mean'] is None and across['std'] is None
    assert across['status'] == 'incomplete_coverage'
    assert across['n_seeds_expected'] == 2 and across['n_seeds_valid'] == 1


def test_overall_is_seed_first_not_mean_of_success_conditioned_sequence_rows(cfg):
    rows = []
    # Case A succeeds with AUC=80 in both seeds; B has AUC=100 in seed 0
    # and fails in seed 1. Overall=(90+80)/2=85, while mean(A=80,B=100)=90.
    for case, seed, offset in [("A", 0, .02), ("A", 1, .02), ("B", 0, 0), ("B", 1, .1)]:
        p = poses(); p[..., 0] = offset
        row = score(cfg, p)[0]
        rows.append({**row, "case_id": case, "seed": seed})
    result = summarize_trajectories(rows)
    sequences = [summarize_trajectories([r for r in rows if r["case_id"] == case]) for case in ("A", "B")]
    assert result["metrics"]["add_auc_10_success_pct"]["mean"] == pytest.approx(85)
    assert np.mean([s["metrics"]["add_auc_10_success_pct"]["mean"] for s in sequences]) == pytest.approx(90)
    assert result["n_expected"] == 4 and result["n_success"] == 3


CCR_CONFIG = {"force_on_n": 0.2, "force_off_n": 0.05, "min_duration_frames": 1, "durations_ms": [200]}
DT = 1 / 300
FRAME = 10  # One 30 Hz metric frame at 300 Hz.


def chattering(forces, config=CCR_CONFIG, dt=DT, frame=FRAME, weight=10.0):
    forces = np.asarray(forces, dtype=float)
    forces = forces[:, None] if forces.ndim == 1 else forces
    return contact_metrics(forces, dt, config, [f"finger_{k}" for k in range(forces.shape[1])], frame, weight)


def held(*segments):
    """Concatenate (force, ticks) segments into one finger's trace."""
    return np.concatenate([np.full(n, force) for force, n in segments])


def events(scores, ms):
    m = scores[CCR[ms]]
    return m["n_brief_touches"], m["n_brief_dropouts"]


# 200 ms is exactly 60 ticks at 300 Hz and falls between 28 and 29 ticks of 7 ms; the cutoff is strict.
@pytest.mark.parametrize("dt, frame, ticks, counted", [(DT, FRAME, 59, 1), (DT, FRAME, 60, 0),
                                                       (.007, 5, 28, 1), (.007, 5, 29, 0)])
def test_ccr_strict_cutoff_on_and_between_ticks(dt, frame, ticks, counted):
    scores, _ = chattering(held((0, 100), (1, ticks), (0, 100)), dt=dt, frame=frame)
    assert events(scores, 200) == (counted, 0)


def test_ccr_counts_brief_dropouts_and_touches_but_not_longer_runs():
    # A 40 ms dropout inside a hold and a 120 ms touch are events; a 240 ms dropout is a release.
    scores, details = chattering(np.column_stack([held((1, 300), (0, 12), (1, 300)),
                                                  held((0, 300), (1, 36), (0, 276)),
                                                  held((1, 270), (0, 72), (1, 270))]))
    assert events(scores, 200) == (1, 1)
    assert details["fingers"]["finger_2"]["200ms"] == {"brief_touches": 0, "brief_dropouts": 0}
    assert sorted((e["finger"], e["type"], e["start_tick"], e["stop_tick"], e["cutoffs_ms"]) for e in details["events"]) == [
        ("finger_0", "brief_dropout", 300, 312, [200]), ("finger_1", "brief_touch", 300, 336, [200])]


def test_the_protocol_fixes_the_200ms_cutoff(cfg):
    for other in ([100, 200], [100], [200, 300], 200):
        cfg["contact"]["durations_ms"] = other
        with pytest.raises(ValueError, match="200 ms"):
            validate_config(cfg)
    del cfg["contact"]
    with pytest.raises(ValueError, match="missing"):
        validate_config(cfg)


def test_ccr_first_and_last_runs_have_one_boundary():
    # Short first and last runs are not events; neither is a trace that is on throughout.
    scores, details = chattering(held((1, 5), (0, 600), (1, 5)))
    assert events(scores, 200) == (0, 0) and not details["events"]
    scores, _ = chattering(held((1, 600)))
    assert scores[CCR[200]]["value"] == 0 and scores["contact_coverage_pct"]["value"] == 100


def test_ccr_hysteresis_equalities_and_band():
    on, off = CCR_CONFIG["force_on_n"], CCR_CONFIG["force_off_n"]
    np.testing.assert_array_equal(contact_states(np.array([[0.], [on], [0.1], [off], [0.1], [on - 1e-9]]), on, off)[:, 0],
                                  [False, True, True, False, False, False])
    # Forces fluctuating inside the band neither switch on nor off.
    band = 0.05 + 0.15 * np.random.default_rng(0).random(600)
    band = np.clip(band, off + 1e-6, on - 1e-6)
    scores, details = chattering(np.r_[np.zeros(100), band, np.zeros(100)])
    assert scores[CCR[200]]["status"] == "no_contact" and scores["contact_coverage_pct"]["value"] == 0
    scores, _ = chattering(np.r_[np.zeros(100), np.ones(50), band, np.zeros(100)])
    assert events(scores, 200) == (0, 0) and scores["contact_coverage_pct"]["value"] == pytest.approx(100 * 650 / 850)


def test_ccr_known_total_includes_unused_fingers():
    # One brief dropout across five fingers in two seconds: 0.1 events per finger per second.
    forces = np.zeros((600, 5))
    forces[:, 0] = held((1, 290), (0, 10), (1, 300))
    scores, _ = chattering(forces)
    for name in CCR.values():
        assert scores[name]["value"] == pytest.approx(0.1)
        assert scores[name]["n_fingers"] == 5 and scores[name]["duration_s"] == pytest.approx(2)
    assert scores["contact_coverage_pct"]["value"] == pytest.approx(100 * 590 / 600)


def test_ccr_absorbs_breaks_shorter_than_one_frame():
    # 9 solve intervals (30 ms) are shorter than one 33.3 ms frame: absorbed, not counted.
    scores, details = chattering(held((1, 300), (0, 9), (1, 300)))
    assert events(scores, 200) == (0, 0) and scores["contact_coverage_pct"]["value"] == 100
    assert details["fingers"]["finger_0"]["absorbed_runs"] == 1 and details["min_duration_ticks"] == FRAME
    scores, _ = chattering(held((0, 300), (1, 9), (0, 300)))
    assert scores[CCR[200]]["status"] == "no_contact" and scores["contact_coverage_pct"]["value"] == 0
    # A hold with a one-solve break every five solves, as the contact model produces, is one steady contact.
    bouncing = np.tile([5.0, 5, 5, 5, 0], 120)
    scores, details = chattering(np.r_[np.zeros(30), bouncing, np.zeros(30)])
    assert events(scores, 200) == (0, 0) and details["fingers"]["finger_0"]["absorbed_runs"] == 119
    assert scores["contact_force_fluctuation_per_s"]["value"] == pytest.approx(0, abs=1e-12)


def test_contact_force_fluctuation_and_grip_force():
    steady, _ = chattering(np.full((600, 2), 2.0))
    assert steady["contact_force_fluctuation_per_s"]["value"] == 0
    assert steady["grip_force_to_weight"]["value"] == pytest.approx(0.4)  # 2 × 2 N over a 10 N weight.
    # A ramp of 1 N/s: frame means rise by 1/30 N per 1/30 s; the rate is divided by the mean loaded force.
    ramp = 1 + np.arange(600) * DT
    scores, _ = chattering(ramp)
    frames = ramp.reshape(60, 10).mean(axis=1)
    assert scores["contact_force_fluctuation_per_s"]["value"] == pytest.approx(1 / (0.5 * (frames[1:] + frames[:-1])).mean())
    assert scores["contact_force_fluctuation_per_s"]["n_loaded_frame_pairs"] == 59
    # Unloaded frames enter neither metric; grip force needs a free target weight.
    scores, _ = chattering(np.r_[np.zeros((300, 2)), np.full((300, 2), 3.0)], weight=None)
    assert scores["contact_force_fluctuation_per_s"]["value"] == 0
    assert scores["grip_force_to_weight"]["status"] == "not_applicable"
    assert chattering(np.r_[np.zeros((300, 2)), np.full((300, 2), 3.0)])[0]["grip_force_to_weight"]["value"] == pytest.approx(0.6)
    none, _ = chattering(np.zeros((600, 2)))
    assert none["contact_force_fluctuation_per_s"]["status"] == none["grip_force_to_weight"]["status"] == "no_contact"


def contact_row(success, seed=0, case="c", method="m", ccr=None, coverage=None, status="valid", complete=True):
    metrics = {name: metric(name, status="unavailable") for name in UNITS}
    for name in CONTACT:
        value = coverage if name == "contact_coverage_pct" else ccr
        state = "valid" if name == "contact_coverage_pct" and coverage is not None else status
        metrics[name] = {"value": value, "status": state if value is not None or status != "valid" else "unavailable",
                         "direction": "lower", "unit": "1/(finger*s)"}
    return {"seed": seed, "case_id": case, "method": method, "success": success, "complete_valid_rollout": complete,
            "metrics": metrics}


def test_ccr_population_no_contact_and_missing_data():
    # A complete failure is measured; a trajectory cut short is not.
    rows = [contact_row(True, ccr=0.5, coverage=40), contact_row(True, status="no_contact", coverage=0),
            contact_row(True, status="unavailable"), contact_row(False, ccr=9, coverage=90, complete=False),
            contact_row(False, ccr=1.5, coverage=20)]
    summary = summarize_metrics(rows)
    m = summary[CCR[200]]
    assert m["value"] == 1.0 and (m["n_valid"], m["n_no_contact"], m["n_unavailable"], m["n_excluded_incomplete"],
                                  m["n_excluded_failed"]) == (2, 1, 1, 1, 0)
    coverage = summary["contact_coverage_pct"]
    assert coverage["value"] == 20 and coverage["n_valid"] == 3  # The no-contact trajectory counts at zero.
    only = summarize_metrics([contact_row(True, status="no_contact", coverage=0)])[CCR[200]]
    assert only["status"] == "no_contact" and only["value"] is None
    # A seed whose successful trajectories never touched is excluded and counted, not averaged as zero.
    seeds = [{"seed": 0, "metrics": summarize_metrics([contact_row(True, ccr=1.0, coverage=50)])},
             {"seed": 1, "metrics": summarize_metrics([contact_row(True, seed=1, status="no_contact", coverage=0)])}]
    across = across_seeds(seeds)[CCR[200]]
    assert across["mean"] == 1.0 and across["n_seeds_excluded_no_contact"] == 1 and across["status"] == "valid"


def test_contact_pairing_needs_a_value_from_every_method():
    rows = [contact_row(True, method="a", ccr=1.0, coverage=50),
            contact_row(False, method="b", ccr=2.0, coverage=50, complete=False),
            contact_row(True, method="a", case="d", ccr=1.0, coverage=50),
            contact_row(True, method="b", case="d", status="no_contact", coverage=0)]
    paired = paired_motion(rows, ["a", "b"], CONTACT, "missing_contact_cases")
    seed = paired["per_seed"][0]
    assert seed["common_cases"] == ["d"]
    assert seed["metrics"][CCR[200]]["n_paired"] == 0
    assert seed["metrics"][CCR[200]]["missing_contact_cases"] == ["d"]
    assert seed["metrics"]["contact_coverage_pct"]["n_paired"] == 1
    assert paired["summary"][CCR[200]]["a"]["mean"] is None


def distances(human, t, continuous):
    return human_hand_scores(human_hand_errors(human, continuous), t, continuous)


def test_distances_from_the_human_hand_average_frames_then_hands():
    t = 4
    identity = np.tile(np.eye(3), (t, 1, 1))
    unit = np.tile([1., 0, 0, 0], (t, 1))
    tips = np.zeros((t, 5, 3))
    # Left: wrist 3 cm off, 2 cm fingertip error at every tip, and the same orientation.
    # Right: wrist on the reference, fingertips 0 and 4 cm apart in alternate frames, turned 30 degrees about x.
    turned = np.tile(Rotation.from_euler("x", 30, degrees=True).as_matrix(), (t, 1, 1))
    right_tips = tips.copy()
    right_tips[::2, :, 1] = .04
    human = {"left": {"robot": (np.tile([.03, 0, 0], (t, 1)), identity, tips + [0, 0, .02]),
                      "reference": (np.zeros((t, 3)), unit, tips), "mano_axes": np.eye(3)},
             "right": {"robot": (np.zeros((t, 3)), turned, right_tips),
                       "reference": (np.zeros((t, 3)), unit, tips), "mano_axes": np.eye(3)}}
    scores = distances(human, t, True)
    tip, position, orientation = (scores[name] for name in HUMAN_HAND)
    assert tip["hands"]["left"]["value"] == pytest.approx(2) and tip["hands"]["right"]["value"] == pytest.approx(2)
    assert tip["value"] == pytest.approx(2) and position["value"] == pytest.approx(1.5)
    assert orientation["value"] == pytest.approx(15) and orientation["unit"] == "degree"
    assert {s["direction"] for s in scores.values()} == {"none"}
    # The wrist axes map the MANO frame into the robot wrist frame before the comparison.
    back = {**human["right"], "mano_axes": Rotation.from_euler("x", -30, degrees=True).as_matrix()}
    assert distances({"right": back}, t, True)[HUMAN_HAND[2]]["value"] == pytest.approx(0, abs=1e-6)
    # A hand without robot frames, an incomplete rollout or no correspondence leaves no value.
    assert distances({**human, "right": {**human["right"], "robot": None}}, t, True)[HUMAN_HAND[0]]["value"] is None
    assert distances(human, t, False)[HUMAN_HAND[0]]["status"] == "incomplete_or_invalid"
    assert distances({}, t, True)[HUMAN_HAND[0]]["status"] == "unavailable"


def test_object_mean_success_averages_each_error_over_the_task_against_tighter_thresholds(cfg):
    assert cfg["object_mean_success"] == {"position_metric": "object_surface_mean", "position_threshold_m": .025,
                                          "orientation_threshold_deg": 15.0, "joint_threshold_deg": 15.0}
    # One frame 6 cm off fails SR-Obj-Max; averaged over five frames it is 1.2 cm and passes SR-Obj-Mean.
    p = poses()
    p[-1, 0, 0] = .06
    r = score(cfg, p)
    assert not r[0]["success"] and r[0]["object_mean_success"]
    assert value(r, "success_rate_pct") == 0 and value(r, "object_mean_success_rate_pct") == 100
    # A constant 3 cm passes SR-Obj-Max at every frame but its mean exceeds 2.5 cm; each object is judged on its own.
    p = poses(5, 3)
    p[:, 2, 0] = .03
    r = score(cfg, p, objects=[[0, 1], [2]])
    assert r[0]["success"] and not r[0]["object_mean_success"]
    p[:, 2, 0], p[:, 1, 0] = 0, .03  # Averaged with its unmoved hinged partner: 1.5 cm.
    assert score(cfg, p, objects=[[0, 1], [2]])[0]["object_mean_success"]
    # Orientation and hinge angle: a constant 20 degrees passes SR-Obj-Max (30) and fails SR-Obj-Mean (15).
    p = poses(5, 1)
    p[:, 0, 3:] = Rotation.from_rotvec([0, 0, np.deg2rad(20)]).as_quat(scalar_first=True)
    assert [score(cfg, p)[0][k] for k in ("success", "object_mean_success")] == [True, False]
    joints = np.full((5, 1), np.deg2rad(20))
    assert [score(cfg, joints=joints)[0][k] for k in ("success", "object_mean_success")] == [True, False]
    joints[:2] = 0  # Mean 12 degrees.
    assert score(cfg, joints=joints)[0]["object_mean_success"]
    # An incomplete rollout fails; a specification sealed without the rules leaves both mean rates unavailable.
    assert value(score(cfg, complete=False), "object_mean_success_rate_pct") == 0
    old = {k: v for k, v in cfg.items() if k not in ("max_success", "object_mean_success", "mean_success")}
    validate_config(old)
    r = score(old)
    assert r[0]["object_mean_success"] is None and r[0]["mean_success"] is None
    assert r[0]["metrics"]["object_mean_success_rate_pct"]["status"] == "unavailable"
    with pytest.raises(ValueError, match="needs object_mean_success"):
        validate_config({**old, "mean_success": cfg["mean_success"]})
    summary = summarize_metrics([score(cfg, p)[0], score(cfg)[0]])["object_mean_success_rate_pct"]
    assert summary["value"] == 50 and summary["population"] == "all_expected" and summary["direction"] == "higher"


def hand(t=5, tip=0.0, wrist=0.0, degrees=0.0):
    """A robot hand whose fingertips, wrist position and wrist rotation are off the human hand by fixed amounts."""
    turned = np.tile(Rotation.from_euler("z", degrees, degrees=True).as_matrix(), (t, 1, 1))
    return {"robot": (np.tile([wrist, 0, 0], (t, 1)), turned, np.tile([0, tip, 0], (t, 5, 1))),
            "reference": (np.zeros((t, 3)), np.tile([1., 0, 0, 0], (t, 1)), np.zeros((t, 5, 3))), "mano_axes": np.eye(3)}


def test_mean_success_adds_each_hands_averaged_distances_from_the_human_hand(cfg):
    assert cfg["mean_success"] == {"fingertip_threshold_m": .05, "wrist_position_threshold_m": .1,
                                   "wrist_orientation_threshold_deg": 45.0}
    within = {"left": hand(tip=.04, wrist=.09, degrees=40), "right": hand()}
    r = score(cfg, human=within)
    assert r[0]["object_mean_success"] and r[0]["mean_success"] and value(r, "mean_success_rate_pct") == 100
    # Each hand on its own: one hand past any threshold fails, even when the mean over hands is within it.
    for change in (dict(tip=.06), dict(wrist=.11), dict(degrees=46)):
        r = score(cfg, human={**within, "left": hand(**change)})
        assert not r[0]["mean_success"] and r[0]["object_mean_success"], change
    # The thresholds come from the configuration.
    looser = {**cfg, "mean_success": {**cfg["mean_success"], "fingertip_threshold_m": .07}}
    assert score(looser, human={**within, "left": hand(tip=.06)})[0]["mean_success"]
    # It needs SR-Obj-Mean: an object 3 cm off on average fails both.
    p = poses()
    p[:, 0, 0] = .03
    r = score(cfg, p, human=within)
    assert r[0]["success"] and not r[0]["object_mean_success"] and not r[0]["mean_success"]
    # An incomplete rollout fails; without a hand correspondence the rate is unavailable.
    assert value(score(cfg, complete=False, human=within), "mean_success_rate_pct") == 0
    r = score(cfg)
    assert r[0]["mean_success"] is None and r[0]["metrics"]["mean_success_rate_pct"]["status"] == "unavailable"


def test_max_success_adds_each_hands_distances_at_every_frame(cfg):
    assert cfg["max_success"] == {"fingertip_threshold_m": .1, "wrist_position_threshold_m": .2,
                                  "wrist_orientation_threshold_deg": 90.0}
    within = {"left": hand(tip=.09, wrist=.19, degrees=85), "right": hand()}
    r = score(cfg, human=within)
    assert r[0]["success"] and r[0]["max_success"] and value(r, "max_success_rate_pct") == 100
    # One frame of one hand past a threshold fails, though its mean over the task is far within it.
    for index in range(3):
        late = hand()
        frames = list(late["robot"])
        if index == 0:
            frames[2] = frames[2].copy(); frames[2][-1] = [0, .11, 0]
        elif index == 1:
            frames[0] = frames[0].copy(); frames[0][-1] = [.21, 0, 0]
        else:
            frames[1] = frames[1].copy(); frames[1][-1] = Rotation.from_euler("z", 91, degrees=True).as_matrix()
        r = score(cfg, human={"left": hand(), "right": {**late, "robot": tuple(frames)}})
        assert not r[0]["max_success"] and r[0]["success"], index
        assert r[0]["mean_success"]  # The task average is within SR-Mean.
    # It needs SR-Obj-Max: one frame of the object 6 cm off fails both.
    p = poses()
    p[-1, 0, 0] = .06
    r = score(cfg, p, human=within)
    assert not r[0]["success"] and not r[0]["max_success"]
    # The thresholds come from the configuration; without a hand correspondence the rate is unavailable.
    stricter = {**cfg, "max_success": {**cfg["max_success"], "wrist_orientation_threshold_deg": 80.0}}
    assert not score(stricter, human=within)[0]["max_success"]
    r = score(cfg)
    assert r[0]["max_success"] is None and r[0]["metrics"]["max_success_rate_pct"]["status"] == "unavailable"
    assert value(score(cfg, complete=False, human=within), "max_success_rate_pct") == 0


def test_success_rules_are_validated(cfg):
    for change, message in ((lambda c: c.pop("success"), "Unknown or missing"),
                            (lambda c: c["max_success"].pop("fingertip_threshold_m"), "Unknown or missing"),
                            (lambda c: c["mean_success"].__setitem__("wrist_position_threshold_m", -1), "nonnegative"),
                            (lambda c: c["object_mean_success"].__setitem__("position_metric", "surface_mean"),
                             "object_mean_success.position_metric")):
        bad = copy.deepcopy(cfg)
        change(bad)
        with pytest.raises(ValueError, match=message):
            validate_config(bad)
