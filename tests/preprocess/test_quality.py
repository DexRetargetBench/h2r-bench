"""Source audit, smoothing and output reliability of object motion."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from h2r_bench.preprocess.quality import OUTPUT_REASONS, REASONS, STATES, detect, detect_output, resample_quality
from h2r_bench.preprocess.smoothing import smooth


@pytest.fixture
def output(source_motion):
    def make(n=9, time=None):
        a = source_motion(n)
        a['time_s'] = np.arange(n)/30 if time is None else np.asarray(time)
        return a

    return make


@pytest.fixture
def check(processing_config):
    def make(a, cfg=None):
        return detect_output(a, ['cup'], processing_config['quality'] if cfg is None else cfg)

    return make


def test_spike_retained_not_smoothed_into_neighbors_or_lost_by_downsampling(processing_config, source_motion):
    cfg, data = processing_config, source_motion()
    data['part_pos_m'][29, 0, 0] = .2
    quality, _ = detect(data, ['cup'], cfg['quality'])
    assert quality['source_state'][29, 0] == STATES['unreliable']
    assert quality['source_reason'][29, 0] & REASONS['isolated_spike']
    out, dependencies, _ = smooth(data, ['cup'], quality, cfg['smoothing'])
    np.testing.assert_array_equal(out['part_pos_m'], data['part_pos_m'])
    mapped = resample_quality(quality, data['source_time_s'][::4], dependencies)
    assert mapped['output_interval_reason'][7, 0] != 0


def test_persistent_relocation_does_not_become_reliable_after_one_frame(processing_config, source_motion):
    cfg, data = processing_config, source_motion()
    data['part_pos_m'][20:, 0, 0] = .2
    q, _ = detect(data, ['cup'], cfg['quality'])
    assert (q['source_state'][20:, 0] == STATES['unknown']).all()
    processed, _, _ = smooth(data, ['cup'], q, cfg['smoothing'])
    np.testing.assert_allclose(processed['part_pos_m'], data['part_pos_m'], rtol=0, atol=1e-15)


def test_review_clears_only_its_interval_and_keeps_automatic_evidence(processing_config, source_motion):
    cfg, data = processing_config, source_motion()
    data['part_pos_m'][20:, 0, 0] = .2
    cfg['quality']['source_audit']['reviews'] = [{'channel': 'object:cup:translation', 'start_frame': 120,
        'end_frame': 161, 'state': 'reliable', 'reason': 'Only the later segment is verified.'}]
    q, _ = detect(data, ['cup'], cfg['quality'])
    assert q['automatic_state'][20:, 0].any() and not q['source_state'][20:, 0].any()
    assert q['source_edge_reason'][19, 0] and not q['source_edge_reason'][20:, 0].any()


def test_quaternion_signs_and_smooth_rotation_are_not_jumps(processing_config, source_motion):
    cfg, data = processing_config, source_motion()
    angles = np.arange(61)*2.
    data['part_quat_wxyz'][:, 0] = Rotation.from_euler('z', angles[:, None], degrees=True).as_quat(scalar_first=True)
    data['part_quat_wxyz'][::2] *= -1
    q, _ = detect(data, ['cup'], cfg['quality'])
    assert not q['source_state'][:, 1].any()
    processed, _, _ = smooth(data, ['cup'], q, cfg['smoothing'])
    np.testing.assert_allclose(np.linalg.norm(processed['part_quat_wxyz'], axis=-1), 1)
    np.testing.assert_allclose(Rotation.from_quat(processed['part_quat_wxyz'][30, 0], scalar_first=True).as_euler('xyz', degrees=True)[2], 60)


def test_zero_sigma_and_exact_source_hit_have_no_neighbor_dependency(processing_config, source_motion):
    cfg, data = processing_config, source_motion()
    cfg['smoothing']['enabled'] = False
    q, _ = detect(data, ['cup'], cfg['quality'])
    q['source_state'][1, 0] = STATES['unreliable']
    processed, deps, _ = smooth(data, ['cup'], q, cfg['smoothing'])
    for key in data:
        np.testing.assert_array_equal(processed[key], data[key])
    result = resample_quality(q, data['source_time_s'][[0, 4]], deps)
    assert result['output_state'][0, 0] == 0


def test_clock_roundoff_does_not_inherit_an_adjacent_bad_frame(processing_config, source_motion):
    cfg, data = processing_config, source_motion()
    cfg['smoothing']['enabled'] = False
    q, _ = detect(data, ['cup'], cfg['quality'])
    q['source_state'][4, 0] = STATES['suspect']
    _, deps, _ = smooth(data, ['cup'], q, cfg['smoothing'])
    t = data['source_time_s'][3]
    result = resample_quality(q, np.array([t-1e-14, t+1e-14]), deps)
    assert not result['output_state'][:, 0].any()
    np.testing.assert_array_equal(result['output_source_ranges'][:, 0], [[3, 4], [3, 4]])
    # A genuinely interpolated sample still depends on the neighboring bad frame.
    result = resample_quality(q, np.array([t+1/240]), deps)
    assert result['output_state'][0, 0] == STATES['suspect']


def test_hand_parameters_share_time_but_shape_is_not_filtered(processing_config, source_motion):
    cfg, data = processing_config, source_motion()
    data['left_mano_trans'][:, 0] = np.sin(np.arange(61)*.5)*.001
    q, _ = detect(data, ['cup'], cfg['quality'])
    out, _, _ = smooth(data, ['cup'], q, cfg['smoothing'])
    assert out['left_mano_trans'][:, 0].std() < data['left_mano_trans'][:, 0].std()
    np.testing.assert_array_equal(out['left_mano_shape'], data['left_mano_shape'])


def test_hand_spikes_do_not_enter_source_or_smoothing_quality(processing_config, source_motion):
    from h2r_bench.preprocess.processing import process
    cfg, data = processing_config, source_motion()
    data['left_mano_trans'][29, 0] = .3
    data['left_mano_quat'][::2, 15] = Rotation.from_euler('x', 20, degrees=True).as_quat(scalar_first=True)
    processed, quality, _, report = process({'object_geometry': {'part_order': ['cup']}}, data, cfg)
    assert report['channels'] == ['object:cup:translation', 'object:cup:rotation']
    assert not quality['source_reason'].any() and not quality['processed_reason'].any()
    assert all(c['channel'].startswith('object:') for c in report['smoothing']['channels'])
    # Processing still smooths the hand; only its diagnostics are removed.
    assert not np.array_equal(processed['left_mano_quat'], data['left_mano_quat'])


def test_derivative_warning_does_not_disable_smoothing(processing_config, source_motion):
    a, cfg = source_motion(), processing_config
    a['part_pos_m'][:, 0, 0] = (-1.)**np.arange(61)*.005
    q, _ = detect(a, ['cup'], cfg['quality'])
    assert q['source_state'][:, 0].any()
    processed, _, _ = smooth(a, ['cup'], q, cfg['smoothing'])
    assert processed['part_pos_m'][5:-5, 0, 0].std() < .001
    cfg['smoothing']['source_guard']['split_on_derivative_warning'] = True
    unchanged, _, _ = smooth(a, ['cup'], q, cfg['smoothing'])
    np.testing.assert_array_equal(unchanged['part_pos_m'], a['part_pos_m'])


def test_output_pose_and_velocity_layers_and_full_frame_mapping(output, check):
    a = output()
    a['part_pos_m'][:, 0, 0] = (-1.)**np.arange(9)*.002
    q, _ = check(a)
    assert q['pose_reliable'].shape == q['velocity_reliable'].shape == (9, 1)
    assert q['interval_velocity_reliable'].shape == (8, 1)
    assert q['frame_pose_reliable'].all()
    assert not q['frame_velocity_reliable'].any()
    np.testing.assert_allclose(q['position_residual_m'][1:-1, 0], .004)
    np.testing.assert_allclose(q['linear_velocity_residual_m_s'][1:-1, 0], .24)
    np.testing.assert_array_equal(q['pose_dependency_indices'][4], [3, 4, 5])
    np.testing.assert_array_equal(q['interval_velocity_dependency_indices'][4], [3, 4, 5, 6])
    np.testing.assert_array_equal(q['interval_velocity_dependency_indices'][[0, -1]], [[0, 1, 2, 3], [5, 6, 7, 8]])
    assert q['pose_prediction_mode'][0] == q['pose_prediction_mode'][-1] == 'one_sided'


def test_fast_uniform_motion_and_constant_world_angular_velocity(output, check):
    a = output()
    a['part_pos_m'][:, 0, 0] = 10*a['time_s']
    r0 = Rotation.from_euler('x', .4)
    a['part_quat_wxyz'][:, 0] = (Rotation.from_rotvec(a['time_s'][:, None]*[0, 0, 20])*r0).as_quat(scalar_first=True)
    a['part_quat_wxyz'][::2] *= -1
    q, _ = check(a)
    assert q['frame_pose_reliable'].all() and q['frame_velocity_reliable'].all()
    np.testing.assert_allclose(q['angular_velocity_rad_s'][:, 0], np.tile([0, 0, 20], (8, 1)), atol=1e-12)


def test_acceleration_and_jerk_identities_including_one_sided_coefficients(output, check):
    a = output(12)
    t, h = a['time_s'], 1/30
    a['part_pos_m'][:, 0, 0] = 3*t**3 + 2*t**2
    q, _ = check(a)
    v = np.diff(a['part_pos_m'][:, 0, 0])/h
    acc, jerk = np.diff(v)/h, np.diff(v, n=2)/h**2
    np.testing.assert_allclose(q['position_residual_m'][1:-1, 0], h*h/2*np.abs(acc), atol=1e-14)
    np.testing.assert_allclose(q['position_residual_m'][[0, -1], 0], h*h*np.abs(acc[[0, -1]]), atol=1e-14)
    np.testing.assert_allclose(q['linear_velocity_residual_m_s'][1:-1, 0], h*h/2*np.abs(jerk), atol=1e-13)
    np.testing.assert_allclose(q['linear_velocity_residual_m_s'][[0, -1], 0], h*h*np.abs(jerk[[0, -1]]), atol=1e-13)
    a['part_pos_m'][:, 0, 0] = 40*t*t
    q, _ = check(a)
    assert not q['pose_reliable'][:, 0].any()
    assert q['velocity_reliable'][:, 0].all()


def test_nonuniform_grid_uses_interval_midpoint_times(output, check):
    a = output(6, [0, .01, .03, .06, .1, .17])
    t = a['time_s']
    a['part_pos_m'][:, 0, 0] = 2*t*t
    q, _ = check(a)
    np.testing.assert_allclose(q['linear_velocity_residual_m_s'][:, 0], 0, atol=1e-13)
    np.testing.assert_allclose(q['interval_time_s'], (t[:-1]+t[1:])/2)
    # Linear extrapolation through times .01 and .03 predicts p(0)=-.0006.
    assert q['position_residual_m'][0, 0] == pytest.approx(.0006)


@pytest.mark.parametrize('n', [1, 3, 4])
def test_short_sequences_keep_both_full_frame_views(n, output, check):
    q, _ = check(output(n))
    assert q['frame_pose_reliable'].shape == q['frame_velocity_reliable'].shape == (n,)
    assert q['frame_pose_reliable'].all() == (n >= 3)
    assert q['frame_velocity_reliable'].all() == (n >= 4)
    if n < 3:
        assert np.isnan(q['position_residual_m']).all()
        assert (q['pose_reason'] & OUTPUT_REASONS['insufficient_samples']).all()


def test_invalid_data_only_affect_numeric_dependencies_not_recursive_labels(output, check):
    a = output(12)
    a['part_quat_wxyz'][5, 0] = [2, 0, 0, 0]
    q, _ = check(a)
    np.testing.assert_array_equal(np.flatnonzero(~q['pose_reliable'][:, 0]), [4, 5, 6])
    np.testing.assert_array_equal(np.flatnonzero(~q['interval_velocity_reliable'][:, 0]), [3, 4, 5, 6])
    np.testing.assert_array_equal(np.flatnonzero(~q['velocity_reliable'][:, 0]), [3, 4, 5, 6, 7])
    assert np.isnan(q['orientation_residual_rad'][4:7, 0]).all()
    assert q['pose_reliable'][3, 0]  # Invalid neighboring label is not itself a dependency.
    a = output(12)
    a['time_s'][5] = a['time_s'][4]
    q, _ = check(a)
    assert not q['pose_metrics_valid'][5].any()
    assert q['pose_metrics_valid'][9].all()


def test_exact_threshold_passes_and_entity_override_yields_to_runtime_default(processing_config, output, check):
    a = output()
    a['part_pos_m'][4, 0, 0] = .01
    cfg = processing_config['quality']
    assert check(a, cfg)[0]['pose_reliable'][4, 0]
    a['part_pos_m'][4, 0, 0] = np.nextafter(.01, np.inf)
    assert not check(a, cfg)[0]['pose_reliable'][4, 0]
    cfg['output']['overrides'] = {'object:cup': {'pose': {'max_position_residual_m': .02}}}
    q, report = check(a, cfg)
    assert q['pose_reliable'][4, 0]
    assert report['thresholds']['object:cup']['pose']['max_position_residual_m'] == .02
    # An explicit runtime default takes precedence over the authored entity value.
    cfg['output']['pose']['max_position_residual_m'] = .005
    history = {
        'quality.output.pose.max_position_residual_m': [{'layer': 'runtime_override', 'value': .005}],
        'quality.output.overrides.object:cup.pose.max_position_residual_m': [{'layer': 'sequence', 'value': .02}]}
    _, r = detect_output(a, ['cup'], cfg, history)
    assert r['thresholds']['object:cup']['pose']['max_position_residual_m'] == .005
    assert r['threshold_sources']['object:cup']['max_position_residual_m']['history'][-1]['layer'] == 'runtime_override'


def test_unknown_overrides_and_invalid_thresholds_fail(processing_config, output, check):
    cfg = processing_config['quality']
    cfg['output']['overrides'] = {'object:missing': {'pose': {'max_position_residual_m': .02}}}
    with pytest.raises(ValueError, match='entity IDs'):
        check(output(), cfg)
    cfg['output']['overrides'] = {}
    for value in [0, np.nan]:
        cfg['output']['velocity']['max_angular_residual_rad_s'] = value
        with pytest.raises(ValueError, match='quality.output'):
            check(output(), cfg)
