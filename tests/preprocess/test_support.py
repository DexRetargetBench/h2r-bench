import numpy as np
import pytest

trimesh = pytest.importorskip("trimesh")

from h2r_bench.preprocess.support import retain_endpoint_supports, surface_gaps


@pytest.fixture
def scene(source_motion):
    """A cup resting on a fixed, excluded platform throughout 61 frames."""
    a = source_motion()
    a['time_s'] = np.arange(61)/30
    a['part_pos_m'] = np.zeros((61, 2, 3))
    a['part_pos_m'][:, 0, 2] = .125
    a['part_quat_wxyz'] = np.tile([1., 0, 0, 0], (61, 2, 1))
    meshes = {'cup': trimesh.creation.box([.05]*3), 'platform': trimesh.creation.box([.2]*3)}
    profile = {'bodies': {'cup': {'source_id': 'cup'}}, 'roots': ['cup'], 'joints': {},
               'scoring_parts': ['cup'], 'excluded_source_ids': ['platform']}
    return a, meshes, profile


def test_surface_rays_do_not_fill_an_opening():
    left = trimesh.creation.box([.02, .1, .01]); left.apply_translation([-.04, 0, 0])
    right = trimesh.creation.box([.02, .1, .01]); right.apply_translation([.04, 0, 0])
    mesh = trimesh.util.concatenate([left, right])
    gaps = surface_gaps(np.array([[0, 0, .006], [-.04, 0, .006]]), mesh.triangles, .7, .002)
    assert np.isinf(gaps[0])
    np.testing.assert_allclose(gaps[1], .001)


def test_endpoints_share_one_fixed_original_and_keep_terminal_support(processing_config, scene):
    a, meshes, profile = scene
    cfg = processing_config['support']
    report, fixed = retain_endpoint_supports(a, ['cup', 'platform'], meshes, cfg, profile, {})
    assert len(fixed['fixed_bodies']) == 1 and not report['unresolved']
    assert report['fixed_objects'][0]['endpoint_frames'] == [0, 60]
    assert report['fixed_objects'][0]['freeze_frame_idx'] == 0
    assert len(report['endpoint_checks']) == 2
    a['part_pos_m'][0, 0, 2] += .1
    report, fixed = retain_endpoint_supports(a, ['cup', 'platform'], meshes, cfg, profile, {})
    assert len(fixed['fixed_bodies']) == 1
    assert report['fixed_objects'][0]['freeze_frame_idx'] == 60
    assert report['fixed_objects'][0]['endpoint_frames'] == [60]


def test_moving_endpoint_support_is_not_duplicated_to_pass(processing_config, scene):
    a, meshes, profile = scene
    a['part_pos_m'][-1, :, 0] += .3
    report, fixed = retain_endpoint_supports(a, ['cup', 'platform'], meshes, processing_config['support'], profile, {})
    assert len(fixed['fixed_bodies']) == 1
    assert any('poses disagree' in r['reason'] for r in report['unresolved'])
    assert any(not r['passed'] for r in report['endpoint_checks'])


def test_distinct_endpoint_supports_are_retained_in_one_scene(processing_config, scene):
    a, meshes, profile = scene
    a['part_pos_m'] = np.concatenate([a['part_pos_m'], a['part_pos_m'][:, 1:2].copy()], axis=1)
    a['part_quat_wxyz'] = np.tile([1., 0, 0, 0], (61, 3, 1))
    a['part_pos_m'][:, 2, 0] = .4
    a['part_pos_m'][-1, 0, 0] = .4
    meshes['other'] = meshes['platform'].copy()
    profile['excluded_source_ids'].append('other')
    report, fixed = retain_endpoint_supports(
        a, ['cup', 'platform', 'other'], meshes, processing_config['support'], profile, {})
    assert len(fixed['fixed_bodies']) == 2 and not report['unresolved']
    assert {r['source_id']: r['freeze_frame_idx'] for r in report['fixed_objects']} == {'platform': 0, 'other': 60}


def test_configured_detection_keeps_no_source_object_as_background(processing_config, scene):
    a, meshes, profile = scene
    cfg = {**processing_config['support'], 'detection': 'configured'}
    report, kept = retain_endpoint_supports(a, ['cup', 'platform'], meshes, cfg, profile, {})
    assert not report['candidates'] and not report['unresolved'] and not kept['fixed_bodies']
    assert kept['excluded_source_ids'] == ['platform']
