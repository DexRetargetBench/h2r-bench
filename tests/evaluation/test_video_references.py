"""Reference identity, independent FK and dynamic mesh rendering at the physical clock."""

import json
import os

import numpy as np
import pytest

from h2r_bench.evaluation.recording import Recording
from h2r_bench.evaluation.visualization.robot_reference import RobotReference
from h2r_bench.evaluation.visualization.video_scene import VideoScene
from h2r_io.files import sha256, write_json


@pytest.fixture
def robot_reference(recording_paths, tmp_path):
    recording = Recording(*recording_paths)
    task = recording.task
    directory = tmp_path / 'robot'
    directory.mkdir()
    np.savez(directory / 'reference.npz', timestamps=[0., .1], q=[[.2, .4], [.6, .8]], valid=[True, True])
    write_json(directory / 'manifest.json', {
        'format': 'h2r-robot-reference-v2', 'frame': 'benchmark_world',
        'task': {'demo_id': task['demo_id'], 'robot_id': task['robot_id']},
        'trajectory': {'path': 'reference.npz', 'sha256': sha256(directory / 'reference.npz')},
        'timestamps': 'timestamps',
        'components': {'right_hand': {'joint_names': ['hand_x', 'hand_z'], 'joint_units': ['m', 'm'],
                                      'q': 'q', 'validity': 'valid'}},
        'provenance': {'method': 'fixture'}})
    return recording, directory / 'manifest.json'


@pytest.mark.parametrize('command', ['evaluate', 'render'])
def test_cli_rejects_appearance_name_that_disagrees_with_group(tmp_path, monkeypatch, command):
    from h2r_bench.evaluation import cli, server
    from h2r_bench.evaluation.visualization import video_cli

    monkeypatch.setenv('HYDRA_FULL_ERROR', '1')
    monkeypatch.setattr(server, 'serve', lambda *a, **kw: pytest.fail('Evaluation started'))
    monkeypatch.setattr(video_cli, 'export', lambda *a: pytest.fail('Rendering started'))
    entry = cli.main if command == 'evaluate' else video_cli.main
    arguments = (['task=task', f'socket={tmp_path / "s"}', f'output={tmp_path / "run"}']
                 if command == 'evaluate' else ['run=run'])
    with pytest.raises(ValueError, match='Select video/appearance='):
        entry([*arguments, 'video.appearance.name=diagnostic'])


def test_robot_reference_named_sampling_and_source_identity(robot_reference):
    recording, path = robot_reference
    ref = RobotReference(path, recording.task, ['right'])
    np.testing.assert_allclose(ref.sample(.05), [.6, .4])  # task order is Z, X
    with pytest.raises(ValueError, match='extrapolate'):
        ref.sample(.101)
    recording.task['demo_id'] = 'another-demo'
    with pytest.raises(ValueError, match='differs'):
        RobotReference(path, recording.task, ['right'])


@pytest.mark.parametrize('change', ['hash', 'units', 'time', 'validity'])
def test_robot_reference_rejects_mismatched_data(robot_reference, change):
    recording, path = robot_reference
    value = json.loads(path.read_text())
    if change == 'hash':
        value['trajectory']['sha256'] = 'changed'
    elif change == 'units':
        value['components']['right_hand']['joint_units'][0] = 'rad'
    else:
        np.savez(path.parent / 'reference.npz', timestamps=[0., .05 if change == 'time' else .1],
                 q=[[.2, .4], [.6, .8]], valid=[True, False if change == 'validity' else True])
        value['trajectory']['sha256'] = sha256(path.parent / 'reference.npz')
    write_json(path, value)
    with pytest.raises(ValueError):
        RobotReference(path, recording.task, ['right']).sample(.05)


def test_robot_overlay_fk_is_independent_of_actual_state(robot_reference, monkeypatch):
    mujoco = pytest.importorskip('mujoco')
    recording, path = robot_reference

    def forbidden(*args):
        pytest.fail('References must not advance physics')

    monkeypatch.setattr(mujoco, 'mj_step', forbidden)
    monkeypatch.setattr(mujoco, 'mj_forward', forbidden)
    scene = VideoScene(recording, {'references': {'human_hand': {'enabled': False}, 'robot_hand': {
        'enabled': True, 'path': str(path), 'sides': ['right']}}})
    arrays, _, _ = recording.load_seed(11)
    scene.update(arrays, 1)
    before = scene.data.qpos.copy()
    scene.overlays.update(None, .05)
    np.testing.assert_array_equal(scene.data.qpos, before)
    np.testing.assert_allclose(scene.overlays.robot_data.body('hand').xpos, [2.4, 0, .6])
    assert scene.overlays.robot_geoms


@pytest.mark.parametrize('change', ['missing_path', 'side'])
def test_robot_reference_preflight_precedes_physics(robot_reference, tmp_path, monkeypatch, change):
    from h2r_bench.evaluation import server

    recording, path = robot_reference
    cfg = {'references': {'robot_hand': {'enabled': True, 'path': str(path), 'sides': ['right']}}}
    if change == 'missing_path':
        cfg['references']['robot_hand']['path'] = None
    else:
        cfg['references']['robot_hand']['sides'] = ['left']
    monkeypatch.setattr(server, 'load_task', lambda path, **_: (path, recording.task))
    monkeypatch.setattr(server, 'Episodes', lambda *a, **kw: pytest.fail('Physics started before reference validation'))
    with pytest.raises(ValueError):
        server.serve(tmp_path, 'mujoco', [0], tmp_path / 'new-evaluation', tmp_path / 's', video_config=cfg)
    assert not (tmp_path / 'new-evaluation').exists()
    assert not (tmp_path / 's').exists()


def test_disabled_video_skips_reference_preflight(robot_reference, tmp_path, monkeypatch):
    from h2r_bench.evaluation import server

    recording, _ = robot_reference
    monkeypatch.setattr(server, 'load_task', lambda path, **_: (path, recording.task))

    def reached(*args, **kwargs):
        raise RuntimeError('Reached physics')

    monkeypatch.setattr(server, 'Episodes', reached)
    with pytest.raises(RuntimeError, match='Reached physics'):
        server.serve(tmp_path, 'mujoco', [0], tmp_path / 'run', tmp_path / 's', video_config={
            'enabled': False, 'references': {'robot_hand': {'enabled': True, 'path': None}}})


@pytest.mark.skipif(os.environ.get('MUJOCO_GL') not in ('egl', 'osmesa'), reason='Requires headless GL')
def test_deforming_human_mesh_moves_on_screen_without_reframing(recording_paths):
    mujoco = pytest.importorskip('mujoco')
    recording = Recording(*recording_paths)
    vertices = np.array([[-.1,-.1,0], [.1,-.1,0], [0,.1,0], [0,0,.2]])
    faces = np.array([[0,2,1], [0,1,3], [0,3,2], [1,2,3]])
    first, last = vertices + [-.3,0,.2], vertices * [1.7,1,1] + [.3,0,.2]
    recording.reference['right_vertices_m'] = np.stack([first, last])
    recording.reference['right_faces'] = faces
    settings = {'width': 320, 'height': 240, 'camera': {'lookat': [0,0,0], 'distance': 2,
                'elevation': -90, 'azimuth': 90}, 'references': {'object': {'enabled': False},
                'human_hand': {'enabled': False}, 'robot_hand': {'enabled': False}}}
    baseline = VideoScene(recording, settings)
    settings['references']['human_hand'] = {'enabled': True, 'sides': ['right'], 'rgba': [.1,.3,1,.5]}
    scene = VideoScene(recording, settings)
    assert scene.camera_config == baseline.camera_config
    arrays, _, _ = recording.load_seed(11)
    masks = []
    with mujoco.Renderer(scene.model, height=240, width=320) as renderer:
        for index, expected in [(0, first), (2, last)]:
            pixels = scene.render(renderer, arrays, index).astype(float)
            masks.append((pixels[:,:,2] > pixels[:,:,0] + 20) & (pixels[:,:,2] > pixels[:,:,1] + 10))
            hand = scene.overlays.hands['right']
            np.testing.assert_allclose(hand['vertices'] @ hand['rotation'].T + hand['position'], expected, atol=1e-6)
            np.testing.assert_allclose(np.linalg.norm(hand['normals'], axis=1), 1, atol=1e-6)
    assert masks[0].sum() > 20 and masks[1].sum() > 20
    assert np.where(masks[1])[1].mean() > np.where(masks[0])[1].mean() + 30
    assert masks[1].sum() > masks[0].sum() * 1.3  # The surface deforms as well as translating.
