"""Participating hands affect task identity, not the archived source arrays."""

import numpy as np
from omegaconf import OmegaConf
import h2r_io
import pytest

from h2r_bench.preprocess.bundle import load_bundle
from h2r_bench.preprocess.pipeline import preprocess_human_demo

VERSION = "v0.4"  # Tests name one suite version explicitly.


@pytest.mark.parametrize('sides', [[], ['right', 'right'], ['both'], 'right'])
def test_invalid_task_hands_rejected_before_preprocessing(demo_config, sides):
    demo_config['task']['hand_sides'] = sides
    with pytest.raises(ValueError, match='task.hand_sides'):
        preprocess_human_demo(demo_config)


def test_task_identity_preserves_source_and_selected_window(prepared, demo_config):
    demo_config['task'] = {'hand_sides': ['right']}
    right = load_bundle(preprocess_human_demo(demo_config))
    assert right.manifest['input_key'] != prepared.manifest['input_key']
    # The reference holds participating hands only; the source archive keeps both.
    assert set(prepared.arrays) - set(right.arrays) == {n for n in prepared.arrays if n.startswith('left_')}
    for name, values in right.arrays.items():
        np.testing.assert_array_equal(values, prepared.arrays[name])
    with np.load(prepared.path / 'source_reference.npz') as both:
        with np.load(right.path / 'source_reference.npz') as source:
            assert set(source.files) == set(both.files) and 'left_mano_quat' in source.files
            for name in both.files:
                np.testing.assert_array_equal(source[name], both[name])
    selected = load_bundle(preprocess_human_demo(dict(demo_config, start=1, end=5)))
    assert selected.reference['task'] == selected.scene['recipe']['task'] == demo_config['task']
    assert selected.reference['source']['source_frame_range'] == [1, 5]
    assert 'left_vertices_m' not in selected.arrays and 'right_vertices_m' in selected.arrays


def test_robot_binding_requires_the_task_hands(prepared, demo_config, tmp_path):
    from suite_copies import by_task_suites
    from h2r_bench.robots.model import compose_config as robot_config, prepare_robot
    from h2r_bench.evaluation.task import prepare_task

    with by_task_suites(tmp_path / "suites"):  # A right-hand package needs a robot packaged by task.
        robots = {hands: prepare_robot(OmegaConf.to_container(robot_config(VERSION, [
            f'hands=[{hands}]', f'output_root={tmp_path / "robots"}',
        ]), resolve=True)) for hands in ('right', 'left,right')}
    demo_config['task'] = {'hand_sides': ['right']}
    right = preprocess_human_demo(demo_config)
    # A missing robot hand is rejected; an additional one (a robot packaged whole) is carried, unscored.
    output = tmp_path / 'rejected'
    with pytest.raises(ValueError, match='must include task.hand_sides'):
        prepare_task(prepared.path, robots['right'], output)
    assert not output.exists()
    whole = prepare_task(right, robots['left,right'], tmp_path / 'whole')
    task = h2r_io.load_task(whole)
    assert task.hand_sides == ('right',) and task.robot.hands == ('left', 'right')
    # Only the task's hand is measured: wrist frame, keypoints and finger regions.
    from h2r_bench.evaluation.specification import compose_config as metric_config, load_spec, prepare_spec
    _, spec = load_spec(prepare_spec(whole, tmp_path / 'spec', OmegaConf.to_container(metric_config().metrics, resolve=True)))
    assert list(spec['hands']) == ['right'] and list(spec['keypoints']['hands']) == ['right']
    assert {region['side'] for region in spec['contact']['regions']} == {'right'}
