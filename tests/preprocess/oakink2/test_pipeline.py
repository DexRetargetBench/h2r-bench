import json
import pickle

import numpy as np
from omegaconf import OmegaConf
import pytest

from h2r_bench.preprocess.bundle import load_bundle
from h2r_bench.preprocess.config import compose_config
from h2r_bench.preprocess.pipeline import preprocess_human_demo
from h2r_bench.preprocess.quaternion import FIELDS, validate_reference

VERSION = "v0.1"  # Tests name one suite version explicitly.


def sealed(bundle, name):
    """A sealed JSON report of the bundle, such as its readiness or diagnostics."""
    return json.loads((bundle.path / f'{name}.json').read_text())


@pytest.fixture
def oak_config(oak_source, demo_config):
    import trimesh
    root, _, _ = oak_source
    for name in ("target", "context"):
        folder = root / "object_repair/align_ds" / name
        folder.mkdir(parents=True)
        trimesh.creation.box(extents=[.05,.05,.05]).export(folder/'model.obj')

    c = OmegaConf.to_container(compose_config(VERSION, [
        '+oakink2/sequences@_global_=source',
        'seq_key=scene/seq', f'input.oakink2_root={root}',
        f'input.mano_root={demo_config["input"]["mano_root"]}',
        f'output_root={root.parent / "output"}', f'collision_cache={root.parent / "collision"}']),resolve=True)
    c['reference_only'] = False
    c['scene']['table']['height_m'] = 0
    c['physical'] = {'bodies':{n:{'source_id':n,'mass_kg':.1,'com_m':[0,0,0],
        'inertia_kg_m2':np.diag([.001]*3).tolist(),'provenance':'benchmark_nominal','basis':'test box'}
        for n in ('target','context')}, 'roots':['target','context'], 'joints':{},
        'scoring_parts':['target'], 'validation':{'max_fk_position_m':1e-6,'max_fk_rotation_deg':1e-5,
                                                'max_table_penetration_m':.02}}
    return c


@pytest.fixture
def robot(tmp_path):
    from h2r_bench.robots.model import compose_config as robot_config, prepare_robot
    return prepare_robot(OmegaConf.to_container(robot_config(VERSION, [f'output_root={tmp_path / "robots"}']), resolve=True))


def hinge_profile(oak_config, **values):
    profile = oak_config['physical']
    profile['roots'] = ['context']
    profile['joints'] = {'hinge': {'type': 'hinge', 'parent': 'context', 'child': 'target',
        'axis': [0, 0, 1], 'origin_m': [0, 0, 0], 'rest_pos_m': [.2, 0, 0],
        'rest_quat_wxyz': [1, 0, 0, 0], 'limits_rad': [-1, 1], 'damping': .01,
        'friction': 0., 'armature': 0., 'solimpfriction': None, **values}}
    return profile


def test_rigid_assembly_merges_geometry_inertia_and_reference(oak_config):
    import mujoco
    import trimesh

    oak_config['physical']['rigid_assemblies'] = {'target': {
        'parts': ['context'], 'freeze_source_frame': 17, 'basis': 'Freeze two boxes'}}
    bundle = load_bundle(preprocess_human_demo(oak_config))
    model = mujoco.MjModel.from_xml_path(str(bundle.path / 'scene.xml'))
    assert model.nq == 7 and model.nv == 6
    assert bundle.reference['object_geometry']['part_order'] == ['target']
    assert bundle.reference['source']['object_selection']['merged_source_ids'] == {'target': ['context']}
    part = bundle.scene['parts']['target']
    assert part['mass_kg'] == pytest.approx(.2)
    np.testing.assert_allclose(part['com_m'], [-.1, 0, 0], atol=1e-12)
    np.testing.assert_allclose(part['inertia_kg_m2'], np.diag([.002, .004, .004]), atol=1e-12)
    visual = trimesh.load_mesh(bundle.path / bundle.scene['resources']['target']['visual'], process=False)
    np.testing.assert_allclose(visual.bounds, [[-.225, -.025, -.025], [.025, .025, .025]], atol=1e-8)
    collisions = bundle.scene['resources']['target']['collision']
    assert len(collisions) == 2
    combined = trimesh.util.concatenate([trimesh.load_mesh(bundle.path / p, process=False) for p in collisions])
    np.testing.assert_allclose(combined.bounds, visual.bounds, atol=1e-6)
    with np.load(bundle.path / 'source_reference.npz') as source:
        assert source['part_pos_m'].shape[1] == 2
    assert bundle.arrays['part_pos_m'].shape[1] == 1
    assert not any(name.startswith('joint_') for name in bundle.arrays)


def test_native_capsule_survives_bundle_and_robot_assembly(oak_config, robot, tmp_path):
    import mujoco
    from h2r_bench.evaluation.task import prepare_task

    scale = 1.5
    oak_config['object_scales'] = {'target': scale}
    before = load_bundle(preprocess_human_demo(oak_config))
    # Use a nonzero local translation/rotation to expose dropped primitive transforms.
    capsule = {'type': 'capsule', 'radius_m': .0033, 'half_length_m': .0926,
               'pos_m': [.001, -.002, .003], 'quat_wxyz': [0., 1., 0., 0.],
               'basis': 'Authored test collider'}
    oak_config['physical']['bodies']['target']['collision_primitive'] = capsule
    after = load_bundle(preprocess_human_demo(oak_config))
    assert before.scene['compiled']['parts'] == after.scene['compiled']['parts']
    assert after.scene['resources']['target']['collision'] == []
    assert after.scene['resources']['context'] == before.scene['resources']['context']
    task_path = prepare_task(after.path, robot, tmp_path / 'task')
    for path in (after.path / 'scene.xml', task_path / 'scene.xml'):
        model = mujoco.MjModel.from_xml_path(str(path))
        geom = model.geom('target_collision_0')
        assert geom.type[0] == mujoco.mjtGeom.mjGEOM_CAPSULE
        np.testing.assert_allclose(geom.size[:2], np.array([.0033, .0926]) * scale)
        np.testing.assert_allclose(geom.pos, np.array(capsule['pos_m']) * scale)
        np.testing.assert_allclose(geom.quat, capsule['quat_wxyz'])


def test_appearance_changes_bundle_identity_but_not_physics_or_motion(oak_config):
    before = load_bundle(preprocess_human_demo(oak_config))
    oak_config['appearance'] = {'target': {'rgba': [.8, .9, .95, .4], 'basis': 'Authored glass'}}
    after = load_bundle(preprocess_human_demo(oak_config))
    assert before.manifest['demo_id'] != after.manifest['demo_id']
    assert before.scene['compiled'] == after.scene['compiled']
    for key in before.arrays:
        np.testing.assert_array_equal(before.arrays[key], after.arrays[key])
    info = json.loads((after.path / 'meshes/target_visual.appearance.json').read_text())
    assert info['display_material']['rgba'] == [.8, .9, .95, .4]
    oak_config['appearance']['misspelled_source'] = oak_config['appearance']['target']
    with pytest.raises(ValueError, match='retained source objects'):
        preprocess_human_demo(oak_config)


def test_source_only_has_no_fake_physics(oak_config):
    from h2r_bench.evaluation.task import prepare_task

    oak_config['reference_only'] = True
    bundle = load_bundle(preprocess_human_demo(oak_config))
    assert bundle.manifest['format'] == 'h2r-source-reference-v1' and bundle.scene == {}
    assert not (bundle.path/'scene.xml').exists()
    assert {p.name for p in bundle.path.glob('meshes/*.obj')} == {'target_visual.obj','context_visual.obj'}
    with pytest.raises(ValueError, match="source-only package"):
        prepare_task(bundle.path, bundle.path, bundle.path.parent / "task")


def test_quaternion_output_keeps_raw_signs_in_audit(oak_config, monkeypatch):
    from h2r_bench.preprocess.oakink2 import dataset

    read = dataset.read_sequence
    original = {}

    def signed_source(*args, **kwargs):
        reference, arrays = read(*args, **kwargs)
        for name in FIELDS:
            if name in arrays:
                arrays[name][4:] *= -1
                original[name] = arrays[name].copy()
        return reference, arrays

    monkeypatch.setattr(dataset, "read_sequence", signed_source)
    oak_config["reference_only"] = True
    bundle = load_bundle(preprocess_human_demo(oak_config))
    validate_reference(bundle.reference, bundle.arrays)
    with np.load(bundle.path / "source_reference.npz") as raw:
        for name, expected in original.items():
            np.testing.assert_array_equal(raw[name], expected)


def test_cropped_scene_starts_at_subtask_and_checks_final_output_frames(oak_config):
    import mujoco

    oak_config.update(start=3, end=9)
    bundle = load_bundle(preprocess_human_demo(oak_config))
    model = mujoco.MjModel.from_xml_path(str(bundle.path / 'scene.xml'))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key('reference_initial').id)
    mujoco.mj_forward(model, data)
    for i, name in enumerate(bundle.reference['object_geometry']['part_order']):
        np.testing.assert_allclose(data.body(f'object_{name}').xpos, bundle.arrays['part_pos_m'][0, i])
        np.testing.assert_allclose(data.body(f'object_{name}').xquat, bundle.arrays['part_quat_wxyz'][0, i])
    assert bundle.reference['source']['source_frame_range'] == [3, 9]
    diagnostics = sealed(bundle, 'diagnostics')
    assert diagnostics['validation']['frames_checked'] == 2
    assert diagnostics['raw_validation']['frames_checked'] == 6


def test_multiple_free_roots_start_at_the_first_frame_and_only_target_is_scored(oak_config, robot, tmp_path):
    from h2r_bench.evaluation.task import prepare_task, load_task
    from h2r_bench.evaluation.specification import compose_config as metric_config, prepare_spec, load_spec

    # This fixture moves at 1 m/s up to each window boundary; keep its original endpoint.
    oak_config['smoothing']['enabled'] = False
    bundle = load_bundle(preprocess_human_demo(oak_config))
    assert set(bundle.scene['compiled']['roots']) == {'target', 'context'}
    assert bundle.scene['compiled']['joints'] == {}
    path = prepare_task(bundle.path, robot, tmp_path / 'task')
    _, task = load_task(path)
    assert set(task['object']['parts']) == {'target', 'context'}
    for i, name in enumerate(bundle.reference['object_geometry']['part_order']):
        np.testing.assert_allclose(task['initialization']['object_roots'][name], np.r_[
            bundle.arrays['part_pos_m'][0, i], bundle.arrays['part_quat_wxyz'][0, i]])
    specpath = prepare_spec(path, tmp_path / 'spec', OmegaConf.to_container(metric_config(), resolve=True)['metrics'])
    _, spec = load_spec(specpath)
    assert spec['parts'] == ['target'] and spec['joint_names'] == []
    with np.load(specpath / 'grid_reference.npz') as data:
        assert data['poses'].shape[1] == 1
        assert data['joints'].shape == (3, 0)


def test_hinge_binding_preserves_raw_targets_and_rejects_inconsistent_motion(oak_config, oak_source):
    from h2r_bench.preprocess.oakink2.dataset import read_sequence
    from h2r_bench.preprocess.binding import bind_physics
    from h2r_bench.preprocess.scene import validate_structure

    ref, a = read_sequence(oak_source[0], 'scene/seq')
    profile = hinge_profile(oak_config)
    validate_structure(profile)
    _, out, _ = bind_physics(ref, a, profile)
    np.testing.assert_array_equal(out['part_pos_m'], a['part_pos_m'])
    np.testing.assert_allclose(out['joint_hinge_rad'], 0)
    a['part_pos_m'][1, 0, 0] += .1
    with pytest.raises(ValueError, match='FK tolerances'):
        bind_physics(ref, a, profile)
    profile['joints']['hinge']['parent'] = 'target'
    with pytest.raises(ValueError, match='cyclic'):
        validate_structure(profile)


def test_passive_spring_survives_bundle_and_robot_assembly(oak_config, robot, tmp_path):
    import mujoco
    from h2r_bench.evaluation.task import prepare_task

    oak_config['smoothing']['enabled'] = False  # A jointed reference is ready for a task only unfiltered.
    profile = hinge_profile(oak_config, damping=.04, friction=.0005, armature=.25)
    before = load_bundle(preprocess_human_demo(oak_config))
    profile['joints']['hinge'].update(stiffness=3., springref_rad=-.067)
    after = load_bundle(preprocess_human_demo(oak_config))
    assert 'stiffness' not in before.scene['compiled']['joints']['hinge']
    for key in before.arrays:
        np.testing.assert_array_equal(before.arrays[key], after.arrays[key])
    for name, bundle in [('without-spring', before), ('with-spring', after)]:
        path = prepare_task(bundle.path, robot, tmp_path / name)
        model = mujoco.MjModel.from_xml_path(str(path / 'scene.xml'))
        joint = model.joint('object_hinge')
        assert model.dof_armature[int(joint.dofadr[0])] == .25
        assert joint.stiffness[0] == (3. if name == 'with-spring' else 0.)
        assert model.qpos_spring[int(joint.qposadr[0])] == (-.067 if name == 'with-spring' else 0.)


@pytest.mark.parametrize('excluded', [[], ['target', 'context']])
def test_object_selection_cannot_silently_drop_or_duplicate_sources(oak_config, excluded):
    profile = oak_config['physical']
    profile['bodies'].pop('context')
    profile['roots'] = ['target']
    profile['excluded_source_ids'] = excluded
    with pytest.raises(ValueError, match='explicitly excluded'):
        preprocess_human_demo(oak_config)


def test_explicit_object_selection_filters_scene_and_reference_but_keeps_hands(oak_config):
    import mujoco

    profile = oak_config['physical']
    profile['bodies'].pop('context')
    profile['roots'] = ['target']
    profile['excluded_source_ids'] = ['context']
    bundle = load_bundle(preprocess_human_demo(oak_config))
    assert bundle.reference['source']['object_selection'] == {
        'source_ids': ['target', 'context'], 'retained_source_ids': ['target'],
        'excluded_source_ids': ['context'], 'interaction_source_ids': ['target'],
        'environment_source_ids': []}
    assert set(bundle.scene['resources']) == {'target'}
    assert bundle.arrays['part_pos_m'].shape == (3, 1, 3)
    assert all(f'{side}_vertices_m' in bundle.arrays for side in ('left', 'right'))
    model = mujoco.MjModel.from_xml_path(str(bundle.path / 'scene.xml'))
    assert model.nbody == 2  # World and the retained body.


def test_discarded_source_spike_does_not_block_final_reference(oak_config, oak_source):
    _, path, raw = oak_source
    raw['obj_transf']['target'][22][0, 3] += .2
    path.write_bytes(pickle.dumps(raw))
    oak_config['smoothing']['enabled'] = False
    bundle = load_bundle(preprocess_human_demo(oak_config))
    with np.load(bundle.path / 'source_reference.npz') as src:
        assert len(src['source_frame']) == 9
        assert src['part_pos_m'][5, 0, 0] == pytest.approx(.3)
    with np.load(bundle.path / 'quality.npz') as q:
        assert q['source_state'][5, 0] > 0
        assert q['source_interval_events'].any()
        assert q['pose_reliable'].all()
    assert sealed(bundle, 'readiness')['ready']


def test_reviewed_raw_data_keeps_processing_anomalies_as_warnings(oak_config, monkeypatch):
    from h2r_bench.preprocess import processing
    original = processing.smooth

    def faulty_processing(*args):
        values, dependencies, report = original(*args)
        values['part_pos_m'][4, 0, 0] += .2
        return values, dependencies, report

    monkeypatch.setattr(processing, 'smooth', faulty_processing)
    oak_config['smoothing']['enabled'] = False
    oak_config['quality']['source_audit']['reviews'] = [{'channel': 'object:target:translation', 'start_frame': 17,
        'end_frame': 26, 'state': 'reliable', 'reason': 'Raw source has been inspected.'}]
    bundle = load_bundle(preprocess_human_demo(oak_config))
    readiness = sealed(bundle, 'readiness')
    assert readiness['ready']
    assert 'unreliable_required_pose:object:target' in readiness['warnings']
    with np.load(bundle.path / 'quality.npz') as quality:
        assert not quality['pose_reliable'].all()


def test_authored_support_is_compiled_and_source_replacement_is_traceable(oak_config):
    p = oak_config['physical']
    p['bodies'].pop('context')
    p['roots'] = ['target']
    oak_config['support']['replacements'] = {'context': ['shelf']}
    oak_config['support']['decisions'] = [{'supported_source_id': 'target', 'supporting_source_id': 'context',
        'action': 'replace', 'reason': 'Synthetic support proxy mapping.'}]
    oak_config['scene']['supports'] = {'shelf': {'pos_m': [0, 0, -.2], 'quat_wxyz': [1,0,0,0],
                                                'size_m': [.1,.2,.02], 'basis': 'Synthetic finite support.'}}
    bundle = load_bundle(preprocess_human_demo(oak_config))
    assert 'support_shelf' in bundle.scene['compiled']['geoms']
    assert bundle.reference['source']['object_selection']['replaced_source_ids'] == {'context': ['shelf']}
    assert 'unresolved_support' in sealed(bundle, 'readiness')['reasons']  # The fixture's context moves.


def test_scaled_fixed_original_support_compiles_and_survives_task_preparation(oak_config, oak_source, robot, tmp_path):
    import mujoco
    import trimesh
    import h2r_io
    from h2r_bench.evaluation.task import prepare_task, load_task

    root, path, raw = oak_source
    for obj, transforms in raw['obj_transf'].items():
        for transform in transforms.values():
            transform[:3, 3] = [0, .125 if obj == 'target' else 0, 0]
    path.write_bytes(pickle.dumps(raw))
    trimesh.creation.box([.1]*3).export(root/'object_repair/align_ds/context/model.obj')
    oak_config['object_scales'] = {'context': 2.}
    oak_config['collision_check']['enabled'] = True
    oak_config['scene']['table']['height_m'] = -.101
    oak_config['physical']['bodies'].pop('context')
    oak_config['physical']['roots'] = ['target']
    oak_config['physical']['excluded_source_ids'] = ['context']
    bundle = load_bundle(preprocess_human_demo(oak_config))
    assert sealed(bundle, 'readiness')['ready']
    (name, fixed), = ((n, e) for n, e in bundle.scene['environment'].items() if e['source_id'] is not None)
    assert fixed['source_id'] == 'context'
    assert bundle.reference['object_geometry']['part_order'] == ['target']
    model = mujoco.MjModel.from_xml_path(str(bundle.path/'scene.xml'))
    assert model.body(f'object_{name}').jntnum[0] == 0
    assert model.nq == 7
    assert set(sealed(bundle, 'quality')['entity_ids']) == {'object:target', 'object:context'}
    task_path = prepare_task(bundle.path, robot, tmp_path/'fixed-task')
    _, task = load_task(task_path)
    demo = h2r_io.load_task(task_path).demo  # The standalone task holds the reference and its processing reports.
    assert demo.path == task_path/'demo' and task['demo'] == str(demo.path)
    assert task['collision_backends'] == ['mujoco', 'mjwarp']
    assert set(task['object']['roots']) == set(task['object']['parts']) == {'target'}
    assert task['environment'][name] == fixed
    assert (demo.path/'collisions.npz').exists()


def test_output_pose_failure_still_completes_collision_queries(oak_config, oak_source, robot, tmp_path):
    """A pose failure that blocks admission does not cut the collision queries short."""
    from h2r_bench.evaluation.task import prepare_task

    _, path, raw = oak_source
    raw['obj_transf']['target'][21][0, 3] += .2  # A retained output sample.
    path.write_bytes(pickle.dumps(raw))
    oak_config['smoothing']['enabled'] = False
    oak_config['collision_check']['enabled'] = True
    oak_config['quality']['admission']['require_reliable_pose'] = True
    bundle = load_bundle(preprocess_human_demo(oak_config))
    readiness = sealed(bundle, 'readiness')
    assert not readiness['ready']
    assert 'unreliable_required_pose:object:target' in readiness['reasons']
    with np.load(bundle.path/'collisions.npz') as values:
        assert values['query_valid'].all()
    with pytest.raises(ValueError, match='not ready for tracking'):
        prepare_task(bundle.path, robot, tmp_path/'rejected-task')
    assert not (tmp_path/'rejected-task').exists()


def test_disabled_checks_skip_queries_and_dynamics_and_allow_task(oak_config, monkeypatch):
    import mujoco
    from h2r_bench.preprocess import collisions
    from h2r_bench.preprocess import pipeline

    def unexpected(*args, **kwargs):
        raise AssertionError('Disabled physics check was executed')

    monkeypatch.setattr(mujoco, 'mj_step', unexpected)
    monkeypatch.setattr(collisions, 'signed_geom_distance', unexpected)
    monkeypatch.setattr(pipeline, 'inspect_rest', unexpected)
    oak_config['smoothing']['enabled'] = False
    oak_config['support']['rest_checks'] = [dict(source_id='target', source_frame=17,
        duration_s=.5, max_translation_m=.001, max_rotation_deg=1.)]
    bundle = load_bundle(preprocess_human_demo(oak_config))
    readiness = sealed(bundle, 'readiness')
    assert readiness['ready']
    assert readiness['checks_enabled'] == dict(collisions=False, rest_stability=False)
    checks = sealed(bundle, 'support')
    assert checks['rest_checks_status'] == 'disabled' and checks['rest_checks'] == []
    assert checks['parameters']['rest_checks']  # Authored states remain available for opt-in.
    report = sealed(bundle, 'collisions')
    assert report['status'] == 'disabled' and report['passed'] is None and report['frames_checked'] == 0
    with np.load(bundle.path/'collisions.npz') as values:
        assert not values['query_valid'].any() and np.isnan(values['depth_m']).all()
    for key in ['validation', 'raw_validation']:
        assert sealed(bundle, 'diagnostics')[key]['free_step_check']['steps'] == 0


def test_enabled_rest_checks_run_on_the_scene_clock_and_block_unstable_state(oak_config):
    oak_config['smoothing']['enabled'] = False
    oak_config['support']['rest_checks_enabled'] = True
    oak_config['support']['rest_checks'] = [dict(source_id='target', source_frame=17,
        duration_s=.5, max_translation_m=.00001, max_rotation_deg=.001)]
    bundle = load_bundle(preprocess_human_demo(oak_config))
    (check,) = sealed(bundle, 'support')['rest_checks']
    assert check['steps'] == 150 and not check['passed']  # 0.5 s on the nominal 300 Hz scene clock.
    assert 'unstable_authored_rest_state' in sealed(bundle, 'readiness')['reasons']
    assert sealed(bundle, 'diagnostics')['validation']['free_step_check']['steps'] > 0


def test_enabled_collision_checks_block_penetration(oak_config, monkeypatch):
    from h2r_bench.preprocess import collisions
    monkeypatch.setattr(collisions, 'signed_geom_distance', lambda *args: -.03)
    oak_config['smoothing']['enabled'] = False
    oak_config['collision_check']['enabled'] = True
    bundle = load_bundle(preprocess_human_demo(oak_config))
    assert 'output_collisions' in sealed(bundle, 'readiness')['reasons']


def test_scale_reaches_geometry_and_appearance_without_moving_reference(oak_config, oak_source):
    from copy import deepcopy
    from PIL import Image
    import trimesh

    source = oak_source[0] / 'object_repair/align_ds/target/model.obj'
    lines = source.read_text().splitlines()
    source.write_text('mtllib paint.mtl\nusemtl paint\nvt 0.5 0.5\n' + '\n'.join(
        'f ' + ' '.join(f'{corner}/1' for corner in line.split()[1:]) if line.startswith('f ') else line
        for line in lines) + '\n')
    (source.parent / 'paint.mtl').write_text('newmtl paint\nmap_Kd paint.png\n')
    Image.new('RGB', (4, 4), 'blue').save(source.parent / 'paint.png')
    source_bytes = source.read_bytes()
    original_config = deepcopy(oak_config)
    before = load_bundle(preprocess_human_demo(oak_config))
    oak_config['object_scales'] = {'target': 1.15}
    after = load_bundle(preprocess_human_demo(oak_config))
    assert source.read_bytes() == source_bytes
    assert oak_config['physical'] == original_config['physical']
    assert after.reference['object_geometry']['object_scales'] == {'target': 1.15, 'context': 1.}
    assert 'object_scales' not in sealed(after, 'source_reference')['object_geometry']
    for key in before.arrays:
        np.testing.assert_array_equal(before.arrays[key], after.arrays[key])
    for name, scale in [('target', 1.15), ('context', 1.)]:
        resource = after.scene['resources'][name]
        for path in [resource['visual'], *resource['collision']]:
            a = trimesh.load_mesh(before.path / path, process=False)
            b = trimesh.load_mesh(after.path / path, process=False)
            np.testing.assert_allclose(b.bounds, a.bounds * scale, atol=1e-8)
    info = json.loads((after.path / 'meshes/target_visual.appearance.json').read_text())
    assert info['status'] == 'textured' and info['unit_to_m'] == 1.15
