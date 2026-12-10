"""TACO units, complete paired trajectories, clock and portable physics bundles."""

import json
from pathlib import Path
import pickle

import numpy as np
from omegaconf import OmegaConf
import pytest

trimesh = pytest.importorskip("trimesh")

from h2r_io.files import sha256
from h2r_bench.preprocess.bundle import load_bundle
from h2r_bench.preprocess.config import compose_config, check_keys
from h2r_bench.preprocess.pipeline import preprocess_human_demo
from h2r_bench.preprocess import collision_geometry as collision_module
from h2r_bench.preprocess.taco import dataset, assets

VERSION = "v0.4"  # Tests name one suite version explicitly.


@pytest.fixture
def taco_config(tmp_path, monkeypatch, synthetic_mano):
    config = OmegaConf.to_container(compose_config(VERSION, [
        '+taco/sequences@_global_=seq_20231002_063',
        f'input.taco_root={tmp_path / "taco"}', f'input.mano_root={tmp_path / "mano"}',
        f'output_root={tmp_path / "outputs"}', f'collision_cache={tmp_path / "collision"}',
    ]), resolve=True)
    root = Path(config['input']['taco_root'])
    model_dir = Path(config['input']['mano_root'])
    model_dir.mkdir()
    for side in ('LEFT','RIGHT'):
        (model_dir/f'MANO_{side}.pkl').write_bytes(b'Injected synthetic hand decoder')
    objects = root/'Object_Poses'/config['triplet']/config['sequence']
    hands = root/'Hand_Poses'/config['triplet']/config['sequence']
    objects.mkdir(parents=True); hands.mkdir(parents=True)
    (root/'object_models_released').mkdir()
    mesh = trimesh.creation.box([10., 8., 6.])  # Centimetres.
    mesh.export(root/'object_models_released/001_cm.obj')
    for i, role in enumerate(('tool','target')):
        poses = np.broadcast_to(np.eye(4), (7,4,4)).copy()
        poses[:,:3,3] = [i*.3, 0, .1]
        poses[:,0,3] += np.arange(7)*.001
        np.save(objects/f'{role}_001.npy', poses)
    for side in ('left','right'):
        records = {f'{i+1:05d}': dict(hand_pose=np.zeros(48),hand_trans=np.array([0.,.1,.2])) for i in range(7)}
        with (hands/f'{side}_hand.pkl').open('wb') as f: pickle.dump(records,f)
        with (hands/f'{side}_hand_shape.pkl').open('wb') as f: pickle.dump({'hand_shape': np.zeros(10)},f)
    config['physical']['bodies'] = {role: dict(source_id=f'{role}_001',mass_kg=.1,com_m=[0.,0.,0.],
        inertia_kg_m2=np.diag([.0001,.0001,.0001]).tolist(),provenance='benchmark_nominal',basis='Synthetic test object',
        source_mesh_sha256=sha256(root/'object_models_released/001_cm.obj')) for role in ('tool','target')}
    config['scene']['table'].update(height_m=0.,center_xy_m=[0.,0.],size_xy_m=[1.,1.])
    def collision(mesh, settings, cache, dest, name):
        filename=f'{name}_collision.obj'; mesh.convex_hull.export(dest/filename)
        return [f'meshes/{filename}']
    monkeypatch.setattr(collision_module,'build_collision',collision)
    return config


def test_roles_clock_units_and_crop(taco_config):
    root=taco_config['input']['taco_root']
    taco_config.update(start=2,end=6)
    ref,a=dataset.read_sequence(root,taco_config)
    assert ref['object_geometry']['part_order']==['tool_001','target_001']
    assert a['source_frame'].tolist()==[2,3,4,5]
    np.testing.assert_allclose(a['source_time_s'],np.arange(2,6)/30)
    np.testing.assert_allclose(a['time_s'],np.arange(4)/30)
    np.testing.assert_allclose(a['part_pos_m'][:,0,0],np.arange(2,6)*.001)
    assert not ref['mano']['left_shapedirs_x_mirrored']
    np.testing.assert_allclose(assets.load_mesh(assets.mesh_path(root,'tool_001')).extents,[.1,.08,.06])


def test_missing_hand_frame_and_invalid_rotation_are_rejected(taco_config):
    root=Path(taco_config['input']['taco_root'])
    path=root/'Hand_Poses'/taco_config['triplet']/taco_config['sequence']/'left_hand.pkl'
    records=pickle.loads(path.read_bytes());records.pop('00003');path.write_bytes(pickle.dumps(records))
    with pytest.raises(ValueError,match='Missing or misaligned'):
        dataset.read_sequence(root,taco_config)
    path=root/'Object_Poses'/taco_config['triplet']/taco_config['sequence']/'tool_001.npy'
    poses=np.load(path);poses[0,0,0]=-1;np.save(path,poses)
    with pytest.raises(ValueError,match='rigid transforms'):
        dataset.read_sequence(root,taco_config)


def test_physical_bundle_keeps_both_instances(taco_config):
    import mujoco
    a=load_bundle(preprocess_human_demo(taco_config))
    assert a.reference['object_geometry']['part_order']==['tool','target']
    assert a.reference['source']['source_frame_range']==[0,7]
    assert json.loads((a.path/'readiness.json').read_text())['ready']
    model=mujoco.MjModel.from_xml_path(str(a.path/'scene.xml'))
    assert model.nq==14 and model.nv==12
    data=mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model,data,0)
    for _ in range(5):mujoco.mj_step(model,data)
    assert np.isfinite(data.qpos).all()


def test_included_profiles_have_valid_nominal_physics():
    from h2r_bench.preprocess.config import preprocess_directory
    from h2r_bench.preprocess.physics import validate_inertia
    from h2r_bench.preprocess.scene import validate_structure
    for sequence in OmegaConf.load(preprocess_directory(VERSION)/'taco/sequences.yaml').included:
        c=OmegaConf.to_container(compose_config(VERSION, [f'+taco/sequences@_global_={sequence}']),resolve=True)
        check_keys(c)
        validate_structure(c['physical'])
        for role,b in c['physical']['bodies'].items():
            assert b['source_id'].startswith(role+'_')
            validate_inertia(b)


def test_set2_taco_index_and_full_sequences():
    from h2r_bench.preprocess.config import profile_config, segment_records, sequence_groups

    version = 'set2-v0.0'
    records = segment_records(version, 'taco')
    groups = sequence_groups(version, 'taco')
    assert len(records) == 2317
    for status in ('included', 'excluded'):
        assert groups[status] == [name for name, record in records.items() if record['status'] == status]

    cfg = profile_config(version, 'taco', groups['included'][0])
    assert cfg.start == 0 and cfg.end is None
    assert cfg.task.hand_sides == ['left', 'right']
    assert cfg.physical.roots == cfg.physical.scoring_parts == ['tool', 'target']
    for name, record in records.items():
        fragment = record['config']
        assert name == fragment['profile'] == 'seq_' + fragment['sequence']
        assert fragment.get('start', 0) == 0 and fragment.get('end') is None
        assert fragment['segment']['source_frame_count'] >= 2
        assert bool(record['reason']) == (record['status'] == 'excluded')
