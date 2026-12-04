import numpy as np
from omegaconf import OmegaConf
import pytest

mujoco = pytest.importorskip("mujoco")

from h2r_bench.preprocess.penetration import inspect_collisions, signed_geom_distance
from h2r_bench.preprocess.config import compose_config

VERSION = "v0.1"  # Tests name one suite version explicitly.


def scene():
    model = mujoco.MjModel.from_xml_string('''<mujoco><compiler fusestatic="false"/>
    <worldbody>
      <geom name="table" type="box" group="3" size=".2 .2 .01" pos="0 0 -.01"/>
      <geom name="support_one" type="box" group="3" size=".1 .1 .02" pos="0 0 -.01"/>
      <geom name="support_two" type="box" group="3" size=".1 .1 .02" pos="0 0 -.01"/>
      <body name="object_base" pos="0 0 1"><freejoint name="object_base_free"/>
        <geom name="base_collision" type="box" group="3" size=".02 .02 .02" mass=".1"/>
        <body name="object_lid" pos=".04 0 0"><joint name="object_hinge" type="hinge" axis="0 0 1"/>
          <geom name="lid_collision" type="box" group="3" size=".02 .02 .02" mass=".1"/>
        </body>
      </body>
      <body name="object_cup" pos=".04 0 1"><geom name="cup_collision" type="box" group="3"
           size=".02 .02 .02" contype="0" conaffinity="0"/></body>
    </worldbody></mujoco>''')
    structure = {'bodies': {n: {'source_id': n} for n in ['base', 'lid', 'cup']},
                 'roots': ['base'], 'joints': {'hinge': {'parent': 'base', 'child': 'lid'}}}
    arrays = {'time_s': np.arange(4)/30, 'source_time_s': 10+np.arange(4)/30,
              'part_pos_m': np.tile([[0., 0, 1], [.04, 0, 1], [.04, 0, 1]], (4, 1, 1)),
              'part_quat_wxyz': np.tile([1., 0, 0, 0], (4, 3, 1)), 'joint_hinge_rad': np.zeros(4)}
    cfg = OmegaConf.to_container(compose_config(VERSION, [
        '+oakink2/sequences@_global_=source', 'collision_check.enabled=true']), resolve=True)['collision_check']
    return model, arrays, structure, cfg


def test_every_output_and_physical_pair_including_masked_and_fixed_geoms():
    model, arrays, structure, cfg = scene()
    report, values = inspect_collisions(model, arrays, structure, cfg)
    assert len(report['pairs']) == 10  # base+lid, cup, table and two independent supports.
    assert values['query_valid'].shape == (4, 10) and values['query_valid'].all()
    assert report['groups']['base']['source_ids'] == ['base', 'lid']
    static_pair = report['pairs'].index(['world:support_one', 'world:support_two'])
    np.testing.assert_allclose(values['depth_m'][:, static_pair], .04)
    pair = report['pairs'].index(['base', 'cup'])
    assert values['exceeds'][:, pair].all()  # Masked cup is still queried against hinge child.
    assert not report['passed']
    geoms = {x['geom_name']: x['physical_object_id'] for x in report['geom_mapping']}
    assert geoms['base_collision'] == geoms['lid_collision']
    assert geoms['support_one'] != geoms['support_two'] != geoms['table']


def test_exact_one_centimeter_and_missing_geometry(monkeypatch):
    model, arrays, structure, cfg = scene()
    monkeypatch.setattr(mujoco, 'mj_geomDistance', lambda *args: -.01)
    report, values = inspect_collisions(model, arrays, structure, cfg)
    assert values['query_valid'].all() and not values['exceeds'].any() and report['passed']
    monkeypatch.setattr(mujoco, 'mj_geomDistance', lambda *args: -np.nextafter(.01, np.inf))
    report, values = inspect_collisions(model, arrays, structure, cfg)
    assert values['exceeds'].any() and not report['passed']
    model.geom_group[model.geom('cup_collision').id] = 2
    report, values = inspect_collisions(model, arrays, structure, cfg)
    j = report['pairs'].index(['base', 'cup'])
    assert not values['query_valid'][:, j].any()
    assert np.isnan(values['depth_m'][:, j]).all()


def test_distance_cutoff_does_not_create_false_box_mesh_penetration():
    # The tetrahedron is at least 8 mm above this large table. A 1 km query
    # cutoff gave a spurious ~0.73 m libccd penetration in older MuJoCo releases.
    model = mujoco.MjModel.from_xml_string('''<mujoco><asset>
      <mesh name="tet" vertex="0 0 0 .02 0 0 0 .02 0 0 0 .02"/>
      </asset><worldbody>
      <geom type="mesh" mesh="tet" pos="-.155 -.097 .006"/>
      <geom type="box" size=".725 .475 .01" pos="-.112 -.051 -.012"/>
      </worldbody></mujoco>''')
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    for flags in [0, int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)]:
        model.opt.disableflags = flags
        assert signed_geom_distance(model, data, 0, 1) > 0
        assert model.opt.disableflags == flags
