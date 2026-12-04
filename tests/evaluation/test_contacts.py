"""Contact identity, signed forces, solve timing and nonintrusive sensing."""

import xml.etree.ElementTree as ET

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from h2r_bench.evaluation import contacts

mujoco = pytest.importorskip("mujoco")

XML = """<mujoco><option timestep=".008333333333333333"/>
<worldbody><body name="floor"><geom name="floor_geom" type="plane" size="1 1 .1"/></body>
<body name="object" pos="0 0 .09" euler="0 0 30"><freejoint/>
<geom name="object_geom" type="box" size=".1 .1 .1"/></body></worldbody></mujoco>"""


def instrument(xml=XML, reverse=False):
    root = ET.fromstring(xml)
    base = mujoco.MjModel.from_xml_string(xml)
    a, b = ("object", "floor") if reverse else ("floor", "object")
    reader = contacts.ContactSensors(base, [a], [b], ET.SubElement(root, "sensor"))
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    return base, model, reader


def sensors(model, data, reader):
    return {name: data.sensor(name).data[None].copy() for name in reader.names}


@pytest.mark.parametrize("reverse", [False, True])
def test_raw_points_forces_and_last_solve_poses(reverse):
    base, model, reader = instrument(reverse=reverse)
    original, data = mujoco.MjData(base), mujoco.MjData(model)
    original.qvel[:3] = data.qvel[:3] = [.1, .2, -.1]
    for _ in range(3):
        mujoco.mj_step(base, original)
        mujoco.mj_step(model, data)
        saved = data.qacc_warmstart.copy()
        records = reader.read(sensors(model, data, reader), 1)[0]
        assert len(records) == data.ncon == 4
        for index, (record, contact) in enumerate(zip(records, data.contact)):
            force = np.zeros(6)
            mujoco.mj_contactForce(model, data, index, force)
            world_force = force[:3] @ contact.frame.reshape(3, 3)
            np.testing.assert_allclose(record["force_on_body2_world"], (-1 if reverse else 1) * world_force)
            for side in (1, 2):
                body = model.body(record[f"body{side}"]).id
                rotation = Rotation.from_quat(data.xquat[body, [1, 2, 3, 0]])
                point = rotation.apply(record[f"point{side}_local"]) + data.xpos[body]
                sign = (1 if side == 2 else -1) * (-1 if reverse else 1)
                np.testing.assert_allclose(point, contact.pos + sign * .5 * contact.dist * contact.frame[:3], atol=1e-12)
        np.testing.assert_array_equal(data.qacc_warmstart, saved)
        np.testing.assert_array_equal(original.qpos, data.qpos)
        np.testing.assert_array_equal(original.qvel, data.qvel)


def test_no_contact_nonfinite_and_capacity_overflow():
    _, model, reader = instrument(XML.replace('pos="0 0 .09"', 'pos="0 0 2"'))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    assert reader.read(sensors(model, data, reader), 1) == [[]]
    _, model, reader = instrument()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    values = sensors(model, data, reader)
    # Inactive slots and the overflow sentinel are validated too.
    rows = values["h2r_contact_0"].reshape(1, contacts.CAPACITY + 1, 14)
    rows[0, 60, 0] = 0
    rows[0, 60, 2] = np.nan
    with pytest.raises(ValueError, match="Non-finite"):
        reader.read(values, 1)
    rows[0, 60, 2] = 0
    rows[0, -1, 0] = 1
    with pytest.raises(ValueError, match="capacity exceeded for floor/object"):
        reader.read(values, 1)


def test_worlds_decode_their_own_slots_and_solve_poses():
    _, model, reader = instrument()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    single = sensors(model, data, reader)
    expected = reader.read(single, 1)[0]
    batch = {name: np.repeat(value, 3, axis=0) for name, value in single.items()}
    rows = batch["h2r_contact_0"].reshape(3, contacts.CAPACITY + 1, 14)
    original = rows[0].copy()
    rows[:] = 0
    rows[0, [3, 17]] = original[[0, 2]]
    rows[2, [1, 63]] = original[[3, 1]]
    # A non-unit quaternion represents the same rotation after per-world normalization.
    batch["h2r_solve_framequat_1"][2] *= 2
    assert reader.read(batch, 3) == [[expected[0], expected[2]], [], [expected[3], expected[1]]]
    batch["h2r_solve_framequat_1"][0] = 0
    with pytest.raises(ValueError, match="zero norm"):
        reader.read(batch, 3)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_torch_float32_sensors_match_numpy_decoding(device):
    torch = pytest.importorskip("torch")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("Requires CUDA")
    _, model, reader = instrument()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    batch = {name: np.repeat(value.astype(np.float32), 3, axis=0)
             for name, value in sensors(model, data, reader).items()}
    batch["h2r_contact_0"][1] = 0
    expected = reader.read(batch, 3)
    assert expected[1] == [] and expected[0] == expected[2] != []
    tensors = {name: torch.from_numpy(value).to(device) for name, value in batch.items()}
    assert reader.read(tensors, 3) == expected
    tensors["h2r_contact_0"].view(3, contacts.CAPACITY + 1, 14)[0, -1, 0] = 1
    with pytest.raises(ValueError, match="capacity exceeded"):
        reader.read(tensors, 3)


@pytest.mark.parametrize('world_geom', [False, True])
def test_environment_contacts_keep_static_entity_identity(world_geom):
    xml = XML
    if world_geom:
        root = ET.fromstring(xml)
        world = root.find('worldbody')
        floor = world.find("body[@name='floor']")
        for geom in list(floor):
            world.append(geom)
        world.remove(floor)
        xml = ET.tostring(root, encoding='unicode')
    root = ET.fromstring(xml)
    base = mujoco.MjModel.from_xml_string(xml)
    body = 'world' if world_geom else 'floor'
    environment = {'support': {'body': body, 'collision_geoms': ['floor_geom']}}
    reader = contacts.ContactSensors(base, ['object'], [], ET.SubElement(root, 'sensor'), environment)
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    data = mujoco.MjData(model)
    mujoco.mj_step(model, data)
    records = reader.read(sensors(model, data, reader), 1)[0]
    assert records and all(r['environment_id'] == 'support' for r in records)
    assert all(r['body1'] == 'object' and r['body2'] == body for r in records)
    assert all(np.isfinite(r['force_on_body2_world']).all() for r in records)


def test_full_coverage_robot_pairs_are_unique_and_exact_bodies():
    xml = '''<mujoco><worldbody>
      <body name="palm"><freejoint/><geom pos="5 0 0" size=".1"/>
        <body name="finger"><joint/><geom size=".1"/><geom pos="0 0 .02" size=".1"/></body>
      </body>
      <body name="other_hand" pos=".15 0 0"><freejoint/><geom size=".1"/></body>
      </worldbody></mujoco>'''
    base = mujoco.MjModel.from_xml_string(xml)
    bodies = ['palm', 'finger', 'other_hand']
    root = ET.fromstring(xml)
    reader = contacts.ContactSensors(base, bodies, [], ET.SubElement(root, 'sensor'),
                                     coverage=contacts.FULL_COVERAGE)
    assert len(reader.pairs) == len(set(reader.pairs)) == 3
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    records = reader.read(sensors(model, data, reader), 1)[0]
    assert len(records) == data.ncon == 2
    assert all((r['body1'], r['body2']) == ('finger', 'other_hand') for r in records)
    actual = sum(np.asarray(r['force_on_body2_world']) for r in records)
    expected = np.zeros(3)
    for i, contact in enumerate(data.contact):
        force = np.zeros(6)
        mujoco.mj_contactForce(model, data, i, force)
        sign = 1 if model.geom_bodyid[contact.geom2] == model.body('other_hand').id else -1
        expected += sign * force[:3] @ contact.frame.reshape(3, 3)
    assert np.linalg.norm(expected) > 0
    np.testing.assert_allclose(actual, expected)
    with pytest.raises(ValueError, match='unbound collision'):
        contacts.ContactSensors(base, ['finger'], [], ET.Element('sensor'), coverage=contacts.FULL_COVERAGE)


def test_disabling_robot_robot_observations_preserves_collisions_and_object_contacts():
    xml = '''<mujoco><worldbody>
      <body name="hand1"><freejoint/><geom size=".1"/></body>
      <body name="hand2" pos=".15 0 0"><freejoint/><geom size=".1"/></body>
      <body name="object" pos="0 .15 0"><freejoint/><geom size=".1"/></body>
      </worldbody></mujoco>'''
    base = mujoco.MjModel.from_xml_string(xml)
    variants = []
    for enabled in (True, False):
        root = ET.fromstring(xml)
        reader = contacts.ContactSensors(base, ['hand1', 'hand2'], ['object'],
            ET.SubElement(root, 'sensor'), coverage=contacts.FULL_COVERAGE,
            observe_robot_robot_contacts=enabled)
        model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
        variants.append((model, mujoco.MjData(model), reader))
    assert len(variants[0][2].pairs) == 3
    assert len(variants[1][2].pairs) == 2
    assert variants[1][2].coverage == contacts.EXTERNAL_COVERAGE
    for _ in range(5):
        results = []
        for model, data, reader in variants:
            mujoco.mj_step(model, data)
            results.append(reader.read(sensors(model, data, reader), 1)[0])
        assert variants[0][1].ncon == variants[1][1].ncon > 0
        assert any(r['body1'] == 'hand1' and r['body2'] == 'hand2' for r in results[0])
        expected = [r for r in results[0] if r['body2'] == 'object']
        assert expected and results[1] == expected
        np.testing.assert_array_equal(variants[0][1].qpos, variants[1][1].qpos)
        np.testing.assert_array_equal(variants[0][1].qvel, variants[1][1].qvel)


FINGERS = """<mujoco><option timestep=".002" gravity="0 0 -10"/>
<worldbody><geom name="table" type="plane" size="1 1 .1"/>
<body name="object" pos="0 0 .2"><freejoint/><geom name="object_geom" type="box" size=".05 .05 .05" mass="1"/></body>
<body name="left_a" pos="0 0 .27"><freejoint/><geom type="box" size=".01 .01 .02" mass=".2"/></body>
<body name="left_b" pos=".03 0 .27"><freejoint/><geom type="box" size=".01 .01 .02" mass=".3"/></body>
<body name="right_a" pos="-.03 0 .27"><freejoint/><geom type="box" size=".01 .01 .02" mass=".5"/></body>
<body name="right_b" pos=".5 0 .02"><freejoint/><geom type="box" size=".01 .01 .02" mass=".5"/></body>
</worldbody></mujoco>"""


def finger_reader(binding, xml=FINGERS):
    root = ET.fromstring(xml)
    reader = contacts.FingerForces(mujoco.MjModel.from_xml_string(xml), binding, ET.SubElement(root, "sensor"))
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    return reader, model, mujoco.MjData(model)


def test_finger_forces_sum_normals_per_finger_and_ignore_other_contacts():
    # left: two links resting on the object; right: one link on it and one on the table only.
    binding = {"regions": [{"name": "left", "bodies": ["left_a", "left_b"]},
                           {"name": "right", "bodies": ["right_a", "right_b"]}], "target_bodies": ["object"]}
    reader, model, data = finger_reader(binding)
    for _ in range(400):
        mujoco.mj_step(model, data)
    forces = reader.read(sensors(model, data, reader), 1)[0]
    expected = {}
    for i in range(data.ncon):
        contact, force = data.contact[i], np.zeros(6)
        mujoco.mj_contactForce(model, data, i, force)
        bodies = {model.body(int(model.geom_bodyid[g])).name for g in (contact.geom1, contact.geom2)}
        if "object" in bodies and len(bodies) == 2:
            (finger,) = bodies - {"object"}
            expected[finger] = expected.get(finger, 0) + force[0]
    # Normal forces are compressive and carry each link's weight; table contacts are excluded.
    np.testing.assert_allclose(forces, [expected["left_a"] + expected["left_b"], expected["right_a"]], rtol=1e-9)
    np.testing.assert_allclose(forces, [5, 5], rtol=1e-3)
    assert "right_b" not in expected


def test_finger_forces_move_between_links_and_check_capacity(monkeypatch):
    binding = {"regions": [{"name": "left", "bodies": ["left_a", "left_b"]}], "target_bodies": ["object"]}
    xml = FINGERS.replace('<body name="left_b" pos=".03 0 .27">', '<body name="left_b" pos="0 .5 .02">')
    reader, model, data = finger_reader(binding, xml)
    columns = []
    for step in range(600):
        if step == 300:  # Link a moves to the table and link b onto the object: the contact moves within the finger.
            data.qpos[7:10], data.qpos[14:17] = [0, -.5, .02], [0, 0, .27]
            data.qvel[:] = 0
        mujoco.mj_step(model, data)
        columns.append(reader.read(sensors(model, data, reader), 1)[0, 0])
    np.testing.assert_allclose([columns[299], columns[-1]], [2, 3], rtol=1e-3)
    monkeypatch.setattr(contacts, "CAPACITY", 1)
    reader, model, data = finger_reader(binding)
    for _ in range(400):
        mujoco.mj_step(model, data)
    with pytest.raises(ValueError, match="capacity exceeded"):
        reader.read(sensors(model, data, reader), 1)
