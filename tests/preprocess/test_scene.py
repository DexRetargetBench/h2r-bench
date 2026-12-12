import json

import numpy as np
import pytest


def test_compiled_scene_retains_inertia_joint_and_finite_table(demo_config):
    import mujoco
    from h2r_bench.preprocess.bundle import load_bundle
    from h2r_bench.preprocess.pipeline import preprocess_human_demo

    demo_config["support"]["rest_checks_enabled"] = True  # The free-step check is opt-in.
    prepared = load_bundle(preprocess_human_demo(demo_config))
    scene = prepared.scene
    assert scene["compiled"]["joints"]["hinge"]["friction"] == .15
    assert scene["compiled"]["joints"]["hinge"]["solimpfriction"] == [.9999, .9999, .001, .5, 2]
    for part in ("bottom", "top"):
        np.testing.assert_allclose(scene["parts"][part]["inertia_kg_m2"], scene["compiled"]["parts"][part]["inertia_kg_m2"], atol=1e-10)
    model = mujoco.MjModel.from_xml_path(str(prepared.path / "scene.xml"))
    assert (model.nu, model.nq) == (0, 8)  # A free base and its hinge; no actuators.
    assert model.geom("table").type[0] == mujoco.mjtGeom.mjGEOM_BOX
    np.testing.assert_allclose(model.geom("table").size, [.1, .1, .01])
    assert scene["compiled"]["collision_rules"] == {
        "floor": "static_plane", "table": "static_box", "excluded_body_pairs": [["object_bottom", "object_top"]]}
    validation = json.loads((prepared.path / "diagnostics.json").read_text())["validation"]
    assert validation["frames_checked"] == 6
    assert validation["free_step_check"]["finite"]


def test_collision_rules_follow_the_compiled_model():
    import mujoco
    from h2r_bench.preprocess.scene import collision_rules

    model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
      <geom name="table" type="cylinder" size=".5 .02"/>
      <body name="object_a"><freejoint/><geom size=".1"/><body name="object_b"><joint/><geom size=".1"/></body></body>
      <body name="hand"><geom name="floor" size=".1"/><body name="finger"><joint/><geom size=".1"/></body></body>
      </worldbody><contact><exclude body1="object_b" body2="object_a"/><exclude body1="hand" body2="finger"/></contact>
      </mujoco>''')
    # A moving geom is reported without "static_"; robot exclusions are not demo scene rules.
    assert collision_rules(model, {"bodies": {"a": {}, "b": {}}}) == {
        "floor": "sphere", "table": "static_cylinder", "excluded_body_pairs": [["object_a", "object_b"]]}
    model = mujoco.MjModel.from_xml_string("<mujoco><worldbody><body name='object_a'><freejoint/>"
                                           "<geom size='.1'/></body></worldbody></mujoco>")
    assert collision_rules(model, {"bodies": {"a": {}}}) == {
        "floor": "absent", "table": "absent", "excluded_body_pairs": []}


@pytest.mark.parametrize("enabled", [True, False])
def test_scene_serializes_explicit_ccd_settings(demo_config, enabled):
    import mujoco
    import xml.etree.ElementTree as ET
    from h2r_bench.preprocess.scene import scene_xml

    settings = demo_config["scene"]
    settings.update(nativeccd=enabled, multiccd=enabled)
    xml, _, _ = scene_xml(settings)
    flags = xml.find("option/flag").attrib
    assert flags == dict(nativeccd="enable" if enabled else "disable",
                         multiccd="enable" if enabled else "disable")
    model = mujoco.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
    assert model.opt.timestep == settings["timestep_s"]
    for bit in (mujoco.mjtDisableBit.mjDSBL_NATIVECCD, mujoco.mjtDisableBit.mjDSBL_MULTICCD):
        assert bool(model.opt.disableflags & bit) is not enabled


def test_cylinder_table_and_supports_reach_the_scene_and_environment(demo_config, monkeypatch):
    import mujoco
    from h2r_bench.preprocess import pipeline
    from h2r_bench.preprocess.bundle import load_bundle
    from h2r_bench.preprocess.pipeline import preprocess_human_demo

    monkeypatch.setattr(pipeline, "check_keys", lambda config: None)  # the fixture's version has no table shape

    table = demo_config["scene"]["table"]
    table.update(shape="cylinder", radius_m=.12, size_xy_m=None)
    demo_config["scene"]["supports"] = {"disk": {
        "shape": "cylinder", "pos_m": [.5, 0, table["height_m"] + .2], "quat_wxyz": [1, 0, 0, 0],
        "radius_m": .04, "length_m": .01, "basis": "test disk"}}
    prepared = load_bundle(preprocess_human_demo(demo_config))
    model = mujoco.MjModel.from_xml_path(str(prepared.path / "scene.xml"))
    assert model.geom("table").type[0] == model.geom("support_disk").type[0] == mujoco.mjtGeom.mjGEOM_CYLINDER
    np.testing.assert_allclose(model.geom("table").size[:2], [.12, table["thickness_m"] / 2])
    np.testing.assert_allclose(model.geom("support_disk").size[:2], [.04, .005])
    environment = prepared.scene["environment"]
    assert environment["table"]["shape"] == "cylinder" and environment["table"]["radius_m"] == .12
    assert environment["table"]["length_m"] == table["thickness_m"] and "size_m" not in environment["table"]
    assert environment["support_disk"]["shape"] == "cylinder" and environment["support_disk"]["length_m"] == .01


def test_a_cylinder_table_takes_a_radius_not_a_size(demo_config):
    from h2r_bench.preprocess.scene import validate_settings

    settings = demo_config["scene"]
    settings["table"].update(shape="cylinder", radius_m=.1)
    with pytest.raises(ValueError, match="radius_m, not size_xy_m"):
        validate_settings(settings)
    settings["table"].update(size_xy_m=None, radius_m=None)
    with pytest.raises(ValueError, match="table radius"):
        validate_settings(settings)
    settings["table"].update(radius_m=.1)
    settings["supports"] = {"disk": {"shape": "cylinder", "pos_m": [0, 0, 0], "quat_wxyz": [1, 0, 0, 0],
                                     "size_m": [.1, .1, .1], "basis": "box fields on a cylinder"}}
    with pytest.raises(ValueError, match="radius_m and length_m"):
        validate_settings(settings)
