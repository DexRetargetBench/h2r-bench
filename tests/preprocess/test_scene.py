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
    validation = json.loads((prepared.path / "diagnostics.json").read_text())["validation"]
    assert validation["frames_checked"] == 6
    assert validation["free_step_check"]["finite"]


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
