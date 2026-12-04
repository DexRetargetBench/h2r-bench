"""ArtiGrasp and explicit nominal ARCTIC inertials reach the bundle without inference."""

from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from h2r_bench.preprocess.arctic.artigrasp import read_physics
from h2r_bench.preprocess.bundle import load_bundle
from h2r_bench.preprocess.pipeline import preprocess_human_demo


@pytest.fixture
def nominal_config(demo_config):
    demo_config["input"].update(physics_source="benchmark_nominal", artigrasp_root=None)
    demo_config["physical"] = {"bodies": {
        name: {"mass_kg": mass, "com_m": [.001, .002, 0.],
               "inertia_kg_m2": np.diag([1e-5, 2e-5, 2e-5]).tolist(),
               "provenance": "benchmark_nominal", "basis": "Synthetic test inertials"}
        for name, mass in (("bottom", .035), ("top", .03))}}
    demo_config["hinge"].update(limits_rad=[0., 3.], friction=0., damping=0., armature=0.)
    return demo_config


def test_urdf_inertia_is_rotated_about_its_com(demo_config):
    path = Path(demo_config["input"]["artigrasp_root"]) / "box/box.urdf"
    parts, joint, _ = read_physics(path)
    rotation = Rotation.from_euler("z", .3).as_matrix()
    np.testing.assert_allclose(parts["top"]["inertia_kg_m2"], rotation @ np.diag([.001, .002, .002]) @ rotation.T)
    assert parts["top"]["com_m"] == [.01, .02, 0]
    assert joint["axis"] == [0, 0, -1]
    path.write_text(path.read_text().replace('xyz="0 0 -1"', 'xyz="0 1 0"'))
    with pytest.raises(ValueError, match="hinge axis"):
        read_physics(path)


def test_nominal_bundle_preserves_authored_inertials(nominal_config):
    bundle = load_bundle(preprocess_human_demo(nominal_config))
    assert "artigrasp" not in bundle.scene["inputs"]
    for name, authored in nominal_config["physical"]["bodies"].items():
        compiled = bundle.scene["compiled"]["parts"][name]
        for field in ("mass_kg", "com_m", "inertia_kg_m2"):
            np.testing.assert_allclose(compiled[field], authored[field], rtol=1e-8, atol=1e-12)
        assert set(bundle.scene["parts"][name]["origins"].values()) == {"benchmark_nominal"}


def test_incomplete_physics_is_never_inferred_or_substituted(nominal_config):
    nominal_config["hinge"]["limits_rad"] = None
    with pytest.raises(ValueError, match="hinge requires limits"):
        preprocess_human_demo(nominal_config)
    del nominal_config["physical"]["bodies"]["bottom"]["inertia_kg_m2"]
    with pytest.raises(ValueError, match="Nominal bottom requires complete"):
        preprocess_human_demo(nominal_config)
    nominal_config["input"]["physics_source"] = "artigrasp"
    nominal_config.pop("physical")
    with pytest.raises(ValueError, match="H2R_ARTIGRASP_ROOT"):
        preprocess_human_demo(nominal_config)
