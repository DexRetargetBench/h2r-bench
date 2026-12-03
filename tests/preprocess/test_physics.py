import numpy as np
import pytest

from h2r_bench.preprocess.physics import complete_part, resolve_joint, validate_inertia


def test_density_uses_material_geometry_and_scales_both_inertials():
    trimesh = pytest.importorskip("trimesh")
    mesh = trimesh.creation.box(extents=[.1, .2, .3])
    result = complete_part(mesh, {}, 200, "density", mass_scale=2)
    assert result["mass_kg"] == pytest.approx(2.4)
    np.testing.assert_allclose(np.diag(result["inertia_kg_m2"]), 2.4 / 12 * np.array([.13, .10, .05]))
    assert result["density_kg_m3"] == pytest.approx(400)
    mesh.update_faces(np.arange(len(mesh.faces) - 1))
    with pytest.raises(ValueError, match="closed"):
        complete_part(mesh, {}, 200)


def test_source_inertials_do_not_require_watertight_mesh():
    part = {"mass_kg": 2., "com_m": [.1, 0, 0], "inertia_kg_m2": np.diag([.02, .03, .04]).tolist()}
    result = complete_part(None, part, 200)
    assert result["mass_kg"] == 2 and result["density_kg_m3"] is None
    with pytest.raises(ValueError, match="realizable"):
        validate_inertia(dict(part, inertia_kg_m2=np.diag([.001, .001, .1]).tolist()))


def test_scaled_inertials_match_material_integral_and_density_mode():
    trimesh = pytest.importorskip("trimesh")
    mesh = trimesh.creation.box(extents=[.1, .2, .3])
    mesh.apply_translation([.1, -.2, .3])
    source = complete_part(mesh, {}, 200, "density")
    scale = 1.15
    mesh.apply_scale(scale)
    fixed_mass = complete_part(mesh, source, 200, geometry_scale=scale)
    integrated = complete_part(mesh, {"mass_kg": source["mass_kg"]}, 200)
    for key in ("mass_kg", "com_m", "inertia_kg_m2"):
        np.testing.assert_allclose(fixed_mass[key], integrated[key], atol=1e-15)
    density = complete_part(mesh, source, 200, "density", geometry_scale=scale)
    assert density["mass_kg"] == pytest.approx(source["mass_kg"] * scale**3)
    np.testing.assert_allclose(density["inertia_kg_m2"], np.array(source["inertia_kg_m2"]) * scale**5, atol=1e-15)


def test_material_cavity_does_not_become_solid_mass():
    trimesh = pytest.importorskip("trimesh")
    outer = trimesh.creation.box(extents=[.2, .2, .2])
    cavity = trimesh.creation.box(extents=[.1, .1, .1])
    cavity.invert()
    result = complete_part(trimesh.util.concatenate([outer, cavity]), {}, 200, "density")
    assert result["mass_kg"] == pytest.approx(200 * (.2**3 - .1**3))


def test_joint_overrides_preserve_null_and_validate_full_reference():
    source = dict(limits_rad=[0, 1], friction=.2, damping=.1, armature=.25)
    joint = resolve_joint(source, dict(friction=None, damping=0, armature=None), np.array([0, .5, 1]))
    assert (joint["friction"], joint["damping"], joint["armature"]) == (.2, 0, .25)
    source.pop("armature")
    assert resolve_joint(source, {}, np.array([.5]))["armature"] == 0
    with pytest.raises(ValueError, match="Source frame 2"):
        resolve_joint(source, {}, np.array([0, .5, 1.1]))


@pytest.mark.parametrize("spring", [
    {"stiffness": -1, "springref_rad": 0},
    {"stiffness": float("nan"), "springref_rad": 0},
    {"stiffness": 3},
    {"stiffness": 3, "springref_rad": float("nan")},
])
def test_passive_spring_requires_finite_stiffness_and_explicit_rest_angle(spring):
    with pytest.raises(ValueError, match="stiffness|springref_rad"):
        resolve_joint(dict(limits_rad=[0, 1], friction=0, damping=.04, **spring), {}, np.array([.1]))
