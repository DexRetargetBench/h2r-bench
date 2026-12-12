import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from h2r_bench.preprocess.dexify.match import match, object_errors
from h2r_bench.preprocess.dexify.segment_list import scene, window


def motion(times):
    """Hand-like points (N, 16, 3) moving aperiodically."""
    rng = np.random.default_rng(0)
    offsets = rng.normal(size=(16, 3)) * .05
    turn = Rotation.from_rotvec(np.stack([np.sin(times), np.cos(1.7 * times), times ** 1.3], 1))
    path = np.stack([np.sin(.9 * times), np.cos(.4 * times), .1 * times], 1)
    return path[:, None] + np.stack([turn.apply(o) for o in offsets], 1)


def test_a_clip_is_found_with_its_start_and_rigid_transform():
    times = np.arange(300) / 30  # a 30 Hz source
    start = 2.3 + 1 / 60  # between two source frames
    clip = start + np.arange(120) / 60  # a 60 Hz clip
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_euler("z", 180, degrees=True).as_matrix()
    transform[:3, 3] = [.1, -.2, .45]
    fine = motion(clip)  # the clip samples the continuous motion
    reference = fine @ transform[:3, :3].T + transform[:3, 3]
    found = match(times, motion(times), reference, 60.0, times[0], times[-1])
    assert abs(found["start_s"] - start) < 2e-3
    np.testing.assert_allclose(found["transform"], transform, atol=5e-3)
    assert found["rms_m"] < 2e-3 < found["second_rms_m"]
    assert window(times, found["start_s"], found["duration_s"]) == (69, 130)  # frames 69.5 to 129 inclusive


def test_object_errors_allow_a_constant_local_offset():
    times = np.arange(100) / 30
    pos = np.stack([times, np.zeros(100), np.zeros(100)], 1)
    quat = Rotation.from_rotvec(np.stack([np.zeros(100), np.zeros(100), times], 1)).as_quat(scalar_first=True)
    turn = Rotation.from_quat(quat, scalar_first=True)
    reference = pos + turn.apply([0.02, 0, 0])  # the other frame's origin, 2 cm along the object's x
    errors = object_errors(np.eye(4), times, pos, quat, 0.0, 30.0, reference[:91], quat[:91])
    assert errors["object_rms_m"] < 1e-9 and errors["object_rotation_max_deg"] < 1e-6
    np.testing.assert_allclose(errors["object_offset_m"], [.02, 0, 0], atol=1e-9)


def test_dexify_disks_become_the_table_and_cylinder_supports():
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_euler("z", 90, degrees=True).as_matrix()
    transform[:3, 3] = [0, 0, .45]  # Dexify frame <- dataset frame
    disks = np.array([[.1, 0, .5, .04, .01], [0, .2, .7, .03, .01]])
    table, supports = scene(disks, transform, "clip")
    np.testing.assert_allclose(table["center_xy_m"], [0, -.1], atol=1e-12)
    assert np.isclose(table["height_m"], .05) and table["radius_m"] == .04 and table["shape"] == "cylinder"
    np.testing.assert_allclose(supports["disk_1"]["pos_m"], [.2, 0, .245], atol=1e-12)
    assert supports["disk_1"]["length_m"] == .01


def test_convex_inertia_spreads_the_mass_over_the_pieces_and_skips_flat_ones():
    trimesh = pytest.importorskip("trimesh")

    from h2r_bench.preprocess.dexify.segment_list import convex_inertia

    a, b = trimesh.creation.box([.1, .1, .1]), trimesh.creation.box([.1, .1, .1])
    b.apply_translation([.1, 0, 0])
    flat = trimesh.Trimesh([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], [[0, 1, 2], [1, 3, 2]])
    com, inertia = convex_inertia([a, b, flat], 2.0)
    whole = trimesh.creation.box([.2, .1, .1])
    np.testing.assert_allclose(com, [.05, 0, 0], atol=1e-12)
    np.testing.assert_allclose(inertia, whole.moment_inertia * 2.0 / whole.volume, atol=1e-12)
