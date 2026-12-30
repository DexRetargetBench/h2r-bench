import socket

import numpy as np
import pytest

from h2r_bench.robots.viewer import RobotPose, geom_mesh, robot_package, start_pose

mujoco = pytest.importorskip("mujoco")
pytest.importorskip("trimesh")  # The viewer meshes geoms with trimesh.


@pytest.fixture(scope="module")
def pose(tmp_path_factory):
    return RobotPose(robot_package(suite_version="v0.4", hands=["left", "right"], output_root=tmp_path_factory.mktemp("robots")))


def test_controls_follow_each_hands_fingers_with_model_limits(pose):
    """The free wrists are dragged with handles; every scalar joint, here the fingers, gets a slider."""
    semantics = pose.package.semantics
    for side, hand in semantics["hands"].items():
        controls = [c for c in pose.controls if c.side == side]
        assert [c.name for c in controls] == hand["fingers"]["joints"]
        assert {c.group for c in controls} == {"fingers"} and {c.unit for c in controls} == {"rad"}
        assert controls[0].label == f"{side}_thumb_CMC_FE (deg)"
    for control in pose.controls:
        joint = pose.model.joint(control.name)
        assert (control.lower, control.upper) == tuple(joint.range) and control.lower <= control.initial <= control.upper


def test_a_finger_slider_is_clipped_leaves_the_wrists_and_reset_restores(pose):
    before, initial = pose.wrist_frames(), pose.position("left_index_PIP")
    pose.set({"left_index_PIP": 100.0})  # Clipped to the joint limit.
    assert pose.position("left_index_PIP") == pose.model.joint("left_index_PIP").range[1]
    for side, (position, orientation) in pose.wrist_frames().items():
        np.testing.assert_allclose(position, before[side][0], atol=1e-12)
        np.testing.assert_allclose(orientation, before[side][1], atol=1e-12)
    pose.reset()
    assert pose.position("left_index_PIP") == initial


def test_a_configured_start_pose_is_the_initial_pose_and_reset_returns_to_it(tmp_path):
    robot = "dual_crx5ia_v2_sharpa_wave"
    start = start_pose(robot)
    pose = RobotPose(robot_package(suite_version="set4-v0.0", robot=robot, output_root=tmp_path), start)
    pose.set({"right_J3": 0.0, "left_J1": 0.5})
    pose.reset()
    assert start and {c.name: pose.position(c.name) for c in pose.controls if pose.position(c.name)} == start
    with pytest.raises(ValueError, match="no_such_joint"):
        RobotPose(pose.package, {"no_such_joint": 0.0})


def test_joint_axes_pass_through_each_anchor(pose):
    segments = pose.joint_axes(0.05)
    assert segments.shape == (len(pose.controls), 2, 3)
    index = [c.name for c in pose.controls].index("right_index_PIP")
    joint = pose.model.joint("right_index_PIP").id
    np.testing.assert_allclose(segments[index].mean(axis=0), pose.data.xanchor[joint])
    np.testing.assert_allclose(segments[index, 1] - segments[index, 0], 0.1 * pose.data.xaxis[joint])


def test_primitive_geoms_are_meshed_at_their_size():
    model = mujoco.MjModel.from_xml_string("""<mujoco><worldbody>
      <geom type="box" size=".1 .2 .3"/><geom type="sphere" size=".2"/>
      <geom type="capsule" size=".1 .3"/><geom type="cylinder" size=".1 .3"/><geom type="ellipsoid" size=".1 .2 .3"/>
    </worldbody></mujoco>""")
    extents = [np.ptp(geom_mesh(model, index)[0], axis=0) for index in range(4)]
    np.testing.assert_allclose(extents[0], [.2, .4, .6], atol=1e-9)
    np.testing.assert_allclose(extents[1], [.4, .4, .4], atol=1e-9)
    np.testing.assert_allclose(extents[2], [.2, .2, .8], atol=1e-3)
    np.testing.assert_allclose(extents[3], [.2, .2, .6], atol=1e-3)
    with pytest.raises(ValueError, match="Unsupported geom type"):
        geom_mesh(model, 4)


def test_viewer_builds_and_follows_a_slider(pose):
    viser = pytest.importorskip("viser")
    from h2r_bench.robots.viewer import RobotViewer

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    server = viser.ViserServer(host="127.0.0.1", port=port, verbose=False)
    try:
        viewer = RobotViewer(server, pose)
        assert set(viewer.sliders) == {c.name for c in pose.controls}
        viewer.sliders["right_index_PIP"].value = 30.0
        viewer.moved("right_index_PIP")
        assert pose.position("right_index_PIP") == pytest.approx(np.pi / 6)
        viewer.home()
        assert pose.position("right_index_PIP") == 0
    finally:
        server.stop()
        pose.reset()


def test_correspondence_viewer_pairs_fingertips_on_each_hand(pose):
    """Without the licensed MANO files: a stand-in mesh whose fingertip vertices sit at known offsets."""
    viser = pytest.importorskip("viser")
    from h2r_bench.evaluation.correspondence import load_correspondence
    from h2r_bench.robots.correspondence_viewer import CorrespondenceViewer

    correspondence = load_correspondence("sharpa_wave")
    vertices = np.zeros((778, 3))
    vertices[list(correspondence.mano_vertices)] = np.arange(15).reshape(5, 3) / 100
    hands = {side: (vertices, np.array([[0, 1, 2]], dtype=np.int32)) for side in pose.package.hands}
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    server = viser.ViserServer(host="127.0.0.1", port=port, verbose=False)
    try:
        viewer = CorrespondenceViewer(server, pose, correspondence, hands)
        for side, (origin, frame, robot, human, shift) in viewer.fingertips().items():
            np.testing.assert_allclose(origin, pose.wrist_frames()[side][0])
            np.testing.assert_allclose(human, origin + vertices[list(correspondence.mano_vertices)] @ frame.T)
            np.testing.assert_allclose(robot, correspondence.robot_fingertips(pose.model, pose.data, side))
            assert not shift.any()
        assert "Robot to MANO fingertip" in viewer.distances.content
        viewer.overlay_toggles["shift"].value = True
        viewer.shift_changed()
        for side, (origin, frame, robot, human, shift) in viewer.fingertips().items():
            # The shift moves the displayed hand up along world z; distances ignore it.
            np.testing.assert_array_equal(shift, [0, 0, 0.3])
            np.testing.assert_allclose(viewer.overlay[side][0].position, origin + shift, atol=1e-9)
            np.testing.assert_allclose(viewer.overlay[side][2].points[:, 1], human + shift, atol=1e-6)
        viewer.overlay_toggles["show"].value = False
        viewer.update_visibility()
        assert not any(node.visible for nodes in viewer.overlay.values() for node in nodes)
    finally:
        server.stop()
        pose.reset()
