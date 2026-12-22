import numpy as np
from omegaconf import OmegaConf
import pytest

from h2r_bench.config import config_directory
from h2r_bench.evaluation import correspondence as module
from h2r_bench.evaluation.correspondence import FINGERS, load_correspondence

mujoco = pytest.importorskip("mujoco")
pytest.importorskip("trimesh")


@pytest.fixture(scope="module")
def pose(tmp_path_factory):
    from h2r_bench.robots.viewer import RobotPose, robot_package

    return RobotPose(robot_package(suite_version="v0.4", output_root=tmp_path_factory.mktemp("robots")))


def test_sharpa_wave_fingertips_lie_on_each_pad_below_the_wrist(pose):
    from h2r_bench.robots.viewer import geom_mesh

    model, data = pose.model, pose.data
    correspondence = load_correspondence(pose.package.semantics["hand"])
    correspondence.check_model(model, pose.package.semantics["hands"])
    for side in pose.package.semantics["hands"]:
        tips = correspondence.robot_fingertips(model, data, side)
        for finger, tip, body in zip(FINGERS, tips, correspondence.robot_bodies(side)):
            distal = model.body(body.replace("fingertip", "DP")).id
            pads = [g for g in range(model.ngeom) if model.geom_bodyid[g] == distal and model.geom_dataid[g] >= 0
                    and "elastomer" in model.mesh(model.geom_dataid[g]).name and not model.geom_contype[g]]
            assert len(pads) == 1, (side, finger)
            vertices, _ = geom_mesh(model, pads[0])
            world = vertices @ data.geom_xmat[pads[0]].reshape(3, 3).T + data.geom_xpos[pads[0]]
            assert np.linalg.norm(world - tip, axis=1).min() < 5e-4, (side, finger)


def test_mano_wrist_follows_the_wrist_measurement_frame(pose):
    correspondence = load_correspondence("sharpa_wave")
    rotation = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
    origin, frame = correspondence.mano_wrist("right", [1, 2, 3], rotation)
    np.testing.assert_array_equal(origin, [1, 2, 3])
    # The flat MANO right hand points its fingers along -x: in the world they follow the wrist frame's +z.
    np.testing.assert_allclose(frame @ [-1, 0, 0], rotation @ [0, 0, 1])
    vertices = np.zeros((2, 778, 3))
    vertices[..., 442, :] = 7
    assert correspondence.human_fingertips(vertices).shape == (2, 5, 3)
    assert (correspondence.human_fingertips(vertices)[:, FINGERS.index("middle")] == 7).all()


@pytest.mark.parametrize("change, message", [
    (lambda c: c["wrist"]["mano_axes_in_wrist_frame"].__setitem__("right", [[1, 0, 0], [0, 1, 0], [0, 0, -1]]),
     "rotation matrix"),
    (lambda c: c["fingertips"]["mano_vertices"].__setitem__("index", 778), "vertex ids"),
    (lambda c: c["fingertips"]["mano_vertices"].pop("pinky"), "expected"),
    (lambda c: c["fingertips"]["robot"]["thumb"].__setitem__("body", "right_thumb_fingertip"), "'{side}' body"),
])
def test_invalid_correspondences_are_rejected(tmp_path, monkeypatch, change, message):
    data = OmegaConf.to_container(OmegaConf.load(config_directory() / "evaluation/hands/sharpa_wave/correspondence.yaml"))
    change(data)
    (tmp_path / "evaluation/hands/sharpa_wave").mkdir(parents=True)
    OmegaConf.save(OmegaConf.create(data), tmp_path / "evaluation/hands/sharpa_wave/correspondence.yaml")
    monkeypatch.setattr(module, "config_directory", lambda: tmp_path)
    with pytest.raises(ValueError, match=message):
        load_correspondence("sharpa_wave")
    assert load_correspondence("unknown_hand") is None
