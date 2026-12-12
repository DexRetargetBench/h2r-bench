"""HRDexDB human sequences: contiguous frames, rotation-matrix MANO, the configured capture-to-task frame."""

import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from h2r_bench.preprocess.hrdexdb import dataset
from h2r_bench.preprocess.quality import VALIDITY_DEFAULTS


def write_sequence(root, frames=5, missing=()):
    hand = root / "human" / "cup" / "3" / "hand" / "mano_params"
    hand.mkdir(parents=True)
    for i in range(frames):
        if i in missing:
            continue
        orient = Rotation.from_euler("z", 10 * i, degrees=True).as_matrix()
        (hand / f"{i:05d}.json").write_text(json.dumps({
            "global_orient": [[orient.tolist()]], "hand_pose": [[np.eye(3).tolist()] * 15],
            "betas": [[0.0] * 10], "transl": [[0.1 * i, 0.0, 0.5]], "joints": [[0.0, 0.0, 0.0]] * 21}))
    poses = (root / "object_6d_pose_v2" / "human")
    poses.mkdir(parents=True)
    values = {}
    for i in range(frames):
        pose = np.eye(4)
        pose[:3, 3] = [0.0, 0.01 * i, 0.4]
        values[f"frame_{i}"] = pose
    np.savez(poses / "cup_3.npz", **values)


def config(transform, start=1, end=4):
    return {"object_name": "cup", "sequence": "3", "start": start, "end": end, "source_to_benchmark": transform,
            "quality": {"validity": VALIDITY_DEFAULTS}}


def test_a_sequence_is_read_in_the_configured_task_frame(tmp_path, synthetic_mano):
    write_sequence(tmp_path)
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_euler("x", 90, degrees=True).as_matrix()  # capture y -> task z
    transform[:3, 3] = [0, 0, 1.0]
    reference, arrays = dataset.read_sequence(tmp_path, config(transform.tolist()), tmp_path)
    assert reference["source_frame_range"] == [1, 4] and reference["mano"]["sides"] == ["right"]
    np.testing.assert_allclose(arrays["time_s"], [0, 1 / 30, 2 / 30])
    np.testing.assert_allclose(arrays["part_pos_m"][:, 0], [[0, -.4, 1.01], [0, -.4, 1.02], [0, -.4, 1.03]], atol=1e-12)
    np.testing.assert_allclose(arrays["right_mano_trans"][0], [.1, -.5, 1.0], atol=1e-12)  # rest wrist is zero here
    wrist = Rotation.from_quat(arrays["right_mano_quat"][0, 0], scalar_first=True)
    expected = Rotation.from_matrix(transform[:3, :3]) * Rotation.from_euler("z", 10, degrees=True)
    assert (wrist.inv() * expected).magnitude() < 1e-9
    assert "left_mano_quat" not in arrays


def test_missing_frames_are_rejected(tmp_path):
    write_sequence(tmp_path, missing=(2,))
    with pytest.raises(ValueError, match="not contiguous"):
        dataset.read_sequence(tmp_path, config(np.eye(4).tolist()), tmp_path)


def test_an_unsupported_source_appearance_is_drawn_untextured(tmp_path):
    trimesh = pytest.importorskip("trimesh")

    from h2r_bench.preprocess.hrdexdb import assets

    folder = tmp_path / "assets" / "mesh_v2" / "cup"
    folder.mkdir(parents=True)
    source = folder / "cup.obj"
    source.write_text("mtllib missing.mtl\nusemtl a\nv 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nvt 0 0\nvt 1 0\nvt 0 1\n"
                      "f 1/1 2/2 3/3\nf 1/1 2/2 4/3\n")
    assert "missing.mtl" in assets.unsupported_appearance(source)
    assert assets.extra_inputs(tmp_path, {"cup": source}) == {}
    target = tmp_path / "cup_visual.obj"
    assets.export_visual(source, trimesh.creation.box(), target)
    info = json.loads(target.with_suffix(".appearance.json").read_text())
    assert info["status"] == "untextured" and "missing.mtl" in info["reason"]
