"""HOT3D clock, geometry and task-boundary checks without licensed source data."""

from copy import deepcopy
import csv
import json
from pathlib import Path
import shutil

import numpy as np
from omegaconf import OmegaConf
import pytest

trimesh = pytest.importorskip("trimesh")
Image = pytest.importorskip("PIL.Image")

from h2r_bench.preprocess.config import preprocess_directory
from h2r_io.files import sha256
from h2r_bench.preprocess.bundle import load_bundle
from h2r_bench.preprocess.config import compose_config, check_keys
from h2r_bench.preprocess import collision_geometry as collision_module
from h2r_bench.preprocess.hot3d import dataset
from h2r_bench.preprocess.hot3d.assets import load_mesh, export_visual
from h2r_bench.preprocess.pipeline import preprocess_human_demo
from h2r_bench.preprocess.resample import resample, validate_sampling

VERSION = "v0.2"  # Tests name one suite version explicitly.


@pytest.fixture
def hot_config(tmp_path, monkeypatch, synthetic_mano):
    root = tmp_path / "hot3d"
    rec = root / "aria/P0001_test"
    rec.mkdir(parents=True)
    (root / "assets").mkdir()
    mesh = trimesh.creation.box([.1, .1, .1])
    mesh.export(root / "assets/10.glb")
    (root / "assets/instance.json").write_text('{"10": {"rigidity": "rigid"}}')
    model_dir = tmp_path / "mano"
    model_dir.mkdir()
    for side in ("LEFT", "RIGHT"):
        (model_dir / f"MANO_{side}.pkl").write_bytes(b"test decoder is injected")
    stamps = 50_000_000_000_000 + np.array([0, 33_400_000, 66_600_000, 100_100_000, 133_500_000,
                                         166_700_000, 200_100_000, 233_600_000, 266_900_000])
    meta = dict(version=4, have_hand_object_pose_gt=True, headset="Aria", recording_name="P0001_test",
                participant_id="P0001", object_uids=["10"])
    (rec / "metadata.json").write_text(json.dumps(meta))
    with (rec / "mano_hand_pose_trajectory.jsonl").open("w") as f:
        for t in stamps:
            for offset in (0, 100_000):
                f.write(json.dumps(dict(timestamp_ns=int(t)+offset, hand_poses={"0": {}, "1": {}})) + "\n")
    with (rec / "dynamic_objects.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["object_uid", "timestamp[ns]", *[f"t_wo_{a}[m]" for a in "xyz"], *[f"q_wo_{a}" for a in "wxyz"]])
        for t in stamps:
            writer.writerow(["10", int(t), .2, .1, .3, 1, 0, 0, 0])
    (rec / "headset_trajectory.csv").write_text("t_wo_x[m],t_wo_y[m],t_wo_z[m]\n0,0,1\n")

    def params(frames, *_args):
        return dict(quat=np.tile([1., 0, 0, 0], (len(frames), 16, 1)),
                    trans=np.zeros((len(frames), 3)), shape=np.zeros(10))

    def collision(mesh, _settings, _cache, destination, name):
        filename = f"{name}_collision.obj"
        mesh.convex_hull.export(destination / filename)
        return [f"meshes/{filename}"]

    monkeypatch.setattr(dataset, "parameters", params)
    monkeypatch.setattr(collision_module, "build_collision", collision)
    c = OmegaConf.to_container(compose_config(VERSION, [
        "+hot3d/sequences@_global_=P0001_9b6feab7_seg017",
        f"input.hot3d_root={root}", f"input.mano_root={model_dir}", f"output_root={tmp_path / 'output'}", f"collision_cache={tmp_path / 'collision'}",
    ]), resolve=True)
    c.update(start=1, end=9)
    c["selection"].update(recording="P0001_test", target_uid="10", native_range=[1, 9],
        timestamp_bounds_ns=[int(stamps[1]), int(stamps[-1])], source_to_benchmark=np.eye(4).tolist(),
        source_checksums={name: sha256(rec / name) for name in dataset.SOURCE_FILES})
    c["physical"]["excluded_source_ids"] = []
    c["physical"]["bodies"] = {"target": dict(source_id="10", mass_kg=.1, com_m=[0, 0, 0],
        inertia_kg_m2=np.diag([.001]*3).tolist(), provenance="benchmark_nominal", basis="Synthetic test box",
        source_mesh_sha256=sha256(root / "assets/10.glb"))}
    c["scene"]["table"].update(height_m=0., center_xy_m=[0., 0.], size_xy_m=[1., 1.])
    return c


def test_all_profiles_fix_native_windows_and_upstream_identity():
    root = preprocess_directory(VERSION) / "hot3d"
    selection = OmegaConf.load(root / "sequences.yaml")
    clips = [clip for profiles in selection.values() for clip in profiles]
    assert clips
    for clip in clips:
        c = OmegaConf.to_container(compose_config(VERSION, [f"+hot3d/sequences@_global_={clip}"]), resolve=True)
        check_keys(c)
        s = c["selection"]
        assert s["clip_id"] == clip and s["native_range"] == [c["start"], c["end"]]
        a, b = s["upstream"]["filtered_range"]
        u, v = s["retained_filtered_range"]
        assert a <= u < v <= b and v-u == c["end"]-c["start"]
        assert s["upstream"]["frames_60hz"] == 2*(b-a)+39
        assert c["physical"]["bodies"]["target"]["source_id"] == s["target_uid"]
        assert c["physical"]["scoring_parts"] == ["target"]


def test_irregular_native_clock_is_preserved_and_sealed(hot_config):
    ref, raw = dataset.read_sequence(hot_config["input"]["hot3d_root"], hot_config, hot_config["input"]["mano_root"])
    assert ref["source_frame_count"] == 9  # Near-duplicate stream stamps are not frames.
    assert raw["source_frame"].tolist() == list(range(1, 9))
    assert raw["source_time_s"][0] == pytest.approx(.0334)
    assert not np.allclose(np.diff(raw["source_time_s"]), 1/30)
    sampled, arrays = resample(ref, raw, 30)
    validate_sampling(sampled, arrays)
    assert sampled["duration_s"] == 7/30
    assert len(arrays["time_s"]) == 8
    assert sampled["sampling"]["omitted_tail_s"] > 0
    tampered = deepcopy(sampled)
    tampered["source_clock"]["timestamps_ns"][2] += 1_000_000
    with pytest.raises(ValueError, match="mapping"):
        validate_sampling(tampered, arrays)
    tampered["source_clock"]["timestamps_ns"][2] += 100_000_000
    with pytest.raises(ValueError, match="timestamps"):
        validate_sampling(tampered, arrays)


def test_missing_target_is_rejected_instead_of_compressing_time(hot_config):
    rec = Path(hot_config["input"]["hot3d_root"]) / "aria/P0001_test"
    path = rec / "dynamic_objects.csv"
    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines[:4] + lines[5:]) + "\n")
    with pytest.raises(ValueError, match="source files differ"):
        dataset.read_sequence(rec.parents[1], hot_config, "unused")
    hot_config["selection"]["source_checksums"][path.name] = sha256(path)
    with pytest.raises(ValueError, match="Incomplete source sample"):
        dataset.read_sequence(rec.parents[1], hot_config, "unused")


def test_glb_node_transform_and_texture_survive_export(tmp_path):
    from trimesh.visual.texture import TextureVisuals
    from trimesh.visual.material import PBRMaterial
    mesh = trimesh.creation.box([.1, .2, .3])
    mesh.visual = TextureVisuals(uv=np.full((len(mesh.vertices), 2), .5),
                               material=PBRMaterial(baseColorTexture=Image.new("RGB", (4, 4), "blue")))
    scene = trimesh.Scene()
    transform = np.eye(4)
    transform[:3, 3] = [.2, .3, .4]
    scene.add_geometry(mesh, transform=transform)
    source = tmp_path / "source.glb"
    scene.export(source)
    loaded = load_mesh(source)
    np.testing.assert_allclose(loaded.centroid, transform[:3, 3], atol=1e-7)
    path = tmp_path / "target_visual.obj"
    export_visual(source, loaded, path)
    info = json.loads(path.with_suffix(".appearance.json").read_text())
    assert info["status"] == "textured" and (tmp_path / info["image"]).is_file()
    scene.add_geometry(mesh, node_name="second")
    scene.export(source)
    with pytest.raises(ValueError, match="one HOT3D geometry node"):
        load_mesh(source)


def test_uid_keyed_object_scale_reaches_glb_geometry(hot_config):
    original = load_bundle(preprocess_human_demo(hot_config))
    hot_config['object_scales'] = {'10': .95}
    scaled = load_bundle(preprocess_human_demo(hot_config))
    assert scaled.reference['object_geometry']['object_scales'] == {'target': .95}
    resource = scaled.scene['resources']['target']
    for path in [resource['visual'], *resource['collision']]:
        a, b = [trimesh.load_mesh(bundle.path / path, process=False) for bundle in (original, scaled)]
        np.testing.assert_allclose(b.bounds, a.bounds * .95, atol=1e-8)


def test_physical_task_runs_on_the_native_window(hot_config, tmp_path):
    import mujoco
    from h2r_bench.evaluation.task import prepare_task, load_task
    from h2r_bench.evaluation.specification import prepare_spec, compose_config as metric_config, load_spec
    from h2r_bench.robots.model import prepare_robot, compose_config as robot_config

    bundle = load_bundle(preprocess_human_demo(hot_config))
    assert json.loads((bundle.path / "readiness.json").read_text())["ready"]
    robot = prepare_robot(OmegaConf.to_container(robot_config(VERSION, [f"output_root={tmp_path / 'robots'}"]), resolve=True))
    task_path = prepare_task(bundle.path, robot, tmp_path / "task")
    _, task = load_task(task_path)
    assert task["end_tick"] == round(7 / 30 / task["dt_s"])
    _, spec = load_spec(prepare_spec(task_path, tmp_path / "metrics",
                                     OmegaConf.to_container(metric_config().metrics, resolve=True)))
    assert spec["parts"] == ["target"] and spec["n_frames"] == 8
    model = mujoco.MjModel.from_xml_path(str(task_path / task["scene"]))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("reference_initial").id)
    mujoco.mj_forward(model, data)
    initial_z = data.body("object_target").xpos[2]
    for _ in range(24):
        mujoco.mj_step(model, data)
    assert np.isfinite(data.qpos).all() and data.body("object_target").xpos[2] < initial_z


def test_background_support_must_be_stationary_throughout_window(hot_config):
    root = Path(hot_config['input']['hot3d_root'])
    rec = root / 'aria/P0001_test'
    meta = json.loads((rec / 'metadata.json').read_text())
    meta['object_uids'].append('20')
    (rec / 'metadata.json').write_text(json.dumps(meta))
    shutil.copyfile(root / 'assets/10.glb', root / 'assets/20.glb')
    path = rec / 'dynamic_objects.csv'
    rows = list(csv.DictReader(path.open()))
    with path.open('a') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        for index, row in enumerate(rows):
            # Supports the target at both endpoints, but moves in between.
            writer.writerow({**row, 'object_uid': '20', 't_wo_z[m]': .2,
                             't_wo_x[m]': .23 if index == 4 else .2})
    hot_config['selection']['source_checksums'] = {name: sha256(rec / name) for name in dataset.SOURCE_FILES}
    hot_config['physical']['excluded_source_ids'] = ['20']
    bundle = load_bundle(preprocess_human_demo(hot_config))
    assert any(e['source_id'] is not None for e in bundle.scene['environment'].values())
    assert 'unresolved_support' in json.loads((bundle.path / 'readiness.json').read_text())['reasons']
    support = json.loads((bundle.path / 'support.json').read_text())
    assert any('moves within' in item['reason'] for item in support['unresolved'])
