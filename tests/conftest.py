"""Small, licensed-data-free source assets for the complete preprocessing path."""

import numpy as np
from omegaconf import OmegaConf
import pytest

from h2r_bench.preprocess.config import compose_config

VERSION = "v0.4"  # Tests name one suite version explicitly.


@pytest.fixture
def synthetic_mano(monkeypatch):
    """Stand in for the licensed MANO model: a small box whose wrist sits at the translation."""
    trimesh = pytest.importorskip("trimesh")
    from h2r_io import mano as common
    from h2r_bench.preprocess import mano, pipeline

    # The synthetic decoder replaces both model packages, including their build provenance.
    version = pipeline.version
    monkeypatch.setattr(pipeline, "version", lambda name: "synthetic" if name in {"smplx", "torch"} else version(name))

    mesh = trimesh.creation.box(extents=[.03, .02, .01])
    vertices = np.resize(mesh.vertices, (778, 3))  # MANO's vertex count; the faces use the first eight.

    def decode(_model_dir, _side, quat, trans, _shape, **_options):
        trans = np.asarray(trans, dtype=float)
        return {"vertices_m": vertices[None] + trans[:, None],
                "joints_m": np.repeat(trans[:, None], 21, axis=1), "faces": mesh.faces.astype(np.int32)}

    monkeypatch.setattr(common, "decode", decode)
    monkeypatch.setattr(common, "rest_wrist", lambda *_args, **_options: np.zeros(3))
    monkeypatch.setattr(mano, "hand_mean", lambda *_args: np.zeros(45))


@pytest.fixture
def demo_config(tmp_path, monkeypatch, synthetic_mano):
    trimesh = pytest.importorskip("trimesh")
    pytest.importorskip("mujoco")
    pytest.importorskip("coacd")
    from h2r_bench.preprocess import collision_geometry

    raw = tmp_path / "arctic"
    sequence = raw / "raw_seqs/s01"
    sequence.mkdir(parents=True)
    objects = np.zeros((6, 7), dtype=np.float32)
    objects[:, 0] = np.arange(6) * .1
    objects[:, 6] = 1100
    np.save(sequence / "box_use_01.object.npy", objects)
    hand = dict(rot=np.zeros((6, 3)), pose=np.zeros((6, 45)), trans=np.zeros((6, 3)),
                shape=np.arange(10, dtype=float), fitting_err=np.zeros(6))
    np.save(sequence / "box_use_01.mano.npy", dict(left=hand, right=hand))
    assets = raw / "meta/object_vtemplates/box"
    assets.mkdir(parents=True)
    for name in ("bottom", "top"):
        trimesh.creation.box(extents=[100, 80, 40]).export(assets / f"{name}.obj")
    (assets / "object_params.json").write_text("{}")
    mano = tmp_path / "mano"
    mano.mkdir()
    for side in ("LEFT", "RIGHT"):
        (mano / f"MANO_{side}.pkl").write_bytes(b"synthetic model; decoder injected")
    ar = tmp_path / "artigrasp/box"
    ar.mkdir(parents=True)
    links = "".join(f'''<link name="{name}"><inertial><origin xyz="0.01 0.02 0" rpy="0 0 .3"/>
        <mass value=".2"/><inertia ixx=".001" iyy=".002" izz=".002" ixy="0" ixz="0" iyz="0"/>
        </inertial></link>''' for name in ("bottom", "top"))
    (ar / "box.urdf").write_text(f'''<robot name="box">{links}<joint name="hinge" type="revolute">
        <origin xyz="0 0 0"/><axis xyz="0 0 -1"/><parent link="bottom"/><child link="top"/>
        <limit lower="0" upper="3" effort="1" velocity="1"/></joint></robot>''')

    def convex(mesh, _settings, _cache, destination, part):
        filename = f"{part}_collision_000.obj"
        mesh.convex_hull.export(destination / filename)
        return [f"meshes/{filename}"]

    monkeypatch.setattr(collision_geometry, "build_collision", convex)
    return OmegaConf.to_container(compose_config(VERSION, [
        "+arctic/sequences@_global_=s01-box_use_01", f"input.arctic_root={raw}", f"input.mano_root={mano}", f"input.artigrasp_root={ar.parent}",
        f"output_root={tmp_path / 'output'}", f"collision_cache={tmp_path / 'collision'}", "scene.table.height_m=1.0",
        "hinge.friction=0.15", "hinge.solimpfriction=[0.9999,0.9999,0.001,0.5,2]",
    ]), resolve=True)


@pytest.fixture
def prepared(demo_config):
    from h2r_bench.preprocess.bundle import load_bundle
    from h2r_bench.preprocess.pipeline import preprocess_human_demo
    return load_bundle(preprocess_human_demo(demo_config))
