"""Texture identity, geometry/UV matching and actual diffuse-texture binding."""

import os
import json
import shutil
from types import SimpleNamespace

import numpy as np
import pytest

from h2r_bench.evaluation.visualization.appearance import bind_textures
from h2r_io.files import sha256
from h2r_bench.preprocess.appearance import appearance_inputs, export_appearance


GLASS = {"rgba": [.82, .92, .96, .38], "specular": .85, "shininess": .8,
         "reflectance": 0., "basis": "Authored translucent glass approximation"}


def seal(recording):
    """Record the current files as the sealed contents of the demo that holds the visual mesh."""
    root = recording.task_path
    files = {p.relative_to(root).as_posix(): sha256(p) for p in root.rglob("*") if p.is_file() and p.name != "demo.json"}
    (root / "demo.json").write_text(json.dumps({"files": files}))


def remove_source_material(original):
    path = original / "bottom.obj"
    path.write_text('\n'.join(line for line in path.read_text().splitlines()
                              if not line.startswith(('mtllib ', 'usemtl '))) + '\n')


@pytest.fixture
def appearance(tmp_path):
    mujoco = pytest.importorskip("mujoco")
    Image = pytest.importorskip("PIL.Image")
    task, original = tmp_path / "task", tmp_path / "assets/box"
    task.mkdir()
    original.mkdir(parents=True)
    # A thin closed box. The top UV maps image-left to world-left, image-top to +Y.
    vertices = np.array([[-1,-1,0], [1,-1,0], [1,1,0], [-1,1,0],
                         [-1,-1,-.1], [1,-1,-.1], [1,1,-.1], [-1,1,-.1]])
    faces = ['1/1 2/2 3/3', '1/1 3/3 4/4', '5/1 8/4 7/3', '5/1 7/3 6/2',
             '1/1 5/2 6/3', '1/1 6/3 2/4', '2/1 6/2 7/3', '2/1 7/3 3/4',
             '3/1 7/2 8/3', '3/1 8/3 4/4', '4/1 8/2 5/3', '4/1 5/3 1/4']
    def obj(scale):
        return ('mtllib material_0.mtl\nusemtl paint\n'
                + ''.join('v ' + ' '.join(map(str, v * scale)) + '\n' for v in vertices)
                + 'vt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\n'
                + ''.join('f ' + f + '\n' for f in faces))
    (original / "bottom.obj").write_text(obj(1000))
    (task / "bottom.obj").write_text(obj(1))
    (original / "material.mtl").write_text('newmtl paint\nmap_Kd colors.png\n')
    pixels = np.zeros((32, 32, 3), dtype=np.uint8)
    pixels[:16,:16] = [255, 0, 0]
    pixels[:16,16:] = [0, 255, 0]
    pixels[16:,:16] = [0, 0, 255]
    pixels[16:,16:] = [255, 255, 0]
    Image.fromarray(pixels).save(original / "colors.png")
    (task / "scene.xml").write_text('''<mujoco><asset><mesh name="bottom_visual" file="bottom.obj"/></asset>
      <worldbody><body name="bottom"><geom name="bottom_visual" mesh="bottom_visual" type="mesh"
      contype="0" conaffinity="0"/></body></worldbody></mujoco>''')
    # The visual mesh is a sealed file of the task's demo; here the demo is the scene directory itself.
    recording = SimpleNamespace(task_path=task, task={"object": {"parts": {"bottom": "bottom"}}, "demo": str(task)})
    seal(recording)
    spec = mujoco.MjSpec.from_file(str(task / "scene.xml"))
    output = tmp_path / "render"
    output.mkdir()
    return spec, recording, original, output


def test_packaged_texture_binds_without_dataset_files_or_physics_changes(appearance):
    import mujoco
    spec, recording, original, output = appearance
    before = spec.compile()
    export_appearance(original / "bottom.obj", recording.task_path / "bottom.obj", .001)
    seal(recording)
    sealed = {p: p.read_bytes() for p in recording.task_path.iterdir()}
    source_image = sha256(original / "colors.png")
    shutil.rmtree(original)  # Evaluation only needs the common asset contract.
    info = bind_textures(spec, recording, None, output)["bottom"]
    after = spec.compile()
    material = after.geom_matid[after.geom("bottom_visual").id]
    texture = after.mat_texid[material, mujoco.mjtTextureRole.mjTEXROLE_RGB]
    assert texture >= 0 and after.tex_width[texture] == after.tex_height[texture] == 32
    assert info["status"] == "textured" and info["declared_mtllib"] == "material_0.mtl"
    assert info["source_image_sha256"] == source_image
    assert sha256(output / info["image"]) == info["image_sha256"]
    assert all(p.read_bytes() == content for p, content in sealed.items())
    for key in ("body_mass", "body_inertia", "geom_pos", "geom_quat", "geom_contype", "mesh_vert"):
        np.testing.assert_array_equal(getattr(before, key), getattr(after, key))


@pytest.mark.parametrize("change", ["geometry", "uv", "escape"])
def test_wrong_assets_fail_explicitly(appearance, change):
    _, recording, original, _ = appearance
    path = original / "bottom.obj"
    if change == "geometry":
        path.write_text(path.read_text().replace('v -1000.0', 'v -2000.0', 1))
    elif change == "uv":
        path.write_text(path.read_text().replace('vt 0 0', 'vt .5 .5'))
    else:
        (original / "material.mtl").write_text('newmtl paint\nmap_Kd ../colors.png\n')
    with pytest.raises((ValueError, FileNotFoundError)):
        export_appearance(path, recording.task_path / "bottom.obj", .001)


@pytest.mark.parametrize("change", ["image", "manifest", "mesh_binding"])
def test_packaged_appearance_rejects_tampering(appearance, change):
    spec, recording, original, output = appearance
    mesh = recording.task_path / "bottom.obj"
    info = export_appearance(original / "bottom.obj", mesh, .001)
    seal(recording)
    manifest = mesh.with_suffix(".appearance.json")
    if change == "image":
        (mesh.parent / info["image"]).write_bytes(b"changed")
    elif change == "manifest":
        manifest.write_text('{}')
    else:
        info["mesh_sha256"] = "wrong mesh"
        manifest.write_text(json.dumps(info))
        seal(recording)
    with pytest.raises(ValueError, match="sealed demo asset|match visual mesh"):
        bind_textures(spec, recording, None, output)


def test_source_without_texture_is_explicit_and_portable(appearance):
    spec, recording, original, output = appearance
    (original / "NO_TEXTURE").touch()
    (original / "TRANSPARENT").touch()
    (original / "material.mtl").unlink()
    mesh = recording.task_path / "bottom.obj"
    info = export_appearance(original / "bottom.obj", mesh, .001)
    assert info["status"] == "untextured" and info["reason"] == "NO_TEXTURE"
    assert info["source_flags"] == ["NO_TEXTURE", "TRANSPARENT"]
    seal(recording)
    result = bind_textures(spec, recording, None, output)["bottom"]
    assert result["status"] == "untextured"
    assert spec.compile().ntex == 0


def test_uv_seam_vertex_splits_preserve_surface_and_texture(appearance):
    from h2r_bench.preprocess.appearance import read_obj

    _, recording, original, _ = appearance
    source, mesh = original / "bottom.obj", recording.task_path / "bottom.obj"
    vertices, uv, faces, face_uv = read_obj(source)[:4]
    # Export each triangle with separate vertices, just as a seam can require.
    mesh.write_text(''.join('v ' + ' '.join(map(str, p * .001)) + '\n' for p in vertices[faces].reshape(-1, 3))
                    + ''.join('vt ' + ' '.join(map(str, p)) + '\n' for p in uv[face_uv].reshape(-1, 2))
                    + ''.join(f'f {i}/{i} {i+1}/{i+1} {i+2}/{i+2}\n' for i in range(1, faces.size, 3)))
    assert export_appearance(source, mesh, .001)["status"] == "textured"


def test_texture_dependencies_participate_in_preprocessing_identity(appearance):
    _, _, original, _ = appearance
    meshes = {"bottom": original / "bottom.obj"}
    before = appearance_inputs(meshes)
    (original / "colors.png").write_bytes(b"different image")
    after = appearance_inputs(meshes)
    assert before["appearance_bottom_image"]["sha256"] != after["appearance_bottom_image"]["sha256"]


@pytest.mark.parametrize("external", [False, True])
def test_authored_glass_changes_display_only(appearance, external):
    spec, recording, original, output = appearance
    remove_source_material(original)
    mesh = recording.task_path / "bottom.obj"
    before = spec.compile()
    original_bytes = mesh.read_bytes()
    assets = output / 'assets' if external else None
    export_appearance(original / "bottom.obj", mesh, .001, fallback=GLASS, output_dir=assets)
    seal(recording)
    info = bind_textures(spec, recording, assets, output)['bottom']
    after = spec.compile()
    assert info['display_material_source'] == 'benchmark_authored'
    np.testing.assert_allclose(after.geom('bottom_visual').rgba, GLASS['rgba'])
    assert after.ntex == 0
    for key in ('body_mass', 'body_inertia', 'geom_pos', 'geom_quat', 'geom_contype', 'mesh_vert'):
        np.testing.assert_array_equal(getattr(before, key), getattr(after, key))
    assert mesh.read_bytes() == original_bytes
    if external:
        assert not mesh.with_suffix('.appearance.json').exists()


@pytest.mark.parametrize('source_kind', ['texture', 'material', 'vertex_colors'])
def test_fallback_cannot_replace_original_appearance(appearance, source_kind):
    _, recording, original, _ = appearance
    if source_kind == 'material':
        (original / 'NO_TEXTURE').touch()  # Still has a source material declaration.
    elif source_kind == 'vertex_colors':
        remove_source_material(original)
        path = original / 'bottom.obj'
        path.write_text('\n'.join(line + ' 1 0 0' if line.startswith('v ') else line
                                  for line in path.read_text().splitlines()) + '\n')
    with pytest.raises(ValueError, match='cannot replace source'):
        export_appearance(original / 'bottom.obj', recording.task_path / 'bottom.obj', .001, fallback=GLASS)


@pytest.mark.parametrize('override', [{'rgba': [0, 1, 2, .3]}, {'roughness': .2}, {'basis': ''}])
def test_invalid_authored_material_is_rejected(appearance, override):
    _, recording, original, _ = appearance
    remove_source_material(original)
    with pytest.raises(ValueError, match='Appearance'):
        export_appearance(original / 'bottom.obj', recording.task_path / 'bottom.obj', .001,
                          fallback={**GLASS, **override})


@pytest.mark.skipif(os.environ.get("MUJOCO_GL") not in ("egl", "osmesa"), reason="Requires headless GL")
def test_rendered_uv_orientation_and_diffuse_color(appearance):
    import mujoco
    spec, recording, original, output = appearance
    export_appearance(original / "bottom.obj", recording.task_path / "bottom.obj", .001)
    seal(recording)
    bind_textures(spec, recording, None, output)
    model = spec.compile()
    model.vis.headlight.ambient = [1, 1, 1]
    model.vis.headlight.diffuse = [0, 0, 0]
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    camera = mujoco.MjvCamera()
    camera.lookat, camera.distance, camera.elevation, camera.azimuth = [0,0,0], 4, -90, 90
    with mujoco.Renderer(model, height=240, width=240) as renderer:
        renderer.update_scene(data, camera=camera)
        pixels = renderer.render()
    # Azimuth 90 looks along -Y; image left is world -X, image top is world +Y.
    colors = [pixels[y,x].astype(float) for y,x in [(90,90),(90,150),(150,90),(150,150)]]
    red, green, blue, yellow = colors
    assert red[0] > 2 * max(red[1:])
    assert green[1] > 2 * max(green[0], green[2])
    assert blue[2] > 2 * max(blue[:2])
    assert min(yellow[:2]) > 2 * yellow[2]
