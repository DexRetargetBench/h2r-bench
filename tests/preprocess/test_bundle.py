import json

import numpy as np
import pytest

from h2r_bench.preprocess.bundle import frame_window, load_bundle
from h2r_bench.preprocess.pipeline import preprocess_human_demo


def test_cache_hit_and_source_window_keep_physics(prepared, demo_config, monkeypatch):
    from h2r_io import mano

    def no_decode(*args, **kwargs):
        raise AssertionError("Cached input must not rerun MANO")

    with monkeypatch.context() as cached:
        cached.setattr(mano, "decode", no_decode)
        assert preprocess_human_demo(demo_config) == prepared.path
    # A window is a package of its own, next to the full sequence.
    cropped = load_bundle(preprocess_human_demo(dict(demo_config, start=1, end=5)))
    assert cropped.path.parent == prepared.path.parent and cropped.path != prepared.path
    for key in ("parts", "joints", "roots", "geoms", "options"):
        assert cropped.scene["compiled"][key] == prepared.scene["compiled"][key]
    with np.load(cropped.path / "sampling.npz") as sampling:
        np.testing.assert_array_equal(sampling["source_frame"], [1, 2, 3, 4])
    np.testing.assert_allclose(cropped.arrays["time_s"], np.arange(4) / 30)
    np.testing.assert_array_equal(cropped.arrays["left_vertices_m"], prepared.arrays["left_vertices_m"][1:5])
    np.testing.assert_array_equal(cropped.arrays["left_mano_shape"], prepared.arrays["left_mano_shape"])


def test_code_change_rebuilds_same_identity_and_settings_change_it(prepared, demo_config, monkeypatch):
    from h2r_bench.preprocess import pipeline

    digest, decode, calls = pipeline.sha256, pipeline.decode_reference, []
    monkeypatch.setattr(pipeline, "sha256", lambda p: "0" * 64 if p.name == "quaternion.py" else digest(p))
    monkeypatch.setattr(pipeline, "decode_reference", lambda *args: calls.append(1) or decode(*args))
    rebuilt = load_bundle(preprocess_human_demo(demo_config))
    # Changed code is rebuilt into a new directory; the same files keep the same identity.
    assert calls and rebuilt.path != prepared.path and rebuilt.manifest == prepared.manifest
    # Code that builds something else for the same recipe is refused until the revision gives it a new identity.
    monkeypatch.setattr(pipeline, "sha256", lambda p: "1" * 64 if p.name == "quaternion.py" else digest(p))
    monkeypatch.setattr(pipeline, "decode_reference", lambda reference, arrays, *rest: (
        decode(reference, arrays, *rest), arrays.update(part_pos_m=arrays["part_pos_m"] + 1e-3)))
    with pytest.raises(ValueError, match="built before"):
        preprocess_human_demo(demo_config)
    monkeypatch.setattr(pipeline, "RECIPE_REVISION", pipeline.RECIPE_REVISION + 1)
    assert load_bundle(preprocess_human_demo(demo_config)).manifest["demo_id"] != prepared.manifest["demo_id"]
    monkeypatch.setattr(pipeline, "RECIPE_REVISION", pipeline.RECIPE_REVISION - 1)
    monkeypatch.setattr(pipeline, "decode_reference", decode)
    friction = demo_config["scene"]["contact"]["friction"][0] + .2
    demo_config["scene"]["contact"]["friction"][0] = friction
    changed = load_bundle(preprocess_human_demo(demo_config))
    assert changed.manifest["input_key"] != prepared.manifest["input_key"]
    assert changed.scene["compiled"]["geoms"]["table"]["friction"][0] == pytest.approx(friction)


def test_loading_detects_mesh_tampering(prepared):
    mesh = prepared.path / prepared.scene["resources"]["bottom"]["collision"][0]
    mesh.write_text(mesh.read_text() + "\n# changed\n")
    with pytest.raises(ValueError, match="Missing or changed file"):
        load_bundle(prepared.path)


def test_cached_package_needs_its_build_record(prepared, demo_config):
    record = prepared.path.parent / f"{prepared.path.name}.build.json"
    record.write_text(json.dumps({**json.loads(record.read_text()), "cache_key": "0" * 64}))
    with pytest.raises(ValueError, match="different recipe or build"):
        preprocess_human_demo(demo_config)


@pytest.mark.parametrize("start,end", [(-1, 4), (0, 7), (0, 1), (True, 4), (0, 2.5)])
def test_invalid_source_windows(start, end):
    with pytest.raises(ValueError, match="source frames"):
        frame_window(start, end, 6)
