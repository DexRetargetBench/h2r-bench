"""ARCTIC resampling and part scales keep the source clock and scale each part's physics."""

import numpy as np

from h2r_bench.preprocess.bundle import load_bundle
from h2r_bench.preprocess.pipeline import preprocess_human_demo


def test_resampled_scaled_window_keeps_source_clock_and_scales_part_physics(prepared, demo_config):
    import trimesh

    scaled = load_bundle(preprocess_human_demo(dict(
        demo_config, start=1, end=5, sampling={"frequency_hz": 60.}, object_scales={"top": 1.2})))
    np.testing.assert_allclose(scaled.arrays["source_time_s"], 1/30 + np.arange(7)/60)
    assert len(scaled.arrays["left_vertices_m"]) == 7
    assert scaled.scene["environment"] == prepared.scene["environment"]
    assert scaled.reference["object_geometry"]["object_scales"] == {"bottom": 1., "top": 1.2}
    for name, scale in [("bottom", 1.), ("top", 1.2)]:
        visual = scaled.scene["resources"][name]["visual"]
        a, b = [trimesh.load_mesh(bundle.path / visual, process=False) for bundle in (prepared, scaled)]
        np.testing.assert_allclose(b.bounds, a.bounds * scale, atol=1e-8)
        a, b = [bundle.scene["compiled"]["parts"][name] for bundle in (prepared, scaled)]
        assert b["mass_kg"] == a["mass_kg"]
        np.testing.assert_allclose(b["com_m"], np.array(a["com_m"]) * scale)
        np.testing.assert_allclose(b["inertia_kg_m2"], np.array(a["inertia_kg_m2"]) * scale**2, atol=1e-12)
