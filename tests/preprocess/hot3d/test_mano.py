"""The mirrored left shape basis (HOT3D) must be applied once, also to already corrected assets."""

from types import SimpleNamespace

import pytest

smplx = pytest.importorskip("smplx")
torch = pytest.importorskip("torch")

from h2r_io import mano


@pytest.mark.parametrize("asset_is_corrected", [False, True])
def test_nonzero_shape_is_mirrored_without_mutating_assets(monkeypatch, asset_is_corrected):
    mirror = torch.tensor([-1., 1., 1.])
    template = torch.tensor([[.1, .2, .3], [.4, .5, .6]])
    right_dirs = torch.arange(12, dtype=torch.float32).reshape(2, 3, 2) / 10
    left_dirs = right_dirs * mirror[None, :, None] if asset_is_corrected else right_dirs.clone()
    assets = {True: right_dirs.clone(), False: left_dirs.clone()}

    class ShapeModel:
        def __init__(self, _path, *, is_rhand, **_kwargs):
            self.shapedirs = assets[is_rhand].clone()
            self.v_template = template.clone() if is_rhand else template * mirror

        def eval(self):
            return self

        def __call__(self, betas):
            return SimpleNamespace(vertices=self.v_template + torch.einsum("vci,bi->bvc", self.shapedirs, betas))

    monkeypatch.setattr(smplx, "MANO", ShapeModel)
    mano.model.cache_clear()
    try:
        left = mano.model("synthetic", "left", True)
        right = mano.model("synthetic", "right")
        betas = torch.tensor([[.7, -.3], [-.4, .8]])
        torch.testing.assert_close(left(betas).vertices, right(betas).vertices * mirror)
        # Reusing a cached left model must not undo the correction.
        assert mano.model("synthetic", "left", True) is left
        torch.testing.assert_close(left(betas).vertices, right(betas).vertices * mirror)
        torch.testing.assert_close(right.shapedirs, right_dirs)
        torch.testing.assert_close(assets[True], right_dirs)
        torch.testing.assert_close(assets[False], left_dirs)
    finally:
        mano.model.cache_clear()
