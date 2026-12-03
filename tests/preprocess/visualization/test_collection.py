from omegaconf import OmegaConf
import pytest

from h2r_bench.preprocess.visualization import viser


def test_collection_paths_are_relative_to_manifest(tmp_path):
    path = tmp_path / 'collection.yaml'
    OmegaConf.save(OmegaConf.create({'First': 'first/full', 'Second': 'second/full'}), path)
    assert viser.viewer_bundles({'collection': str(path)}) == {
        'First': tmp_path / 'first/full', 'Second': tmp_path / 'second/full'}
    with pytest.raises(ValueError, match='exactly one'):
        viser.viewer_bundles({'bundle': 'one', 'collection': str(path)})
