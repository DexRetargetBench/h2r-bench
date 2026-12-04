"""Dataset and MANO roots are checked before any source data is read."""

import re

import pytest

from h2r_bench.preprocess import arctic
from h2r_bench.preprocess.datasets import roots


def config(dataset, root, mano):
    return {"dataset": dataset, "input": {f"{dataset}_root": root, "mano_root": mano}}


@pytest.fixture
def mano(tmp_path):
    path = tmp_path / "mano"
    path.mkdir()
    for side in ("LEFT", "RIGHT"):
        (path / f"MANO_{side}.pkl").write_bytes(b"model")
    return path


def test_roots_name_the_missing_variable_or_directory(tmp_path, mano):
    with pytest.raises(ValueError, match="Set H2R_TACO_ROOT and H2R_MANO_ROOT"):
        roots(config("taco", None, str(mano)))
    with pytest.raises(ValueError, match=re.escape(f"H2R_TACO_ROOT is not a directory: {tmp_path / 'taco'}")):
        roots(config("taco", str(tmp_path / "taco"), str(mano)))
    (mano / "MANO_RIGHT.pkl").unlink()
    with pytest.raises(ValueError, match=re.escape(f"MANO_RIGHT.pkl not found in {mano}")):
        roots(config("taco", str(tmp_path), str(mano)))


def test_arctic_uses_the_shared_check_and_the_extracted_download_layout(tmp_path, mano):
    with pytest.raises(ValueError, match="Set H2R_ARCTIC_ROOT and H2R_MANO_ROOT"):
        arctic.roots(config("arctic", str(tmp_path), None))
    with pytest.raises(ValueError, match="raw_seqs not found"):
        arctic.roots(config("arctic", str(tmp_path), str(mano)))
    data = tmp_path / "unpack/arctic_data/data"
    (data / "raw_seqs").mkdir(parents=True)
    assert arctic.roots(config("arctic", str(tmp_path), str(mano))) == (data, mano)
