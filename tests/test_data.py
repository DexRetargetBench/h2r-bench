"""Selection and extraction of download-data (no network)."""

import io
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest

from h2r_bench.data.download import RAW_SOURCES, resolve_datasets, _extract_archives

ROOT = Path(__file__).parent.parent


def test_dataset_selection_expands_all_drops_repeats_and_refuses_unknown():
    assert resolve_datasets(["all"]) == sorted(RAW_SOURCES)
    assert resolve_datasets(["taco", "dexterhand", "taco"]) == ["taco", "dexterhand"]
    with pytest.raises(SystemExit, match="h2o"):
        resolve_datasets(["h2o"])


def test_raw_source_revisions_are_pinned_in_the_docs():
    for name, source in RAW_SOURCES.items():
        docs = (ROOT / f"docs/datasets/{name}.md").read_text()
        assert source.revision in docs and source.repo in docs, name


def test_zip_and_tar_archives_are_extracted_and_removed(tmp_path):
    with zipfile.ZipFile(tmp_path / "Hand_Poses.zip", "w") as bundle:
        bundle.writestr("Hand_Poses/seq/a.pkl", b"zip")
    with tarfile.open(tmp_path / "object_repair.tar", "w") as bundle:
        info = tarfile.TarInfo("object_repair/obj_desc.json")
        info.size = 3
        bundle.addfile(info, io.BytesIO(b"tar"))
    _extract_archives(tmp_path)
    assert (tmp_path / "Hand_Poses/seq/a.pkl").read_bytes() == b"zip"
    assert (tmp_path / "object_repair/obj_desc.json").read_bytes() == b"tar"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["Hand_Poses", "object_repair"]


def test_completed_raw_download_is_not_fetched_again(tmp_path, monkeypatch):
    from h2r_bench.data import download

    calls = []
    monkeypatch.setattr(download, "_snapshot", lambda repo, revision, patterns, target: (
        calls.append(repo), target.mkdir(parents=True, exist_ok=True)))
    download.download_raw(tmp_path, ["dexterhand"])
    download.download_raw(tmp_path, ["dexterhand"])
    assert len(calls) == 1 and download.raw_complete(tmp_path / "raw/dexterhand", RAW_SOURCES["dexterhand"])


def test_missing_dependency_is_reported_before_anything_is_created(tmp_path, monkeypatch):
    from h2r_bench.data import download

    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    with pytest.raises(SystemExit, match="uv run --extra data"):
        download.main(["--dest", str(tmp_path / "data")])
    assert not (tmp_path / "data").exists()
