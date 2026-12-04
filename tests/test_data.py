"""Selection, extraction and manifest verification of download-data (no network)."""

import io
import json
import sys
import tarfile
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from h2r_bench.data.download import RAW_SOURCES, resolve_datasets, _extract_archives
from h2r_bench.data.manifest import verify_manifest, write_manifest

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


def test_manifest_detects_changed_files_and_skips_missing_ones(tmp_path):
    payload = tmp_path / "demos/taco/seq_x/abc123"
    payload.mkdir(parents=True)
    (payload / "reference.npz").write_bytes(b"npz-bytes")
    (payload / "manifest.json").write_text("{}")  # Only the root manifest is left out of itself.
    manifest = write_manifest(tmp_path)
    assert verify_manifest(manifest) == ([], [])
    (payload / "reference.npz").write_bytes(b"tampered!")
    assert verify_manifest(manifest)[0] == ["demos/taco/seq_x/abc123/reference.npz: sha256 mismatch"]
    (payload / "reference.npz").unlink()
    assert verify_manifest(manifest) == ([], ["demos/taco/seq_x/abc123/reference.npz"])
    manifest.write_text(json.dumps({"format": "other", "files": {}}))
    assert verify_manifest(manifest)[0]


def test_completed_raw_download_is_not_fetched_again(tmp_path, monkeypatch):
    from h2r_bench.data import download

    calls = []
    monkeypatch.setattr(download, "_snapshot", lambda repo, revision, patterns, target: (
        calls.append(repo), target.mkdir(parents=True, exist_ok=True)))
    download.download_raw(tmp_path, ["dexterhand"])
    download.download_raw(tmp_path, ["dexterhand"])
    assert len(calls) == 1 and download.raw_complete(tmp_path / "raw/dexterhand", RAW_SOURCES["dexterhand"])


def test_requested_demos_must_exist_in_the_manifest():
    from h2r_bench.data.download import available_demos

    files = {"demos/taco/seq_x/demo.json": {}, "README.md": {}}
    assert available_demos(files, ["taco", "oakink2"], requested_all=True) == ["taco"]
    with pytest.raises(SystemExit, match="oakink2"):
        available_demos(files, ["taco", "oakink2"], requested_all=False)
    with pytest.raises(SystemExit, match="dexterhand"):
        available_demos({"README.md": {}}, ["dexterhand"], requested_all=True)


def test_missing_dependency_is_reported_before_anything_is_created(tmp_path, monkeypatch):
    from h2r_bench.data import download

    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    with pytest.raises(SystemExit, match="uv run --extra data"):
        download.main(["--dest", str(tmp_path / "data")])
    assert not (tmp_path / "data").exists()


def test_packaging_script_copies_redistributable_demos_of_a_sealed_suite(tmp_path, monkeypatch):
    import importlib.util
    import h2r_io

    suite = tmp_path / "suite"
    for dataset in ("taco", "hot3d"):
        package = suite / "demos" / dataset / "seq_x"
        package.mkdir(parents=True)
        (package / "demo.json").write_text("{}")
    cases = [SimpleNamespace(dataset=dataset, profile="seq_x") for dataset in ("taco", "taco", "hot3d")]
    monkeypatch.setattr(h2r_io, "load_suite", lambda path: SimpleNamespace(
        path=Path(path), name="example", suite_id="abc", cases=cases))
    loaded = []
    monkeypatch.setattr(h2r_io, "load_demo", loaded.append)
    spec = importlib.util.spec_from_file_location("hf_data", ROOT / "release/hf_data.py")
    hf_data = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hf_data)
    output = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["hf_data.py", "--suite", str(suite), "--output", str(output)])
    hf_data.main()
    assert loaded == [suite / "demos/taco/seq_x"]
    assert (output / "demos/taco/seq_x/demo.json").is_file() and not (output / "demos/hot3d").exists()
    assert "DexRetargetBench" in (output / "README.md").read_text()
    assert verify_manifest(output / "manifest.json") == ([], [])
    with pytest.raises(SystemExit, match="overwrite"):  # An existing output is not overwritten.
        hf_data.main()
