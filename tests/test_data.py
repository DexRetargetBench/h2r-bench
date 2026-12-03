"""Selection, extraction and manifest verification of download-data (no network)."""

import io
import json
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest

from h2r_bench.data.download import RAW_SOURCES, resolve_datasets, _extract_archives
from h2r_bench.data.manifest import verify_manifest, write_manifest


def test_dataset_selection_expands_all_drops_repeats_and_refuses_unknown():
    assert resolve_datasets(["all"]) == sorted(RAW_SOURCES)
    assert resolve_datasets(["taco", "dexterhand", "taco"]) == ["taco", "dexterhand"]
    with pytest.raises(SystemExit, match="h2o"):
        resolve_datasets(["h2o"])


def test_raw_source_revisions_are_pinned_in_the_docs():
    for name, source in RAW_SOURCES.items():
        docs = (Path(__file__).parent.parent / f"docs/dataset/{name}.md").read_text()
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


def test_packaging_script_builds_manifest_and_skips_unknown(tmp_path):
    root = tmp_path / "runs/preprocess"
    for dataset in ("taco", "h2o"):
        package = root / "demos" / dataset / "seq_x/key"
        package.mkdir(parents=True)
        (package / "demo.json").write_text("{}")
    corpus = tmp_path / "corpus/clips"
    corpus.mkdir(parents=True)
    (corpus / "c.npz").write_bytes(b"clip")
    output = tmp_path / "out"
    command = [sys.executable, "release/hf_data.py", "--output", str(output), "--demos-root", str(root)]
    result = subprocess.run([*command, "--hand-corpus", str(corpus.parent)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert (output / "demos/taco/seq_x/key/demo.json").is_file() and not (output / "demos/h2o").exists()
    assert (output / "hand-corpus/clips/c.npz").is_file() and (output / "README.md").is_file()
    assert verify_manifest(output / "manifest.json") == ([], [])
    assert subprocess.run(command, capture_output=True).returncode != 0  # An existing output is not overwritten.
