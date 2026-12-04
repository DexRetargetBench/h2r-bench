import io
import json
import zipfile

import numpy as np
import pytest

from h2r_bench.preprocess.arctic import rgb


@pytest.fixture
def rgb_source(tmp_path):
    root = tmp_path / "arctic"
    (root / "raw_seqs/s02").mkdir(parents=True)
    (root / "meta").mkdir()
    (root / "meta/misc.json").write_text(json.dumps({"s02": {"ioi_offset": 2}}))
    np.save(root / "raw_seqs/s02/box_use_01.object.npy", np.zeros((4, 7)))
    return rgb.read_rgb_sequence(root, "s02", "box_use_01")


def archive_bytes(extra=None):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as zipped:
        for view in range(9):
            for frame in range(2, 6):
                zipped.writestr(f"{view}/{frame:05d}.jpg", f"view {view}, image {frame}")
        if extra is not None:
            zipped.writestr(extra, "unexpected")
    return stream.getvalue()


def test_subject_offset_and_missing_frame_are_not_inferred_from_filenames(rgb_source, tmp_path):
    archive = tmp_path / "rgb.zip"
    archive.write_bytes(archive_bytes())
    rgb.extract_images(archive, rgb_source)
    assert rgb_source.frame_path(8, 0).name == "00002.jpg"
    assert rgb_source.frame_path(8, 3).name == "00005.jpg"
    rgb_source.validate_frames([0, 8], 1, 4)
    rgb_source.frame_path(8, 2).unlink()
    with pytest.raises(FileNotFoundError, match="00004.jpg"):
        rgb_source.validate_frames([8], 1, 4)


@pytest.mark.parametrize("extra", ["../../outside.txt", "9/00002.jpg", "corrupt"])
def test_invalid_archive_publishes_no_images(rgb_source, tmp_path, extra):
    archive = tmp_path / "rgb.zip"
    if extra == "corrupt":
        archive.write_bytes(archive_bytes().replace(b"view 0, image 2", b"bad! 0, image 2", 1))
    else:
        archive.write_bytes(archive_bytes(extra))
    with pytest.raises(zipfile.BadZipFile if extra == "corrupt" else ValueError):
        rgb.extract_images(archive, rgb_source)
    assert not rgb_source.images.exists()
    assert not (tmp_path / "outside.txt").exists()


def test_official_download_rejects_login_pages_and_keeps_credentials_out(rgb_source, tmp_path, monkeypatch):
    payload = archive_bytes()
    archives = tmp_path / "archives"
    monkeypatch.setattr(rgb, "_credentials", lambda: {"username": "dummy-account", "password": "dummy-secret"})
    monkeypatch.setattr(rgb, "urlopen", lambda *args, **kwargs: io.BytesIO(b"<html>Sign in</html>"))
    with pytest.raises(ValueError, match="no ZIP"):
        rgb.download_images(rgb_source, archives)
    assert not list(archives.rglob("*.zip")) and not list(archives.rglob("*.part"))

    def open_request(request, **kwargs):
        assert request.full_url.startswith("https://download.is.tue.mpg.de/download.php?")
        assert request.method == "POST"
        response = io.BytesIO(payload)
        response.headers = {"Content-Length": str(len(payload))}
        return response

    monkeypatch.setattr(rgb, "urlopen", open_request)
    destination = rgb.download_images(rgb_source, archives)
    assert destination == rgb_source.images
    record = (archives / "s02/box_use_01.json").read_text()
    assert "dummy-account" not in record and "dummy-secret" not in record
    monkeypatch.setattr(rgb, "_credentials", lambda: pytest.fail("Local images must not request credentials"))
    assert rgb.download_images(rgb_source, archives) == destination
