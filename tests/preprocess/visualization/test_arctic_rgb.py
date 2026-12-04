import json
import shutil
import subprocess
from threading import Thread
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pytest

from h2r_bench.preprocess.arctic.rgb import read_rgb_sequence
from h2r_bench.preprocess.visualization.arctic_rgb import FORMAT, file_digest, prepare_rgb
from h2r_bench.preprocess.visualization.rgb_server import make_server


@pytest.fixture
def source(tmp_path):
    (tmp_path / "raw_seqs/s02").mkdir(parents=True)
    (tmp_path / "meta").mkdir()
    (tmp_path / "meta/misc.json").write_text(json.dumps({"s02": {"ioi_offset": 2}}))
    np.save(tmp_path / "raw_seqs/s02/box_use_01.object.npy", np.zeros((4, 7)))
    result = read_rgb_sequence(tmp_path, "s02", "box_use_01")
    for frame in range(4):
        path = result.frame_path(0, frame)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"original source frame {frame}".encode())
    return result


@pytest.fixture
def bundle(source):
    path = source.root / "prepared"
    (path / "videos").mkdir(parents=True)
    video = path / "videos/view_0.mp4"
    video.write_bytes(b"0123456789abcdef")
    manifest = {"format": FORMAT, "arctic_root": str(source.root), "subject": "s02", "sequence": "box_use_01",
                "source_hz": 30, "source_frame_count": 4, "source_frame_range": [1, 4], "image_offset": 2,
                "motion_sha256": file_digest(source.root / "raw_seqs/s02/box_use_01.object.npy"),
                "encoding": {"max_size": 1920, "crop_xywh": None},
                "views": {"0": {"video_sha256": file_digest(video)}}}
    (path / "rgb.json").write_text(json.dumps(manifest))
    return path


def test_server_aligns_clock_and_serves_only_the_window(bundle, source):
    with make_server(bundle, port=0, time=2/30, reference_hz=120,
                     reference_start_frame=1, bookmark=[3/30]) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        url = f"http://127.0.0.1:{server.server_port}"
        try:
            with urlopen(url + "/config.json") as response:
                cfg = json.load(response)
            assert cfg["initial_frame"] == 2 and cfg["start"] == 1 and cfg["image_offset"] == 2
            with urlopen(url + "/rgb/0/00004.jpg") as response:
                assert response.read() == b"original source frame 2"
            with urlopen(Request(url + "/videos/view_0.mp4", headers={"Range": "bytes=2-5"})) as response:
                assert response.status == 206 and response.read() == b"2345"
            with pytest.raises(HTTPError) as exc:
                urlopen(Request(url + "/videos/view_0.mp4", headers={"Range": "bytes=20-"}))
            assert exc.value.code == 416
            for route in ["/rgb/0/00002.jpg", "/rgb.json", "/rgb/0/%2e%2e/%2e%2e/meta/misc.json"]:
                with pytest.raises(HTTPError) as exc:
                    urlopen(url + route)
                assert exc.value.code == 404
        finally:
            server.shutdown()
            thread.join()


def test_view_rejects_changed_alignment(bundle, source):
    (source.root / "meta/misc.json").write_text(json.dumps({"s02": {"ioi_offset": 1}}))
    with pytest.raises(ValueError, match="alignment"):
        make_server(bundle, port=0)


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="System FFmpeg required")
def test_real_encoding_preserves_offset_window_and_reuses_cache(source, tmp_path):
    # Each source frame has a distinct red value, independent of its RGB filename.
    pixels = b"".join(bytes([i * 60, 0, 0]) * (32 * 24) for i in range(4))
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-threads", "1",
                    "-filter_threads", "1", "-f", "rawvideo", "-pixel_format", "rgb24",
                    "-video_size", "32x24", "-framerate", "30", "-i", "pipe:0",
                    "-start_number", "2", str(source.images / "0/%05d.jpg")], input=pixels, check=True)
    output = tmp_path / "videos"
    prepare_rgb(source.root, "s02", "box_use_01", output, views=[0], start=1, stop=3, max_size=32)
    video = output / "videos/view_0.mp4"
    decoded = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-threads", "1",
        "-filter_threads", "1", "-i", str(video), "-frames:v", "1", "-f", "rawvideo",
        "-pix_fmt", "rgb24", "pipe:1"], check=True, capture_output=True).stdout
    mean = np.frombuffer(decoded, dtype=np.uint8).reshape(-1, 3).mean(axis=0)
    assert abs(mean[0] - 60) < 8 and max(mean[1:]) < 8
    timestamp = video.stat().st_mtime_ns
    prepare_rgb(source.root, "s02", "box_use_01", output, views=[0], start=1, stop=3, max_size=32)
    assert video.stat().st_mtime_ns == timestamp
    with pytest.raises(ValueError, match="different source"):
        prepare_rgb(source.root, "s02", "box_use_01", output, views=[0], start=0, stop=3, max_size=32)
    source.frame_path(0, 1).write_bytes(b"changed source")
    with pytest.raises(ValueError, match="Original RGB changed"):
        prepare_rgb(source.root, "s02", "box_use_01", output, views=[0], start=1, stop=3, max_size=32)
