"""Read-only RGB browser server, with bounded image routes and MP4 byte ranges."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import mimetypes
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit

from ..arctic.dataset import SOURCE_HZ
from ..arctic.rgb import read_rgb_sequence
from .arctic_rgb import FORMAT, file_digest


def make_server(bundle: Path, *, arctic_root: Path | None = None,
                host: str = "127.0.0.1", port: int = 11118, view: int | None = None,
                time: float | None = None, bookmark: list[float] | None = None,
                reference_hz: float | None = None, reference_start_frame: int = 0) -> ThreadingHTTPServer:
    bundle = bundle.expanduser().resolve()
    manifest = json.loads((bundle / "rgb.json").read_text())
    if manifest.get("format") != FORMAT or manifest.get("source_hz") != SOURCE_HZ:
        raise ValueError("Unsupported ARCTIC RGB bundle or source clock")
    source = read_rgb_sequence(arctic_root or Path(manifest["arctic_root"]),
                               manifest["subject"], manifest["sequence"])
    if (source.image_offset != manifest["image_offset"]
            or source.frame_count != manifest["source_frame_count"]
            or file_digest(source.root / "raw_seqs" / source.subject / f"{source.sequence}.object.npy")
            != manifest["motion_sha256"]):
        raise ValueError("Original data and the saved RGB alignment do not match")
    views = sorted(int(v) for v in manifest["views"])
    start, stop = manifest["source_frame_range"]
    source.validate_frames(views, start, stop)
    for camera in views:
        path = bundle / "videos" / f"view_{camera}.mp4"
        if file_digest(path) != manifest["views"][str(camera)]["video_sha256"]:
            raise ValueError(f"Camera {camera} video changed; rerun prepare-arctic-rgb")
    view = views[0] if view is None else view
    if view not in views:
        raise ValueError("Initial camera is not included in this RGB bundle")
    time = start / SOURCE_HZ if time is None else time
    bookmark = [] if bookmark is None else bookmark
    for value in [time, *bookmark]:
        if not math.isfinite(value) or not start / SOURCE_HZ <= value <= (stop - 1) / SOURCE_HZ:
            raise ValueError("Initial time and bookmarks must lie within the source-frame window")
    if reference_hz is not None and (not math.isfinite(reference_hz) or reference_hz <= 0):
        raise ValueError("Reference Hz must be finite and positive")
    if not 0 <= reference_start_frame < source.frame_count:
        raise ValueError("Reference start must be an existing source frame")
    if reference_hz is None and reference_start_frame != 0:
        raise ValueError("--reference-start-frame requires --reference-hz")
    settings = {
        "subject": source.subject, "sequence": source.sequence, "views": views,
        "source_hz": SOURCE_HZ, "start": start, "stop": stop, "image_offset": source.image_offset,
        "initial_view": view, "initial_frame": int(math.floor(time * SOURCE_HZ + 0.5)),
        "bookmarks": bookmark, "reference_hz": reference_hz,
        "reference_start_frame": reference_start_frame, "encoding": manifest["encoding"],
    }
    web = Path(__file__).with_name("rgb_web")

    class Handler(BaseHTTPRequestHandler):
        def do_HEAD(self):
            self.respond(head=True)

        def do_GET(self):
            self.respond(head=False)

        def respond(self, *, head):
            route = unquote(urlsplit(self.path).path)
            if route == "/config.json":
                payload = json.dumps(settings).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                if not head:
                    self.wfile.write(payload)
                return
            path = None
            if route in ("/", "/index.html", "/viewer.js"):
                path = web / ("viewer.js" if route == "/viewer.js" else "index.html")
            elif match := re.fullmatch(r"/videos/view_([0-8])\.mp4", route):
                if int(match[1]) in views:
                    path = bundle / "videos" / f"view_{match[1]}.mp4"
            elif match := re.fullmatch(r"/rgb/([0-8])/(\d{5,})\.jpg", route):
                camera, frame = int(match[1]), int(match[2]) - source.image_offset
                if camera in views and start <= frame < stop:
                    candidate = source.frame_path(camera, frame)
                    if candidate.resolve().is_relative_to(source.images.resolve()):
                        path = candidate
            if path is None or not path.is_file():
                self.send_error(404)
                return
            size = path.stat().st_size
            begin, end = 0, size - 1
            header = self.headers.get("Range")
            if header is not None:
                match = re.fullmatch(r"bytes=(\d*)-(\d*)", header.strip())
                if match and any(match.groups()):
                    left, right = match.groups()
                    begin = int(left) if left else max(0, size - int(right))
                    end = min(size - 1, int(right)) if left and right else size - 1
                if not match or not any(match.groups()) or not 0 <= begin <= end < size:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
            try:
                with path.open("rb") as stream:
                    self.send_response(206 if header else 200)
                    self.send_header("Content-Type", mimetypes.guess_type(path.name)[0] or "application/octet-stream")
                    self.send_header("Content-Length", str(end - begin + 1))
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Cache-Control", "no-cache")
                    if header:
                        self.send_header("Content-Range", f"bytes {begin}-{end}/{size}")
                    self.end_headers()
                    if head:
                        return
                    stream.seek(begin)
                    remaining = end - begin + 1
                    while remaining:
                        data = stream.read(min(1024 * 1024, remaining))
                        if not data:
                            break
                        self.wfile.write(data)
                        remaining -= len(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

    return ThreadingHTTPServer((host, port), Handler)


def serve(**options) -> None:
    with make_server(**options) as server:
        host, port = server.server_address
        print(f"ARCTIC RGB viewer: http://{host}:{port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
