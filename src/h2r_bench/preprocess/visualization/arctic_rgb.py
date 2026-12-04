"""Prepare motion-aligned RGB videos and route the ARCTIC RGB commands."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from ..arctic.dataset import ARCTIC_SOURCE, SOURCE_HZ
from ..arctic.rgb import download_images, read_rgb_sequence

FORMAT = "h2r-arctic-rgb-v1"


def file_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_manifest(path: Path, manifest: dict) -> None:
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(manifest, stream, indent=2)
        stream.write("\n")
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def probe_video(path: Path, ffprobe: str, count: int) -> dict:
    result = subprocess.run([
        ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=width,height,r_frame_rate,nb_frames,duration,codec_name", "-of", "json", str(path),
    ], check=True, capture_output=True, text=True)
    stream = json.loads(result.stdout)["streams"][0]
    if (stream["r_frame_rate"] != f"{SOURCE_HZ}/1" or int(stream["nb_frames"]) != count
            or stream["codec_name"] != "h264"):
        raise ValueError(f"Encoded video does not preserve the source frame count and clock: {path}")
    return stream


def prepare_rgb(root: Path, subject: str, sequence: str, output: Path, *,
                views: list[int] | None = None, start: int = 0, stop: int | None = None,
                max_size: int = 1920, crop: list[int] | None = None,
                ffmpeg: str = "ffmpeg", ffprobe: str = "ffprobe") -> Path:
    source = read_rgb_sequence(root, subject, sequence)
    views = list(range(9)) if views is None else views
    stop = source.frame_count if stop is None else stop
    source.validate_frames(views, start, stop)
    if max_size < 2 or max_size % 2:
        raise ValueError("--max-size must be a positive even number of at least 2 pixels")
    if crop is not None and (len(views) != 1 or len(crop) != 4
                             or min(crop[:2]) < 0 or min(crop[2:]) < 2
                             or any(v % 2 for v in crop)):
        raise ValueError("--crop requires one camera and even X Y WIDTH HEIGHT with positive dimensions")
    for executable in (ffmpeg, ffprobe):
        if shutil.which(executable) is None:
            raise FileNotFoundError(f"{executable} not found; install system FFmpeg")
    filters = []
    if crop is not None:
        x, y, width, height = crop
        # ffmpeg otherwise silently moves a crop that exceeds an image boundary.
        result = subprocess.run([ffprobe, "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height", "-of", "json",
            str(source.frame_path(views[0], start))], check=True, capture_output=True, text=True)
        dimensions = json.loads(result.stdout)["streams"][0]
        if x + width > dimensions["width"] or y + height > dimensions["height"]:
            raise ValueError("Crop exceeds the original image dimensions")
        filters.append(f"crop={width}:{height}:{x}:{y}")
    filters.append(f"scale={max_size}:{max_size}:force_original_aspect_ratio=decrease:force_divisible_by=2")
    output = output.expanduser().resolve()
    manifest_path = output / "rgb.json"
    identity = {
        "format": FORMAT, "subject": subject, "sequence": sequence,
        "source_hz": SOURCE_HZ, "source_frame_count": source.frame_count,
        "source_frame_range": [start, stop], "image_offset": source.image_offset,
        "encoding": {"max_size": max_size, "crop_xywh": crop, "crf": 18, "codec": "libx264"},
        "motion_sha256": file_digest(source.root / "raw_seqs" / subject / f"{sequence}.object.npy"),
        "alignment_source": f"{ARCTIC_SOURCE}/src/mesh_loaders/arctic.py",
    }
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if any(manifest.get(key) != value for key, value in identity.items()):
            raise ValueError("RGB output belongs to different source data or encoding settings; use another --output")
    else:
        if output.exists() and any(output.iterdir()):
            raise ValueError("RGB output is not empty and has no rgb.json; use another --output")
        output.mkdir(parents=True, exist_ok=True)
        manifest = {**identity, "arctic_root": str(source.root), "views": {}}
        write_manifest(manifest_path, manifest)
    (output / "videos").mkdir(exist_ok=True)
    for view in views:
        digest = source.image_digest(view, start, stop)
        previous = manifest["views"].get(str(view))
        video = output / "videos" / f"view_{view}.mp4"
        if previous is not None:
            if previous["source_sha256"] != digest:
                raise ValueError(f"Original RGB changed in camera {view}; use another --output")
            if video.is_file() and file_digest(video) == previous["video_sha256"]:
                print(f"Reusing camera {view}: {video}", flush=True)
                continue
        with tempfile.NamedTemporaryFile(dir=video.parent, suffix=".mp4", delete=False) as stream:
            temporary = Path(stream.name)
        try:
            print(f"Encoding camera {view}: source frames [{start}, {stop})", flush=True)
            subprocess.run([
                ffmpeg, "-hide_banner", "-loglevel", "error", "-xerror", "-y",
                "-threads", "2", "-filter_threads", "2", "-framerate", str(SOURCE_HZ),
                "-start_number", str(start + source.image_offset), "-i",
                str(source.images / str(view) / "%05d.jpg"), "-frames:v", str(stop - start),
                "-vf", ",".join(filters), "-c:v", "libx264", "-threads", "4",
                "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", str(temporary),
            ], check=True)
            info = probe_video(temporary, ffprobe, stop - start)
            temporary.replace(video)
        finally:
            temporary.unlink(missing_ok=True)
        manifest["views"][str(view)] = {
            "source_sha256": digest, "video_sha256": file_digest(video), "stream": info,
        }
        write_manifest(manifest_path, manifest)
    return output


def main(command: str, arguments: list[str]) -> None:
    parser = argparse.ArgumentParser(prog=f"h2r-bench {command}")
    if command == "view-arctic-rgb":
        parser.add_argument("--bundle", type=Path, required=True, help="Prepared directory containing rgb.json")
        parser.add_argument("--arctic-root", type=Path, help="Override the saved data path, e.g. across container mounts")
        parser.add_argument("--host", default="127.0.0.1")
        parser.add_argument("--port", type=int, default=11118)
        parser.add_argument("--view", type=int, help="Initially selected camera")
        parser.add_argument("--time", type=float, help="Initial absolute source time in seconds")
        parser.add_argument("--bookmark", type=float, nargs="+", default=[], help="Absolute source times shown as jump buttons")
        parser.add_argument("--reference-hz", type=float, help="Optional uniformly resampled reference clock")
        parser.add_argument("--reference-start-frame", type=int, default=0,
                            help="Source frame corresponding to reference frame zero")
    else:
        parser.add_argument("--arctic-root", type=Path, default=os.environ.get("H2R_ARCTIC_ROOT"),
                            required=not bool(os.environ.get("H2R_ARCTIC_ROOT")))
        parser.add_argument("--subject", required=True)
        parser.add_argument("--sequence", required=True)
        if command == "download-arctic-rgb":
            parser.add_argument("--archive-dir", type=Path, default=Path("runs/downloads/arctic"))
        else:
            parser.add_argument("--output", type=Path, required=True)
            parser.add_argument("--views", type=int, nargs="+", default=list(range(9)))
            parser.add_argument("--start", type=int, default=0, help="First source frame, inclusive")
            parser.add_argument("--stop", type=int, help="Last source frame, exclusive; default: full sequence")
            parser.add_argument("--max-size", type=int, default=1920, help="Maximum video width or height in pixels")
            parser.add_argument("--crop", type=int, nargs=4, metavar=("X", "Y", "WIDTH", "HEIGHT"))
            parser.add_argument("--ffmpeg", default="ffmpeg")
            parser.add_argument("--ffprobe", default="ffprobe")
    args = vars(parser.parse_args(arguments))
    try:
        if command == "view-arctic-rgb":
            from .rgb_server import serve
            serve(**args)
        elif command == "download-arctic-rgb":
            source = read_rgb_sequence(args["arctic_root"], args["subject"], args["sequence"])
            print(download_images(source, args["archive_dir"]))
        else:
            args["root"] = args.pop("arctic_root")
            print(prepare_rgb(**args))
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.error(str(error))
