"""Original ARCTIC RGB images, their source clock, and authenticated acquisition."""

from dataclasses import dataclass
import getpass
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import sys
import tempfile
import time
from urllib.parse import urlencode
from urllib.request import Request, urlopen
import zipfile

import numpy as np

from .dataset import ARCTIC_SOURCE, SOURCE_HZ

# Official bash/assets/urls/images.txt, v1.0 full-resolution image release.
IMAGE_RELEASE = (
    "arctic_release/c7216c3b205186106a1f8326ed7b948f838e4907e69b21c8b3c87bb69d87206e"
    "/v1_0/data/images_zips"
)


@dataclass(frozen=True)
class RGBSequence:
    root: Path
    subject: str
    sequence: str
    frame_count: int
    image_offset: int

    @property
    def images(self) -> Path:
        return self.root / "images" / self.subject / self.sequence

    def frame_path(self, view: int, source_frame: int) -> Path:
        if view not in range(9) or not 0 <= source_frame < self.frame_count:
            raise ValueError("Camera or source frame is out of range")
        return self.images / str(view) / f"{source_frame + self.image_offset:05d}.jpg"

    def validate_frames(self, views: list[int], start: int, stop: int) -> None:
        if not views or len(set(views)) != len(views) or any(v not in range(9) for v in views):
            raise ValueError("Select distinct camera views from 0 through 8")
        if not 0 <= start < stop <= self.frame_count:
            raise ValueError(f"Require 0 <= start < stop <= {self.frame_count}")
        for view in views:
            for frame in range(start, stop):
                path = self.frame_path(view, frame)
                if not path.is_file():
                    raise FileNotFoundError(f"Missing original RGB frame: {path}; no frames were skipped")

    def image_digest(self, view: int, start: int, stop: int) -> str:
        """Content identity independent of machine-specific root paths."""
        digest = hashlib.sha256()
        for frame in range(start, stop):
            path = self.frame_path(view, frame)
            digest.update(path.name.encode())
            with path.open("rb") as stream:
                digest.update(hashlib.file_digest(stream, "sha256").digest())
        return digest.hexdigest()


def read_rgb_sequence(root: Path, subject: str, sequence: str) -> RGBSequence:
    if not re.fullmatch(r"s\d{2}", subject) or not re.fullmatch(r"[A-Za-z0-9_]+", sequence):
        raise ValueError("Require a subject such as s07 and an individual sequence name")
    root = root.expanduser().resolve()
    if not (root / "raw_seqs").is_dir():
        root = root / "unpack/arctic_data/data"
    with (root / "meta/misc.json").open() as stream:
        meta = json.load(stream)
    if subject not in meta:
        raise ValueError(f"Subject {subject} is absent from meta/misc.json")
    offset = meta[subject]["ioi_offset"]
    if type(offset) is not int or offset < 0:
        raise ValueError("ARCTIC ioi_offset must be a nonnegative integer")
    motion = np.load(root / "raw_seqs" / subject / f"{sequence}.object.npy",
                     mmap_mode="r", allow_pickle=False)
    if motion.ndim != 2 or motion.shape[1] != 7 or not len(motion):
        raise ValueError(f"Unexpected object motion shape: {motion.shape}")
    return RGBSequence(root, subject, sequence, len(motion), offset)


def image_download_url(sequence: RGBSequence) -> str:
    return "https://download.is.tue.mpg.de/download.php?" + urlencode({
        "domain": "arctic", "resume": "1",
        "sfile": f"{IMAGE_RELEASE}/{sequence.subject}/{sequence.sequence}.zip",
    })


def _credentials() -> dict[str, str]:
    username, password = os.environ.get("ARCTIC_USERNAME"), os.environ.get("ARCTIC_PASSWORD")
    if not username or not password:
        if not sys.stdin.isatty():
            raise ValueError("Run download-arctic-rgb in an interactive terminal, or set "
                             "ARCTIC_USERNAME and ARCTIC_PASSWORD in its environment")
        username = username or input("ARCTIC account email: ").strip()
        password = password or getpass.getpass("ARCTIC password: ")
    if not username or not password:
        raise ValueError("ARCTIC account email and password are required")
    return {"username": username, "password": password}


def extract_images(archive: Path, sequence: RGBSequence) -> None:
    """Publish a complete image directory only after ZIP CRC and frame checks."""
    destination = sequence.images
    if destination.exists():
        sequence.validate_frames(list(range(9)), 0, sequence.frame_count)
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zipped:
        names = set()
        for member in zipped.infolist():
            if (not re.fullmatch(r"[0-8]/(?:\d{5,}\.jpg)?", member.filename)
                    or stat.S_ISLNK(member.external_attr >> 16)
                    or member.filename in names):
                raise ValueError(f"Unexpected image archive member: {member.filename}")
            names.add(member.filename)
        required = {f"{v}/{f + sequence.image_offset:05d}.jpg"
                    for v in range(9) for f in range(sequence.frame_count)}
        if not required.issubset(names):
            raise ValueError("Image archive does not cover all motion-aligned frames and cameras")
        with tempfile.TemporaryDirectory(prefix=".arctic-rgb-", dir=destination.parent) as temp:
            staging = Path(temp) / "images"
            zipped.extractall(staging)  # zipfile checks each member's CRC while extracting.
            staging.rename(destination)


def download_images(sequence: RGBSequence, archive_dir: Path) -> Path:
    """Download one official sequence; reuse complete local images or archives."""
    if sequence.images.exists():
        sequence.validate_frames(list(range(9)), 0, sequence.frame_count)
        print(f"Using existing original RGB: {sequence.images}", flush=True)
        return sequence.images
    archive = archive_dir.expanduser().resolve() / sequence.subject / f"{sequence.sequence}.zip"
    archive.parent.mkdir(parents=True, exist_ok=True)
    url = image_download_url(sequence)
    if not archive.exists():
        credentials = _credentials()
        try:
            request = Request(url, data=urlencode(credentials).encode(), method="POST")
        finally:
            credentials.clear()
        temporary = None
        try:
            with urlopen(request, timeout=60) as response:
                first = response.read(4)
                if first != b"PK\x03\x04":
                    raise ValueError("ARCTIC returned no ZIP archive; check account access and credentials")
                with tempfile.NamedTemporaryFile(dir=archive.parent, suffix=".part", delete=False) as stream:
                    temporary = Path(stream.name)
                    stream.write(first)
                    count, last = len(first), time.monotonic()
                    while chunk := response.read(1024 * 1024):
                        stream.write(chunk)
                        count += len(chunk)
                        if time.monotonic() - last >= 15:
                            print(f"Downloaded {count / 1e6:.1f} MB", flush=True)
                            last = time.monotonic()
                length = response.headers.get("Content-Length")
                if length is not None and int(length) != count:
                    raise ValueError("Incomplete ARCTIC archive download")
            # Validate the central directory before retaining the download.
            with zipfile.ZipFile(temporary):
                pass
            temporary.replace(archive)
        finally:
            request.data = None
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    print(f"Extracting {archive}", flush=True)
    extract_images(archive, sequence)
    with archive.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    archive.with_suffix(".json").write_text(json.dumps({
        "url": url, "url_list_source": f"{ARCTIC_SOURCE}/bash/assets/urls/images.txt",
        "sha256": checksum, "bytes": archive.stat().st_size,
        "subject": sequence.subject, "sequence": sequence.sequence,
    }, indent=2) + "\n")
    return sequence.images
