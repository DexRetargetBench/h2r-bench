"""Export all available hand recordings as a robot-independent motion corpus."""

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from h2r_io import mano as common

from h2r_io.files import sha256
from ..mano import to_common
from ..oakink2.dataset import WORLD_ROTATION
from .sources import discover, read_hands, source_files

# v2: the common MANO convention (h2r-mano-v1) and one fingertip definition for every dataset.
FORMAT = "h2r-hand-motion-corpus-v2"
QUALITY = "hand-motion-quality-v1"
DATASETS = ("arctic", "oakink2", "hot3d", "taco")
OAKINK2_TRANSFORM = np.eye(4)
OAKINK2_TRANSFORM[:3, :3] = WORLD_ROTATION


def identity(value):
    import hashlib
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def write_rows(path, rows):
    with path.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")


def segments(ids, times, params, *, nanosecond_clock=False):
    """Split before decoding: invalid frames, source gaps and shape changes."""
    count = len(ids)
    expected = dict(quat=(count, 16, 4), trans=(count, 3), shape=(count, 10))
    if any(np.shape(params[k]) != shape for k, shape in expected.items()):
        raise ValueError("Inconsistent hand parameter arrays")
    if len(times) != count or not np.isfinite(times).all():
        raise ValueError("Invalid source clock")
    valid = np.ones(count, dtype=bool)
    for value in params.values():
        valid &= np.isfinite(value).reshape(count, -1).all(axis=1)
    norm = np.linalg.norm(params["quat"], axis=-1)
    valid &= (np.abs(norm-1) <= 1e-5).all(axis=1)
    edge = (np.diff(times) > 0)
    edge &= np.diff(times) <= .05 if nanosecond_clock else np.diff(ids) == 1
    edge &= np.all(np.abs(np.diff(params["shape"], axis=0)) <= 1e-6, axis=1)
    intervals, start = [], None
    for i in range(count):
        if start is not None and (not valid[i] or not edge[i-1]):
            intervals.append((start, i))
            start = None
        if valid[i] and start is None:
            start = i
    if start is not None:
        intervals.append((start, count))
    return intervals, np.flatnonzero(~valid).tolist(), np.flatnonzero(~edge).tolist()


def geometric_segments(points, root_quat, times):
    if len(times) < 2:
        return [(0, len(times))], []
    dt = np.diff(times)
    wrist = np.linalg.norm(np.diff(points[:, 0], axis=0), axis=-1)
    relative = points - points[:, :1]
    joint = np.linalg.norm(np.diff(relative, axis=0), axis=-1).max(axis=1)
    rot = Rotation.from_quat(root_quat, scalar_first=True)
    angle = (rot[1:]*rot[:-1].inv()).magnitude()
    bad = ((wrist > .20) & (wrist/dt > 10)) | ((angle > np.pi/2) & (angle/dt > 60)) | ((joint > .08) & (joint/dt > 5))
    bounds = [0, *(np.flatnonzero(bad)+1).tolist(), len(times)]
    return list(zip(bounds[:-1], bounds[1:])), np.flatnonzero(bad).tolist()


# How each dataset's absolute rotations and translation map to the common MANO convention.
# Clips keep their established frames: OakInk2 in the benchmark frame, the others in the source frame.
CONVENTIONS = {
    "arctic": dict(translation="smplx"),
    "hot3d": dict(translation="smplx", left_shapedirs_x_mirrored=True),
    "oakink2": dict(translation="wrist", transform=OAKINK2_TRANSFORM),
    "taco": dict(translation="wrist"),
}


def decode(dataset, mano_dir, side, params):
    """Joints of one valid segment through the common decoder; full-recording vertices are never kept."""
    convention = CONVENTIONS[dataset]
    shape = params["shape"][0]
    quat, trans = to_common(mano_dir, side, params["quat"], params["trans"], shape, **convention)
    return common.decode(mano_dir, side, quat, trans, shape,
                         left_shapedirs_x_mirrored=convention.get("left_shapedirs_x_mirrored", False))["joints_m"]


def export(args):
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "clips").mkdir()
    inventory, clips, quality = [], [], []
    mano_dir = Path(args.mano_root)
    mano_hashes = {side: sha256(mano_dir / f"MANO_{side.upper()}.pkl") for side in ("left", "right")}
    expected = [] if args.expected_recordings is None else [json.loads(line) for line in Path(args.expected_recordings).read_text().splitlines() if line.strip()]
    for dataset in args.datasets:
        hot3d_shape_fix = CONVENTIONS[dataset].get("left_shapedirs_x_mirrored", False)
        root = Path(getattr(args, f"{dataset}_root")).resolve()
        if not root.is_dir():
            raise FileNotFoundError(root)
        found = {str(p.relative_to(root)): p for p in discover(dataset, root)}
        wanted = {r["recording"] for r in expected if r["dataset"] == dataset}
        for missing in sorted(wanted - found.keys()):
            inventory.append(dict(dataset=dataset, recording=missing, status="missing"))
        if not found:
            inventory.append(dict(dataset=dataset, recording="", status="missing", reason="no_hand_recordings"))
        for index, (recording, path) in enumerate(found.items()):
            row = dict(dataset=dataset, recording=recording, status="available", side_frames={}, inputs={})
            inventory.append(row)
            if args.limit_recordings and index >= args.limit_recordings:
                row.update(status="not_exported", reason="explicit_smoke_limit")
                continue
            try:
                files = source_files(dataset, path)
                row["inputs"] = {str(p.relative_to(root)): sha256(p) for p in files if p.is_file()}
                if dataset == "hot3d":
                    meta = json.loads((path / "metadata.json").read_text())
                    row["source_version"] = meta.get("version")
                    if meta.get("version") != 4 or meta.get("have_hand_object_pose_gt") is not True:
                        row.update(status="no_public_gt")
                        continue
                elif any(not p.exists() for p in files):
                    row.update(status="missing", reason="missing_hand_annotation")
                for side in ("left", "right"):
                    try:
                        for side, ids, times, params, stamps in read_hands(dataset, path, mano_dir, sides=[side]):
                            row["side_frames"][side] = len(ids)
                            if len(ids) == 0:
                                continue
                            ranges, invalid, broken = segments(ids, times, params, nanosecond_clock=stamps is not None)
                            quality.append(dict(dataset=dataset, recording=recording, side=side,
                                                invalid_frame_indices=invalid, broken_edge_indices=broken))
                            for begin, end in ranges:
                                part = {k: v[begin:end].copy() for k, v in params.items()}
                                part["quat"] /= np.linalg.norm(part["quat"], axis=-1, keepdims=True)
                                points = decode(dataset, mano_dir, side, part)
                                root_quat = part["quat"][:, 0]
                                transform = np.eye(4)
                                if dataset == "oakink2":
                                    transform = OAKINK2_TRANSFORM
                                    root_quat = (Rotation.from_matrix(WORLD_ROTATION)*Rotation.from_quat(root_quat, scalar_first=True)).as_quat(scalar_first=True)
                                chunks, jumps = geometric_segments(points, root_quat, times[begin:end])
                                if jumps:
                                    quality.append(dict(dataset=dataset, recording=recording, side=side,
                                                        geometric_broken_edges=[begin+j for j in jumps]))
                                for a, b in chunks:
                                    start, stop = begin+a, begin+b
                                    duration = float(times[stop-1]-times[start])
                                    metadata = dict(dataset=dataset, recording=recording, source_side=side,
                                        source_interval=[start, stop], source_frame_bounds=[int(ids[start]), int(ids[stop-1])],
                                        duration_s=duration, num_samples=b-a, flat_absolute_pose=True,
                                        mano_sha256=mano_hashes[side], source_to_benchmark=transform.tolist(),
                                        source_inputs=row["inputs"], quality=QUALITY, hot3d_shapedirs_fix=hot3d_shape_fix,
                                        tip_vertex_ids=list(common.TIP_VERTEX_IDS))
                                    key = identity(metadata)
                                    metadata.update(id=key, path=f"clips/{key}.npz")
                                    arrays = dict(source_frame=ids[start:stop], time_s=times[start:stop]-times[start],
                                        joints_m=points[a:b].astype(np.float32), wrist_quat_wxyz=root_quat[a:b].astype(np.float32),
                                        local_quat_wxyz=part["quat"][a:b, 1:].astype(np.float32), betas=part["shape"][a].astype(np.float32))
                                    if stamps is not None:
                                        arrays["source_time_ns"] = stamps[start:stop]
                                    np.savez_compressed(output / metadata["path"], **arrays)
                                    metadata["sha256"] = sha256(output / metadata["path"])
                                    clips.append(metadata)
                    except (ValueError, KeyError, OSError, TypeError, IndexError, EOFError, pickle.UnpicklingError) as exc:
                        row["status"] = "invalid"
                        row.setdefault("side_errors", {})[side] = f"{type(exc).__name__}: {exc}"
                print(f"{dataset}: {index+1}/{len(found)} {recording} ({len(clips)} clips)", flush=True)
            except (ValueError, KeyError, OSError, TypeError, IndexError) as exc:
                row.update(status="invalid", reason=f"{type(exc).__name__}: {exc}")
    complete = all(r["status"] in {"available", "no_public_gt"} for r in inventory) and bool(clips)
    write_rows(output / "inventory.jsonl", inventory)
    write_rows(output / "clips.jsonl", clips)
    write_rows(output / "quality.jsonl", quality)
    metadata = dict(format=FORMAT, quality=QUALITY, clip_selection="all_valid_segments",
        datasets=args.datasets, inventory_complete=complete,
        partial=not complete, scope="available_local_source_recordings", expected_inventory_supplied=bool(expected),
        mano_sha256=mano_hashes, clip_count=len(clips), duration_s=sum(c["duration_s"] for c in clips),
        decoder_sha256=sha256(Path(common.__file__)),
        files={str(p.relative_to(output)): sha256(p) for p in sorted(output.rglob("*")) if p.is_file()})
    metadata["id"] = identity(metadata)
    write_json(output / "corpus.json", metadata)
    if not complete and not args.allow_incomplete:
        raise ValueError(f"Incomplete corpus; diagnostics saved in {output}. Use --allow-incomplete only for checks.")
    return metadata


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    for dataset in DATASETS:
        parser.add_argument(f"--{dataset}-root", type=Path)
    parser.add_argument("--mano-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-recordings", type=Path, help="Official inventory JSONL: dataset, recording (relative source path)")
    parser.add_argument("--limit-recordings", type=int, help="Explicit partial-corpus smoke check per dataset")
    parser.add_argument("--allow-incomplete", action="store_true")
    args = parser.parse_args(arguments)
    if any(getattr(args, f"{d}_root") is None for d in args.datasets):
        parser.error("Provide every selected dataset root")
    if args.limit_recordings is not None and args.limit_recordings < 1:
        parser.error("--limit-recordings must be positive")
    import torch
    torch.set_num_threads(4)
    result = export(args)
    print(json.dumps({k: result[k] for k in ("id", "clip_count", "duration_s", "inventory_complete", "scope")}, indent=2))
