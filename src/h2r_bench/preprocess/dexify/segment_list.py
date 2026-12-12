"""Author a suite version's segment lists from the Dexify clip list.

For every human clip of a dataset, `preprocess/<dataset>/segments/segments.jsonl` holds one record
{profile, status, reason, match, config}. The profile is the Dexify clip id, `match` the result of the window
search (`match.py`), and `config` the demo's configuration fragment (see `config.segment_config`):

- the source window that holds the clip, in whole source frames;
- the clip's hands and its one object, the only one scored; the other source objects are left out;
- the table and supports: Dexify's support disks moved into the dataset frame, the first disk (under the object's
  start) as the table and the others as cylinder supports;
- the scale of objects Dexify resized (OakInk2 ids `<id>@s<scale>`).

Each object gets `objects/<source id>.yaml`: Dexify's mass, spread uniformly over the bench's own convex collision
pieces for the center of mass and inertia. A clip is excluded, with its reason, when it is not found in its source
within the tolerances of `dexify/list.yaml`, when its source misses data, or when its demo fails to build or to be
admitted. Usage:

    python -m h2r_bench.preprocess.dexify.segment_list --suite-version set3-v0.0 --dataset TACO
"""

import json
from collections import Counter, defaultdict
from pathlib import Path
import re
import tempfile

import numpy as np
from omegaconf import OmegaConf
import yaml

from h2r_io.files import sha256

from .. import datasets
from ..config import SEGMENT_LIST, compose_config, preprocess_directory
from . import match, release, sources


def rules(version):
    """The authoring settings of a version (`dexify/list.yaml`) with its Dexify revision (`dexify/source.json`)."""
    directory = preprocess_directory(version) / "dexify"
    settings = yaml.safe_load((directory / "list.yaml").read_text())
    return {**settings, "revision": json.loads((directory / "source.json").read_text())["revision"]}


def window(times, start_s, duration_s, tolerance_s=1e-4):
    """[start, end) indices of `times` that hold the clip's time span."""
    start = int(np.searchsorted(times, start_s + tolerance_s, side="right")) - 1
    last = int(np.searchsorted(times, start_s + duration_s - tolerance_s, side="left"))
    return max(start, 0), min(last, len(times) - 1) + 1


def tilt_deg(transform):
    """Angle between the dataset's up axis and Dexify's (+z) under the matched transform."""
    return float(np.degrees(np.arccos(np.clip(transform[2, 2], -1.0, 1.0))))


def scene(disks, transform, clip):
    """Table and supports in the dataset frame from Dexify's disks (x, y, top z, radius, thickness)."""
    inverse = np.linalg.inv(transform)
    entries = [(inverse[:3, :3] @ [x, y, top - thickness / 2] + inverse[:3, 3], float(radius), float(thickness))
               for x, y, top, radius, thickness in disks]
    (center, radius, thickness), others = entries[0], entries[1:]
    table = {"shape": "cylinder", "center_xy_m": center[:2].tolist(), "radius_m": radius,
             "height_m": float(center[2] + thickness / 2), "thickness_m": thickness, "size_xy_m": None}
    supports = {f"disk_{i}": {"shape": "cylinder", "pos_m": c.tolist(), "quat_wxyz": [1.0, 0.0, 0.0, 0.0],
                              "radius_m": r, "length_m": t, "basis": f"Dexify support disk {i} of {clip}"}
                for i, (c, r, t) in enumerate(others, start=1)}
    return table, supports


def still_ends(reference, sides):
    """Leading and trailing frames that repeat the first and last pose (Dexify pads HOT3D clips with them)."""
    motion = np.concatenate([reference["joints"][s].reshape(len(reference["object_pos"]), -1) for s in sides], 1)
    moving = np.flatnonzero(np.abs(np.diff(motion, axis=0)).max(1) > 1e-7)
    if not len(moving):
        raise ValueError("The reference hands never move")
    return int(moving[0]), int(len(motion) - 2 - moving[-1])


def body_name(source, source_id, stream):
    """The body of the clip's object: TACO's role, HOT3D's object name, otherwise its source id."""
    if "mesh_id" in source:
        return source_id.split("_")[0]  # tool or target
    return re.sub(r"\W", "_", stream.get("names", {}).get(source_id, source_id)).lower()


def fragment(row, source, stream, source_id, start, end, table, supports, settings):
    """The configuration fragment of one clip (see the module docstring)."""
    clip, name = row["clip_id"], body_name(source, source_id, stream)
    return {
        **source["config"], "profile": clip, "start": int(start), "end": int(end), "object_profile": [source_id],
        "task": {"hand_sides": release.hands(row)},
        "physical": {"bodies": {name: {"source_id": source_id}}, "roots": [name], "joints": {},
                     "scoring_parts": [name], "excluded_source_ids": sorted(set(stream["objects"]) - {source_id}),
                     "validation": dict(settings["validation"]),
                     "basis": {"variant": "dexify_single_object_motion_reproduction",
                               "selection": "The clip's one object and hands, as listed by Dexify; the other "
                                            "source objects are left out."}},
        "scene": {"table": table, "supports": supports},
        "segment": {"list": SEGMENT_LIST, "dexify": {"clip_id": clip, "object_id": row["object_id"]}},
        "evidence": {"task": {"source": f"{row['dataset']} via the Dexify clip list ({release.REPOSITORY}@"
                                        f"{release.REVISION[:7]})",
                              "note": "The source window that holds the Dexify clip, found by matching its hand "
                                      "joints; one object and the clip's hands."},
                     "table": {"source": "Dexify support disks",
                               "note": "The clip's first support disk is the table; the others are cylinder "
                                       "supports."}},
    }


def hot3d_fields(config, stream, recording, source_id, start, end, sides, limit):
    """Add the HOT3D segment reader's fields; returns why the clip cannot be read, or None."""
    from ..hot3d.dataset import gaps

    interpolated = {}
    for name in (*sides, source_id):
        ok = stream["present"][name][start:end]
        if not ok[0] or not ok[-1]:
            return f"missing_data: {name} has no sample at a window end"
        spans = [[start + a, start + b] for a, b in gaps(ok)]
        if any(b - a > limit for a, b in spans):
            return f"missing_data: {name} misses more than {limit} frames"
        if spans:
            interpolated[name] = spans
    body = next(iter(config["physical"]["bodies"]))
    config["physical"]["excluded_source_ids"] = []  # the segment reader reads only the task object
    config["segment"].update(objects={body: source_id}, environment=[], interpolated=interpolated,
                             max_interpolated_frames=limit)
    stamps = stream["stamps"]
    config["selection"] = {"variant": "dexify_v1", "clip_id": config["profile"], "recording": recording,
                           "device": stream["device"], "native_range": [int(start), int(end)],
                           "timestamp_bounds_ns": [int(stamps[start]), int(stamps[end - 1])],
                           "source_to_benchmark": sources.hot3d_transform(stream["device"]).tolist(),
                           "source_checksums": stream["checksums"],
                           "crop_reason": "The source window of a Dexify clip (dexify/segment_list.py)"}
    return None


def author_clip(row, stream, dexify_root, settings):
    """One clip's record: a `candidate` with its configuration, or `excluded` with the reason."""
    record = {"profile": row["clip_id"], "status": "excluded", "reason": None, "match": None, "config": None}
    dataset, source, sides = row["dataset"], sources.parse(row), release.hands(row)
    reference = release.reference(dexify_root, dataset, row["clip_id"])
    if not set(sides) <= set(reference["joints"]):
        return {**record, "reason": "reference_without_hand"}
    lead, trail = still_ends(reference, sides)  # each keeps one frame of its still pose
    keep = slice(lead, len(reference["object_pos"]) - trail)
    reference = {**reference, "object_pos": reference["object_pos"][keep], "object_quat": reference["object_quat"][keep],
                 "joints": {s: v[keep] for s, v in reference["joints"].items()}}
    joints = list(match.FIT_JOINTS)
    found = match.match(stream["times"], np.concatenate([stream["joints"][s][:, joints] for s in sides], axis=1),
                        np.concatenate([reference["joints"][s][:, joints] for s in sides], axis=1),
                        reference["fps"], stream["times"][0], stream["times"][-1])
    transform = found.pop("transform")
    objects = {}
    for candidate in sources.object_candidates(source, stream):
        pos, quat = stream["objects"][candidate]
        errors = match.object_errors(transform, stream["times"], pos, quat, found["start_s"], reference["fps"],
                                     reference["object_pos"], reference["object_quat"])
        if errors["object_rms_m"] is not None:
            objects[candidate] = errors
    source_id = min(objects, key=lambda k: objects[k]["object_rms_m"]) if objects else None
    record["match"] = {**found, "still_frames": [lead, trail], "transform": transform.tolist(),
                       "tilt_deg": tilt_deg(transform), "source_id": source_id, **objects.get(source_id, {})}
    if (source_id is None or found["rms_m"] > settings["max_hand_rms_m"]
            or objects[source_id]["object_rms_m"] > settings["max_object_rms_m"]
            or objects[source_id]["object_rotation_max_deg"] > settings["max_object_rotation_deg"]):
        return {**record, "reason": "unmatched"}
    registered = dataset in sources.REGISTERED  # the task frame is Dexify's frame
    if not registered and record["match"]["tilt_deg"] > settings["max_tilt_deg"]:
        return {**record, "reason": "tilted: Dexify's up axis differs from the dataset's"}
    first, stop = window(stream["times"], found["start_s"], found["duration_s"])
    start, end = int(stream["frames"][first]), int(stream["frames"][stop - 1]) + 1
    disks = release.support_disks(dexify_root, dataset, row["clip_id"])
    table, supports = scene(disks, np.eye(4) if registered else transform, row["clip_id"])
    config = fragment(row, source, stream, source_id, start, end, table, supports, settings)
    if registered:
        config["source_to_benchmark"] = transform.tolist()
    if dataset == "HOT3D":
        limit = int(round(settings["max_interpolated_gap_s"] * 30.0))
        reason = hot3d_fields(config, stream, source["key"], source_id, start, end, sides, limit)
        if reason:
            return {**record, "reason": reason}
    return {**record, "status": "candidate", "config": config}


def _author_sequence(job):
    """The records of the clips of one source sequence."""
    import torch

    torch.set_num_threads(1)
    dataset, rows, dexify_root, source_root, mano_dir, settings = job
    try:
        stream = sources.load(dataset, sources.parse(rows[0]), source_root, mano_dir)
    except Exception as error:  # recorded, so that one sequence cannot stop the list
        return [{"profile": r["clip_id"], "status": "excluded", "match": None, "config": None,
                 "reason": f"source_error: {type(error).__name__}: {error}"} for r in rows]
    records = []
    for row in rows:
        try:
            records.append(author_clip(row, stream, dexify_root, settings))
        except Exception as error:  # recorded, so that one clip cannot stop the list
            records.append({"profile": row["clip_id"], "status": "excluded", "match": None, "config": None,
                            "reason": f"authoring_error: {type(error).__name__}: {error}"})
    return records


def convex_inertia(pieces, mass):
    """COM (3,) and inertia about it (3, 3) of `mass` spread uniformly over the volume of convex pieces."""
    volume, first, second = 0.0, np.zeros(3), np.zeros((3, 3))
    for piece in pieces:
        with np.errstate(invalid="ignore", divide="ignore"):  # trimesh divides by a flat piece's zero volume
            if not piece.volume > 1e-12:
                continue  # a flat piece carries no volume
        v, c = piece.volume, piece.center_mass
        volume += v
        first += v * c
        second += piece.moment_inertia + v * (c @ c * np.eye(3) - np.outer(c, c))  # about the origin
    com = first / volume
    inertia = second - volume * (com @ com * np.eye(3) - np.outer(com, com))
    return com, inertia * mass / volume


def object_profile(job):
    """(source id, text of `objects/<source id>.yaml`): Dexify's mass over the bench's collision pieces."""
    import torch
    import trimesh

    from ..collision_geometry import build_collision

    torch.set_num_threads(1)
    adapter_name, source_root, source_id, object_id, mass, collision, cache = job
    adapter = datasets.adapter(adapter_name)
    path = adapter.mesh_path(source_root, source_id)
    with tempfile.TemporaryDirectory() as temp:
        names = build_collision(adapter.load_mesh(path), collision, Path(cache), Path(temp) / "meshes", "object")
        pieces = [trimesh.load_mesh(Path(temp) / name, process=False).convex_hull for name in names]
        com, inertia = convex_inertia(pieces, mass)
    body = {"source_id": source_id, "mass_kg": mass, "com_m": com.tolist(), "inertia_kg_m2": inertia.tolist(),
            "provenance": "benchmark_nominal",
            "basis": f"Dexify simulation mass of {object_id} ({release.REPOSITORY}@{release.REVISION[:7]}); "
                     "COM and inertia of that mass spread uniformly over the bench's convex collision pieces of "
                     "the unscaled source mesh. Not measured.",
            "source_mesh_sha256": sha256(path)}
    text = yaml.safe_dump({"physical": {"bodies": {"object": body}}}, sort_keys=False, width=110)
    return source_id, "# @package _global_\n" + text


def write_object_profiles(version, adapter_name, records, source_root, masses, cache, workers, context):
    """Write `objects/<source id>.yaml` for the candidates' objects that have none yet."""
    from concurrent.futures import ProcessPoolExecutor

    directory = preprocess_directory(version) / adapter_name / "objects"
    directory.mkdir(parents=True, exist_ok=True)
    collision = OmegaConf.to_container(compose_config(
        version, [f"+{adapter_name}@_global_={adapter_name}_defaults"]).scene.collision)
    jobs = {}
    for record in records:
        if record["status"] != "candidate":
            continue
        source_id = record["config"]["object_profile"][0]
        object_id = record["config"]["segment"]["dexify"]["object_id"]
        if source_id not in jobs and not (directory / f"{source_id}.yaml").exists():
            jobs[source_id] = (adapter_name, str(source_root), source_id, object_id,
                               float(masses[object_id]["mass_kg"]), collision, str(cache))
    if jobs:
        with ProcessPoolExecutor(min(workers, len(jobs)), mp_context=context) as pool:
            for source_id, text in pool.map(object_profile, jobs.values()):
                (directory / f"{source_id}.yaml").write_text(text)


def _build(job):
    """Build one candidate's demo: ("included", None) when it is admitted, else ("excluded", reason)."""
    from h2r_io.files import read_json

    from ..config import segment_config
    from ..pipeline import preprocess_human_demo

    version, adapter_name, config, overrides = job
    try:
        settings = OmegaConf.to_container(segment_config(version, adapter_name, config, overrides), resolve=True)
        readiness = read_json(preprocess_human_demo(settings) / "readiness.json")
    except Exception as error:  # recorded, so that one segment cannot stop the list
        return "excluded", f"build_failed: {type(error).__name__}: {error}"
    return ("included", None) if readiness["ready"] else ("excluded", "not_ready: " + ", ".join(readiness["reasons"]))


def author_list(version, dataset, dexify_root, source_root, mano_dir, output_dir, *, clips=None, workers=8,
                build=True, overrides=()):
    """Match, author and build the clips of one dataset; writes `segments.jsonl` and returns the records.

    `clips` limits the list to these clip ids (a pilot); `overrides` configure the demo builds.
    """
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing

    settings = rules(version)
    if settings["revision"] != release.REVISION:
        raise ValueError("The version lists another Dexify revision than this code reads")
    adapter_name = sources.DATASETS[dataset]
    rows = [r for r in release.metadata(dexify_root)
            if r["dataset"] == dataset and r["demonstration"] == settings["demonstration"]
            and (clips is None or r["clip_id"] in clips)]
    groups, records = defaultdict(list), []
    for row in rows:
        try:
            groups[sources.parse(row)["key"]].append(row)
        except ValueError as error:
            records.append({"profile": row["clip_id"], "status": "excluded", "match": None, "config": None,
                            "reason": f"unknown_source: {error}"})
    jobs = [(dataset, group, str(dexify_root), str(source_root), str(mano_dir), settings)
            for _, group in sorted(groups.items(), key=lambda item: str(item[0]))]
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max(1, min(workers, len(jobs))), mp_context=context) as pool:
        records += [r for rs in pool.map(_author_sequence, jobs) for r in rs]
    records.sort(key=lambda r: r["profile"])
    overrides = [f"input.{adapter_name}_root={source_root}", f"input.mano_root={mano_dir}", *overrides]
    cache = next((o.split("=", 1)[1] for o in overrides if o.startswith("collision_cache=")),
                 compose_config(version).collision_cache)
    write_object_profiles(version, adapter_name, records, source_root, release.objects(dexify_root), cache, workers,
                          context)
    candidates = [r for r in records if r["status"] == "candidate"]
    if build and candidates:
        with ProcessPoolExecutor(min(workers, len(candidates)), mp_context=context) as pool:
            outcomes = list(pool.map(_build, [(version, adapter_name, r["config"], overrides) for r in candidates]))
        for record, (status, reason) in zip(candidates, outcomes):
            record.update(status=status, reason=reason)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "segments.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in records))
    return records


def main(argv=None):
    import argparse
    import os

    parser = argparse.ArgumentParser(description="Author a segment list of a suite version from the Dexify clips")
    parser.add_argument("--suite-version", required=True)
    parser.add_argument("--dataset", required=True, choices=sorted(sources.DATASETS))
    parser.add_argument("--dexify-root", default=os.environ.get("H2R_DEXIFY_ROOT"))
    parser.add_argument("--source-root", help="default: H2R_<DATASET>_ROOT")
    parser.add_argument("--mano-root", default=os.environ.get("H2R_MANO_ROOT"))
    parser.add_argument("--output-dir", type=Path, help="default: the version's preprocess/<dataset>/segments")
    parser.add_argument("--clips", type=Path, help="a file of clip ids, one per line: author only these (a pilot)")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--no-build", action="store_true", help="author the records without building demos")
    parser.add_argument("overrides", nargs="*", help="demo build overrides, e.g. output_root=... collision_cache=...")
    args = parser.parse_args(argv)
    adapter_name = sources.DATASETS[args.dataset]
    variable = f"H2R_{adapter_name.upper()}_ROOT"
    source_root = args.source_root or os.environ.get(variable)
    if not args.dexify_root or not source_root or not args.mano_root:
        parser.error(f"set --dexify-root, --source-root and --mano-root (or H2R_DEXIFY_ROOT, {variable}, H2R_MANO_ROOT)")
    output = args.output_dir or preprocess_directory(args.suite_version) / adapter_name / SEGMENT_LIST
    clips = set(args.clips.read_text().split()) if args.clips else None
    records = author_list(args.suite_version, args.dataset, args.dexify_root, source_root, args.mano_root, output,
                          clips=clips, workers=args.workers, build=not args.no_build, overrides=args.overrides)
    reasons = Counter((r["reason"] or "").split(":")[0] for r in records if r["status"] != "included")
    print(dict(Counter(r["status"] for r in records)), dict(reasons), "->", output)


if __name__ == "__main__":
    main()
