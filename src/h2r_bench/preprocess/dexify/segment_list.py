"""Author the segment lists of a suite version from the Dexify clip list.

For every human clip of a dataset, the list `preprocess/<dataset>/segments/segments.jsonl` holds a record
{profile, status, reason, match, config}: the profile is the Dexify clip id, `match` the window search
(`match.py`) and `config` the configuration fragment of the demo (see `config.segment_config`):

- the source window that holds the clip, in whole source frames;
- the hands of the clip and its one object, which alone is scored; every other source object is left out;
- the table and supports: the clip's Dexify support disks moved into the dataset frame, the first disk (under
  the object's start) as the table and the others as cylinder supports;
- the scale of objects Dexify enlarged or shrank (OakInk2 ids with `@s<scale>`).

The object's mass is Dexify's; `objects/<source id>.yaml` spreads it uniformly over the bench's own convex
collision pieces for the center of mass and the inertia. A clip is excluded, with its reason, when it is not
found in its source within the version's tolerances (`dexify/list.yaml`), when its source misses data, or when
its demo fails to build or to be admitted (`readiness.json`). Usage:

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
    """The authoring settings of a version (`preprocess/dexify/list.yaml`) and its Dexify revision (`source.json`)."""
    directory = preprocess_directory(version) / "dexify"
    settings = yaml.safe_load((directory / "list.yaml").read_text())
    return {**settings, "revision": json.loads((directory / "source.json").read_text())["revision"]}


def window(times, start_s, duration_s, tolerance_s=1e-4):
    """[start, end) source frames that hold the clip's time span."""
    start = int(np.searchsorted(times, start_s + tolerance_s, side="right")) - 1
    last = int(np.searchsorted(times, start_s + duration_s - tolerance_s, side="left"))
    return max(start, 0), min(last, len(times) - 1) + 1


def tilt_deg(transform):
    """Angle between the dataset's up axis and Dexify's (+z) under the matched transform."""
    return float(np.degrees(np.arccos(np.clip(transform[2, 2], -1.0, 1.0))))


def scene(disks, transform, clip, shifts=None):
    """The table and the supports in the dataset frame from Dexify's disks (x, y, top z, radius, thickness).

    `shifts` (first disk, other disks), in the dataset frame, move the disks after the transform.
    """
    inverse = np.linalg.inv(transform)
    entries = []
    for i, (x, y, top, radius, thickness) in enumerate(disks):
        center = inverse[:3, :3] @ [x, y, top - thickness / 2] + inverse[:3, 3]
        if shifts is not None:
            center = center + shifts[0 if i == 0 else 1]
        entries.append((center, float(radius), float(thickness)))
    (center, radius, thickness), others = entries[0], entries[1:]
    table = {"shape": "cylinder", "center_xy_m": center[:2].tolist(), "radius_m": radius,
             "height_m": float(center[2] + thickness / 2), "thickness_m": thickness, "size_xy_m": None}
    supports = {f"disk_{i}": {"shape": "cylinder", "pos_m": c.tolist(), "quat_wxyz": [1.0, 0.0, 0.0, 0.0],
                              "radius_m": r, "length_m": t, "basis": f"Dexify support disk {i} of {clip}"}
                for i, (c, r, t) in enumerate(others, start=1)}
    return table, supports


def body_name(dataset, source, source_id, names=None):
    if dataset == "TACO":
        return source_id.split("_")[0]  # tool or target
    if dataset == "HOT3D":
        return re.sub(r"\W", "_", names[source_id]).lower()
    return re.sub(r"\W", "_", source_id).lower()


def fragment(dataset, row, source, stream, source_id, start, end, table, supports, settings):
    """The configuration fragment of one clip (see the module docstring)."""
    clip, name = row["clip_id"], body_name(dataset, source, source_id, stream.get("names"))
    others = sorted(set(stream["objects"]) - {source_id})
    config = {
        "profile": clip, "start": int(start), "end": int(end), "object_profile": [source_id],
        "task": {"hand_sides": release.hands(row)},
        "physical": {"bodies": {name: {"source_id": source_id}}, "roots": [name], "joints": {},
                     "scoring_parts": [name], "excluded_source_ids": others,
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
    if dataset == "TACO":
        config.update(sequence=source["sequence"], triplet=source["triplet"])
    elif dataset == "OakInk2":
        config.update(seq_key=source["seq_key"])
        if source["scale"] != 1.0:
            config["object_scales"] = {source_id: source["scale"]}
    elif dataset == "HRDexDB":
        config.update(object_name=source["object_name"], sequence=source["sequence"])
    elif dataset == "DexCanvas":
        config.update(trajectory=source["trajectory"])
    elif dataset == "HOI4D":
        config.update(sequence=source["sequence"])
    elif dataset == "HOT3D":
        config.update(sequence=clip, subject=source["recording"].split("_")[0])
        config["physical"]["excluded_source_ids"] = []  # the segment reader reads only the task object
    return config


def still_ends(reference, sides):
    """Leading and trailing frames that repeat the first and last pose (Dexify pads HOT3D clips with them)."""
    motion = np.concatenate([reference["joints"][s].reshape(len(reference["object_pos"]), -1) for s in sides], 1)
    moving = np.flatnonzero(np.abs(np.diff(motion, axis=0)).max(1) > 1e-7)
    if not len(moving):
        raise ValueError("The reference hands never move")
    return int(moving[0]), int(len(motion) - 2 - moving[-1])


def hot3d_segment(config, stream, source, source_id, start, end, sides, limit, checksums):
    """The HOT3D reader's segment and selection fields; None with a reason when data is missing."""
    from ..hot3d.dataset import gaps

    present = {name: stream["present"][name][start:end] for name in (*sides, source_id)}

    interpolated = {}
    for name, ok in present.items():
        if not ok[0] or not ok[-1]:
            return f"missing_data: {name} has no sample at a window end"
        spans = [[start + a, start + b] for a, b in gaps(ok)]
        if any(b - a > limit for a, b in spans):
            return f"missing_data: {name} misses more than {limit} frames"
        if spans:
            interpolated[name] = spans
    name = next(iter(config["physical"]["bodies"]))
    config["segment"].update(objects={name: source_id}, environment=[], interpolated=interpolated,
                             max_interpolated_frames=limit)
    stamps = stream["stamps"]
    config["selection"] = {"variant": "dexify_v1", "clip_id": config["profile"], "recording": source["recording"],
                           "device": stream["device"], "native_range": [int(start), int(end)],
                           "timestamp_bounds_ns": [int(stamps[start]), int(stamps[end - 1])],
                           "source_to_benchmark": sources.hot3d_transform(stream["device"]).tolist(),
                           "source_checksums": checksums,
                           "crop_reason": "The source window of a Dexify clip (dexify/segment_list.py)"}
    return None


def _author_sequence(job):
    """Records (candidates still `candidate`) of the clips of one source sequence."""
    import torch

    torch.set_num_threads(1)
    dataset, rows, dexify_root, source_root, mano_dir, settings = job
    settings = {**settings, **settings.get("datasets", {}).get(dataset, {})}  # per-dataset tolerances
    records = []
    try:
        source = sources.parse(rows[0])
        stream = sources.load(dataset, source, source_root, mano_dir, settings.get("source_options"))
    except Exception as error:  # recorded, so that one sequence cannot stop the list
        return [{"profile": r["clip_id"], "status": "excluded", "reason": f"source_error: {type(error).__name__}: "
                 f"{error}", "match": None, "config": None} for r in rows]
    checksums = None
    if dataset == "HOT3D":
        from ..hot3d.dataset import SOURCE_FILES

        path = Path(source_root) / stream["device"] / source["recording"]
        checksums = {name: sha256(path / name) for name in SOURCE_FILES}
    for row in rows:
        record = {"profile": row["clip_id"], "status": "excluded", "reason": None, "match": None, "config": None}
        records.append(record)
        try:
            source = sources.parse(row)
            sides = release.hands(row)
            reference = release.reference(dexify_root, row["dataset"], row["clip_id"])
            if not set(sides) <= set(reference["joints"]):
                record["reason"] = "reference_without_hand"
                continue
            lead, trail = still_ends(reference, sides)  # each keeps one frame of its still pose
            keep = slice(lead, len(reference["object_pos"]) - trail)
            reference = {**reference, "object_pos": reference["object_pos"][keep],
                         "object_quat": reference["object_quat"][keep],
                         "joints": {s: v[keep] for s, v in reference["joints"].items()}}
            joints = list(match.FIT_JOINTS)
            points = np.concatenate([stream["joints"][s][:, joints] for s in sides], axis=1)
            target = np.concatenate([reference["joints"][s][:, joints] for s in sides], axis=1)
            found = match.match(stream["times"], points, target, reference["fps"], stream["times"][0],
                                stream["times"][-1])
            transform = found.pop("transform")
            candidates = {}
            for source_id in sources.object_candidates(dataset, source, stream):
                pos, quat = stream["objects"][source_id]
                candidates[source_id] = match.object_errors(transform, stream["times"], pos, quat, found["start_s"],
                                                            reference["fps"], reference["object_pos"],
                                                            reference["object_quat"])
            scored = {k: v for k, v in candidates.items() if v["object_rms_m"] is not None}
            source_id = min(scored, key=lambda k: scored[k]["object_rms_m"]) if scored else None
            record["match"] = {**found, "still_frames": [lead, trail], "transform": transform.tolist(),
                               "tilt_deg": tilt_deg(transform),
                               "source_id": source_id, **(scored[source_id] if source_id else {})}
            separated = found["second_rms_m"] is None or found["second_rms_m"] >= settings["min_separation"] * found["rms_m"]
            if (not separated or found["rms_m"] > settings["max_hand_rms_m"] or source_id is None
                    or scored[source_id]["object_rms_m"] > settings["max_object_rms_m"]
                    or scored[source_id]["object_rotation_max_deg"] > settings["max_object_rotation_deg"]):
                record["reason"] = "unmatched"
                continue
            registered = dataset in sources.REGISTERED  # the task frame is Dexify's frame
            if not registered and record["match"]["tilt_deg"] > settings["max_tilt_deg"]:
                record["reason"] = "tilted: Dexify's up axis differs from the dataset's"
                continue
            first, stop = window(stream["times"], found["start_s"], found["duration_s"])
            start, end = int(stream["frames"][first]), int(stream["frames"][stop - 1]) + 1
            disks = release.support_disks(dexify_root, row["dataset"], row["clip_id"])
            shifts = None
            if settings.get("anchor_disks_to_object"):  # keep each disk where Dexify has it relative to the object
                pos = stream["objects"][source_id][0]
                ends = match.interpolate(stream["times"], pos, np.array([found["start_s"],
                                                                         found["start_s"] + found["duration_s"]]))
                ours = ends @ transform[:3, :3].T + transform[:3, 3]  # in Dexify's frame
                shifts = [ours[0] - reference["object_pos"][0], ours[1] - reference["object_pos"][-1]]
                if not registered:
                    shifts = [transform[:3, :3].T @ s for s in shifts]
            table, supports = scene(disks, np.eye(4) if registered else transform, row["clip_id"], shifts)
            config = fragment(dataset, row, source, stream, source_id, start, end, table, supports, settings)
            if registered:
                config["source_to_benchmark"] = transform.tolist()
            if dataset == "HOT3D":
                limit = int(round(settings["max_interpolated_gap_s"] * 30.0))
                reason = hot3d_segment(config, stream, source, source_id, start, end, sides, limit, checksums)
                if reason:
                    record["reason"] = reason
                    continue
            if dataset == "HOI4D":
                from ..hoi4d.dataset import SOURCE_HZ
                from ..hot3d.dataset import gaps

                ok = stream["present"]["right"][start:end]
                limit = int(round(settings["max_interpolated_gap_s"] * SOURCE_HZ))
                spans = [[start + a, start + b] for a, b in gaps(ok)]
                if not ok[0] or not ok[-1] or any(b - a > limit for a, b in spans):
                    record["reason"] = f"missing_data: the right hand misses a window end or more than {limit} frames"
                    continue
                config["segment"].update(interpolated={"right": spans} if spans else {}, max_interpolated_frames=limit)
            record.update(status="candidate", config=config)
        except Exception as error:  # recorded, so that one clip cannot stop the list
            record["reason"] = f"authoring_error: {type(error).__name__}: {error}"
    return records


def convex_inertia(pieces, mass):
    """COM (3,) and inertia about it (3, 3) of `mass` spread uniformly over the volume of convex pieces."""
    volume, first, second = 0.0, np.zeros(3), np.zeros((3, 3))
    for piece in pieces:
        with np.errstate(invalid="ignore", divide="ignore"):  # trimesh divides by a flat piece's zero volume
            flat = not piece.volume > 1e-12
        if flat:  # a flat piece carries no volume
            continue
        v, c = piece.volume, piece.center_mass
        volume += v
        first += v * c
        second += piece.moment_inertia + v * (c @ c * np.eye(3) - np.outer(c, c))  # about the origin
    com = first / volume
    inertia = second - volume * (com @ com * np.eye(3) - np.outer(com, com))
    return com, inertia * mass / volume


def object_profile(job):
    """The text of `objects/<source id>.yaml`: Dexify's mass over the bench's collision pieces."""
    import torch
    import trimesh

    from ..collision_geometry import build_collision

    torch.set_num_threads(1)
    adapter_name, source_root, source_id, object_id, mass, collision, cache = job
    adapter = datasets.adapter(adapter_name)
    path = adapter.mesh_path(source_root, source_id)
    mesh = adapter.load_mesh(path)
    with tempfile.TemporaryDirectory() as temp:
        names = build_collision(mesh, collision, Path(cache), Path(temp) / "meshes", "object")
        pieces = [trimesh.load_mesh(Path(temp) / name, process=False).convex_hull for name in names]
        com, inertia = convex_inertia(pieces, mass)
    body = {"source_id": source_id, "mass_kg": mass, "com_m": com.tolist(), "inertia_kg_m2": inertia.tolist(),
            "provenance": "benchmark_nominal",
            "basis": f"Dexify simulation mass of {object_id} ({release.REPOSITORY}@{release.REVISION[:7]}); "
                     "COM and inertia of that mass spread uniformly over the bench's convex collision pieces of "
                     "the unscaled source mesh. Not measured.",
            "source_mesh_sha256": sha256(path)}
    return source_id, "# @package _global_\n" + yaml.safe_dump({"physical": {"bodies": {"object": body}}},
                                                                sort_keys=False, width=110)


def write_object_profiles(version, dataset, records, source_root, masses, cache, workers):
    """Write `objects/<source id>.yaml` for the objects of the candidates that have none; returns the new ids."""
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing

    adapter_name = sources.DATASETS[dataset]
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
        if (directory / f"{source_id}.yaml").exists() or source_id in jobs:
            continue
        jobs[source_id] = (adapter_name, str(source_root), source_id, object_id,
                           float(masses[object_id]["mass_kg"]), collision, str(cache))
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max(1, min(workers, len(jobs) or 1)), mp_context=context) as pool:
        for source_id, text in pool.map(object_profile, jobs.values()):
            (directory / f"{source_id}.yaml").write_text(text)
    return sorted(jobs)


def _build(job):
    """Build one candidate's demo: ("included", None) when it is admitted, else ("excluded", reason)."""
    version, adapter_name, fragment_, overrides = job
    from h2r_io.files import read_json

    from ..config import segment_config
    from ..pipeline import preprocess_human_demo

    try:
        settings = OmegaConf.to_container(segment_config(version, adapter_name, fragment_, overrides), resolve=True)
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
    defaults = OmegaConf.to_container(compose_config(version, [f"+{adapter_name}@_global_={adapter_name}_defaults"]),
                                      resolve=False)
    if "rest_fixing" in defaults:  # the source is matched as the reader will build it
        settings["source_options"] = {"rest_fixing": defaults["rest_fixing"]}
    rows = [r for r in release.metadata(dexify_root) if r["dataset"] == dataset
            and r["demonstration"] == settings["demonstration"]]
    if clips is not None:
        rows = [r for r in rows if r["clip_id"] in set(clips)]
    groups, unparsed = defaultdict(list), []
    for row in rows:
        try:
            groups[sources.sequence_key(dataset, sources.parse(row))].append(row)
        except ValueError as error:
            unparsed.append({"profile": row["clip_id"], "status": "excluded", "reason": f"unknown_source: {error}",
                             "match": None, "config": None})
    jobs = [(dataset, group, str(dexify_root), str(source_root), str(mano_dir), settings)
            for _, group in sorted(groups.items(), key=lambda item: str(item[0]))]
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max(1, min(workers, len(jobs))), mp_context=context) as pool:
        records = sorted([*unparsed, *(r for rs in pool.map(_author_sequence, jobs) for r in rs)],
                         key=lambda r: r["profile"])
    overrides = [f"input.{adapter_name}_root={source_root}", f"input.mano_root={mano_dir}", *overrides]
    cache = next((o.split("=", 1)[1] for o in overrides if o.startswith("collision_cache=")),
                 compose_config(version).collision_cache)
    write_object_profiles(version, dataset, records, source_root, release.objects(dexify_root), cache, workers)
    candidates = [r for r in records if r["status"] == "candidate"]
    if build and candidates:
        with ProcessPoolExecutor(max(1, min(workers, len(candidates))), mp_context=context) as pool:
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
    parser.add_argument("--clips", type=Path, help="a file of clip ids, one per line: only these (a pilot)")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--no-build", action="store_true", help="author the records without building demos")
    parser.add_argument("overrides", nargs="*", help="overrides of the demo builds, e.g. output_root=... collision_cache=...")
    args = parser.parse_args(argv)
    adapter_name = sources.DATASETS[args.dataset]
    source_root = args.source_root or os.environ.get(f"H2R_{adapter_name.upper()}_ROOT")
    if not args.dexify_root or not source_root or not args.mano_root:
        parser.error(f"set --dexify-root, --source-root and --mano-root "
                     f"(or H2R_DEXIFY_ROOT, H2R_{adapter_name.upper()}_ROOT and H2R_MANO_ROOT)")
    output = args.output_dir or preprocess_directory(args.suite_version) / adapter_name / SEGMENT_LIST
    records = author_list(args.suite_version, args.dataset, args.dexify_root, source_root, args.mano_root, output,
                          clips=args.clips and args.clips.read_text().split(), workers=args.workers, build=not args.no_build, overrides=args.overrides)
    print(dict(Counter(r["status"] for r in records)), dict(Counter((r["reason"] or "").split(":")[0]
                                                                    for r in records if r["status"] != "included")),
          "->", output)


if __name__ == "__main__":
    main()
