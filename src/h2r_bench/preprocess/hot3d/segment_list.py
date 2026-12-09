"""Author the HOT3D segment list of a suite version (`preprocess/hot3d/segments/`) from a segment selection.

For every candidate of `segments.py`, the list holds a record {profile, status, reason, config}:

- `config` is the configuration fragment of the demo (see `config.segment_config`): the task hands and
  objects, the recorded objects with complete data in the window (environment: support candidates for the
  build), the interpolated spans, the support boxes and table (`support_planes.py`) and the source checksums.
- A candidate is excluded, with its reason, when the selection dropped it, when a task object moves before a
  hand touches it, when an object without data at a segment edge is close enough to carry a task object,
  when its support boxes cannot be made, or when its demo fails to build or to be admitted (`readiness.json`).
  A segment may start with an object already in the hand (`segment.starts_in_contact`); when it never rests
  untouched, the segment has no supports (`segment.held_throughout`).

`recordings.json` lists the recordings with their source checksums. Usage:

    python -m h2r_bench.preprocess.hot3d.segment_list --suite-version set2-v0.0 --selection selection.json
"""

import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from h2r_io.files import sha256

from ..config import SEGMENT_LIST, compose_config, preprocess_directory
from .assets import load_mesh, mesh_path
from .dataset import SOURCE_FILES, fill_hand, gaps, read_recording
from .segments import SIDES, Rules, load, tip_contact
from .segments import surface as surface_samples
from .support_planes import fit_to_hands, scene_entries, support_boxes, table_below

QUEST3_UP = np.array([[1.0, 0, 0, 0], [0, 0, -1.0, 0], [0, 1.0, 0, 0], [0, 0, 0, 1.0]])  # y-up -> z-up
VALIDATION = {"max_fk_position_m": 0.01, "max_fk_rotation_deg": 1.0, "max_table_penetration_m": 0.02}  # as the
# selected HOT3D tasks


def profile_name(recording, contact_start, names):
    return f"{recording}_c{contact_start:05d}_{'+'.join(names)}"


def hand_vertices(rec, raw_hands, side, lo, hi, mano_dir, transform):
    """MANO vertices (T, 778, 3) of a hand on [lo, hi) in benchmark coordinates, gaps interpolated."""
    from h2r_io import mano as common

    from ..mano import to_common
    from .mano import parameters

    ok = rec.present[side][lo:hi]
    hand = parameters([raw_hands[int(t)]["0" if side == "left" else "1"] for t in rec.stamps[lo:hi][ok]],
                      mano_dir, side)
    quat, trans = np.empty((hi - lo, 16, 4)), np.empty((hi - lo, 3))
    quat[ok], trans[ok] = hand["quat"], hand["trans"]
    fill_hand(quat, trans, ok)
    quat, trans = to_common(mano_dir, side, quat, trans, hand["shape"], translation="smplx", transform=transform,
                            left_shapedirs_x_mirrored=True)
    return common.decode(mano_dir, side, quat, trans, hand["shape"], left_shapedirs_x_mirrored=True)["vertices_m"]


def environment(rec, objects, lo, hi, limit):
    """The other objects with complete data on [lo, hi) (gaps up to `limit`), and those without."""
    complete, incomplete = [], []
    for uid in rec.uids:
        if uid in objects:
            continue
        ok = rec.present[uid][lo:hi]
        (complete if ok[0] and ok[-1] and all(b - a <= limit for a, b in gaps(ok)) else incomplete).append(uid)
    return complete, incomplete


def undetermined_support(rec, objects, incomplete, lo, hi, meshes, rules):
    """An object without data that could carry a task object at a segment edge, or None."""
    radius = {u: float(np.linalg.norm(meshes[u].vertices, axis=1).max()) for u in [*objects, *incomplete]}
    window = int(round(rules.undetermined_support_window_s * rec.fps))
    for edge in (lo, hi - 1):
        for other in incomplete:
            start = max(0, edge - window)
            known = np.flatnonzero(rec.present[other][start:edge + window + 1]) + start
            if not len(known):
                continue
            frame = known[np.argmin(np.abs(known - edge))]
            for uid in objects:
                distance = np.linalg.norm(rec.pos[other][frame] - rec.pos[uid][edge])
                if distance < radius[uid] + radius[other] + rules.undetermined_support_distance_m:
                    return other
    return None


def moves_before_contact(rec, objects, lo, first_contact, rules):
    """Whether a task object moves from its pose at the segment start before the first contact."""
    for uid in objects:
        frames = np.arange(lo, first_contact)[rec.present[uid][lo:first_contact]]
        if len(frames) < 2:
            continue
        moved = np.linalg.norm(rec.pos[uid][frames] - rec.pos[uid][frames[0]], axis=1).max()
        turned = np.degrees((rec.rot[uid][frames[0]].inv() * rec.rot[uid][frames]).magnitude()).max()
        if moved > rules.pre_contact_translation_m or turned > rules.pre_contact_rotation_deg:
            return True
    return False


def author_segment(rec, raw_hands, checksums, task, mano_dir, meshes, shapes, rules, surface):
    """(configuration fragment, None) of a selected segment, or (None, reason) when it cannot become a task.

    `shapes` are the surface samples of segments.surface, for fingertip contact.
    """
    lo, hi = task["range"]
    objects, hands = task["objects"], task["hands"]
    names = [rec.names[u] for u in objects]
    if moves_before_contact(rec, objects, lo, task["contact_range"][0], rules):
        return None, "object_moves_before_contact"
    touched = {u: np.any([tip_contact(rec, shapes[u], side, u, rules.contact_distance_m) for side in SIDES], axis=0)
               for u in objects}
    limit = int(round(rules.max_interpolated_gap_s * rec.fps))
    complete, incomplete = environment(rec, objects, lo, hi, limit)
    other = undetermined_support(rec, objects, incomplete, lo, hi, meshes, rules)
    if other is not None:
        return None, f"support_undetermined: {rec.names[other]} has no data near a segment edge"
    transform = QUEST3_UP if rec.device == "quest3" else np.eye(4)
    in_hand = all(touched[u][lo] for u in objects)
    boxes, reason = support_boxes(rec, objects, complete, lo, hi, transform, meshes, rules, surface, touched)
    if reason and not (reason == "no_support_plane" and in_hand):
        return None, reason
    vertices = np.concatenate([hand_vertices(rec, raw_hands, side, lo, hi, mano_dir, transform) for side in hands],
                              axis=1)
    if boxes is None:  # held throughout: no supports, a table below everything
        table, supports = table_below(rec, objects, lo, hi, transform, meshes, vertices, rules), {}
    else:
        reason = fit_to_hands(boxes, vertices, rules, lo)
        if reason:
            return None, reason
        table, supports = scene_entries(boxes, rec.names)
    missing = {s: [[lo + a, lo + b] for a, b in gaps(rec.present[s][lo:hi])] for s in [*hands, *objects, *complete]}
    profile = profile_name(rec.name, task["contact_range"][0], names)
    return {
        "profile": profile, "sequence": profile, "subject": rec.name.split("_")[0], "object_profile": objects,
        "start": int(lo), "end": int(hi), "task": {"hand_sides": hands},
        "segment": {"list": SEGMENT_LIST, "objects": dict(zip(names, objects)), "environment": complete,
                    "interpolated": {s: g for s, g in missing.items() if g}, "max_interpolated_frames": limit,
                    "contact_range": task["contact_range"],
                    "starts_in_contact": bool(any(touched[u][lo] for u in objects)),
                    "held_throughout": boxes is None},
        "selection": {"variant": "segment_v1", "clip_id": profile, "recording": rec.name, "device": rec.device,
                      "native_range": [int(lo), int(hi)],
                      "timestamp_bounds_ns": [int(rec.stamps[lo]), int(rec.stamps[hi - 1])],
                      "source_to_benchmark": transform.tolist(), "source_checksums": checksums,
                      "crop_reason": "Automatically selected contact segment (hot3d/segments.py)",
                      "upstream": {"repo": None, "commit": None}},
        "physical": {"bodies": {n: {"source_id": u} for n, u in zip(names, objects)}, "roots": names, "joints": {},
                     "scoring_parts": names, "excluded_source_ids": complete, "validation": dict(VALIDATION),
                     "basis": {"variant": "interaction_geometry_motion_reproduction",
                               "selection": "The touched objects and their hands; recorded objects with complete "
                                            "data are environment candidates."}},
        "scene": {"table": table, "supports": supports},
        "evidence": {"task": {"source": "HOT3D v4 and automatic segment selection",
                              "note": "Observed motion at native timestamps; gaps up to the limit interpolated."},
                     "table": {"source": "benchmark_nominal",
                               "note": "Smallest boxes under the task objects where they rest or slide; the table "
                                       "is the largest axis-aligned square inside the first box." if boxes else
                                       "The objects are held throughout: no supports; the table lies below every "
                                       "hand and object point, as the height reference."}},
    }, None


def _author_recording(job):
    """The recording entry and the records of its candidates (built ones still `candidate`)."""
    root, device, name, mano_dir, tasks, rules, surface = job
    import torch

    torch.set_num_threads(1)
    path = Path(root) / device / name
    rec = load(root, device, name, Path(mano_dir))
    _, raw_hands, _, _ = read_recording(path)
    checksums = {f: sha256(path / f) for f in SOURCE_FILES}
    meshes = {u: load_mesh(mesh_path(root, u)) for u in rec.uids}
    rules = Rules(**rules)
    shapes = {u: surface_samples(str(root), u, rules.surface_samples, rules.surface_seed) for u in rec.uids}
    records = []
    for task in tasks:
        fragment, reason = None, task.get("reason")
        if task["status"] == "kept":
            try:
                fragment, reason = author_segment(rec, raw_hands, checksums, task, Path(mano_dir), meshes, shapes,
                                                  rules, surface)
            except Exception as error:  # recorded, so that one segment cannot stop the list
                reason = f"authoring_error: {type(error).__name__}: {error}"
        records.append({"profile": profile_name(name, task["contact_range"][0], [rec.names[u] for u in task["objects"]]),
                        "status": "candidate" if fragment else "excluded", "reason": reason, "config": fragment})
    return {"device": device, "recording": name, "source_checksums": checksums}, records


def _build(job):
    """Build one candidate's demo: ("included", None) when it is admitted, else ("excluded", reason)."""
    version, fragment, overrides = job
    from h2r_io.files import read_json

    from ..config import segment_config
    from ..pipeline import preprocess_human_demo

    try:
        settings = OmegaConf.to_container(segment_config(version, "hot3d", fragment, overrides), resolve=True)
        readiness = read_json(preprocess_human_demo(settings) / "readiness.json")
    except Exception as error:  # recorded, so that one segment cannot stop the list
        return "excluded", f"build_failed: {type(error).__name__}: {error}"
    return ("included", None) if readiness["ready"] else ("excluded", "not_ready: " + ", ".join(readiness["reasons"]))


def author_list(version, selection, root, mano_dir, output_dir, workers=8, build=True, overrides=()):
    """Write recordings.json and segments.jsonl from a selection (the output of segments.py); returns the records.

    `overrides` configure the demo builds (e.g. output_root, collision_cache).
    """
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    rules = asdict(Rules.of_version(version))
    if selection["rules"] != rules:
        raise ValueError("The selection was made with other rules than the suite version's")
    support = compose_config(version, ["+hot3d@_global_=hot3d_defaults"]).support
    surface = (float(support.min_upward_normal), float(support.max_penetration_m))
    jobs = [(str(root), r["device"], r["recording"], str(mano_dir), r["tasks"], rules, surface)
            for r in selection["recordings"]]
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max(1, min(workers, len(jobs))), mp_context=context) as pool:
        results = list(pool.map(_author_recording, jobs))
    records = sorted((r for _, rs in results for r in rs), key=lambda r: r["profile"])
    candidates = [r for r in records if r["status"] == "candidate"]
    if build and candidates:
        overrides = [f"input.hot3d_root={root}", f"input.mano_root={mano_dir}", *overrides]
        with ProcessPoolExecutor(max(1, min(workers, len(candidates))), mp_context=context) as pool:
            outcomes = list(pool.map(_build, [(version, r["config"], overrides) for r in candidates]))
        for record, (status, reason) in zip(candidates, outcomes):
            record.update(status=status, reason=reason)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    recordings = sorted((entry for entry, _ in results), key=lambda r: r["recording"])
    (output_dir / "recordings.json").write_text(json.dumps(recordings, indent=1) + "\n")
    (output_dir / "segments.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in records))
    return records


def main(argv=None):
    import argparse
    import os

    parser = argparse.ArgumentParser(description="Author the HOT3D segment list of a suite version")
    parser.add_argument("--suite-version", required=True)
    parser.add_argument("--selection", required=True, type=Path, help="the output of hot3d.segments")
    parser.add_argument("--hot3d-root", default=os.environ.get("H2R_HOT3D_ROOT"))
    parser.add_argument("--mano-root", default=os.environ.get("H2R_MANO_ROOT"))
    parser.add_argument("--output-dir", type=Path, help="default: the version's preprocess/hot3d/segments")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--no-build", action="store_true", help="author the records without building demos")
    parser.add_argument("overrides", nargs="*", help="overrides of the demo builds, e.g. output_root=... collision_cache=...")
    args = parser.parse_args(argv)
    if not args.hot3d_root or not args.mano_root:
        parser.error("set --hot3d-root and --mano-root (or H2R_HOT3D_ROOT and H2R_MANO_ROOT)")
    output = args.output_dir or preprocess_directory(args.suite_version) / "hot3d" / SEGMENT_LIST
    records = author_list(args.suite_version, json.loads(args.selection.read_text()), args.hot3d_root,
                          args.mano_root, output, args.workers, not args.no_build, args.overrides)
    print(dict(Counter(r["status"] for r in records)), "->", output)


if __name__ == "__main__":
    main()
