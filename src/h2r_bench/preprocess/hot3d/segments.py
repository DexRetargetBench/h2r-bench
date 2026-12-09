"""Select HOT3D interaction segments automatically, for a large-scale suite (in development).

Whole recordings are cut where the hands touch objects, with the rules of
`suites/<version>/preprocess/hot3d/segments.yaml`:

- A frame is a contact of a hand and an object when one of the hand's MANO fingertips is within
  `contact_distance_m` of the object surface. Each object gets its own contact windows: gaps shorter than
  `contact_gap_s` are bridged and windows shorter than `min_contact_s` dropped.
- Windows of different objects that overlap in time form one task when the objects touch each other
  (surfaces within `object_contact_distance_m` for `min_object_contact_s`); otherwise each is its own task.
  The task's hands are those that touch its objects.
- Before the first and after the last contact the task extends to the frame where every fingertip of the
  task's hands is at least `extension_distance_m` from every task object, at most `max_extension_s`.
- Only the task's hands and objects need data. Gaps up to `max_interpolated_gap_s` are left for interpolation;
  a longer one inside the contact span drops the task, inside an extension it truncates the extension. A
  step of the source clock longer than resampling accepts (`dataset.MAX_GAP_NS`) is a boundary no task crosses.
- Objects nobody touches are not part of the selection; static supports are found when the demo is built.
- A task in which no object moves at least `min_object_translation_m` or turns at least
  `min_object_rotation_deg` from its pose at the task start is excluded (typing, steadying a bowl).

No filter depends on a retargeting method. Every candidate is written, dropped ones with their reason.
Frame indices are those of `dataset.read_recording`: the deduplicated hand-stream timestamps.
"""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from h2r_io import mano as common
from h2r_io.files import sha256

from ...config import suite_version_directory
from ..mano import to_common
from .assets import load_mesh, mesh_path
from .dataset import MAX_GAP_NS, SOURCE_FILES, gaps, read_recording, runs
from .mano import parameters

SIDES = {"left": "0", "right": "1"}


@dataclass(frozen=True)
class Rules:
    contact_distance_m: float
    contact_gap_s: float
    min_contact_s: float
    extension_distance_m: float
    max_extension_s: float
    max_interpolated_gap_s: float
    object_contact_distance_m: float
    min_object_contact_s: float
    min_object_translation_m: float
    min_object_rotation_deg: float
    surface_samples: int
    surface_seed: int
    # Authoring of the segment list (segment_list.py, support_planes.py)
    pre_contact_translation_m: float
    pre_contact_rotation_deg: float
    undetermined_support_distance_m: float
    undetermined_support_window_s: float
    rest_speed_m_s: float
    rest_turn_rad_s: float
    rest_min_s: float
    rest_lookback_s: float
    support_level_tolerance_m: float
    slide_tolerance_m: float
    bottom_band_m: float
    support_margin_m: float
    support_thickness_m: float
    hand_penetration_m: float
    support_com_margin_m: float
    held_table_clearance_m: float

    @classmethod
    def of_version(cls, version):
        path = suite_version_directory(version) / "preprocess" / "hot3d" / "segments.yaml"
        return cls(**OmegaConf.to_container(OmegaConf.load(path)))


def bridge(mask, gap):
    """Fill runs of False shorter than `gap` frames that lie between two True frames."""
    mask = np.array(mask, bool)
    for a, b in runs(~mask):
        if b - a < gap and a > 0 and b < len(mask):
            mask[a:b] = True
    return mask


def long_gaps(present, limit, lo, hi):
    """Runs of missing frames longer than `limit` that intersect [lo, hi)."""
    return [(a, b) for a, b in gaps(present) if b - a > limit and a < hi and b > lo]


def lead_start(present, limit, first, earliest):
    """First frame of the lead before contact frame `first`: from `earliest`, cut after long missing data.

    The task starts on a frame where every stream has data, so that gaps can be interpolated: after the lead's
    missing frames, or after those of the first contact frames when there is no lead (at most `limit`).
    """
    start = earliest
    for p in present:
        for _, end in long_gaps(p, limit, earliest, first):
            start = max(start, end)
    while start <= first + limit and not all(p[start] for p in present):
        start += 1
    return start


def tail_end(present, limit, end, latest):
    """End (exclusive) of the tail after the contact range [.., end): up to `latest`, cut before long missing data.

    The task ends on a frame where every stream has data, as `lead_start` starts on one.
    """
    stop = latest
    for p in present:
        for start, _ in long_gaps(p, limit, end, latest):
            stop = min(stop, start)
    while stop >= end - limit and not all(p[stop - 1] for p in present):
        stop -= 1
    return stop


class Surface:
    """Surface samples of an object mesh in its own frame, for nearest-surface distances."""

    def __init__(self, path, samples, seed):
        import trimesh

        mesh = load_mesh(path)
        self.points, _ = trimesh.sample.sample_surface(mesh, samples, seed=seed)  # queried against other objects
        reference = np.vstack([self.points, mesh.vertices])
        self.tree = cKDTree(reference)
        self.radius = float(np.linalg.norm(reference, axis=1).max())

    def distance(self, local, limit):
        """Distances to the surface, inf beyond `limit` (which keeps the search short)."""
        return self.tree.query(local, distance_upper_bound=limit)[0]


@lru_cache(maxsize=None)
def surface(root, uid, samples, seed):
    return Surface(mesh_path(root, uid), samples, seed)


@dataclass
class Recording:
    device: str
    name: str
    stamps: np.ndarray
    fps: float
    blocks: list            # [start, end) frame ranges without a clock gap
    uids: list
    names: dict
    present: dict           # stream ("left", "right" or an object uid) -> (T,) bool
    tips: dict              # side -> (T, 5, 3), NaN where missing
    pos: dict               # uid -> (T, 3), NaN where missing
    rot: dict               # uid -> Rotation (T,), identity where missing
    issues: list


def load(root, device, name, mano_dir):
    path = Path(root) / device / name
    meta, hands, objects, stamps = read_recording(path)
    count = len(stamps)
    dt = np.diff(stamps) / 1e9
    fps = 1.0 / float(np.median(dt))
    cuts = np.flatnonzero(dt > MAX_GAP_NS / 1e9) + 1
    blocks = [(int(a), int(b)) for a, b in zip(np.r_[0, cuts], np.r_[cuts, count])]
    present, tips, issues = {}, {}, []
    for side, key in SIDES.items():
        ok = np.array([key in hands[int(s)] for s in stamps])
        tip = np.full((count, 5, 3), np.nan)
        idx = np.flatnonzero(ok)
        if len(idx):
            try:
                hand = parameters([hands[int(stamps[i])][key] for i in idx], mano_dir, side)
            except ValueError as error:
                issues.append(f"{side}: {error}")
                ok[:] = False
            else:
                quat, trans = to_common(mano_dir, side, hand["quat"], hand["trans"], hand["shape"],
                                        translation="smplx", left_shapedirs_x_mirrored=True)
                tip[idx] = common.decode(mano_dir, side, quat, trans, hand["shape"],
                                         left_shapedirs_x_mirrored=True)["joints_m"][:, 16:]
        present[side], tips[side] = ok, tip
    uids = [str(u) for u in meta["object_uids"]]
    pos, rot = {}, {}
    for uid in uids:
        ok = np.array([uid in objects.get(int(s), {}) for s in stamps])
        p, q = np.full((count, 3), np.nan), np.tile([1.0, 0.0, 0.0, 0.0], (count, 1))
        for i in np.flatnonzero(ok):
            row = objects[int(stamps[i])][uid]
            p[i] = [float(row[f"t_wo_{a}[m]"]) for a in "xyz"]
            q[i] = [float(row[f"q_wo_{a}"]) for a in "wxyz"]
        present[uid], pos[uid], rot[uid] = ok, p, Rotation.from_quat(q, scalar_first=True)
    return Recording(device, name, stamps, fps, blocks, uids, dict(zip(uids, meta.get("object_names", uids))),
                     present, tips, pos, rot, issues)


def tip_contact(rec, shape, side, uid, distance):
    out = np.zeros(len(rec.stamps), bool)
    idx = np.flatnonzero(rec.present[side] & rec.present[uid])
    if len(idx):
        inverse = rec.rot[uid][idx].inv()
        tips = rec.tips[side][idx]
        nearest = np.stack([shape.distance(inverse.apply(tips[:, k] - rec.pos[uid][idx]), distance) for k in range(5)], 1)
        out[idx] = nearest.min(1) < distance
    return out


def object_contact(rec, shapes, a, b, frames, distance):
    """Frames (bool, aligned with `frames`) where the surfaces of objects a and b are within `distance`."""
    frames = np.asarray(frames, int)
    out = np.zeros(len(frames), bool)
    both = rec.present[a][frames] & rec.present[b][frames]
    near = both & (np.linalg.norm(rec.pos[a][frames] - rec.pos[b][frames], axis=1)
                   < shapes[a].radius + shapes[b].radius + distance)
    for j in np.flatnonzero(near):
        i = frames[j]
        world = rec.rot[a][i].apply(shapes[a].points) + rec.pos[a][i]
        out[j] = shapes[b].distance(rec.rot[b][i].inv().apply(world - rec.pos[b][i]), distance).min() < distance
    return out


def motion(rec, objects, span):
    """Largest translation (m) and rotation (deg) of any object from its first pose on `span`."""
    moved = turned = 0.0
    for uid in objects:
        frames = span[rec.present[uid][span]]
        rot = rec.rot[uid][frames]
        moved = max(moved, float(np.linalg.norm(rec.pos[uid][frames] - rec.pos[uid][frames[0]], axis=1).max()))
        turned = max(turned, float(np.degrees((rot[0].inv() * rot).magnitude()).max()))
    return moved, turned


def select(rec, shapes, rules):
    """Every candidate task of a recording, kept or dropped."""
    frames = lambda seconds: int(round(seconds * rec.fps))
    gap, min_len, limit = frames(rules.contact_gap_s), frames(rules.min_contact_s), frames(rules.max_interpolated_gap_s)
    extend, min_touch = frames(rules.max_extension_s), frames(rules.min_object_contact_s)
    contact = {(s, u): tip_contact(rec, shapes[u], s, u, rules.contact_distance_m) for s in SIDES for u in rec.uids}
    near = {(s, u): tip_contact(rec, shapes[u], s, u, rules.extension_distance_m) for s in SIDES for u in rec.uids}

    def clear(frame, hands, objects):
        """Every fingertip of `hands` is known to be at least the extension distance from every object."""
        return all(rec.present[h][frame] and rec.present[u][frame] and not near[h, u][frame]
                   for h in hands for u in objects)
    windows, short = [], 0
    for block in rec.blocks:
        for uid in rec.uids:
            touched = contact["left", uid] | contact["right", uid]
            for a, b in runs(bridge(touched[block[0]:block[1]], gap)):
                if b - a >= min_len:
                    windows.append((uid, block[0] + a, block[0] + b, block))
                else:
                    short += 1
    parent = list(range(len(windows)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, (ua, a0, a1, _) in enumerate(windows):
        for j in range(i + 1, len(windows)):
            ub, b0, b1, _ = windows[j]
            lo, hi = max(a0, b0), min(a1, b1)
            if ua != ub and lo < hi and object_contact(rec, shapes, ua, ub, np.arange(lo, hi),
                                                       rules.object_contact_distance_m).sum() >= min_touch:
                parent[root(i)] = root(j)
    groups = {}
    for i, window in enumerate(windows):
        groups.setdefault(root(i), []).append(window)
    tasks = []
    for members in groups.values():
        objects = sorted({m[0] for m in members})
        a, b, block = min(m[1] for m in members), max(m[2] for m in members), members[0][3]
        hands = [s for s in SIDES if any(contact[s, u][a:b].any() for u in objects)]
        task = dict(id=f"{rec.name}_{a:05d}_{'-'.join(objects)}", device=rec.device, recording=rec.name,
                    objects=objects, object_names=[rec.names[u] for u in objects], hands=hands,
                    contact_range=[a, b])
        streams = hands + objects
        missing = [s for s in streams if long_gaps(rec.present[s], limit, a, b)]
        if missing:
            task.update(status="dropped", reason="missing_data_in_contact", missing_streams=missing)
            tasks.append(task)
            continue
        present = [rec.present[s] for s in streams]
        earliest, latest = max(block[0], a - extend), min(block[1], b + extend)
        lo = next((f for f in range(a - 1, earliest - 1, -1) if clear(f, hands, objects)), earliest)
        hi = next((f + 1 for f in range(b, latest) if clear(f, hands, objects)), latest)
        lo, hi = lead_start(present, limit, a, lo), tail_end(present, limit, b, hi)
        span = np.arange(lo, hi)
        interpolated = {s: int((~rec.present[s][span]).sum()) for s in streams}
        moved, turned = motion(rec, objects, span)
        if moved < rules.min_object_translation_m and turned < rules.min_object_rotation_deg:
            task.update(status="dropped", reason="objects_static", range=[int(lo), int(hi)],
                        max_object_displacement_m=moved, max_object_rotation_deg=turned)
            tasks.append(task)
            continue
        task.update(status="kept", range=[int(lo), int(hi)],
                    timestamp_bounds_ns=[int(rec.stamps[lo]), int(rec.stamps[hi - 1])],
                    duration_s=(hi - lo) / rec.fps, contact_s=(b - a) / rec.fps, lead_s=(a - lo) / rec.fps,
                    tail_s=(hi - b) / rec.fps, starts_clear=bool(lo < a and clear(lo, hands, objects)),
                    ends_clear=bool(hi > b and clear(hi - 1, hands, objects)), interpolated_frames=interpolated,
                    max_object_displacement_m=moved, max_object_rotation_deg=turned)
        tasks.append(task)
    tasks.sort(key=lambda t: (t["contact_range"][0], t["objects"]))
    return dict(short_contacts=short, windows=len(windows), tasks=tasks)


def process(job):
    root, device, name, mano_dir, rules = job
    import torch

    torch.set_num_threads(1)
    rules = Rules(**rules)
    rec = load(root, device, name, mano_dir)
    shapes = {u: surface(str(root), u, rules.surface_samples, rules.surface_seed) for u in rec.uids}
    path = Path(root) / device / name
    return dict(device=device, recording=name, fps=rec.fps, frames=len(rec.stamps), blocks=rec.blocks,
                issues=rec.issues, source_checksums={f: sha256(path / f) for f in SOURCE_FILES},
                **select(rec, shapes, rules))


def recordings(root):
    """(device, name) of every recording with public hand and object ground truth."""
    out = []
    for device in ("aria", "quest3"):
        for path in sorted((Path(root) / device).iterdir()):
            meta = path / "metadata.json"
            if meta.is_file() and json.loads(meta.read_text()).get("have_hand_object_pose_gt") is True:
                out.append((device, path.name))
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--suite-version", required=True)
    parser.add_argument("--hot3d-root", default=os.environ.get("H2R_HOT3D_ROOT"))
    parser.add_argument("--mano-root", default=os.environ.get("H2R_MANO_ROOT"))
    parser.add_argument("--recordings", help="comma-separated <device>/<recording>; default: all with ground truth")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    if not args.hot3d_root or not args.mano_root:
        parser.error("set --hot3d-root and --mano-root (or H2R_HOT3D_ROOT and H2R_MANO_ROOT)")
    rules = Rules.of_version(args.suite_version)
    jobs = recordings(args.hot3d_root) if not args.recordings else [
        tuple(item.split("/")) for item in args.recordings.split(",")]
    work = [(args.hot3d_root, device, name, Path(args.mano_root), asdict(rules)) for device, name in jobs]
    with ProcessPoolExecutor(max(1, min(args.workers, len(work)))) as pool:
        results = list(pool.map(process, work))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(suite_version=args.suite_version, rules=asdict(rules),
                                           recordings=results), indent=1) + "\n")
    tasks = [t for r in results for t in r["tasks"]]
    kept = [t for t in tasks if t["status"] == "kept"]
    print(f"{len(results)} recordings: {len(kept)} tasks kept, {len(tasks) - len(kept)} dropped -> {args.output}")


if __name__ == "__main__":
    main()
