"""Support boxes of an automatically selected HOT3D segment: the smallest under where its objects rest or slide.

A task object at rest (slower than `rest_speed_m_s` and `rest_turn_rad_s` for `rest_min_s`) with no hand
touching it defines a support level at its lowest point; rests within `support_level_tolerance_m` share a
level. Each level gets
one box per place: the frames in which the object rests there or slides on it (its bottom within
`slide_tolerance_m` for `rest_min_s`; a carried object only passes through a level), merged where their
footprints meet. A box is the smallest rectangle around the object's lowest points (within `bottom_band_m`
of its bottom), `support_margin_m` larger on each side and `support_thickness_m` thick.

A level on which a recorded environment object carries the task object gets no box: the demo build keeps
that object as a fixed support. When only recorded objects carry the task objects, one box goes under the
carrier of the first object at the start. The required table is the largest axis-aligned square inside the
box under the first object's start pose (or inside the lowest box). A hand may touch a box up to
`hand_penetration_m` deep. Where it goes deeper, as fingers reaching under an object's edge, the box shrinks
to the largest rectangle of the same orientation without those points that still holds the object's center
of mass, `support_com_margin_m` inside, on every frame it supports it; when none does, the segment fails.

A segment whose objects are in the hand from its start and never rest untouched has no support; its table
(`table_below`) lies `held_table_clearance_m` below every hand and object point, under the objects' start.

The rules are those of `segments.yaml` (`segments.Rules`); coordinates are benchmark coordinates.
"""

import numpy as np

from .. import support as support_surfaces
from .dataset import runs


def min_rectangle(points):
    """Smallest-area rectangle around 2D points: center (2,), size (2,) and yaw (rad) of its first side."""
    from scipy.spatial import ConvexHull, QhullError

    try:
        hull = points[ConvexHull(points).vertices]
    except (QhullError, ValueError):  # fewer than three points or all on a line
        hull = points
    best = None
    for i in range(len(hull)):
        edge = hull[(i + 1) % len(hull)] - hull[i]
        yaw = float(np.arctan2(edge[1], edge[0])) if np.linalg.norm(edge) > 1e-9 else 0.0
        axes = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])  # columns: the sides
        local = hull @ axes
        lo, hi = local.min(0), local.max(0)
        if best is None or np.prod(hi - lo) < best[0]:
            best = (float(np.prod(hi - lo)), yaw, axes, lo, hi)
    _, yaw, axes, lo, hi = best
    return axes @ ((lo + hi) / 2), hi - lo, yaw


def inside_box(points, box):
    """Which points (N, 3) lie inside a box {pos_m, size_m, yaw}."""
    c, s = np.cos(box["yaw"]), np.sin(box["yaw"])
    d = np.asarray(points) - np.asarray(box["pos_m"])
    local = np.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1], d[:, 2]], 1)
    return (np.abs(local) <= np.asarray(box["size_m"]) / 2).all(1)


def table_in(box):
    """The table inside a box: the largest axis-aligned square in it, at its top."""
    c, s = abs(np.cos(box["yaw"])), abs(np.sin(box["yaw"]))
    side = float(min(box["size_m"][:2]) / (c + s))
    return {"height_m": box["top_m"], "center_xy_m": box["pos_m"][:2], "size_xy_m": [side, side],
            "thickness_m": box["size_m"][2]}


def _box(points, level, rules, carried, frames, com):
    """A support box with its top at `level` around 2D `points`; `com` (N, 2) are the centers of mass it holds."""
    centre, size, yaw = min_rectangle(points)
    margin, thickness = rules.support_margin_m, rules.support_thickness_m
    return {"pos_m": [*centre.tolist(), level - thickness / 2], "size_m": [*(size + 2 * margin).tolist(), thickness],
            "yaw": yaw, "top_m": level, "object": carried, "frames": frames, "com": np.asarray(com)}


def _transformed(rec, uid, frame, points, transform):
    return (rec.rot[uid][frame].apply(points) + rec.pos[uid][frame]) @ transform[:3, :3].T + transform[:3, 3]


def _lasting(stamps, mask, seconds):
    """`mask` without its runs shorter than `seconds` (by the timestamps)."""
    out = np.zeros(len(mask), bool)
    for a, b in runs(mask):
        if (stamps[b - 1] - stamps[a]) / 1e9 >= seconds:
            out[a:b] = True
    return out


def _at_rest(rec, uid, frames, rules):
    """Which of `frames` (with data) belong to a rest of the object."""
    stamps = rec.stamps[frames]
    dt = np.diff(stamps) / 1e9
    speed = np.r_[np.linalg.norm(np.diff(rec.pos[uid][frames], axis=0), axis=1) / dt, np.inf]
    turn = np.r_[(rec.rot[uid][frames[1:]] * rec.rot[uid][frames[:-1]].inv()).magnitude() / dt, np.inf]
    still = (speed < rules.rest_speed_m_s) & (turn < rules.rest_turn_rad_s)
    still[1:] |= still[:-1]  # a still step covers both of its frames
    return _lasting(stamps, still, rules.rest_min_s)


def _places(footprints, margin):
    """Merge footprints (2D points, frame runs) whose bounds meet within two margins."""
    places = [dict(points=p, runs=[r]) for p, r in footprints]
    merged = True
    while merged:
        merged = False
        for i in range(len(places)):
            for j in range(i + 1, len(places)):
                a, b = places[i]["points"], places[j]["points"]
                if (a.min(0) <= b.max(0) + 2 * margin).all() and (b.min(0) <= a.max(0) + 2 * margin).all():
                    places[i] = dict(points=np.concatenate([a, b]), runs=places[i]["runs"] + places[j]["runs"])
                    del places[j]
                    merged = True
                    break
            if merged:
                break
    return places


def _carrier(rec, uid, frames, world, bottom, sample, environment, meshes, rules, surface, transform):
    """The environment object that carries the object on most of the sampled frames, or None."""
    min_upward_normal, max_penetration = surface
    radius = {env: float(np.linalg.norm(meshes[env].vertices, axis=1).max()) for env in environment}
    found = []
    for i in sample:
        lowest = world[i][world[i][:, 2] < bottom[i] + rules.bottom_band_m]
        lo, hi = lowest[:, :2].min(0), lowest[:, :2].max(0)
        for env in environment:
            if not rec.present[env][frames[i]]:
                continue
            centre = (rec.pos[env][frames[i]] @ transform[:3, :3].T + transform[:3, 3])[:2]
            if (centre < lo - radius[env]).any() or (centre > hi + radius[env]).any():
                continue  # too far to be under the object
            vertices = _transformed(rec, env, frames[i], meshes[env].vertices, transform)
            triangles = vertices[meshes[env].faces]
            # Only triangles that overlap the object's lowest points can be under them (as support.candidates).
            near = (triangles[:, :, :2].max(1) >= lo).all(1) & (triangles[:, :, :2].min(1) <= hi).all(1)
            gap = support_surfaces.surface_gaps(lowest, triangles[near], min_upward_normal, max_penetration)
            if np.mean((gap >= -max_penetration) & (gap <= rules.support_level_tolerance_m)) >= 0.5:
                found.append(env)
                break
    return max(set(found), key=found.count) if 2 * len(found) > len(sample) else None


def support_boxes(rec, objects, environment, lo, hi, transform, meshes, rules, surface, touched):
    """Support boxes {name: box} of the segment [lo, hi), the table's box first; or (None, reason).

    `surface` = (min_upward_normal, max_penetration_m) of the version's support detection; `touched` maps each
    task object to the frames (whole recording) in which a fingertip touches it.
    """
    from .object_profiles import shell_inertia

    boxes, start_box, start_carrier = {}, None, None
    block = next(b for b in rec.blocks if b[0] <= lo < b[1])
    early = max(block[0], lo - int(round(rules.rest_lookback_s * rec.fps)))  # a rest can begin before the task
    for uid in objects:
        span = np.arange(early, hi)[rec.present[uid][early:hi]]
        rest = (_at_rest(rec, uid, span, rules) & ~touched[uid][span])[span >= lo]  # resting on something
        frames = span[span >= lo]
        if not len(frames):
            continue
        hull = meshes[uid].convex_hull.vertices
        world = np.stack([_transformed(rec, uid, f, hull, transform) for f in frames])
        bottom = world[:, :, 2].min(1)
        com_local = shell_inertia(meshes[uid], 1.0)[0][None]
        com = np.stack([_transformed(rec, uid, f, com_local, transform)[0, :2] for f in frames])
        levels = []
        for z in bottom[rest]:
            if all(abs(z - level) >= rules.support_level_tolerance_m for level in levels):
                levels.append(float(z))
        for level in levels:
            resting = np.flatnonzero(rest & (np.abs(bottom - level) < rules.support_level_tolerance_m))
            sample = resting[np.linspace(0, len(resting) - 1, min(5, len(resting))).astype(int)]
            carrier = _carrier(rec, uid, frames, world, bottom, sample, environment, meshes, rules, surface,
                               transform)
            if carrier is not None:
                if resting[0] == 0 and start_carrier is None:
                    start_carrier = carrier
                continue
            on = _lasting(rec.stamps[frames], np.abs(bottom - level) < rules.slide_tolerance_m, rules.rest_min_s)
            on[resting] = True
            footprints = [(np.concatenate([w[w[:, 2] < z + rules.bottom_band_m, :2]
                                           for w, z in zip(world[a:b], bottom[a:b])]), (a, b)) for a, b in runs(on)]
            for place in _places(footprints, rules.support_margin_m):
                (first, _), last = min(place["runs"]), max(place["runs"])[1]
                held = np.concatenate([com[a:b] for a, b in place["runs"]])
                name = f"support_{len(boxes)}"
                boxes[name] = _box(place["points"], level, rules, uid, [int(frames[first]), int(frames[last - 1]) + 1],
                                   held)
                if start_box is None and first == 0 and frames[0] == lo:
                    start_box = name
    if not boxes and start_carrier is not None:
        world = _transformed(rec, start_carrier, lo, meshes[start_carrier].convex_hull.vertices, transform)
        level = float(world[:, 2].min())
        com = _transformed(rec, start_carrier, lo, shell_inertia(meshes[start_carrier], 1.0)[0][None], transform)
        boxes["support_0"] = _box(world[world[:, 2] < level + rules.bottom_band_m, :2], level, rules, start_carrier,
                                  [int(lo), int(lo) + 1], com[:, :2])
    if not boxes:
        return None, "no_support_plane"
    first = start_box or min(boxes, key=lambda k: boxes[k]["top_m"])
    return {first: boxes[first], **{k: v for k, v in boxes.items() if k != first}}, None


def _shrink(box, points, margin):
    """The largest box of the same orientation and top inside `box` without the 2D `points` that keeps its centers
    of mass `margin` inside; None when there is none."""
    c, s = np.cos(box["yaw"]), np.sin(box["yaw"])
    axes, centre = np.array([[c, -s], [s, c]]), np.asarray(box["pos_m"][:2])
    half = np.asarray(box["size_m"][:2]) / 2
    local, com = (points - centre) @ axes, (box["com"] - centre) @ axes
    local = np.unique(np.round(local[(np.abs(local) <= half).all(1)], 3), axis=0)  # millimetres suffice
    need = np.stack([com.min(0) - margin, com.max(0) + margin])
    if (need[0] < -half).any() or (need[1] > half).any():
        return None
    if ((local > need[0]) & (local < need[1])).all(1).any():
        return None  # a hand under the center of mass
    eps = 1e-3  # edges pass beside a point, beyond its rounding
    lefts = np.r_[-half[0], np.unique(local[local[:, 0] <= need[0, 0], 0]) + eps]
    rights = np.r_[half[0], np.unique(local[local[:, 0] >= need[1, 0], 0]) - eps]
    best = None
    for x0 in lefts:
        for x1 in rights:
            rest = local[(local[:, 0] > x0) & (local[:, 0] < x1)]
            below, above = rest[:, 1] <= need[0, 1], rest[:, 1] >= need[1, 1]
            if not (below | above).all():
                continue
            y0 = max(-half[1], rest[below, 1].max() + eps) if below.any() else -half[1]
            y1 = min(half[1], rest[above, 1].min() - eps) if above.any() else half[1]
            area = (x1 - x0) * (y1 - y0)
            if best is None or area > best[0]:
                best = (area, x0, x1, y0, y1)
    if best is None:
        return None
    _, x0, x1, y0, y1 = best
    middle = centre + axes @ np.array([(x0 + x1) / 2, (y0 + y1) / 2])
    return {**box, "pos_m": [*middle.tolist(), box["pos_m"][2]],
            "size_m": [float(x1 - x0), float(y1 - y0), box["size_m"][2]]}


def fit_to_hands(boxes, hand_vertices, rules, first_frame):
    """Shrink the boxes a hand enters until none does; the reason when one cannot be shrunk, else None.

    `hand_vertices` (T, V, 3) of all task hands over the segment.
    """
    points = hand_vertices.reshape(-1, 3)
    for name, box in boxes.items():
        probe = {**box, "pos_m": (np.asarray(box["pos_m"]) - [0, 0, rules.hand_penetration_m]).tolist()}
        inside = inside_box(points, probe)
        if not inside.any():
            continue
        fitted = _shrink(box, points[inside, :2], rules.support_com_margin_m)
        if fitted is None:
            frame = first_frame + int(np.argmax(inside.reshape(len(hand_vertices), -1).any(1)))
            return f"support_collides_with_hand: a hand enters {name} under the object at frame {frame}"
        boxes[name] = fitted
    return None


def table_below(rec, objects, lo, hi, transform, meshes, hand_vertices, rules):
    """The table of a segment without supports, below every point of the hands and objects on [lo, hi)."""
    lows, start = [hand_vertices[..., 2].min()], []
    for uid in objects:
        hull = meshes[uid].convex_hull.vertices
        frames = np.arange(lo, hi)[rec.present[uid][lo:hi]]
        world = np.stack([_transformed(rec, uid, f, hull, transform) for f in frames])
        lows.append(world[..., 2].min())
        start.append(world[0, :, :2])
    start = np.concatenate(start)
    low, high = start.min(0), start.max(0)
    return {"height_m": float(min(lows) - rules.held_table_clearance_m), "center_xy_m": ((low + high) / 2).tolist(),
            "size_xy_m": (high - low + 2 * rules.support_margin_m).tolist(), "thickness_m": rules.support_thickness_m}


def scene_entries(boxes, names):
    """`scene.table` and `scene.supports` of the boxes; `names` maps source ids to object names."""
    supports = {name: {"pos_m": box["pos_m"], "size_m": box["size_m"],
                       "quat_wxyz": [float(np.cos(box["yaw"] / 2)), 0.0, 0.0, float(np.sin(box["yaw"] / 2))],
                       "basis": f"Smallest box under {names[box['object']]} where it rests or slides at "
                                f"{box['top_m']:.4f} m, source frames {box['frames'][0]}-{box['frames'][1]}"}
                for name, box in boxes.items()}
    return table_in(next(iter(boxes.values()))), supports
