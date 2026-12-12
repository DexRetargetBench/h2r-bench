"""Geometry-based support candidates and deterministic checks of authored decisions."""

import numpy as np
from scipy.spatial.transform import Rotation


def surface_gaps(points, triangles, min_upward_normal, penetration):
    """Vertical ray/triangle intersections; holes remain holes (no convex hull filling)."""
    a, b, c = triangles.transpose(1, 0, 2)
    u, v = b-a, c-a
    normals = np.cross(u, v)
    lengths = np.linalg.norm(normals, axis=1)
    valid = (lengths > 1e-12) & (normals[:, 2] >= min_upward_normal * lengths)
    a, u, v = a[valid], u[valid], v[valid]
    if not len(a):
        return np.full(len(points), np.inf)
    det = u[:, 0]*v[:, 1] - u[:, 1]*v[:, 0]
    p = points[:, None, :2] - a[None, :, :2]
    s = (p[..., 0]*v[:, 1] - p[..., 1]*v[:, 0]) / det
    t = (u[:, 0]*p[..., 1] - u[:, 1]*p[..., 0]) / det
    z = a[:, 2] + s*u[:, 2] + t*v[:, 2]
    inside = (s >= -1e-9) & (t >= -1e-9) & (s+t <= 1+1e-9) & (z <= points[:, None, 2]+penetration)
    return points[:, 2] - np.max(np.where(inside, z, -np.inf), axis=1)


def motion_extent(pos, quat):
    r = Rotation.from_quat(quat, scalar_first=True)
    return float(np.linalg.norm(pos-pos[0], axis=1).max()), float(np.rad2deg((r[0].inv()*r).magnitude()).max())


def candidates(arrays, objects, meshes, cfg):
    """Support contacts between finite object poses at the two source endpoints."""
    from .quality import quaternion_valid
    if not cfg["enabled"]:
        return []
    time = arrays["source_time_s"]
    stride = max(1, int(round(1 / np.median(np.diff(time)) / cfg["sample_hz"])))
    indices = np.unique([0, len(time)-1])
    good = np.isfinite(arrays["part_pos_m"]).all(-1) & quaternion_valid(arrays["part_quat_wxyz"], 1e-5)
    pos, rot = arrays["part_pos_m"], Rotation.from_quat(arrays["part_quat_wxyz"].reshape(-1, 4), scalar_first=True)
    matrices = rot.as_matrix().reshape(len(time), len(objects), 3, 3)
    records = {(a, b): [] for a in range(len(objects)) for b in range(len(objects)) if a != b}
    for k in indices:
        vertices = [meshes[o].vertices @ matrices[k, i].T + pos[k, i] for i, o in enumerate(objects)]
        for a, va in enumerate(vertices):
            if not good[k, a]:
                continue
            bottom = va[va[:, 2] <= va[:, 2].min()+cfg["max_gap_m"]]
            bottom = bottom[np.linspace(0, len(bottom)-1, min(24, len(bottom)), dtype=int)]
            for b, vb in enumerate(vertices):
                if a == b or not good[k, b]:
                    continue
                lo, hi = vb.min(0), vb.max(0)
                if ((bottom[:, :2].max(0) < lo[:2]).any() or (bottom[:, :2].min(0) > hi[:2]).any()
                        or hi[2] < bottom[:, 2].min()-cfg["max_gap_m"]):
                    continue
                triangles = vb[meshes[objects[b]].faces]
                # Restrict to nearby triangles before the ray queries.
                nearby = ((triangles[:, :, :2].max(1) >= bottom[:, :2].min(0)).all(1) &
                          (triangles[:, :, :2].min(1) <= bottom[:, :2].max(0)).all(1))
                gap = surface_gaps(bottom, triangles[nearby], cfg["min_upward_normal"], cfg["max_penetration_m"])
                touching = (gap >= -cfg["max_penetration_m"]) & (gap <= cfg["max_gap_m"])
                if touching.any():
                    records[a, b].append((int(k), float(np.median(gap[touching])), bottom[touching]))
    out = []
    for (a, b), rows in records.items():
        if not rows:
            continue
        runs, run = [], []
        for row in rows:
            k = row[0]
            if run and (k-run[-1][0] > stride or not good[run[-1][0]:k+1, [a, b]].all()):
                runs.append(run)
                run = []
            run.append(row)
        runs.append(run)
        move, angle = motion_extent(pos[indices, b], arrays["part_quat_wxyz"][indices, b])
        frames = arrays.get("source_frame", arrays.get("source_frame_left"))
        out.append({"supported_source_id": objects[a], "supporting_source_id": objects[b],
                    "intervals": [[int(frames[r[0][0]]), int(frames[r[-1][0]])+1] for r in runs],
                    "samples": [{"frame_idx": k, "source_time_s": float(time[k]), "gap_m": gap,
                                 "contact_points_m": points.tolist()} for k, gap, points in rows],
                    "median_gap_m": float(np.median([r[1] for run in runs for r in run])),
                    "contact_center_m": np.mean([r[2].mean(0) for run in runs for r in run], axis=0).tolist(),
                    "contact_centers_m": [r[2].mean(0).tolist() for run in runs for r in run],
                    "contact_points_m": np.concatenate([r[2] for run in runs for r in run]).tolist(),
                    "support_motion_m": move, "support_motion_deg": angle,
                    "static_candidate": bool(move <= cfg["max_motion_m"] and angle <= cfg["max_motion_deg"]),
                    "evidence": "persistent upward triangle surface; hand-held ambiguity requires review"})
    return out


def inspect_rest(model, arrays, structure, checks):
    """Run only explicitly declared unheld states; falling held objects are not failures."""
    import mujoco
    from .scene import set_reference_state
    mapping = {b["source_id"]: n for n, b in structure["bodies"].items()}
    results = []
    for check in checks:
        required = {"source_id", "source_frame", "duration_s", "max_translation_m", "max_rotation_deg"}
        if set(check) != required or check["source_id"] not in mapping:
            raise ValueError("Invalid explicit support rest check")
        for key in ("duration_s", "max_translation_m", "max_rotation_deg"):
            if not np.isfinite(check[key]) or check[key] <= 0:
                raise ValueError(f"Rest-check {key} must be positive and finite")
        indices = np.flatnonzero(arrays["source_frame"] == check["source_frame"])
        if len(indices) != 1:
            raise ValueError("Rest check needs a frame inside the selected source window")
        data = mujoco.MjData(model)
        set_reference_state(model, data, arrays, structure, int(indices[0]))
        mujoco.mj_forward(model, data)
        bid = model.body(f"object_{mapping[check['source_id']]}").id
        position = data.xpos[bid].copy()
        rotation = Rotation.from_quat(data.xquat[bid], scalar_first=True)
        translation, angle, finite = 0., 0., True
        steps = int(np.ceil(check["duration_s"]/model.opt.timestep))
        for _ in range(steps):
            mujoco.mj_step(model, data)
            mujoco.mj_forward(model, data)
            if not np.isfinite(data.qpos).all() or any(w.number for w in data.warning):
                finite = False
                break
            translation = max(translation, float(np.linalg.norm(data.xpos[bid]-position)))
            angle = max(angle, float(np.rad2deg((rotation.inv()*Rotation.from_quat(data.xquat[bid], scalar_first=True)).magnitude())))
        results.append({**check, "steps": steps, "translation_m": translation, "rotation_deg": angle,
                        "passed": bool(finite and translation <= check["max_translation_m"] and angle <= check["max_rotation_deg"])})
    return results


def check_static_window(arrays, objects, profile, cfg, report):
    """A fixed support must stay stationary throughout the selected source window."""
    for name, fixed in profile.get("fixed_bodies", {}).items():
        j = objects.index(fixed["source_id"])
        move, angle = motion_extent(arrays["part_pos_m"][:, j], arrays["part_quat_wxyz"][:, j])
        if move > cfg["max_endpoint_translation_m"] or angle > cfg["max_endpoint_rotation_deg"]:
            report["unresolved"].append({"body": name, "reason": "Background support moves within the source window",
                                         "translation_m": move, "rotation_deg": angle})


def retain_endpoint_supports(arrays, objects, meshes, cfg, profile, supports):
    """Find endpoint support chains and bind each background object once, fixed."""
    from copy import deepcopy
    if cfg['detection'] not in {'endpoints', 'configured'}:
        raise ValueError('Support detection must be endpoints or configured')
    if cfg['background_representation'] != 'fixed_source_mesh' or cfg['freeze_pose'] != 'first_detected_endpoint':
        raise ValueError('Unsupported background representation or freeze policy')
    for key in ('max_gap_m', 'sample_hz', 'max_endpoint_translation_m', 'max_endpoint_rotation_deg'):
        if not np.isfinite(cfg[key]) or cfg[key] <= 0:
            raise ValueError(f'Invalid support.{key}')
    if not 0 < cfg['min_upward_normal'] <= 1 or not np.isfinite(cfg['max_penetration_m']) or cfg['max_penetration_m'] < 0:
        raise ValueError('Invalid support surface tolerances')
    # `configured`: the scene's table and supports carry everything; no source object is kept as background.
    found = candidates(arrays, objects, meshes, cfg) if cfg['detection'] == 'endpoints' else []
    profile = deepcopy(profile)
    retained = {b['source_id'] for b in profile['bodies'].values()} if profile else set(objects)
    initial_retained = retained.copy()
    unresolved, decisions, fixed = [], {}, {}
    if not cfg['enabled']:
        unresolved.append({'reason': 'support detection disabled'})
    for d in cfg['decisions']:
        key = (d['supported_source_id'], d['supporting_source_id'])
        if (set(d) != {'supported_source_id', 'supporting_source_id', 'action', 'reason'} or
                not set(key) <= set(objects) or d['action'] not in {'retain', 'replace', 'irrelevant'} or
                not d['reason'] or key in decisions):
            raise ValueError('Invalid or duplicate endpoint support decision')
        decisions[key] = d
    groups, source_group = {}, {}
    for group, spec in cfg['fixed_objects'].items():
        if (set(spec) != {'source_ids', 'freeze_frame_idx', 'reason'} or not spec['reason'] or
                not spec['source_ids'] or len(set(spec['source_ids'])) != len(spec['source_ids']) or
                not set(spec['source_ids']) <= set(objects) or
                type(spec['freeze_frame_idx']) is not int or not 0 <= spec['freeze_frame_idx'] < len(arrays['time_s'])):
            raise ValueError('fixed_objects requires source_ids, output freeze_frame_idx and reason')
        for obj in spec['source_ids']:
            if obj in source_group:
                raise ValueError('A fixed source part cannot belong to two physical objects')
            source_group[obj] = group
        groups[group] = spec
    for obj, names in cfg['replacements'].items():
        if obj not in objects or obj in retained or not names or not set(names) <= set(supports):
            raise ValueError('Invalid finite support replacement')
        if any(supports[name].get('shape', 'box') != 'box' for name in names):
            raise ValueError('A support replacement must be a box')
        if not any(d['supporting_source_id'] == obj and d['action'] == 'replace' for d in decisions.values()):
            raise ValueError('Support replacement requires an explicit reasoned decision')
        if not any(c['supporting_source_id'] == obj for c in found):
            unresolved.append({'source_id': obj, 'reason': 'replacement has no observed load-bearing surface'})
    needed = retained | set(cfg['replacements']) | set(source_group)
    # Follow supporting objects downward, including supports of supports.
    changed = True
    while changed:
        changed = False
        for c in found:
            a, b = c['supported_source_id'], c['supporting_source_id']
            if a not in needed:
                continue
            decision = decisions.get((a, b), {'action': 'retain', 'reason': 'endpoint load-bearing surface'})
            c['decision'] = decision
            if decision['action'] == 'irrelevant':
                continue
            if decision['action'] == 'replace':
                if b not in cfg['replacements']:
                    raise ValueError('Support replacement decision has no proxy mapping')
            elif b not in initial_retained and b not in fixed:
                group = source_group.get(b, b)
                spec = groups.get(group, {'source_ids': [b], 'freeze_frame_idx': min(s['frame_idx'] for s in c['samples']),
                                           'reason': decision['reason']})
                for obj in spec['source_ids']:
                    fixed[obj] = {**spec, 'physical_object_id': group}
            if b not in needed:
                needed.add(b)
                changed = True
        for obj, group in source_group.items():
            if obj not in fixed:
                fixed[obj] = {**groups[group], 'physical_object_id': group}
            if obj not in needed:
                needed.add(obj)
                changed = True
    # The earliest selected endpoint wins across all candidate references.
    for obj, spec in fixed.items():
        if obj not in source_group:
            spec['freeze_frame_idx'] = min(s['frame_idx'] for c in found if c['supporting_source_id'] == obj
                                           and c.get('decision', {}).get('action') == 'retain' for s in c['samples'])
    frozen = {k: v.copy() for k, v in arrays.items()}
    frozen_bodies, freeze_records = {}, []
    if profile:
        scored = {profile['bodies'][b]['source_id'] for b in profile['scoring_parts']}
        if scored & set(fixed):
            raise ValueError('Scored objects cannot be converted into fixed background supports')
        for joint in profile['joints'].values():
            pair = {profile['bodies'][joint[k]]['source_id'] for k in ('parent', 'child')}
            if pair & set(fixed) and not pair <= set(fixed):
                raise ValueError('Freeze every part of an articulated background object together')
            if pair <= set(fixed) and len({fixed[o]['physical_object_id'] for o in pair}) != 1:
                raise ValueError('Articulated fixed parts must share one physical object ID')
    for obj, spec in fixed.items():
        j, k = objects.index(obj), spec['freeze_frame_idx']
        pos, quat = arrays['part_pos_m'][k, j], arrays['part_quat_wxyz'][k, j]
        frozen['part_pos_m'][:, j], frozen['part_quat_wxyz'][:, j] = pos, quat
        uses = sorted({s['frame_idx'] for c in found if c['supporting_source_id'] == obj and
                       c.get('decision', {}).get('action') == 'retain' for s in c['samples']})
        if len(uses) > 1:
            move, angle = motion_extent(arrays['part_pos_m'][uses, j], arrays['part_quat_wxyz'][uses, j])
            if move > cfg['max_endpoint_translation_m'] or angle > cfg['max_endpoint_rotation_deg']:
                unresolved.append({'source_id': obj, 'reason': 'endpoint support poses disagree',
                                   'translation_m': move, 'rotation_deg': angle})
        record = {**spec, 'source_id': obj, 'pos_m': pos.tolist(), 'quat_wxyz': quat.tolist(), 'endpoint_frames': uses,
                  'freeze_source_time_s': float(arrays['source_time_s'][k])}
        if 'source_frame_left' in arrays:
            record['freeze_source_mapping'] = {field: arrays[field][k].item() for field in
                                               ('source_frame_left', 'source_frame_right', 'source_weight')}
        freeze_records.append(record)
        if profile:
            name = next((n for n, b in profile['bodies'].items() if b['source_id'] == obj), f'fixed_source_{j}')
            if name in profile['bodies'] and profile['bodies'][name]['source_id'] != obj:
                raise ValueError('Fixed body name collides with an authored body')
            profile['bodies'][name] = {'source_id': obj, 'physical_object_id': spec['physical_object_id'],
                                       'basis': spec['reason'], 'provenance': 'fixed_source_mesh'}
            frozen_bodies[name] = record
    if profile:
        profile['fixed_bodies'] = frozen_bodies
        profile['roots'] = [n for n in profile['roots'] if n not in frozen_bodies]
        profile['joints'] = {n: j for n, j in profile['joints'].items() if j['child'] not in frozen_bodies}
        profile['excluded_source_ids'] = [o for o in profile.get('excluded_source_ids', []) if o not in fixed]
    checks = []
    for c in found:
        if c['supported_source_id'] not in needed or c.get('decision', {}).get('action') == 'irrelevant':
            continue
        a, b = c['supported_source_id'], c['supporting_source_id']
        for sample in c['samples']:
            k = sample['frame_idx']
            points = np.asarray(sample['contact_points_m'])
            if a in fixed:
                ia = objects.index(a)
                local = Rotation.from_quat(arrays['part_quat_wxyz'][k, ia], scalar_first=True).inv().apply(points-arrays['part_pos_m'][k, ia])
                points = Rotation.from_quat(frozen['part_quat_wxyz'][k, ia], scalar_first=True).apply(local)+frozen['part_pos_m'][k, ia]
            if c['decision']['action'] == 'replace':
                covered = np.zeros(len(points), bool)
                for name in cfg['replacements'][b]:
                    proxy = supports[name]
                    r = Rotation.from_quat(proxy['quat_wxyz'], scalar_first=True)
                    local = r.inv().apply(points-np.asarray(proxy['pos_m']))
                    half = np.asarray(proxy['size_m'])/2
                    gap = local[:, 2]-half[2]
                    covered |= ((np.abs(local[:, :2]) <= half[:2]).all(1) & (gap >= -cfg['max_penetration_m']) &
                                (gap <= cfg['max_gap_m']) & (r.apply([0., 0., 1.])[2] >= cfg['min_upward_normal']))
            else:
                ib = objects.index(b)
                vertices = Rotation.from_quat(frozen['part_quat_wxyz'][k, ib], scalar_first=True).apply(meshes[b].vertices)+frozen['part_pos_m'][k, ib]
                gap = surface_gaps(points, vertices[meshes[b].faces], cfg['min_upward_normal'], cfg['max_penetration_m'])
                covered = (gap >= -cfg['max_penetration_m']) & (gap <= cfg['max_gap_m'])
            check = {'supported_source_id': a, 'supporting_source_id': b, 'frame_idx': k,
                     'passed': bool(covered.all()), 'uncovered_samples': int((~covered).sum())}
            checks.append(check)
            if not check['passed']:
                unresolved.append({**check, 'reason': 'fixed scene does not cover endpoint support surface'})
    report = {'format': 'h2r-support-v2', 'scope': 'final output endpoints', 'parameters': cfg,
              'endpoint_frames': sorted(set([0, len(arrays['time_s'])-1])),
              'endpoint_source_time_s': arrays['source_time_s'][[0, -1]].tolist(),
              'candidates': found, 'fixed_objects': freeze_records, 'endpoint_checks': checks,
              'retained_source_ids': sorted(initial_retained | set(fixed)), 'decisions': cfg['decisions'],
              'replacements': cfg['replacements'], 'unresolved': unresolved}
    return report, profile
