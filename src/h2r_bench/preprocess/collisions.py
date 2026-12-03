"""All output-frame inter-object queries on actual compiled collision geometry."""

from itertools import combinations, product

import numpy as np

from .scene import set_reference_state


def signed_geom_distance(model, data, a, b, points=None):
    """Penetration query, with positive separation capped at one micrometre.

    MuJoCo 3.7 native CCD returns zero for some coincident convex shapes.
    Retry zero distances with libccd on the same geometry; restore model options
    before returning so reference diagnostics never change simulation physics.
    A large distmax expands the CCD search margin and can produce false negative
    distances for separated box/mesh pairs. Only penetration is needed here.
    """
    import mujoco
    distance = float(mujoco.mj_geomDistance(model, data, a, b, 1e-6, points))
    flag = mujoco.mjtDisableBit.mjDSBL_NATIVECCD
    if distance == 0 and not model.opt.disableflags & flag:
        original = model.opt.disableflags
        try:
            model.opt.disableflags |= flag
            distance = float(mujoco.mj_geomDistance(model, data, a, b, 1e-6, points))
        finally:
            model.opt.disableflags = original
    return distance



def object_groups(model, structure):
    """Joint-connected bodies share identity; world geoms keep separate identities."""
    parents = {j['child']: j['parent'] for j in structure['joints'].values()}
    groups, geom_mapping = {}, []
    for name, body in structure['bodies'].items():
        root = name
        while root in parents:
            root = parents[root]
        fixed = structure.get('fixed_bodies', {}).get(root)
        group = fixed['physical_object_id'] if fixed else root
        if fixed and group in structure['roots']:
            raise ValueError('A fixed object ID cannot merge with an independent dynamic root')
        entry = groups.setdefault(group, {'body_names': [], 'source_ids': [], 'geom_ids': [], 'missing_geometry': []})
        entry['body_names'].append(f'object_{name}')
        entry['source_ids'].append(body['source_id'])
        bid = model.body(f'object_{name}').id
        body_geoms = []
        # Group 3 declares collision geometry even when solver masks disable it.
        for g in range(model.ngeom):
            if model.geom_bodyid[g] == bid and model.geom_group[g] == 3:
                entry['geom_ids'].append(g)
                body_geoms.append(g)
                geom_mapping.append({'geom_id': g, 'geom_name': model.geom(g).name, 'body_name': f'object_{name}',
                                     'source_id': body['source_id'], 'physical_object_id': group})
        if not body_geoms:
            entry['missing_geometry'].append(f'object_{name}')
    for g in range(model.ngeom):
        if model.geom_bodyid[g] == 0 and model.geom_group[g] == 3:
            name = model.geom(g).name
            group = f'world:{name}'
            groups[group] = {'body_names': ['world'], 'source_ids': [], 'geom_ids': [g], 'missing_geometry': []}
            geom_mapping.append({'geom_id': g, 'geom_name': name, 'body_name': 'world',
                                 'source_id': None, 'physical_object_id': group})
    return groups, geom_mapping


def validate_config(cfg):
    if (cfg['sampling'] != 'output_frames' or cfg['group_by'] != 'physical_object_id' or
            cfg['exclude_same_object'] is not True or cfg['include_fixed'] is not True or
            type(cfg['enabled']) is not bool):
        raise ValueError('Collision checks require all output frames, distinct physical objects and fixed geometry')
    if not np.isfinite(cfg['max_penetration_m']) or cfg['max_penetration_m'] <= 0:
        raise ValueError('collision_check.max_penetration_m must be positive and finite')


def inspect_collisions(model, arrays, structure, cfg):
    """Query convex geom distances directly, including fixed/fixed and masked pairs."""
    import mujoco
    validate_config(cfg)
    groups, mapping = object_groups(model, structure)
    pairs = list(combinations(groups, 2))
    n = len(arrays['time_s'])
    depth = np.full((n, len(pairs)), np.nan)
    valid = np.zeros_like(depth, bool)
    worst_geoms = np.full((n, len(pairs), 2), -1, np.int64)
    reasons, worst = [], None
    data = mujoco.MjData(model)
    for i in range(n if cfg['enabled'] else 0):
        pos, quat = arrays['part_pos_m'][i], arrays['part_quat_wxyz'][i]
        state_valid = (np.isfinite(pos).all() and np.isfinite(quat).all() and
                       np.isclose(np.linalg.norm(quat, axis=-1), 1, rtol=0, atol=1e-5).all() and
                       all(np.isfinite(arrays[f'joint_{j}_rad'][i]) for j in structure['joints']))
        if not state_valid:
            reasons.append({'frame_idx': i, 'reason': 'invalid_pose'})
            continue
        set_reference_state(model, data, arrays, structure, i)
        mujoco.mj_forward(model, data)
        for j, (a, b) in enumerate(pairs):
            ga, gb = groups[a]['geom_ids'], groups[b]['geom_ids']
            if not ga or not gb or groups[a]['missing_geometry'] or groups[b]['missing_geometry']:
                reasons.append({'frame_idx': i, 'pair_idx': j, 'reason': 'missing_collision_geometry'})
                continue
            maximum, pair = 0., (ga[0], gb[0])
            try:
                for x, y in product(ga, gb):
                    # Conservative bounding spheres prove separation without relying on contacts.
                    if np.linalg.norm(data.geom_xpos[x]-data.geom_xpos[y]) > model.geom_rbound[x]+model.geom_rbound[y]:
                        continue
                    distance = signed_geom_distance(model, data, x, y)
                    if not np.isfinite(distance):
                        raise ValueError('nonfinite_distance')
                    if -distance > maximum:
                        maximum, pair = -distance, (x, y)
            except (ValueError, RuntimeError) as exc:
                reasons.append({'frame_idx': i, 'pair_idx': j, 'reason': str(exc)})
                continue
            depth[i, j], valid[i, j], worst_geoms[i, j] = maximum, True, pair
            if worst is None or maximum > worst['depth_m']:
                worst = {'frame_idx': i, 'pair_idx': j, 'physical_object_ids': [a, b], 'depth_m': maximum,
                         'geom_names': [model.geom(g).name for g in pair],
                         'body_names': [model.body(int(model.geom_bodyid[g])).name for g in pair]}
    exceeds = valid & (depth > cfg['max_penetration_m'])
    values = dict(depth_m=depth, query_valid=valid, exceeds=exceeds, worst_geom_ids=worst_geoms,
                  time_s=arrays['time_s'], source_time_s=arrays['source_time_s'])
    report = {'format': 'h2r-collisions-v1', 'parameters': cfg, 'backend': 'mujoco',
              'mujoco_version': mujoco.__version__, 'groups': groups, 'geom_mapping': mapping,
              'distance_query': 'mj_geomDistance(distmax=1e-6); retry native CCD zero with libccd on unchanged geometry',
              'pairs': [list(p) for p in pairs], 'frames_checked': n if cfg['enabled'] else 0,
              'status': 'completed' if cfg['enabled'] else 'disabled', 'worst': worst, 'unresolved': reasons,
              'passed': bool(valid.all() and not exceeds.any()) if cfg['enabled'] else None,
              'scope': 'Every output frame; maximum local convex penetration. No between-frame or insertion conclusion.',
              'arrays': {k: {'shape': list(v.shape), 'dtype': str(v.dtype)} for k, v in values.items()}}
    return report, values
