"""Compose descriptive comparisons from saved episode scores, without re-scoring."""

from collections import defaultdict
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path

from .reporting import FORMAT, METRIC_GROUPS, checkpoint_label, write_report
from .conditions import CONDITION_FIELDS, condition_metadata

# Paths kept relative to the file that contains them; a build record is optional.
PATH_FIELDS = ('run', 'spec', 'task', 'build_record', 'shared_build_record')


def file_hash(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, allow_nan=False)


def condition_issues(groups, inputs, episodes):
    """Describe recorded differences; never infer physics equivalence from filenames."""
    sources = {s['id']: s for s in inputs}
    cases = sorted({s['case_id'] for s in inputs})
    issues = []
    for case in cases:
        selected = [s for s in inputs if s['case_id'] == case]
        fields = ['task_id', 'robot_id', 'evaluation_simulator', 'backend_config_sha256', *CONDITION_FIELDS]
        for field in ('reference', 'observation'):
            if any(s.get(field) is None for s in selected):
                fields.append(field)
            else:
                fields.extend(f'{field}.{key}' for key in sorted({key for s in selected for key in s[field]}))
        coverage = {g['id']: sum(e['input_id'] in {s['id'] for s in selected if s['group_id'] == g['id']}
                                 for e in episodes) for g in groups}
        if len(set(coverage.values())) > 1:
            issues.append({'field': 'Expected trajectories', 'case_id': case, 'values': coverage})
        seeds = {g['id']: sorted({e['seed'] for e in episodes if sources[e['input_id']]['case_id'] == case
                                  and sources[e['input_id']]['group_id'] == g['id']}) for g in groups}
        if len({canonical(v) for v in seeds.values()}) > 1:
            issues.append({'field': 'Evaluation seeds (not paired)', 'case_id': case, 'values': seeds})
        for field in fields:
            def value(source, field=field):
                parent, _, child = field.partition('.')
                return source.get(parent, {}).get(child) if child else source.get(parent)
            values = {g['id']: list({canonical(value(s)): value(s) for s in selected
                                    if s['group_id'] == g['id']}.values()) for g in groups}
            recorded = [v for v in values.values() if v]
            if len({canonical(v) for v in recorded}) > 1 or any(None in v for v in recorded):
                issues.append({'field': field, 'case_id': case, 'values': values})
    return issues


def build_comparison(selections, *, title='Cross-batch comparison'):
    """Selections contain a report path, group IDs, an optional cohort label and optional case IDs.

    A label can join fragments of the same experiment across reports. Conflicting
    scores, checkpoints or conditions within a joined case are rejected. With `cases`,
    only those cases of the selected groups are taken.
    """
    from .aggregate import AGGREGATION_POLICY, summarize_group
    from .layout import pacific_now

    if not isinstance(title, str) or not title.strip() or len(title) > 160:
        raise ValueError('Comparison title must contain 1–160 characters')
    if not selections or len(selections) > 256:
        raise ValueError('Select between 1 and 256 report groups')
    inputs, episodes, entries, origins = [], [], [], []
    cohorts, rows, seen, case_inputs = {}, defaultdict(list), {}, {}
    scoring_version, protocol, duplicates = None, None, 0
    for selection in selections:
        path = Path(selection['report']).resolve()
        digest = file_hash(path)
        if selection.get('sha256') and selection['sha256'] != digest:
            raise ValueError('Source report changed; refresh and select it again')
        data = json.loads(path.read_text())
        if data.get('format') != FORMAT or data.get('aggregation_policy') != AGGREGATION_POLICY:
            raise ValueError(f'Comparison requires v2 reports with {AGGREGATION_POLICY}; regenerate the source report')
        version = {k: data.get('code_hashes', {}).get(k) for k in
                   ('metrics.py', 'specification.py', 'scoring.py', 'recording.py')}
        if any(v is None for v in version.values()):
            raise ValueError('Source report lacks scoring provenance; regenerate it')
        if scoring_version is not None and version != scoring_version:
            raise ValueError('Source reports use different scoring code; regenerate them together')
        scoring_version = version
        by_input = defaultdict(list)
        for episode in data['episodes']:
            by_input[episode['input_id']].append(episode)
        wanted = selection.get('groups')
        if not isinstance(wanted, list) or not wanted or set(wanted) - {g['id'] for g in data['groups']}:
            raise ValueError('Select existing, nonempty report groups')
        alias = selection.get('label') or None
        if alias is not None and (not isinstance(alias, str) or len(alias) > 160):
            raise ValueError('Cohort label must be a string of at most 160 characters')
        only = selection.get('cases')
        if only is not None and (not isinstance(only, list) or not only or not all(isinstance(c, str) for c in only)):
            raise ValueError('Selected cases must be a nonempty list of case IDs')
        origins.append({'report': str(path), 'sha256': digest, 'groups': wanted, 'label': alias,
                        **({'cases': sorted(only)} if only is not None else {})})
        for group in (g for g in data['groups'] if g['id'] in wanted):
            condition_metadata({}, group)
            if not group.get('protocol_id') or (protocol and protocol != group['protocol_id']):
                raise ValueError('Different metric protocols cannot share a comparison')
            protocol = group['protocol_id']
            label = alias or group.get('variant') or group['group']
            progress = group.get('checkpoint_progress')
            key = canonical([label, group['method'], group.get('training_seed'), progress,
                             group.get('robot_id'), group.get('dataset'), group.get('evaluation_simulator'),
                             *[group.get(k) for k in CONDITION_FIELDS]])
            if key not in cohorts:
                cohorts[key] = {k: deepcopy(v) for k, v in group.items() if k not in
                                ('metrics', 'sequences', 'per_seed', 'coverage_by_seed', 'resources')}
                cohorts[key].update(id=f'group-{len(cohorts)-1}', group=label,
                                    label=f"{group['method']} · {label}",
                                    checkpoint_label=checkpoint_label({'progress': progress}) if progress else 'Per-sequence selection')
            target = cohorts[key]
            group_sources = [(i, s) for i, s in enumerate(data['inputs']) if s['group_id'] == group['id']]
            if sum(len(by_input[s['id']]) for _, s in group_sources) != group['n_expected']:
                raise ValueError('Source report is missing expected episode records; regenerate it')
            for index, original in group_sources:
                condition_metadata({}, original)
                if any(original[k] != group[k] for k in CONDITION_FIELDS):
                    raise ValueError('Source condition differs from its report group; regenerate it')
                expected = data['evaluation_set']['entries'][index]['seeds']
                actual = [e['seed'] for e in by_input[original['id']]]
                if sorted(actual) != sorted(expected) or len(actual) != len(set(actual)):
                    raise ValueError('Source episodes do not match the declared seeds; regenerate the source report')
                if only is not None and original['case_id'] not in only:
                    continue
                run = str((path.parent / original['run']).resolve())
                kept = []
                for episode in by_input[original['id']]:
                    identity = (run, episode['seed'])
                    # Include failures and missing records; their expected slots still count.
                    fingerprint = canonical([original.get('run_sha256'), original['spec_id'],
                                             original['case_id'], original['method'], original.get('training_seed'),
                                             {k: v for k, v in episode.items() if k not in ('id', 'input_id')}])
                    if identity in seen:
                        if seen[identity] != fingerprint:
                            raise ValueError('The same rollout has conflicting scores or provenance; select one scoring version')
                        duplicates += 1
                        continue
                    seen[identity] = fingerprint
                    kept.append(deepcopy(episode))
                if not kept:
                    continue
                case_key = (key, original['case_id'])
                identity = canonical([original['checkpoint'], original['task_id'],
                                      original.get('backend_config_sha256'), original.get('observation'),
                                      *[original.get(k) for k in CONDITION_FIELDS]])
                if case_key in case_inputs:
                    if case_inputs[case_key] != identity:
                        raise ValueError('Different checkpoints or conditions in one cohort/case; use separate cohort labels')
                    if not any(original['checkpoint'].get(k) for k in ('path', 'sha256', 'progress')):
                        raise ValueError('Merged runs need recorded checkpoint identities; use separate cohort labels')
                case_inputs[case_key] = identity
                source = deepcopy(original)
                source.update(id=f'run-{len(inputs)}', group_id=target['id'],
                              robot_id=group.get('robot_id'),
                              evaluation_simulator=group.get('evaluation_simulator'))
                source['origin'] = {'report': str(path), 'sha256': digest, 'input_id': original['id'], 'group_id': group['id']}
                entry = deepcopy(data['evaluation_set']['entries'][index])
                for field in (f for f in PATH_FIELDS if f in source):
                    source[field] = str((path.parent / source[field]).resolve())
                    entry[field] = source[field]
                entry.update(group=label, seeds=[e['seed'] for e in kept])
                inputs.append(source)
                entries.append(entry)
                for episode in kept:
                    episode.update(id=len(episodes), input_id=source['id'])
                    episodes.append(episode)
                    rows[key].append({**episode, 'case_id': source['case_id']})
    groups = []
    sources = {source['id']: source for source in inputs}
    for key, group in cohorts.items():
        if not rows[key]:
            continue
        for case in sorted({r['case_id'] for r in rows[key]}):
            records = [r for r in rows[key] if r['case_id'] == case]
            # Separate executions with an identical seed would otherwise silently share a seed slot.
            if len({r['seed'] for r in records}) != len(records):
                raise ValueError('Distinct rollouts reuse a case/evaluation seed; choose separate cohort labels')
        summary = summarize_group(rows[key], sources)
        for sequence in summary['sequences']:
            source = sources[sequence['input_ids'][0]]
            sequence['checkpoint_label'] = checkpoint_label(source['checkpoint'])
        groups.append({**group, **summary})
    if not groups:
        raise ValueError('No episode data selected')
    comparison = {'title': title.strip(), 'mode': 'descriptive', 'selections': origins,
                  'n_duplicates_removed': duplicates, 'issues': condition_issues(groups, inputs, episodes)}
    return {'format': FORMAT, 'created_at': pacific_now().isoformat(), 'report_id': 'preview', 'batch_id': None,
            'aggregation_policy': AGGREGATION_POLICY, 'metric_groups': METRIC_GROUPS,
            'comparison': comparison, 'evaluation_set': {'format': 'h2r-evaluation-set-v1',
                'entries': entries, 'excluded': [], 'comparison': comparison},
            'groups': groups, 'inputs': inputs, 'episodes': episodes, 'paired_jerk': [], 'paired_acceleration': [],
            'paired_contact': [],
            'code_hashes': {**scoring_version, 'comparison.py': file_hash(Path(__file__)),
                            'aggregate.py': file_hash(Path(__file__).with_name('aggregate.py'))}}


def save_comparison(report, output):
    output = Path(output).resolve()
    data = deepcopy(report)
    if output.exists():
        raise FileExistsError(output)
    if any(output.is_relative_to(Path(s[field]).resolve()) for s in data['inputs'] for field in ('run', 'spec', 'task')):
        raise ValueError('Report output must be outside all inputs')
    data.update(report_id=output.name, batch_id=output.parent.parent.name if output.parent.name == 'reports' else None)
    for source, entry in zip(data['inputs'], data['evaluation_set']['entries']):
        for field in (f for f in PATH_FIELDS if f in source):
            source[field] = entry[field] = os.path.relpath(source[field], output)
        source['origin']['report'] = os.path.relpath(source['origin']['report'], output)
    for selection in data['comparison']['selections']:
        selection['report'] = os.path.relpath(selection['report'], output)
    data['evaluation_set']['comparison'] = data['comparison']
    return write_report(data, output)


def compare_evaluations(manifest_path, output):
    """Replay a comparison selection embedded in an evaluation set or report."""
    path = Path(manifest_path).resolve()
    data = json.loads(path.read_text())
    comparison = data.get('comparison', data.get('evaluation_set', {}).get('comparison'))
    if not comparison:
        raise ValueError('Expected an evaluation set or report with comparison.selections')
    selections = [{**s, 'report': str((path.parent / s['report']).resolve())} for s in comparison['selections']]
    return save_comparison(build_comparison(selections, title=comparison['title']), output)


def save_comparison_batch(report, root, *, label='comparison'):
    """Save a named comparison using the ordinary batch/report directory layout."""
    from .layout import create_batch, resolve_output

    batch = create_batch(label, root)
    output = save_comparison(report, resolve_output(None, batch, 'reports'))
    manifest = deepcopy(report['evaluation_set'])
    for entry in manifest['entries']:
        for field in (f for f in PATH_FIELDS if f in entry):
            entry[field] = os.path.relpath(entry[field], batch)
    for selection in manifest['comparison']['selections']:
        selection['report'] = os.path.relpath(selection['report'], batch)
    (batch / 'evaluation_set.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return output
