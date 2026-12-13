import json
import os
from pathlib import Path

import pytest

from h2r_bench.evaluation.aggregate import AGGREGATION_POLICY, summarize_group
from h2r_bench.evaluation.comparison import build_comparison, compare_evaluations, save_comparison
from h2r_bench.evaluation.metrics import UNITS
from h2r_bench.evaluation.reporting import FORMAT, METRIC_GROUPS, checkpoint_metadata, file_sha256, read_report
from h2r_bench.evaluation.scoring import code_hashes
from h2r_bench.evaluation.visualization.results_server import ResultsStore


CONDITION = dict(evaluation_mode="sim", backend_implementation="unisim", dr_config_sha256="off",
                 dt_s=1 / 300, initialization={"max_penetration_m": .02},
                 disturbance={"enabled": False}, termination={"object_deviation_m": 1.0})


@pytest.fixture
def report_factory(tmp_path):
    def make(name, *, method='method-a', cases=None, training_seed=42, run_prefix='shared', contacts=False):
        cases = cases or {'box': [(0, True, 100.), (1, False, 20.)]}
        path = tmp_path / name / 'reports/scored/summary.json'
        path.parent.mkdir(parents=True)
        inputs, entries, episodes, rows = [], [], [], []
        for case, repeats in cases.items():
            run = tmp_path / 'rollouts' / run_prefix / case
            run.mkdir(parents=True, exist_ok=True)
            (run / 'run.json').write_text(json.dumps({'task_id': case}))
            source = {**CONDITION, 'id': f'run-{len(inputs)}', 'group_id': 'g', 'case_id': case, 'label': case,
                      'method': method, 'training_seed': training_seed, 'checkpoint': {'path': f'/models/{method}.pt',
                      'sha256': method, 'iteration': 100, 'progress': {'value': 100, 'unit': 'iterations'}},
                      'task_id': case, 'spec_id': case, 'protocol_id': 'protocol',
                      'reference': {'dataset': 'fixture', 'profile': case}, 'observation': {'contacts': contacts},
                      'run_sha256': file_sha256(run / 'run.json'), 'training_backend': None,
                      'resources': {'build': None, 'online': None, 'human_s': 1.},
                      'run': str(run), 'spec': str(tmp_path / 'spec' / case), 'task': str(tmp_path / 'task' / case)}
            inputs.append(source)
            entries.append({'method': method, 'group': 'final', 'simulator': 'mujoco', 'training_seed': training_seed,
                            'case_id': case, 'seeds': [r[0] for r in repeats], **{k: source[k] for k in ('run', 'spec', 'task')}})
            for seed, success, auc in repeats:
                metrics = {name: {'value': None if name == 'synthesis_time_ratio' else
                           float(success)*100 if name == 'success_rate_pct' else auc if name == 'add_auc_10_pct' else 1.,
                           'unit': unit, 'status': 'deferred' if name == 'synthesis_time_ratio' else 'valid',
                           'direction': 'higher' if name in ('success_rate_pct', 'add_auc_10_pct') else 'lower'}
                           for name, unit in UNITS.items()}
                row = {'id': len(episodes), 'input_id': source['id'], 'seed': seed, 'success': success,
                       'complete_valid_rollout': True, 'metrics': metrics, 'input_files': {'physical.npz': f'{case}-{seed}'}}
                episodes.append(row); rows.append({**row, 'case_id': case})
        group = {**CONDITION, 'id': 'g', 'group': 'final', 'method': method, 'training_seed': training_seed,
                 'robot_id': 'robot', 'robot_name': 'fixture', 'dataset': 'fixture', 'variant': None,
                 'evaluation_simulator': 'mujoco', 'protocol_id': 'protocol', 'training_backends': ['unrecorded'],
                 'aggregation_policy': AGGREGATION_POLICY, 'checkpoint_progress': {'value': 100, 'unit': 'iterations'},
                 **summarize_group(rows, {source['id']: source for source in inputs})}
        data = {'format': FORMAT, 'aggregation_policy': AGGREGATION_POLICY, 'metric_groups': METRIC_GROUPS,
                'report_id': 'scored', 'groups': [group], 'inputs': inputs, 'episodes': episodes, 'paired_jerk': [],
                'code_hashes': code_hashes(), 'evaluation_set': {'format': 'h2r-evaluation-set-v1', 'entries': entries}}
        path.write_text(json.dumps(data))
        (tmp_path / name / 'evaluation_set.json').write_text(json.dumps(data['evaluation_set']))
        return path
    return make


def select(path, **kwargs):
    return {'report': path, 'groups': ['g'], **kwargs}


def test_merge_split_batches_deduplicate_and_keep_failure_denominators(report_factory, tmp_path):
    a = report_factory('a')
    b = report_factory('b', cases={'box': [(0, True, 100.), (1, False, 20.)], 'cup': [(0, False, 0.), (1, False, 0.)]})
    report = build_comparison([select(a), select(b)], title='Split batches')
    assert len(report['groups']) == 1
    group = report['groups'][0]
    assert group['n_expected'] == 4 and group['n_success'] == 1
    assert group['metrics']['success_rate_pct']['mean'] == 25
    assert group['metrics']['add_auc_10_all_pct']['mean'] == 30
    assert group['metrics']['add_auc_10_success_pct']['mean'] == 100
    assert report['comparison']['n_duplicates_removed'] == 2
    assert len(report['episodes']) == 4
    assert [e['seed'] for e in report['episodes']] == [0, 1, 0, 1]
    out = save_comparison(report, tmp_path / 'saved/reports/comparison')
    assert {p.name for p in out.iterdir()} == {'summary.json', 'episodes.jsonl.gz', 'results.md'}
    saved = read_report(out / 'summary.json')
    assert (out / saved['inputs'][0]['run']).resolve() == Path(report['inputs'][0]['run'])
    # summary.json holds no episode records itself, only the hash of their file.
    stored = json.loads((out / 'summary.json').read_text())
    assert 'episodes' not in stored and stored['episodes_file']['count'] == 4
    assert [e['seed'] for e in saved['episodes']] == [0, 1, 0, 1]
    text = (out / 'results.md').read_text()
    assert 'Overall' in text and 'box' in text and 'cup' in text and 'Descriptive comparison' in text
    replay = compare_evaluations(out / 'summary.json', tmp_path / 'replayed')
    assert read_report(replay / 'summary.json')['groups'] == report['groups']
    assert (replay / 'episodes.jsonl.gz').read_bytes() == (out / 'episodes.jsonl.gz').read_bytes()
    (out / 'episodes.jsonl.gz').write_bytes(b'')
    with pytest.raises(ValueError, match='not the episode file'):
        read_report(out / 'summary.json')


def test_unequal_repeats_conditions_and_training_seeds_stay_separate(report_factory):
    first = report_factory('first')
    other_train = report_factory('train43', training_seed=43, run_prefix='train43')
    flash = report_factory('flash', method='flash', run_prefix='flash', cases={'box': [(42, True, 100.)]}, contacts=True)
    report = build_comparison([select(first), select(other_train), select(flash)])
    assert [g['n_expected'] for g in report['groups']] == [2, 2, 1]
    assert [g['training_seed'] for g in report['groups']] == [42, 43, 42]
    assert report['paired_jerk'] == []
    assert {i['field'] for i in report['comparison']['issues']} >= {'Expected trajectories', 'Evaluation seeds (not paired)', 'observation.contacts'}


def test_modes_dr_physics_step_and_initialization_do_not_merge_across_reports(report_factory):
    selections = []
    conditions = [dict(evaluation_mode='sim', dr_config_sha256='off'), dict(evaluation_mode='sim-dr', dr_config_sha256='half'),
                  dict(evaluation_mode='sim-dr', dr_config_sha256='full'), dict(dt_s=1 / 600),
                  dict(initialization={'max_penetration_m': .01}),
                  dict(disturbance={'enabled': True, 'hold_s': 1 / 30, 'linear_acceleration_std_m_s2': .1,
                                    'angular_acceleration_std_rad_s2': .3})]
    for index, condition in enumerate(conditions):
        path = report_factory(f'condition-{index}', run_prefix=f'condition-{index}')
        data = json.loads(path.read_text())
        data['groups'][0].update(condition)
        for source in data['inputs']:
            source.update(condition)
        path.write_text(json.dumps(data))
        selections.append(select(path))
    report = build_comparison(selections)
    assert len(report['groups']) == len(conditions)
    assert all(g['n_expected'] == 2 for g in report['groups'])
    # The differences are reported, never averaged away.
    assert {'dt_s', 'initialization', 'dr_config_sha256'} <= {i['field'] for i in report['comparison']['issues']}
    # A source that does not record its physics step or initialization rule cannot be compared.
    data = json.loads(path.read_text())
    del data['groups'][0]['dt_s']
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match='physics step'):
        build_comparison([select(path)])


@pytest.mark.parametrize('change,match', [('protocol', 'protocol'), ('policy', 'regenerate'), ('score_code', 'scoring code'),
                                         ('scores', 'conflicting'), ('checkpoint', 'checkpoints')])
def test_reject_ambiguous_or_incompatible_sources(report_factory, change, match):
    a, b = report_factory('a'), report_factory('b')
    data = json.loads(b.read_text())
    if change == 'protocol': data['groups'][0]['protocol_id'] = 'different'
    if change == 'policy': data['aggregation_policy'] = 'old-policy'
    if change == 'score_code': data['code_hashes']['metrics.py'] = 'different'
    if change == 'scores': data['episodes'][0]['metrics']['add_auc_10_pct']['value'] = 70
    if change == 'checkpoint':
        data['inputs'][0]['run'] += '-other-execution'
        data['inputs'][0]['checkpoint']['sha256'] = 'other-checkpoint'
    b.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=match):
        build_comparison([select(a), select(b)])


def test_distinct_executions_with_same_seed_require_separate_labels(report_factory):
    a, b = report_factory('a'), report_factory('b', run_prefix='independent')
    with pytest.raises(ValueError, match='reuse'):
        build_comparison([select(a), select(b)])
    assert len(build_comparison([select(a), select(b, label='independent repeat')])['groups']) == 2


def test_missing_sequence_coverage_and_source_hash(report_factory):
    a = report_factory('a')
    b = report_factory('b', method='flash', run_prefix='flash', cases={'cup': [(42, True, 100.)]})
    report = build_comparison([select(a), select(b)])
    assert any(0 in i['values'].values() for i in report['comparison']['issues'] if i['field'] == 'Expected trajectories')
    with pytest.raises(ValueError, match='changed'):
        build_comparison([select(a, sha256='stale')])


def test_saved_comparison_keeps_episode_provenance_and_replays(report_factory, tmp_path):
    report_factory('a')
    store = ResultsStore(tmp_path)
    report_id = next(b for b in store.catalog()['batches'] if b['id'] == 'a')['reports'][0]['id']
    result = store.compare({'title': 'Saved', 'selections': [{'report_id': report_id, 'groups': ['g']}]})
    saved = store.save(result['id'])
    path, report = store.report(saved['report_id'])
    run = tmp_path / 'rollouts/shared/box'
    (run / 'seed-0').mkdir()
    (run / 'seed-0/video.mp4').write_bytes(b'mp4')
    (run / 'video.json').write_text(json.dumps({'source': {'files': {'run.json': file_sha256(run / 'run.json')}},
                                                'episodes': {'seed-0': {'status': 'complete', 'path': 'seed-0/video.mp4'}}}))
    assert store.video(saved['report_id'], 0).parent.name == 'seed-0'
    replay = compare_evaluations(path.parent.parent.parent / 'evaluation_set.json', tmp_path / 'replay')
    assert read_report(replay / 'summary.json')['groups'] == report['groups']


def test_checkpoint_units_have_explicit_sources():
    flash = checkpoint_metadata({'binding': {'controller': 'flash.controller'}}, {'checkpoint_environment_steps': 250003456})
    assert flash['iteration'] is None
    assert flash['progress'] == {'value': 250003456, 'unit': 'environment_steps', 'source': 'evaluation_set.checkpoint_environment_steps'}
    assert checkpoint_metadata({'binding': {'controller': {'completed_iterations': 10000}}})['progress']['unit'] == 'iterations'


def test_http_comparison_actions_use_discovered_ids_and_same_origin(report_factory, tmp_path):
    from http.client import HTTPConnection
    from threading import Thread
    from h2r_bench.evaluation.visualization.results_server import make_server

    report_factory('a')
    server = make_server(tmp_path, port=0)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    def request(path, data=None, origin=None):
        conn = HTTPConnection(*server.server_address, timeout=10)
        headers = {'Content-Type': 'application/json'}
        if origin: headers['Origin'] = origin
        conn.request('GET' if data is None else 'POST', path,
                     body=None if data is None else json.dumps(data), headers=headers)
        response = conn.getresponse()
        result = response.status, json.loads(response.read())
        conn.close()
        return result
    try:
        _, catalog = request('/api/catalog')
        source_id = next(b for b in catalog['batches'] if b['id'] == 'a')['reports'][0]['id']
        body = {'title': 'HTTP comparison', 'selections': [{'report_id': source_id, 'groups': ['g']}]}
        assert request('/api/comparisons/preview', body, 'https://unrelated.example')[0] == 400
        assert request('/api/comparisons/preview', {'selections': [{'report_id': '/etc/passwd', 'groups': ['g']}]})[0] == 404
        status, preview = request('/api/comparisons/preview', body)
        assert status == 200 and request(f"/api/reports/{preview['id']}/episodes")[1]['total'] == 2
        status, saved = request('/api/comparisons/save', {'report_id': preview['id']})
        assert status == 200 and request(f"/api/reports/{saved['report_id']}")[0] == 200
        assert request('/api/comparisons/save', {'report_id': source_id})[0] == 400
    finally:
        server.shutdown(); server.server_close(); thread.join(timeout=5)


def test_index_defaults_to_newest_report_and_pools_episodes(report_factory, tmp_path):
    a = report_factory('a')
    b = report_factory('b', cases={'box': [(0, False, 50.), (1, False, 20.)], 'cup': [(0, True, 90.), (1, True, 80.)]},
                       run_prefix='second')
    os.utime(a, (1, 1))  # Older report: created_at falls back to the file time.
    store = ResultsStore(tmp_path)
    index = store.index({})
    assert len(index['contexts']) == 1 and index['contexts'][0]['datasets'] == ['fixture']
    box = [r for r in index['results'] if r['case_id'] == 'box']
    assert [r['batch_id'] for r in box] == ['b', 'a']  # Newest first: the matrix default.
    assert box[0]['column'] == 'method-a' and box[0]['metrics']['success_rate_pct']['mean'] == 0
    newest = [r['id'] for r in index['results'] if r['batch_id'] == 'b']
    pooled = store.aggregate({'sets': {'b': newest, 'twice': [box[0]['id'], box[1]['id']]}})
    group = json.loads(b.read_text())['groups'][0]
    assert pooled['b']['n_cases'] == 2 and pooled['b']['n_success'] == group['n_success'] == 2
    assert pooled['b']['metrics']['success_rate_pct']['mean'] == group['metrics']['success_rate_pct']['mean']
    assert 'one result per sequence' in pooled['twice']['error']
    # A cup result from the older report pooled with the newer box keeps both denominators.
    cup = next(r for r in index['results'] if r['case_id'] == 'cup')
    mixed = store.aggregate({'sets': {'m': [box[1]['id'], cup['id']]}})['m']
    assert mixed['n_expected'] == 4 and mixed['n_success'] == 3
    with pytest.raises(ValueError):
        store.aggregate({'sets': {}})
    # Saved comparisons repeat their sources, so only a report scope shows them.
    save_comparison(build_comparison([select(a)], title='Saved'), tmp_path / 'c' / 'reports' / 'saved')
    (tmp_path / 'c' / 'evaluation_set.json').write_text('{}')
    assert len(store.index({})['results']) == 3
    saved = next(r['id'] for x in store.catalog()['batches'] if x['id'] == 'c' for r in x['reports'])
    scoped = store.index({'report': saved})
    assert scoped['scope']['comparison']['title'] == 'Saved' and len(scoped['results']) == 1


def test_aggregate_cache_key_includes_column_mapping_and_report_version(report_factory, tmp_path):
    path = report_factory('a', cases={'box': [(0, True, 100.)]})
    report_factory('b', method='flash', cases={'cup': [(0, True, 90.)]})
    store = ResultsStore(tmp_path)
    ids = tuple(sorted(r['id'] for r in store.index({})['results']))
    assert store.aggregate_set(ids, {result_id: 'shared' for result_id in ids})['n_cases'] == 2
    with pytest.raises(ValueError, match='differ'):
        store.aggregate_set(ids, dict(zip(ids, ('method-a', 'flash'))))
    box, = (r['id'] for r in store.index({})['results'] if r['case_id'] == 'box')
    assert store.aggregate_set((box,))['n_success'] == 1
    data = json.loads(path.read_text())
    data['episodes'][0]['success'] = False
    path.write_text(json.dumps(data))
    assert store.aggregate_set((box,))['n_success'] == 0
