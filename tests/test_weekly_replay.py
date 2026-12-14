"""Replay saved direction readings without collecting new papers or calling a model."""
from contextlib import closing
from pathlib import Path
from uuid import uuid4

import pytest

from neuroei.config import Config
from neuroei.direction_feedback import direction_feedback_state, feedback_snapshot, save_direction_feedback
from neuroei.direction_weekly import run_direction_weekly, weekly_freshness
from neuroei.directions import direction_context, direction_state, save_direction
from neuroei.store import Store


@pytest.fixture
def daily(tmp_path, monkeypatch):
    monkeypatch.setenv('NEUROEI_DATA_DIR', str(tmp_path))
    monkeypatch.setattr('neuroei.direction_weekly.code_revision', lambda: 'offline')
    with closing(Store(tmp_path)) as store:
        setting = save_direction(store, {'user_id': 'reader', 'title': '轨迹跟踪',
                                         'questions': ['怎样验证泛化？'], 'public_queries': ['robot tracking']})
        scope = {'user_id': 'reader', 'direction_id': setting['direction_id'],
                 'direction_version': setting['version'],
                 'context_version': direction_context(setting).version}
        paper = {'paper_id': 'arxiv:2610.12345', 'version': 'v1', 'title': 'Tracking',
                 'published': '2026-10-21', 'sources': ['arxiv'], 'url': 'https://example.invalid/paper'}
        store.put('pool', 'papers', {'papers': [paper]})
        claim = {'kind': 'paper_fact', 'text': '采用了留出测试。',
                 'evidence_ids': ['e'], 'question_ids': ['direction-q0']}
        store.put('direction_analysis', 'read', {'run_id': 'read', 'direction_id': scope['direction_id'],
            'profile_version': scope['context_version'], 'paper_id': paper['paper_id'], 'paper_version': 'v1',
            'accepted_claims': [{'claim': claim, 'verification': {'claim_index': 0}}],
            'evidence': [{'evidence_id': 'e', 'block_id': 'p1', 'text': claim['text']}]})
        synthesis = {
            'claim_lookup': {'read#claim-0': {**paper, 'paper_title': paper['title'], 'claim': claim}},
            'insights': [{'category': 'open_question', 'text': '能否跨场景复现？', 'claim_refs': ['read#claim-0'],
                          'question_ids': ['direction-q0'], 'conditions_and_limits': '尚未独立复现。'}],
            'evidence_gaps': []}
        for day in ('2026-11-01', '2026-11-02', '2026-11-05', '2026-11-08'):
            run = {**scope, 'date': day, 'started_at': day + 'T08:00:00+08:00', 'run_id': day}
            if day == '2026-11-05':
                store.put('direction_run', day, {**run, 'status': 'failed'})
                continue
            report = {**run, 'report_id': 'report-' + day}
            store.put('direction_report', report['report_id'], {**report, 'content': '日报'})
            store.put('direction_run', day, {**report, 'pool_id': 'papers', 'status': 'completed',
                'synthesis': synthesis, 'recommendations': [{'paper_id': paper['paper_id']}],
                'papers': [{**paper, 'analysis_id': 'read', 'status': 'completed'}]})
        yield store, setting['direction_id']


def test_weekly_reuses_saved_judgments_and_displays_actual_coverage(daily):
    store, did = daily
    args = (Config(), 'reader', did, '2026-11-08')
    with pytest.raises(ValueError, match='1-7'):
        run_direction_weekly(*args, since='2026-11-01', allow_model=False)
    report = run_direction_weekly(*args, allow_model=False)
    assert report['covered_dates'] == ['2026-11-02', '2026-11-08']
    missing = {row['date']: row['reason'] for row in report['missing_dates']}
    assert len(missing) == 5 and missing['2026-11-05'] == 'run_failed' and missing['2026-11-07'] == 'no_run'
    assert report['analysis_ids'] == ['read'] and report['llm_requests'] == 0
    assert '能否跨场景复现？' in report['content']
    assert Path(report['path']).read_text(encoding='utf-8') == report['content']
    assert run_direction_weekly(*args, allow_model=False) == {**report, 'reused': True}
    summary, = direction_state(store, 'reader')['weekly_reports']
    assert summary['report_id'] == report['report_id'] and summary['status'] == 'partial'
    assert len(store.list('direction_weekly_run')) == 1
    assert not weekly_freshness(store, report)['is_stale']
    late = store.get('direction_run', '2026-11-05')
    store.put('direction_run', 'retry', {**late, 'run_id': 'retry', 'status': 'completed'})
    changed = weekly_freshness(store, report)
    assert changed['is_stale'] and [r['run_id'] for r in changed['pending_runs']] == ['retry']


def test_daily_feedback_is_bound_to_displayed_report_and_paper_version(daily):
    store, did = daily
    view = direction_feedback_state(store, 'reader', did, run_id='2026-11-08')
    paper, = view['papers']
    fields = ('user_id', 'direction_id', 'direction_version', 'run_id', 'report_id')
    payload = {key: view[key] for key in fields}
    payload.update(event_id=str(uuid4()), paper_id=paper['paper_id'],
                   paper_version=paper['version'], action='later')
    with pytest.raises(ValueError, match='version'):
        save_direction_feedback(store, {**payload, 'paper_version': 'v2'})
    with pytest.raises(ValueError, match='run'):
        save_direction_feedback(store, {**payload, 'report_id': 'report-2026-11-02'})
    assert save_direction_feedback(store, payload)['saved']
    assert save_direction_feedback(store, payload)['reused']
    feedback, = direction_feedback_state(store, 'reader', did)['feedback']
    assert feedback['report_id'] == view['report_id'] and feedback['action'] == 'later'
    with pytest.raises(ValueError, match='different action'):
        save_direction_feedback(store, {**payload, 'action': 'known'})
    with pytest.raises(ValueError, match='reason'):
        save_direction_feedback(store, {**payload, 'action': 'fact_correction', 'reason': '  '})


@pytest.mark.parametrize(('entity', 'changes', 'error'), [
    ('direction_run', {'user_id': 'another'}, 'user'),
    ('direction_run', {'direction_id': 'another'}, 'direction'),
    ('direction_run', {'direction_version': 'other'}, 'version'),
    ('direction_run', {'papers': []}, 'display'),
    ('direction_run', {'recommendations': []}, 'recommendation'),
    ('direction_run', {'pool_id': None}, 'pool'),
    ('direction_run', {'pool_id': 'absent'}, 'pool'),
    ('direction_report', {'user_id': 'another'}, 'user'),
    ('direction_report', {'direction_id': 'another'}, 'direction'),
    ('direction_report', {'direction_version': 'other'}, 'version'),
    ('direction_report', {'report_id': 'another'}, 'report'),
    ('direction_report', {'date': '2026-11-09'}, 'date'),
    ('pool', {'pool_id': 'another'}, 'pool'),
    ('pool', {'user_id': 'other'}, 'pool'),
    ('pool', {'papers': []}, 'version'),
])
def test_feedback_rechecks_frozen_inputs_after_display(daily, entity, changes, error):
    store, _ = daily
    run = store.get('direction_run', '2026-11-08')
    key = {'direction_run': run['run_id'], 'direction_report': run['report_id'], 'pool': run['pool_id']}[entity]
    store.put(entity, key, {**store.get(entity, key), **changes})
    payload = {key: run[key] for key in ('user_id', 'direction_id', 'direction_version', 'run_id', 'report_id')}
    with pytest.raises(ValueError, match=error):
        save_direction_feedback(store, dict(payload, event_id=str(uuid4()), paper_id=run['papers'][0]['paper_id'],
                                            paper_version='v1', action='known'))
    assert not store.list('direction_feedback')


def test_snapshot_respects_exclusive_cutoff_versions_and_non_interest_actions(daily):
    store, did = daily
    run = store.get('direction_run', '2026-11-08')

    def add(key, action, at, **fields):
        event = {'direction_id': did, 'direction_version': run['direction_version'], 'user_id': 'reader',
                 'paper_id': 'paper', 'paper_version': 'v1', 'action': action, 'feedback_id': key, 'occurred_at': at}
        store.put('direction_feedback', key, {**event, **fields})

    add('old', 'relevant', '2026-11-08T07:00:00+08:00')
    add('version', 'relevant', '2026-11-08T07:00:00+08:00', paper_version='v2')
    add('new', 'irrelevant', '2026-11-08T00:00:00Z')
    add('later', 'later', '2026-11-08T08:00:01+08:00')
    add('cutoff', 'relevant', '2026-11-08T09:00:00+08:00')
    add('user', 'known', None, user_id='other')
    add('stale', 'known', None, direction_version='old')
    args = store, 'reader', did, '2026-11-08T01:00:00Z'
    result = feedback_snapshot(*args)
    assert result['eligible_event_count'] == 4
    assert [row['feedback_id'] for row in result['positive']] == ['version']
    assert [row['feedback_id'] for row in result['negative']] == ['new']
    assert result['other_channels']['later'][0]['feedback_id'] == 'later'
    add('conflict', 'relevant', '2026-11-08T08:00:00+08:00')
    with pytest.raises(ValueError, match='Conflicting'):
        feedback_snapshot(*args)


@pytest.mark.parametrize(('cutoff', 'event', 'reason'), [
    (None, {}, 'cutoff'),
    ('2026-11-08', {}, 'timezone'),
    ('2026-11-08T00:00:00Z', {'occurred_at': '2026-11-07'}, 'timezone'),
    ('2026-11-08T00:00:00Z', {'occurred_at': None}, 'occurred_at'),
    ('2026-11-08T00:00:00Z', {'occurred_at': '2026-11-07T00:00:00Z', 'action': 'unknown'}, 'action'),
])
def test_snapshot_rejects_invalid_interest_signals_and_ambiguous_times(daily, cutoff, event, reason):
    store, did = daily
    run = store.get('direction_run', '2026-11-08')
    store.put('direction_feedback', 'event', {'user_id': 'reader', 'direction_id': did,
                                             'direction_version': run['direction_version'], **event})
    with pytest.raises((TypeError, ValueError), match=reason):
        feedback_snapshot(store, 'reader', did, cutoff)


@pytest.mark.parametrize(('entity', 'changes', 'error'), [
    ('direction_report', {'user_id': 'another'}, 'owner'),
    ('direction_report', {'run_id': 'not-selected'}, 'another run'),
    ('direction_report', {'report_id': 'different'}, 'identity'),
    ('direction_analysis', {'run_id': 'foreign'}, 'identity'),
    ('direction_analysis', {'profile_version': 'stale'}, 'context version'),
    ('direction_analysis', {'direction_id': 'other'}, 'another direction'),
    ('direction_analysis', {'paper_version': 'v2'}, 'version substitution'),
    ('direction_analysis', {'paper_id': ''}, 'identity'),
    ('direction_report', {'analysis_ids': ['missing']}, 'missing analysis'),
    ('direction_run', {'report_id': 'missing'}, 'missing report'),
    ('direction_run', {'pool_id': None}, 'paper pool'),
    ('direction_run', {'pool_id': 'missing'}, 'paper pool'),
    ('pool', {'pool_id': 'another'}, 'pool'),
    ('pool', {'direction_id': 'another'}, 'pool'),
    ('direction_analysis', {'evidence': []}, 'evidence'),
    ('direction_analysis', {'evidence': [{'evidence_id': 'e', 'paper_version': 'v2'}]}, 'evidence'),
])
def test_weekly_rejects_mismatched_sources_before_reusing_a_judgment(daily, entity, changes, error):
    store, did = daily
    key = {'direction_report': 'report-2026-11-08', 'direction_analysis': 'read',
           'direction_run': '2026-11-08', 'pool': 'papers'}[entity]
    store.put(entity, key, {**store.get(entity, key), **changes})
    with pytest.raises(ValueError, match=error):
        run_direction_weekly(Config(), 'reader', did, '2026-11-08', allow_model=False)
    assert not store.list('direction_weekly_run')


def test_weekly_rejects_analysis_of_a_different_displayed_version_even_in_same_pool(daily):
    store, did = daily
    run = store.get('direction_run', '2026-11-08')
    paper, = store.get('pool', 'papers')['papers']
    store.put('pool', 'papers', {'papers': [paper, {**paper, 'version': 'v2'}]})
    run['papers'][0]['version'] = 'v2'
    store.put('direction_run', run['run_id'], run)
    with pytest.raises(ValueError, match='version'):
        run_direction_weekly(Config(), 'reader', did, run['date'], allow_model=False)


@pytest.mark.parametrize('fault', ['claim', 'version', 'paper_id', 'question', 'reference', 'quote', 'verdict'])
def test_weekly_never_reuses_misattributed_judgments(daily, fault):
    store, did = daily
    run = store.get('direction_run', '2026-11-08')
    source = run['synthesis']['claim_lookup']['read#claim-0']
    if fault == 'question':
        run['synthesis']['insights'][0]['question_ids'] = ['foreign']
    elif fault == 'reference':
        run['synthesis']['insights'][0]['claim_refs'] = ['foreign#claim-0']
    elif fault == 'quote':
        source['source_spans'] = [{'evidence_id': 'e', 'quote': 'foreign quote'}]
    elif fault == 'verdict':
        analysis = store.get('direction_analysis', 'read')
        analysis['accepted_claims'][0]['verification']['support'] = 'unsupported'
        store.put('direction_analysis', 'read', analysis)
    else:
        source[fault] = 'other'
    store.put('direction_run', run['run_id'], run)
    with pytest.raises(ValueError, match='reuse-only'):
        run_direction_weekly(Config(), 'reader', did, run['date'], since=run['date'], allow_model=False)


def test_weekly_observes_report_revisions_and_ignores_foreign_revisions(daily, monkeypatch):
    store, did = daily
    args = Config(), 'reader', did, '2026-11-08'
    monkeypatch.setattr('neuroei.direction_weekly.now', lambda: '2026-11-09T00:00:00Z')
    first = run_direction_weekly(*args, allow_model=False)
    report = store.get('direction_report', 'report-2026-11-08')
    future = '2026-11-09T01:00:00Z'
    store.put('direction_report', 'foreign', {**report, 'report_id': 'foreign', 'user_id': 'other',
                                              'revised_at': future})
    assert not weekly_freshness(store, first)['is_stale']
    key = report.pop('report_id')
    store.put('direction_report', key, {**report, 'revised_at': future, 'analysis_ids': ['read']})
    pending, = weekly_freshness(store, first)['pending_revisions']
    assert pending['report_id'] == key
    monkeypatch.setattr('neuroei.direction_weekly.now', lambda: '2026-11-09T02:00:00Z')
    second = run_direction_weekly(*args, allow_model=False)
    assert second['report_id'] != first['report_id']
    assert not weekly_freshness(store, second)['is_stale']
    assert run_direction_weekly(*args, allow_model=False)['reused']
    store.put('direction_report', 'replacement', {**report, 'report_id': 'replacement',
                                                  'created_at': '2026-11-09T03:00:00Z'})
    pending, = weekly_freshness(store, second)['pending_revisions']
    assert pending['report_id'] == 'replacement'


def test_unfinished_weekly_rendering_keeps_no_report_or_private_error_details(daily, monkeypatch):
    store, did = daily

    def interrupted(*_):
        raise OSError('private path')

    monkeypatch.setattr('neuroei.direction_weekly._render_report', interrupted)
    result = run_direction_weekly(Config(), 'reader', did, '2026-11-08', allow_model=False)
    assert result['status'] == 'failed' and result['error_type'] == 'OSError'
    assert 'private path' not in str(store.list('direction_weekly_run'))
    assert not store.list('direction_weekly')


@pytest.mark.parametrize('overrides', [
    {'until': 1}, {'until': '2026-02-29'}, {'until': '2099-12-31'}, {'user': '  '}, {'trigger': 'other'},
])
def test_weekly_rejects_invalid_requests_before_creating_attempts(daily, overrides):
    store, did = daily
    with pytest.raises((ValueError, TypeError)):
        run_direction_weekly(Config(), **{'user': 'reader', 'direction_id': did, 'until': '2026-11-08',
                                          'allow_model': False, **overrides})
    assert not store.list('direction_weekly_run')


def test_weekly_explains_missing_days_while_direction_is_paused(daily):
    store, did = daily
    run = store.get('direction_run', '2026-11-08')
    save_direction(store, {'user_id': 'reader', 'direction_id': did, 'expected_version': run['direction_version'],
                           'title': '轨迹跟踪', 'questions': ['怎样验证泛化？'], 'public_queries': ['robot tracking'],
                           'enabled': False})
    for suffix, changes in [('03', {'status': 'cancelled'}), ('04', {'status': 'awaiting_remote_read'}),
                            ('05', {'status': 'unknown'}), ('06', {'context_version': 'stale'}),
                            ('07', {'report_id': None})]:
        day = '2026-11-' + suffix
        store.put('direction_run', day, {**run, 'run_id': day, 'date': day, **changes})
    result = run_direction_weekly(Config(), 'reader', did, run['date'], allow_model=False)
    assert [row['reason'] for row in result['missing_dates']] == [
        'run_cancelled', 'run_unfinished', 'run_ineligible', 'settings_mismatch', 'no_report']
    assert '当前已暂停' in result['content'] and result['llm_requests'] == 0


@pytest.mark.parametrize('status', ['running', 'completed', 'failed', 'orphan'])
def test_weekly_does_not_repeat_an_interrupted_attempt(daily, status):
    store, did = daily
    args = Config(), 'reader', did, '2026-11-08'

    def interrupt(event):
        raise InterruptedError

    with pytest.raises(InterruptedError):
        run_direction_weekly(*args, progress=interrupt, allow_model=False)
    attempt, = store.list('direction_weekly_run')
    if status == 'orphan':
        path = store.root / 'directions' / did / (attempt['report_id'] + '.md')
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('旧文件', encoding='utf8')
    else:
        store.put('direction_weekly_run', attempt['attempt_id'], {**attempt, 'status': status})
    with pytest.raises(ValueError, match='inspection'):
        run_direction_weekly(*args, allow_model=False)
    assert len(store.list('direction_weekly_run')) == 1


def test_weekly_rechecks_settings_after_progress_callback_before_publishing(daily):
    store, did = daily

    def pause(event):
        if event['phase'] == 'publish':
            direction = store.get('direction_run', '2026-11-08')
            save_direction(store, {'direction_id': did, 'user_id': 'reader', 'title': '新主题',
                                   'expected_version': direction['direction_version'], 'enabled': False})

    report = run_direction_weekly(Config(), 'reader', did, '2026-11-08', allow_model=False, progress=pause)
    assert report['status'] == 'cancelled' and report['error_type'] == 'DirectionChanged'
    assert not store.list('direction_weekly') and not list(store.root.rglob('directionweekly-*.md'))


@pytest.mark.parametrize(('finish', 'expected', 'calls'), [
    ('length', 'partial', 2), ('invalid', 'failed', 1), ('busy', 'failed', 1)])
def test_weekly_retries_only_a_truncated_response_and_never_redispatches_on_read(
        daily, monkeypatch, finish, expected, calls):
    import httpx
    from model_samples import replay_client

    from neuroei import direction_weekly

    store, did = daily
    for run in store.list('direction_run'):
        store.put('direction_run', run['run_id'], {**run, 'synthesis': {}})
    seen = []

    def respond(system, payload):
        assert 'read#claim-0' in payload['claims']
        seen.append(payload)
        if finish == 'busy':
            return httpx.Response(429, text='internal-detail')
        if finish == 'invalid':
            return {'insights': [{'claim_refs': ['foreign']}], 'evidence_gaps': []}
        if len(seen) == 1:
            return httpx.Response(200, json={'choices': [{'finish_reason': 'length', 'message': {'content': '{'}}]})
        return {'insights': [], 'evidence_gaps': ['缺少跨场景测试。']}

    monkeypatch.setattr(direction_weekly, 'DirectionWeeklyClient',
                        lambda config, *_: replay_client(store, respond, calls=config.max_calls_per_run))
    args = Config(), 'reader', did, '2026-11-08'
    with pytest.raises(ValueError, match='reuse-only'):
        run_direction_weekly(*args, allow_model=False)
    report = run_direction_weekly(*args)
    assert report['status'] == expected and report['llm_requests'] == calls
    assert 'internal-detail' not in report['content']
    if expected == 'failed':
        assert report['period']['synthesis_failure'] and not report['synthesis']['insights']
    else:
        assert report['period']['compact_retry'] and '缺少跨场景测试' in report['content']
    assert run_direction_weekly(*args, allow_model=False) == {**report, 'reused': True}
    assert len(seen) == calls
