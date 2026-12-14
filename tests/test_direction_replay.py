"""Replay the CLI's public paper pools, model boundary and saved reports in an isolated store."""
from contextlib import closing

import pytest
from model_samples import replay_client

from neuroei import direction_workflow, workflow
from neuroei.config import Config
from neuroei.directions import direction_context, save_direction
from neuroei.projects import approve
from neuroei.store import Store

DAY = '2026-11-08'


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.setenv('NEUROEI_DATA_DIR', str(tmp_path))
    monkeypatch.setattr(direction_workflow, 'code_revision', lambda: 'offline')
    monkeypatch.setattr(workflow, 'inspect_inputs', lambda *_: [])
    monkeypatch.setattr(workflow, 'fetch_arxiv_html', lambda *_: pytest.fail('Unexpected full text request'))
    with closing(Store(tmp_path)) as store:
        setting = save_direction(store, {'user_id': 'reader', 'title': '轨迹跟踪',
                                         'questions': ['怎样验证泛化？'], 'public_queries': ['robot tracking']})
        profile = direction_context(setting)
        store.put('profile', f'{profile.project_id}:{profile.version}', profile.model_dump())
        approve(store, profile.project_id, profile.version, 'reviewer')
        paper = {'paper_id': 'arxiv:2610.12345', 'version': 'v10', 'title': 'Robot tracking',
                 'published': '2026-11-04', 'sources': ['arxiv'], 'url': 'https://example.invalid/paper'}
        window = {'since': '2026-11-02', 'until': DAY}
        papers = [{**paper, 'version': 'v2', 'title': 'Superseded'}, paper]
        source = {**window, 'source': 'arxiv', 'query': 'robot tracking', 'status': 'ok', 'papers': papers}
        pool = {**window, 'project_id': profile.project_id, 'pool_id': 'snapshot',
                'sources': [source], 'papers': papers}
        store.put('pool', 'snapshot', pool)
        store.put('pool', 'other', {**pool, 'pool_id': 'other', 'until': '2026-11-09'})
        calls = []

        def rank(system, payload):
            assert system.startswith('发现与推荐')
            assert payload['candidates'] == [{'paper_id': paper['paper_id'], 'title': paper['title'], 'abstract': ''}]
            question, = [fact for fact in payload['profile_facts'] if fact['kind'] == 'question']
            assert question['text'] == '怎样验证泛化？'
            calls.append(question['id'])
            return {'recommendations': [{'paper_id': paper['paper_id'], 'question_ids': [question['id']],
                                         'relevance': 3, 'reason': '评估跨任务轨迹跟踪。'}]}

        def client(config, *_):
            return replay_client(store, rank, calls=config.max_calls_per_run)

        monkeypatch.setattr(direction_workflow, 'DirectionClient', client)
        monkeypatch.setattr(workflow, 'FlashClient', client)
        yield store, setting['direction_id'], profile.project_id, calls


def test_direction_reuses_only_the_requested_paper_pool(workspace):
    store, did, _, calls = workspace
    args = (Config(), 'reader', did)
    result = direction_workflow.run_direction_daily(*args, report_date=DAY, pool_id='snapshot', read_limit=0)
    assert result['status'] == 'completed' and result['candidate_count'] == 1
    item, = result['papers']
    assert item['version'] == 'v10' and item['reading_skip_reason'] == 'read_limit'
    assert 'Robot tracking' in store.get('direction_report', result['report_id'])['content']
    repeat = direction_workflow.run_direction_daily(*args, report_date=DAY, pool_id='snapshot')
    assert repeat['reused'] and repeat['report_id'] == result['report_id']
    with pytest.raises(ValueError, match='pool'):
        direction_workflow.run_direction_daily(*args, report_date=DAY, pool_id='other')
    assert calls == ['direction-q0']


def test_project_resume_preserves_the_pool_and_weekly_report_inputs(workspace, monkeypatch):
    _store, _, pid, calls = workspace
    args = (Config(), pid, DAY)

    def unavailable(paper):
        raise OSError('fixture has no full text')

    monkeypatch.setattr(workflow, 'fetch_arxiv_html', unavailable)
    result = workflow.run_daily(*args, pool_id='snapshot')
    assert result['status'] == 'partial' and result['papers'][0]['status'] == 'unavailable'
    assert result['reading_plan']['items'] == [{'paper_id': 'arxiv:2610.12345', 'version': 'v10', 'kind': 'new_read'}]
    assert workflow.run_daily(*args, pool_id='snapshot')['reused_existing_workflow']
    weekly = workflow.run_weekly(*args)
    assert weekly['input_report_ids'] == [result['report_id']] and weekly['llm_requests'] == 0
    assert workflow.run_weekly(*args) == weekly
    with pytest.raises(ValueError, match='pool'):
        workflow.run_daily(*args, pool_id='other', resume=result['run_id'])
    assert calls == ['direction-q0']


def test_project_does_not_rank_candidates_from_a_future_window(workspace):
    store, _, pid, calls = workspace
    result = workflow.run_daily(Config(), pid, DAY, pool_id='other')
    assert result['status'] == 'failed' and 'future' in result['error_detail']
    # Rejected input must not freeze the wrong pool or leak the old error into a successful resume.
    pool = store.get('pool', 'snapshot')
    source = {**pool['sources'][0], 'papers': [], 'status': 'empty'}
    store.put('pool', 'empty', {**pool, 'pool_id': 'empty', 'papers': [], 'sources': [source]})
    resumed = workflow.run_daily(Config(), pid, DAY, pool_id='empty', resume=result['run_id'])
    assert resumed['status'] == 'completed' and resumed['pool_id'] == 'empty'
    assert 'error_type' not in resumed and 'error_detail' not in resumed
    assert not calls


def test_archive_uses_real_time_and_feedback_stays_on_the_selected_version(workspace, monkeypatch):
    from neuroei.portal import paper_analysis, portal_state, save_feedback

    store, _, pid, _ = workspace
    monkeypatch.setattr(workflow, 'fetch_arxiv_html', lambda *_: None)
    report = workflow.run_daily(Config(), pid, DAY, pool_id='snapshot')
    key = report['run_id']
    store.put('workflow', key, {**report, 'started_at': '2026-11-08T01:00:00+00:00'})
    store.put('workflow', 'earlier', {**report, 'run_id': 'earlier', 'started_at': '2026-11-08T08:00:00+08:00'})
    state = portal_state(store, pid, allowed=[pid])
    assert state['workflow']['run_id'] == key
    assert workflow.run_daily(Config(), pid, DAY)['run_id'] == key
    card, = state['cards']
    paper = card['paper']
    assert paper['version'] == 'v10' and not paper_analysis(store, key, paper['paper_id'])['available']
    data = {'event_id': '13b28b53-897e-41f7-961f-b24fe06e5af7', 'workflow_id': key,
            'paper_id': paper['paper_id'], 'paper_version': paper['version'], 'profile_version': report['profile_version'],
            'report_id': report['report_id'], 'action': 'relevant'}
    first = save_feedback(store, data, user='reader', allowed=[pid])
    assert save_feedback(store, data, user='reader', allowed=[pid]) == first
    with pytest.raises(ValueError, match='different action'):
        save_feedback(store, {**data, 'action': 'known'}, user='reader', allowed=[pid])
    with pytest.raises(ValueError, match='context changed'):
        save_feedback(store, {**data, 'paper_version': 'v2'}, user='reader', allowed=[pid])
    with pytest.raises(PermissionError):
        save_feedback(store, data, user='reader', allowed=[])
    assert len(portal_state(store, pid, only_user='reader')['feedback']) == 1
    assert not portal_state(store, pid, only_user='another')['feedback']


def test_pausing_before_daily_publication_prevents_stale_report(workspace):
    store, did, _, _ = workspace

    def pause(event):
        if event['phase'] == 'report':
            run = store.get('direction_run', event['run_id'])
            save_direction(store, {'direction_id': did, 'user_id': 'reader', 'title': '暂停',
                                   'expected_version': run['direction_version'], 'enabled': False})

    result = direction_workflow.run_direction_daily(Config(), 'reader', did, report_date=DAY, pool_id='snapshot',
                                                    read_limit=0, progress=pause)
    assert result['status'] == 'cancelled'
    assert not store.list('direction_report')


def test_failed_read_is_sanitized_and_does_not_hide_recommendation(workspace, monkeypatch):
    store, did, _, _ = workspace

    def fail(_):
        raise OSError('private-source-query')

    monkeypatch.setattr(direction_workflow, 'fetch_arxiv_html', fail)
    result = direction_workflow.run_direction_daily(Config(), 'reader', did, report_date=DAY, pool_id='snapshot')
    assert result['status'] == 'partial'
    assert result['papers'][0]['reading_skip_reason'] == 'reading_error'
    assert 'private-source-query' not in str(store.list('direction_run'))
    assert 'Robot tracking' in store.get('direction_report', result['report_id'])['content']


def test_unusable_cached_claim_does_not_consume_a_read_slot(workspace, monkeypatch):
    store, did, pid, _ = workspace
    version = store.get('active_profile', pid)['key'].split(':')[-1]
    store.put('direction_analysis', 'bad', {'run_id': 'bad', 'direction_id': did, 'profile_version': version,
        'paper_id': 'arxiv:2610.12345', 'paper_version': 'v10', 'retrieval': {'strategy': 'bm25-section-coverage-v3'},
        'accepted_claims': [{'claim': {'evidence_ids': ['missing'], 'question_ids': ['direction-q0']}}],
        'evidence': []})
    attempts = []

    def unavailable(paper):
        attempts.append(paper.version)
        raise OSError('missing')

    monkeypatch.setattr(direction_workflow, 'fetch_arxiv_html', unavailable)
    result = direction_workflow.run_direction_daily(Config(), 'reader', did, report_date=DAY, pool_id='snapshot')
    assert attempts == ['v10'] and result['reading_attempts'] == 1
    assert result['papers'][0]['status'] == 'unavailable'


def test_remote_resume_charges_one_reservation_and_never_dispatches_twice(workspace, monkeypatch):
    store, _, pid, calls = workspace
    jobs = []

    def read(_config, _profile, paper, *, release, budget, job_id, resume_only):
        saved, = store.list('workflow')
        assert saved['papers'][0]['remote_job_id'] == job_id
        assert saved['remote_llm_requests'] == budget and budget > 0
        assert paper.version == 'v10' and release == 'release-1'
        jobs.append((job_id, resume_only))
        return {'status': 'failed' if resume_only else 'awaiting_result', 'billing_unknown': True,
                'llm_requests': budget, 'error_type': 'RemoteTimeout'}

    monkeypatch.setattr(workflow, 'read_remote', read)
    args = (Config(), pid, DAY)
    first = workflow.run_daily(*args, pool_id='snapshot', reader_release='release-1')
    assert first['status'] == 'awaiting_remote_read'
    with pytest.raises(ValueError, match='release'):
        workflow.run_daily(*args, resume=first['run_id'], reader_release='release-2')
    final = workflow.run_daily(*args, resume=first['run_id'])
    assert final['status'] == 'partial' and final['papers'][0]['error_type'] == 'RemoteTimeout'
    assert final['remote_llm_requests'] == first['papers'][0]['remote_budget']
    assert jobs == [(first['papers'][0]['remote_job_id'], flag) for flag in (False, True)]
    assert calls == ['direction-q0']


@pytest.mark.parametrize('fault', ['kind', 'version', 'handle'])
def test_unrecoverable_read_checkpoint_never_starts_another_reader(workspace, monkeypatch, fault):
    store, _, pid, _ = workspace
    monkeypatch.setattr(workflow, 'read_remote', lambda *a, **kw: {
        'status': 'awaiting_result', 'llm_requests': kw['budget'], 'billing_unknown': True})
    args = (Config(), pid, DAY)
    first = workflow.run_daily(*args, pool_id='snapshot', reader_release='release-1')
    if fault == 'handle':
        first['papers'][0].pop('remote_job_id')
    else:
        first['reading_plan']['items'][0].pop(fault)
    store.put('workflow', first['run_id'], first)
    observations = []
    monkeypatch.setattr(workflow, 'read_remote', lambda *a, **kw: observations.append(kw) or {})
    result = workflow.run_daily(*args, resume=first['run_id'])
    assert not observations
    if fault == 'handle':
        assert result['status'] == 'awaiting_remote_read'
        assert result['papers'][0]['error_type'] == 'LegacyReaderHandleRequiresInspection'
    else:
        assert result['status'] == 'failed' and 'Reading plan' in result['error_detail']
    assert result['remote_llm_requests'] == first['remote_llm_requests']
    assert not store.list('report')


def test_project_skips_broken_cache_and_pins_a_valid_review_across_resume(workspace, monkeypatch):
    store, _, pid, calls = workspace
    version = store.get('active_profile', pid)['key'].split(':')[-1]
    analysis = {'paper_id': 'arxiv:2610.12345', 'paper_version': 'v10', 'profile_version': version,
                'verification_method': workflow.CACHED_ANALYSIS_METHOD, 'run_id': 'valid',
                'accepted_claims': [], 'rejected_claims': [], 'evidence': [], 'unanswered': []}
    store.put('analysis', 'valid', analysis)
    store.put('analysis', 'wrong', {**analysis, 'run_id': 'wrong', 'accepted_claims': [
        {'claim': {'evidence_ids': ['missing'], 'question_ids': ['direction-q0']}}]})
    monkeypatch.setattr(workflow, 'reading_report', lambda **kw: kw['entries'][0]['analysis']['run_id'])
    monkeypatch.setattr(workflow, 'synthesize', lambda *_: {'insights': [], 'claim_lookup': {}, 'evidence_gaps': []})
    args = (Config(), pid, DAY)
    first = workflow.run_daily(*args, pool_id='snapshot')
    assert first['status'] == 'completed' and first['papers'][0]['analysis_id'] == 'valid'
    assert first['papers'][0]['reader'] == 'cached_checked_analysis'
    store.put('analysis', 'valid', {**analysis, 'paper_version': 'v2'})
    result = workflow.run_daily(*args, resume=first['run_id'])
    assert result['status'] == 'failed' and 'identity' in result['error_detail']
    assert calls == ['direction-q0']
