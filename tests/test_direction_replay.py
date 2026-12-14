"""Replay the CLI's public paper pools, model boundary and saved reports in an isolated store."""
from contextlib import closing

import pytest
from model_samples import replay_client

from neuroei import direction_workflow, workflow
from neuroei.config import Config
from neuroei.direction_workflow import DirectionClient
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


@pytest.mark.parametrize('kwargs', [
    {'read_limit': 4}, {'run_id': 'invalid'}, {'report_date': '2099-12-31'},
    {'report_date': '20261108'}, {'rerun_of': 'missing'},
])
def test_invalid_direction_request_does_not_start_a_run(workspace, kwargs):
    store, did, _, calls = workspace
    with pytest.raises(ValueError):
        direction_workflow.run_direction_daily(Config(), 'reader', did, pool_id='snapshot',
                                              **{'report_date': DAY, 'read_limit': 0, **kwargs})
    assert not calls and not store.list('direction_run')


@pytest.mark.parametrize('changes', [
    {'pool_id': 'other'}, {'until': '2026-11-09'}, {'since': '2026-11-09'}, {'user_id': 'other'},
])
def test_direction_rejects_mismatched_pool_before_ranking(workspace, changes):
    store, did, _, calls = workspace
    store.put('pool', 'snapshot', {**store.get('pool', 'snapshot'), **changes})
    args = Config(), 'reader', did
    result = direction_workflow.run_direction_daily(*args, report_date=DAY, pool_id='snapshot', read_limit=0)
    assert result['status'] == 'failed' and not calls and not store.list('direction_report')
    with pytest.raises(ValueError, match='inspection'):
        direction_workflow.run_direction_daily(*args, report_date=DAY, pool_id='snapshot')


def test_daily_rerun_never_overwrites_run_id_or_marks_repeated_papers_as_new(workspace):
    store, did, _, calls = workspace
    args = Config(), 'reader', did
    kwargs = {'report_date': DAY, 'pool_id': 'snapshot', 'read_limit': 0}
    first = direction_workflow.run_direction_daily(*args, **kwargs)
    with pytest.raises(ValueError, match='identity'):
        direction_workflow.run_direction_daily(*args, **kwargs, rerun_of=first['run_id'], run_id=first['run_id'])
    assert store.get('direction_run', first['run_id']) == first
    second = direction_workflow.run_direction_daily(*args, **kwargs, rerun_of=first['run_id'])
    assert second['rerun_of'] == first['run_id'] and second['previous_run_id'] == first['run_id']
    assert not second['new_papers'] and not second['first_seen_recommendations']
    with pytest.raises(ValueError, match='latest'):
        direction_workflow.run_direction_daily(*args, **kwargs, rerun_of=first['run_id'])
    assert len(calls) == 2


def test_history_is_conservative_when_a_direction_pool_is_no_longer_available(workspace):
    from neuroei.directions import direction_paper_history

    store, did, _, _ = workspace
    base = {'user_id': 'reader', 'direction_id': did, 'date': DAY, 'status': 'failed',
            'run_id': 'test', 'candidate_count': 1}
    store.put('pool', 'swapped', {**store.get('pool', 'snapshot'), 'pool_id': 'swapped', 'user_id': 'foreign'})
    rows = [{**base, 'pool_id': pid} for pid in ('other', 'swapped', 'removed')]
    history = direction_paper_history(store, rows + [base, {**base, 'user_id': 'other', 'pool_id': 'snapshot'}],
                                      'reader', did, DAY)
    assert history['missing_pool_ids'] == ['other', 'removed', 'swapped', 'unrecorded-pool:test']
    assert not history['candidate_history_complete'] and not history['first_seen']


def test_direction_orders_public_queries_and_keeps_partial_results(workspace, monkeypatch):
    from neuroei.models import SourceResult

    store, did, _, calls = workspace
    source, = store.get('pool', 'snapshot')['sources']
    events = []

    def collect(adapter, name, query, since, until):
        assert adapter.coordination_dir == store.root
        assert (name, query, since, until) == ('arxiv', 'robot tracking', '2026-11-02', DAY)
        events.append(name)
        return SourceResult.model_validate({**source, 'papers': source['papers'][-1:]})

    def journal(name, since, until):
        events.append(name)
        return SourceResult(source=name, query='rss', since=since, until=until, status='failed', error='HTTP429')

    monkeypatch.setattr(direction_workflow.Sources, 'collect', collect)
    monkeypatch.setattr('neuroei.journals.collect_journal', journal)
    config = Config(sources={'enabled': ['arxiv'], 'journals': ['Science']})
    result = direction_workflow.run_direction_daily(config, 'reader', did, report_date=DAY, read_limit=0)
    assert result['status'] == 'partial' and result['sources_planned'] == result['sources_completed'] == 2
    assert events == ['arxiv', 'Science'] and calls == ['direction-q0']
    pool = store.get('pool', result['pool_id'])
    assert pool['direction_id'] == did and pool['papers'][0]['version'] == 'v10'
    assert '检索词：robot tracking' in store.get('direction_report', result['report_id'])['content']


def test_direction_ranking_retries_invalid_references_only_once(workspace, monkeypatch):
    store, did, _, calls = workspace

    def respond(system, payload):
        assert system.startswith('发现与推荐')
        calls.append(payload)
        return {'recommendations': [{'paper_id': 'absent', 'relevance': 3, 'reason': 'unknown',
                                     'question_ids': ['direction-q0']}]}

    monkeypatch.setattr(direction_workflow, 'DirectionClient', lambda *_: replay_client(store, respond, calls=6))
    result = direction_workflow.run_direction_daily(Config(), 'reader', did, report_date=DAY, pool_id='snapshot')
    assert result['error_code'] == 'invalid_recommendation_references' and len(calls) == 2
    assert calls[1]['reference_repair']['paper_ids'] == ['arxiv:2610.12345']
    assert not store.list('direction_report')


def test_low_budget_still_allows_a_rank_when_reading_is_disabled(workspace):
    _, did, _, calls = workspace
    result = direction_workflow.run_direction_daily(Config(llm={'max_calls_per_run': 1}), 'reader', did,
                                                    report_date=DAY, pool_id='snapshot', read_limit=0)
    assert result['status'] == 'completed' and calls == ['direction-q0'] and result['llm_requests'] == 1


def test_direction_without_sources_fails_before_retrieval_and_paused_runs_are_blocked(workspace):
    store, did, _, calls = workspace
    args = Config(sources={'enabled': [], 'journals': []}), 'reader', did
    result = direction_workflow.run_direction_daily(*args, report_date=DAY)
    assert result['status'] == 'failed' and result['phase'] == 'collect'
    assert '未启用公开来源' in result['summary']
    save_direction(store, {'user_id': 'reader', 'direction_id': did, 'enabled': False,
                           'title': '暂停', 'expected_version': result['direction_version']})
    with pytest.raises(ValueError, match='paused'):
        direction_workflow.run_direction_daily(*args, report_date=DAY, pool_id='snapshot')
    assert not calls and not store.list('direction_report')


def test_direction_synthesis_failure_keeps_recommendations_without_exception_text(workspace, monkeypatch):
    store, did, _, _ = workspace

    def fail(*args, **kwargs):
        raise ValueError('private-model-output')

    monkeypatch.setattr(direction_workflow, 'synthesize', fail)
    result = direction_workflow.run_direction_daily(Config(), 'reader', did, report_date=DAY,
                                                    pool_id='snapshot', read_limit=0)
    assert result['status'] == 'partial' and result['synthesis_unavailable']
    report = store.get('direction_report', result['report_id'])
    assert 'Robot tracking' in report['content'] and '科研综合未完成' in report['content']
    assert 'private-model-output' not in str((store.list('direction_run'), report))


@pytest.mark.parametrize('fault', [None, 'save', 'profile', 'stale'])
def test_linked_direction_uses_only_saved_and_renderable_readings(workspace, monkeypatch, fault):
    import json

    from neuroei.direction_weekly import run_direction_weekly
    from neuroei.llm import FlashClient

    store, _, pid, calls = workspace
    linked = save_direction(store, {'user_id': 'reader', 'title': '跨平台评估', 'project_id': pid,
                                    'questions': ['能否迁移？']})
    did = linked['direction_id']
    paper = store.get('pool', 'snapshot')['papers'][-1]
    quote = 'We held out test trajectories for evaluation.'
    evidence = {'paper_id': paper['paper_id'], 'paper_version': 'v10', 'block_id': 'S1.p1',
                'evidence_id': 'e', 'section': 'Methods', 'file': 'paper.html',
                'text': quote, 'parser_version': 'fixture'}

    def fetch(requested):
        assert requested.version == 'v10'
        if fault == 'profile':
            store.put('active_profile', pid, {'key': 'changed'})
        return {'evidence': [evidence], 'section_context': {}, 'limitations': []}

    def respond(client, prompt, *, system, json_mode):
        assert json_mode and client.remaining() > 0
        role = system.splitlines()[0]
        calls.append(role)
        client.calls += 1
        if role == '发现与推荐':
            assert f'project:{pid}:direction-q0' in prompt
            body = {'recommendations': [{'paper_id': paper['paper_id'], 'question_ids': ['direction-q0'],
                                         'relevance': 3, 'reason': '留出测试适合评估迁移效果。'}]}
        elif role == '有原文定位的科研分析':
            assert quote in prompt and json.loads(prompt)['paper']['version'] == 'v10'
            body = {'items': [{'claim': {'kind': 'paper_fact', 'text': '研究采用留出的测试轨迹进行评估。',
                                         'evidence_ids': ['e'], 'question_ids': ['direction-q0'],
                                         'limitation': '未验证跨平台迁移。'},
                               'supports': [{'evidence_id': 'e', 'role': 'method', 'quote': quote}]}]}
        elif role == '比较条件与原文证据核验':
            assert quote in prompt and '留出的测试轨迹' in prompt
            body = {'verdicts': [{'claim_index': 0, 'support': 'supported', 'reason': '原文已说明。'}]}
        else:
            assert role == '跨论文科研情报综合'
            ref, = json.loads(prompt)['claims']
            body = {'insights': [{'category': 'open_question', 'text': '跨平台验证能否复现？',
                                  'claim_refs': [ref], 'question_ids': ['direction-q0'],
                                  'conditions_and_limits': '只有单平台测试。'}], 'evidence_gaps': []}
        return json.dumps(body)

    put = Store.put

    def persist(self, kind, *args, **kwargs):
        if kind == 'direction_analysis' and fault == 'save':
            raise OSError('private file name')
        return put(self, kind, *args, **kwargs)

    monkeypatch.setattr(direction_workflow, 'DirectionClient', DirectionClient)
    monkeypatch.setattr(FlashClient, 'complete', respond)
    monkeypatch.setattr(direction_workflow, 'fetch_arxiv_html', fetch)
    monkeypatch.setattr(Store, 'put', persist)
    args = Config(), 'reader', did
    kwargs = {'report_date': DAY, 'pool_id': 'snapshot'}
    first = direction_workflow.run_direction_daily(*args, **kwargs)
    if fault == 'profile':
        assert first['status'] == 'cancelled' and calls == ['发现与推荐']
        assert not store.list('direction_report')
        return
    item, = first['papers']
    if fault == 'save':
        assert first['status'] == 'partial' and item['status'] == 'unavailable'
        assert 'analysis_id' not in item and '跨论文科研情报综合' not in calls
        return
    assert first['status'] == 'completed' and len(calls) == 4
    analysis = store.get('direction_analysis', item['analysis_id'])
    assert '留出的测试轨迹' in store.get('direction_report', first['report_id'])['content']
    if fault == 'stale':
        analysis['evidence'][0]['text'] = 'Different passage'
        store.put('direction_analysis', item['analysis_id'], analysis)
        with pytest.raises(ValueError, match='evidence'):
            run_direction_weekly(*args, DAY, allow_model=False)
    second = direction_workflow.run_direction_daily(*args, **kwargs, rerun_of=first['run_id'], read_limit=0)
    reused, = second['papers']
    if fault == 'stale':
        assert reused['status'] == 'unavailable' and 'analysis_id' not in reused
        assert '留出的测试轨迹' not in store.get('direction_report', second['report_id'])['content']
        return
    assert reused['analysis_id'] == item['analysis_id'] and second['reading_attempts'] == 0
    assert calls[4:] == ['发现与推荐', '跨论文科研情报综合']
    weekly = run_direction_weekly(*args, DAY, allow_model=False)
    assert weekly['project_context'] == first['project_context'] and weekly['llm_requests'] == 0
    assert '关联项目研究档案' in weekly['content'] and '跨平台验证' in weekly['content']


def test_question_labels_keep_project_and_direction_references_distinct(workspace):
    from neuroei.directions import resolve_direction_context

    store, _, pid, _ = workspace
    linked = save_direction(store, {'user_id': 'reader', 'title': '迁移', 'project_id': pid,
                                    'questions': ['测试平台？']})
    context, _ = resolve_direction_context(store, linked)
    details = '<details><summary>追溯详情</summary>direction-q0</details>'
    text = f'project:{pid}:direction-q0 和 direction-q0\n' + details
    assert direction_workflow.clean_report_text(text, context.facts) == '「怎样验证泛化？」 和 「测试平台？」\n' + details


@pytest.mark.parametrize('status', ['missing', 'disabled', 'denied', 'wrong-profile', 'unapproved'])
def test_linked_report_rechecks_permissions_and_approval_before_retrieval(workspace, status):
    from neuroei.directions import resolve_direction_context

    store, _, pid, calls = workspace
    linked = save_direction(store, {'user_id': 'reader', 'title': '迁移', 'project_id': pid})
    if status in ('wrong-profile', 'unapproved'):
        key = store.get('active_profile', pid)['key']
        profile = store.get('profile', key)
        if status == 'wrong-profile':
            store.put('profile', key, {**profile, 'project_id': 'other'})
        else:
            store.put('profile', pid + ':draft', {**profile, 'version': 'draft'})
            store.put('active_profile', pid, {'key': pid + ':draft'})
        with pytest.raises(ValueError, match='identity mismatch|approved'):
            resolve_direction_context(store, linked)
    else:
        store.put('account', 'id', {'user_id': 'id', 'role': 'member', 'disabled': status == 'disabled',
                                    'display_name': 'someone' if status == 'missing' else 'reader'})
        with pytest.raises(PermissionError):
            resolve_direction_context(store, linked)
        with pytest.raises(PermissionError):
            direction_workflow.run_direction_daily(Config(), 'reader', linked['direction_id'],
                                                   report_date=DAY, pool_id='snapshot', read_limit=0)
    assert not calls and not store.list('direction_run')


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



@pytest.fixture
def experiment(workspace):
    store, _, pid, _ = workspace
    version = store.get('active_profile', pid)['key'].split(':')[-1]
    mapping = {'project_id': pid, 'profile_version': version, 'mapping_version': 'map-v1', 'provenance': 'reviewed',
                   'topics': [{'topic_id': 'neuroei-test', 'label': 'tracking', 'aliases': ['robot'], 'weight': 1,
                                'fact_ids': ['direction-q0']}]}
    store.put('interest_mapping', 'map', mapping)
    return {'pool_id': 'snapshot', 'reader_release': 'cpu', 'ranking_strategy': 'paperflow-experimental',
                'interest_mapping': 'map'}


@pytest.mark.parametrize('backend', ['ssh', 'server-local'])
def test_experimental_ranking_reuses_job_and_reconciles_remote_calls(workspace, experiment, monkeypatch, backend):
    from neuroei import local_ranking, local_reader

    store, _, pid, calls = workspace
    monkeypatch.setenv('NEUROEI_READER_BACKEND', backend)
    jobs = []

    def rank(*args, release, job_id, resume_only):
        profile, papers, mapping = args[-3:]
        assert (len(args) == 4) == (backend == 'server-local')
        saved, = store.list('workflow')
        assert saved['ranking_job_id'] == job_id
        jobs.append((job_id, resume_only))
        if not resume_only:
            return {'status': 'awaiting_result', 'job_id': job_id}
        return {'status': 'completed', 'job_id': job_id, 'profile_version': profile.version,
                    'paper_versions': [[p.paper_id, p.version] for p in papers], 'mapping_version': mapping.mapping_version,
                    'code_revision': release, 'candidate_ids': [papers[0].paper_id], 'llm_requests': 0}

    def read(_, profile, paper, **options):
        assert options['budget'] >= 2 and not options['resume_only'] and options['release'] == 'cpu'
        analysis = {'run_id': options['job_id'], 'code_revision': 'cpu', 'limitations': [],
                        'paper_id': paper.paper_id, 'paper_version': paper.version,
                        'profile_version': profile.version, 'accepted_claims': [], 'rejected_claims': [], 'evidence': [],
                        'verification_method': workflow.CACHED_ANALYSIS_METHOD, 'unanswered': []}
        return {'status': 'completed', 'analysis': analysis, 'llm_requests': 2}

    if backend == 'server-local':
        monkeypatch.setattr(local_ranking, 'rank_local', rank)
        monkeypatch.setattr(local_reader, 'read_local', read)
    else:
        monkeypatch.setattr(workflow, 'rank_remote', rank)
        monkeypatch.setattr(workflow, 'read_remote', read)
    args = (Config(), pid, DAY)
    first = workflow.run_daily(*args, **experiment)
    assert first['status'] == 'awaiting_remote_rank' and not calls
    second = workflow.run_daily(*args, **experiment, resume=first['run_id'])
    assert jobs == [(first['ranking_job_id'], False), (first['ranking_job_id'], True)]
    assert second['status'] == 'completed' and second['remote_llm_requests'] == 2
    assert calls == ['direction-q0'] and second['papers'][0]['analysis_id'] == second['papers'][0]['remote_job_id']
    assert store.get('report', second['report_id'])['kind'] == 'workflow-experimental-daily'
    with pytest.raises(ValueError, match='No evidence'):
        workflow.run_weekly(*args)


@pytest.mark.parametrize('fault', ['missing-handle', 'changed-paper', 'failed-job'])
def test_broken_ranking_checkpoint_never_launches_another_rank_or_model(workspace, experiment, monkeypatch, fault):
    store, _, pid, calls = workspace
    args = (Config(), pid, DAY)
    jobs = []

    def rank(*args, **options):
        jobs.append(options['job_id'])
        return {'status': 'failed' if options['resume_only'] else 'awaiting_result', 'job_id': options['job_id']}

    monkeypatch.setattr(workflow, 'rank_remote', rank)
    monkeypatch.setattr(workflow, 'read_remote', lambda *a, **kw: pytest.fail('Reader dispatched after invalid rank'))
    first = workflow.run_daily(*args, **experiment)
    job_id = first['ranking_job_id']
    if fault == 'missing-handle':
        first.pop('ranking_job_id')
    elif fault == 'changed-paper':
        first['ranking_features_id'] = job_id
        store.put('ranking_features', job_id, {'status': 'completed', 'job_id': job_id, 'llm_requests': 0,
            'mapping_version': 'map-v1', 'code_revision': 'cpu', 'profile_version': first['profile_version'],
            'paper_versions': [['arxiv:2610.12345', 'v2']], 'candidate_ids': ['arxiv:2610.12345']})
    store.put('workflow', first['run_id'], first)
    result = workflow.run_daily(*args, **experiment, resume=first['run_id'])
    assert jobs == ([job_id, job_id] if fault == 'failed-job' else [job_id])
    assert result['status'] == 'failed' and not calls and not store.list('report')


def test_remote_budget_is_preserved_after_interruption_before_synthesis(workspace, monkeypatch):
    store, _, pid, calls = workspace
    config = Config(llm={'max_calls_per_run': 5})
    dispatches = []

    def remote(*args, **options):
        dispatches.append(options['job_id'])
        return {'status': 'failed', 'billing_unknown': True, 'llm_requests': options['budget']}

    def interrupt(event):
        if event['phase'] == 'report' and event['status'] == 'running':
            raise InterruptedError

    monkeypatch.setattr(workflow, 'read_remote', remote)
    args = (config, pid, DAY)
    result = workflow.run_daily(*args, pool_id='snapshot', reader_release='cpu', progress=interrupt)
    assert result['status'] == 'failed' and result['remote_llm_requests'] == 4
    available = []

    def synthesize(client, *_):
        available.append(client.remaining())
        return {'insights': [], 'claim_lookup': {}, 'evidence_gaps': []}

    monkeypatch.setattr(workflow, 'synthesize', synthesize)
    resumed = workflow.run_daily(*args, resume=result['run_id'])
    assert resumed['status'] == 'partial'
    assert available == [0] and calls == ['direction-q0'] and len(dispatches) == 1
    assert store.get('workflow', result['run_id'])['desktop_llm_requests'] == 1


@pytest.mark.parametrize('fault', ['pool-id', 'project', 'profile', 'date'])
def test_project_rejects_changed_inputs_before_ranking(workspace, monkeypatch, fault):
    store, _, pid, calls = workspace
    pool = store.get('pool', 'snapshot')
    day = DAY
    if fault == 'pool-id':
        pool['pool_id'] = 'other'
    elif fault == 'project':
        pool['project_id'] = 'elsewhere'
    elif fault == 'profile':
        key = store.get('active_profile', pid)['key']
        store.put('profile', key, {**store.get('profile', key), 'project_id': 'unrelated'})
    else:
        day = '20261108'
        pool['until'] = '2026-11-29'
    store.put('pool', 'snapshot', pool)
    monkeypatch.setattr(workflow, 'fetch_arxiv_html', lambda *_: None)
    try:
        result = workflow.run_daily(Config(), pid, day, pool_id='snapshot')
    except ValueError as exc:
        assert 'date' in str(exc).lower() or 'profile' in str(exc).lower()
    else:
        assert result['status'] == 'failed'
    assert not calls and not store.list('report')


def test_weekly_reuse_prefers_latest_matching_version_and_rejects_invalid_dates(workspace, monkeypatch):
    from types import SimpleNamespace

    store, _, pid, _ = workspace
    monkeypatch.setattr(workflow, 'fetch_arxiv_html', lambda *_: None)
    args = (Config(), pid, DAY)
    workflow.run_daily(*args, pool_id='snapshot')
    ids = iter(['z', 'a'])
    monkeypatch.setattr(workflow, 'uuid', SimpleNamespace(uuid4=lambda: SimpleNamespace(hex=next(ids))))
    first = workflow.run_weekly(*args)
    # Simulate a crash after the report was stored but before its pointer was committed.
    store.delete('report_latest', f'{pid}:{DAY}:workflow-weekly')
    assert workflow.run_weekly(*args) == first
    second = workflow.run_weekly(*args, new_version=True)
    assert second['report_id'] != first['report_id']
    assert workflow.run_weekly(*args) == second
    for since, until in [('2026-11-09', DAY), ('2026-02-30', DAY), ('2026-11-01', '2026-11-32')]:
        with pytest.raises(ValueError):
            workflow.run_weekly(Config(), pid, until, since=since)
    assert len(store.list('report')) == 3



def test_collection_tracks_each_source_and_preserves_partial_pools(workspace, monkeypatch):
    from types import SimpleNamespace

    from neuroei.models import SourceResult

    store, _, pid, _ = workspace
    paper = store.get('pool', 'snapshot')['papers'][-1]
    closed, delayed, events = [], [], []

    class Sources:
        def __init__(self, limit):
            self.limit = limit

        def collect(self, source, query, since, until):
            assert self.coordination_dir == store.root and self.limit == Config().sources.max_results
            return SourceResult(source=source, query=query, since=since, until=until,
                                status='ok' if source == 'arxiv' else 'empty',
                                papers=[paper] if source == 'arxiv' else [])

        def close(self):
            closed.append(self)

    def journal(name, since, until):
        return SourceResult(source='journal:'+name, status='failed', error='HTTP429', query='rss',
                            since=since, until=until)

    monkeypatch.setattr(workflow, 'Sources', Sources)
    monkeypatch.setattr(workflow, 'collect_journal', journal)
    monkeypatch.setattr(workflow, 'FEEDS', ['Science'])
    monkeypatch.setattr(workflow, 'time', SimpleNamespace(sleep=delayed.append))
    pool = workflow.collect_pool(Config(), store, pid, DAY, events.append)
    assert pool == store.get('pool', pool['pool_id'])
    assert pool['since'] == '2026-11-02' and len(pool['papers']) == 1
    assert len(closed) == 4 and delayed == [3]
    assert {s['source']: s['status'] for s in pool['sources']} == {
        'arxiv': 'ok', 'journal:Science': 'failed', 'biorxiv': 'empty', 'pubmed': 'empty'}
    assert sorted(e['source'] for e in events) == sorted(s['source'] for s in pool['sources'])


@pytest.mark.parametrize('failure', [None, 'supplement', 'synthesis'])
def test_supplement_errors_keep_the_body_and_synthesis_failure_is_partial(workspace, monkeypatch, failure):
    from neuroei import pmc_reader, supplement_materials
    from neuroei.llm import FlashClient

    store, _, pid, calls = workspace
    pool = store.get('pool', 'snapshot')
    paper = {**pool['papers'][-1], 'paper_id': 'pmid:123', 'sources': ['pubmed'], 'version': '1'}
    store.put('pool', 'pmc', {**pool, 'pool_id': 'pmc', 'papers': [paper], 'sources': [
        {**pool['sources'][0], 'papers': [paper], 'source': 'pubmed'}]})
    body = {'paper_id': paper['paper_id'], 'paper_version': '1', 'evidence_id': 'body', 'file': 'PMC123.xml',
                'block_id': 'b1', 'text': 'Robot tracking on unseen environments.', 'parser_version': 'test', 'section': 'Methods'}
    appendix = {**body, 'evidence_id': 'extra', 'file': 'appendix.pdf', 'block_id': 'b2', 'page': 1}
    payload = {'evidence': [body], 'section_context': {}, 'provenance': {'service': 'europepmc', 'pmcid': 'PMC123'},
                   'supplementary_materials': ['appendix.pdf'], 'limitations': []}
    monkeypatch.setattr(pmc_reader, 'fetch_pmc_xml', lambda _: payload)

    def supplements(original, directory):
        assert original == payload and directory == store.root/'supplements'
        if failure == 'supplement':
            raise OSError('sensitive body')
        return {'status': 'parsed_text', 'evidence': [appendix], 'section_context': {}, 'limitations': [],
                    'files': [{'name': 'appendix.pdf', 'status': 'parsed_text'}]}

    def generate(client, prompt, schema, role):
        client.calls += 1
        if role == '发现与推荐':
            return schema.model_validate({'recommendations': [{'paper_id': paper['paper_id'],
                'question_ids': ['direction-q0'], 'relevance': 3, 'reason': '评估跨任务轨迹跟踪。'}]})
        assert 'PMC123.xml' in prompt and ('appendix.pdf' in prompt) == (failure != 'supplement')
        calls.append(role)
        return schema.model_validate({'items': []} if role == '有原文定位的科研分析' else {'verdicts': []})

    def broken_synthesis(*_):
        raise RuntimeError('sensitive body')

    original_synthesis = workflow.synthesize
    if failure == 'synthesis':
        monkeypatch.setattr(workflow, 'synthesize', broken_synthesis)
    monkeypatch.setattr(FlashClient, 'structured', generate)
    monkeypatch.setattr(supplement_materials, 'acquire_supplement_text', supplements)
    result = workflow.run_daily(Config(), pid, DAY, pool_id='pmc')
    assert calls == ['有原文定位的科研分析', '比较条件与原文证据核验']
    item, = result['papers']
    assert item['status'] == 'completed' and item['model_calls'] == 2
    assert item['supplement_files_parsed'] == int(failure != 'supplement')
    analysis = store.get('analysis', item['analysis_id'])
    assert analysis['selected_blocks'] == 1 + int(failure != 'supplement')
    report = store.get('report', result['report_id'])
    assert 'sensitive body' not in str((report, analysis))
    if failure == 'synthesis':
        assert result['status'] == 'partial' and '科研综合未完成' in report['content']
    else:
        assert item['supplementary_status'] == ('parsed_text' if failure is None else 'unavailable')
    monkeypatch.setattr(workflow, 'synthesize', original_synthesis)
    assert workflow.run_weekly(Config(), pid, DAY)['input_report_ids'] == [result['report_id']]



def test_resuming_older_report_never_replaces_newer_daily_pointer(workspace, monkeypatch):
    store, _, pid, _ = workspace
    monkeypatch.setattr(workflow, 'fetch_arxiv_html', lambda *_: None)
    args = (Config(), pid, DAY)
    first = workflow.run_daily(*args, pool_id='snapshot')
    newer = workflow.run_daily(*args, pool_id='snapshot', new_version=True)
    old = workflow.run_daily(*args, resume=first['run_id'])
    assert old['report_id'] == first['report_id']
    current = store.get('report_latest', f'{pid}:{DAY}:workflow-daily')
    assert current['report_id'] == newer['report_id']
    assert workflow.run_weekly(*args)['input_report_ids'] == [newer['report_id']]



def test_resume_requires_unchanged_run_limit_and_backend(workspace, monkeypatch):
    store, _, pid, calls = workspace
    monkeypatch.setenv('NEUROEI_READER_BACKEND', 'ssh')
    args = (Config(), pid, DAY)
    with pytest.raises(ValueError, match='explicit mapping'):
        workflow.run_daily(*args, ranking_strategy='paperflow-experimental')
    first = workflow.run_daily(*args, pool_id='other')
    key = first['run_id']
    store.put('workflow', 'alias', first)
    for kwargs, reason in [({}, 'unfinished'), ({'resume': 'alias'}, 'mismatch'),
                           ({'resume': key, 'new_version': True}, 'new version'),
                           ({'resume': key, 'read_limit': 1}, 'limit')]:
        with pytest.raises(ValueError, match=reason):
            workflow.run_daily(*args, **kwargs)
    monkeypatch.setenv('NEUROEI_READER_BACKEND', 'server-local')
    with pytest.raises(ValueError, match='backend'):
        workflow.run_daily(*args, resume=key)
    assert not calls and store.get('workflow', key) == first
