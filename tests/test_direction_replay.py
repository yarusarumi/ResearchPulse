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
