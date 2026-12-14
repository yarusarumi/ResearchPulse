"""Workspace operations against a fresh local store, with no live worker or provider."""
from contextlib import closing

import pytest
from feishu_samples import member

from neuroei import recommendation_jobs as jobs
from neuroei import research_workspace as workspace
from neuroei import scope_deletion as deletion
from neuroei.directions import direction_state, save_direction
from neuroei.recommendation_schedule import schedule
from neuroei.store import Store

STAMP = '2026-11-10T16:01:00+00:00'


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setattr('neuroei.feishu_user_auth.configured', lambda: False)
    with closing(Store(tmp_path)) as store:
        owner = member(store)
        created = workspace.create_project(store, owner, {'title': '运动控制', 'background': '原始设计'})
        yield store, owner, created['project_id']


@pytest.fixture
def direction(project):
    store, owner, pid = project
    data = {'title': '轨迹跟踪', 'user_id': owner['display_name'], 'project_id': pid,
            'questions': ['如何评估跟踪误差？'], 'public_queries': ['robot tracking']}
    saved = save_direction(store, data, allow_research_project=True)
    return {**data, 'direction_id': saved['direction_id'], 'expected_version': saved['version']}


def test_project_edits_and_repeat_import_keep_queued_material_frozen(project):
    store, owner, pid = project
    entry = {'project_id': pid, 'title': '首次记录', 'record_date': '2026-11-09', 'text': '初稿'}
    original = workspace.import_journal(store, owner, entry)
    assert workspace.import_journal(store, owner, entry) == original
    task = {'action': 'project_understanding', 'project_id': pid}
    queued = jobs.enqueue(store, owner, task)

    edit = workspace.editable_project(workspace.project_for(store, owner, pid), owner)
    workspace.update_project(store, owner, {**edit, 'background': '修订设计'})
    with pytest.raises(workspace.ProjectChanged):
        workspace.update_project(store, owner, {**edit, 'title': '旧页面覆盖'})
    revised = workspace.import_journal(store, owner, {**entry, 'text': '修订稿'})
    assert len(store.list('research_journal')) == 2
    current, = workspace.current_journals(store, owner, pid)
    assert current['journal_id'] == revised['journal_id']
    new = jobs.enqueue(store, owner, task)
    assert new['job_id'] != queued['job_id']
    for job, journal, background, text in [(queued, original, '原始设计', '初稿'), (new, revised, '修订设计', '修订稿')]:
        snapshot = store.get('recommendation_job', job['job_id'])['snapshot']
        assert snapshot['journal_versions'] == [journal['journal_id']]
        assert snapshot['background']['blocks'][0]['text'] == background
        assert snapshot['batch']['records'][0]['blocks'][0]['text'] == text
    other = workspace.import_journal(store, owner, {**entry, 'title': '同日补充'})
    assert workspace.import_journal(store, owner, entry) == original
    assert set(workspace.analysis_snapshot(store, owner, pid)['journal_versions']) == {
        original['journal_id'], other['journal_id']}


def test_project_brief_edits_survive_regeneration_and_can_be_restored(project):
    store, owner, pid = project
    edit = workspace.editable_project(workspace.project_for(store, owner, pid), owner)
    workspace.update_project(store, owner, {**edit, 'background': ''})
    scope = workspace.identity([owner['user_id'], pid])

    def regenerate(version, kind, text):
        store.put('understanding_state', version, {'version': version, 'items': []})
        store.put('understanding_head', scope, {'key': version})
        store.put('research_project_brief', scope, {'state_version': version, 'policy': 'fixture',
            'sections': [{'kind': kind, 'title': '摘要', 'text': text, 'conditions': [], 'sources': []}]})
        return workspace.workspace_state(store, owner)['projects'][0]

    initial = regenerate('v1', 'goal', '原目标')
    payload = {'project_id': pid, 'version': initial['brief_edits_version'], 'edits': {'goal': '手动修订'}}
    saved = workspace.update_project_brief(store, owner, payload)
    assert '手动修订' in workspace.analysis_snapshot(store, owner, pid)['project_context']
    revised = regenerate('v2', 'methods', '新方法')
    assert [s['text'] for s in revised['generated_background_sections']] == ['新方法', '手动修订']
    with pytest.raises(workspace.ProjectChanged):
        workspace.update_project_brief(store, owner, {**payload, 'version': saved['brief_edits_version']})
    restored = workspace.update_project_brief(store, owner, {
        'project_id': pid, 'version': revised['brief_edits_version'], 'edits': {}})
    assert restored['generated_background'] == '摘要：新方法'


def test_direction_preview_pause_resume_and_daily_deduplication(project, direction):
    store, owner, _ = project

    def plan(when=STAMP, *, submit=True):
        row, = schedule(store, owner, as_of=when, submit=submit)['directions']
        return row

    def no_candidates(job, account):
        return {'user_id': account['user_id'], 'event_id': job['job_id'],
                'status': 'completed', 'reason': 'no_candidates'}

    assert plan(submit=False)['action'] == 'direction_bootstrap' and not jobs.visible_jobs(store, owner)
    first = plan()
    assert first['date'] == '2026-11-11' and first['status'] == 'queued'
    assert plan()['reason'] == 'initial_pending'
    jobs.process_one(store, execute=no_candidates)
    paused = save_direction(store, {**direction, 'enabled': False}, allow_research_project=True)
    assert plan()['reason'] == 'paused'
    save_direction(store, {**direction, 'expected_version': paused['version']}, allow_research_project=True)
    daily = plan()
    assert daily['action'] == 'direction_daily'
    jobs.process_one(store, execute=no_candidates)
    repeat = plan('2026-11-11T15:59:00+00:00')
    assert repeat['reason'] == 'already_recorded' and repeat['job_id'] == daily['job_id']
    assert plan('2026-11-11T16:00:00+00:00')['job_id'] != daily['job_id']


def test_direction_schedule_recognizes_successful_retry_after_failed_bootstrap(project, direction):
    store, owner, _ = project
    task = {'action': 'direction_bootstrap', 'direction_id': direction['direction_id']}
    current = jobs.enqueue(store, owner, task, as_of=STAMP)
    jobs.persist_job(store, {**current, 'queued_at': STAMP, 'status': 'completed'})
    # An older failure may sort first by opaque ID and appear later as a raw local timestamp.
    earlier = '2026-11-11T00:00:00+08:00'
    store.put('recommendation_job', '0000', {**current, 'job_id': '0000', 'created_at': earlier,
                                             'queued_at': earlier, 'status': 'failed'})
    row, = schedule(store, owner, as_of='2026-11-12T05:00:00+08:00', submit=True)['directions']
    assert row['action'] == 'direction_daily' and row['status'] == 'queued'


def test_manual_direction_can_retry_if_worker_never_started(project, direction, monkeypatch):
    from neuroei import direction_jobs

    store, owner, _ = project

    def unavailable(*args, **kwargs):
        raise OSError('worker unavailable')

    monkeypatch.setattr(direction_jobs.subprocess, 'Popen', unavailable)
    first, retry = [direction_jobs.start_direction_job(store, owner['display_name'], direction['direction_id'])
                    for _ in range(2)]
    assert first['status'] == retry['status'] == 'failed'
    assert retry['run_id'] != first['run_id'] and not retry['reused']


def test_project_removal_checks_owner_session_and_queue_then_hides_history(project, direction, monkeypatch):
    store, owner, pid = project
    entry = {'project_id': pid, 'title': '记录', 'record_date': '2026-11-09', 'text': '存档原文'}
    journal = workspace.import_journal(store, owner, entry)
    target = {'kind': 'project', 'target_id': pid}
    monkeypatch.setattr(deletion, '_answer', lambda: '12345')
    with pytest.raises(PermissionError):
        deletion.create_challenge(store, member(store, 'bob'), 'other', **target)
    challenge = deletion.create_challenge(store, owner, 'session', **target)
    confirm = {**target, **challenge, 'answer': '12345'}
    with pytest.raises(ValueError, match='失效'):
        deletion.delete_scope(store, owner, 'other', **confirm)
    queued, = schedule(store, owner, as_of=STAMP, submit=True)['directions']
    with pytest.raises(deletion.ScopeBusy):
        deletion.delete_scope(store, owner, 'session', **confirm)
    jobs.cancel(store, owner, queued['job_id'])
    deletion.delete_scope(store, owner, 'session', **confirm)
    assert not workspace.workspace_state(store, owner)['projects']
    assert not direction_state(store, owner['display_name'])['directions']
    assert not schedule(store, owner, as_of=STAMP, submit=True)['directions']
    assert not jobs.visible_jobs(store, owner)
    assert store.get('research_journal', journal['journal_id'])['record']['blocks'][0]['text'] == '存档原文'
    with pytest.raises(PermissionError):
        workspace.import_journal(store, owner, entry)
    with pytest.raises(PermissionError):
        save_direction(store, {**direction, 'title': '尝试重新写入'}, allow_research_project=True)
