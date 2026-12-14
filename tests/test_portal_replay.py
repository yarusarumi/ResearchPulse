"""Replay laboratory portal actions against a private, temporary loopback server."""
import json
import re
import threading
from contextlib import closing

import httpx
import pytest

from neuroei import accounts
from neuroei.portal import make_server
from neuroei.research_workspace import analysis_snapshot, identity
from neuroei.store import Store

MEMBER = {'username': 'reader', 'display_name': '读者', 'password': 'temporary-fixture'}


@pytest.fixture
def portal(tmp_path, monkeypatch):
    monkeypatch.setenv('NEUROEI_DATA_DIR', str(tmp_path))
    monkeypatch.setattr('neuroei.account_email.SMTPMailer.configured', lambda: None)
    with closing(Store(tmp_path)) as store:
        owner = accounts.create(store, 'editor', '管理者', 'portal-fixture', 'admin')
        server = make_server(store, 0, legacy_execution_enabled=False)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f'http://127.0.0.1:{server.server_port}'
        try:
            with httpx.Client(base_url=base, trust_env=False) as client:
                token = re.search(r"const token='([^']+)'", client.get('/login').text)[1]
                client.headers.update({'Origin': base, 'X-Review-Token': token})
                login = {'username': 'editor', 'password': 'portal-fixture'}
                assert client.post('/api/login', json=login).status_code == 200
                yield client, store, owner
        finally:
            server.shutdown()
            server.server_close()
            thread.join(3)


@pytest.mark.parametrize('field', ['disabled', 'granted'])
def test_membership_requires_explicit_boolean(portal, field):
    client, store, _ = portal
    target = client.post('/api/admin/account', json=MEMBER).json()['account']
    project = client.post('/api/research-project', json={'title': '研究计划'}).json()
    action = 'access' if field == 'granted' else 'status'
    path = f'/api/admin/{action}'
    body = {'user_id': target['user_id']}
    if action == 'access':
        body['project_id'] = project['project_id']
    assert client.post(path, json={**body, field: 'false'}).status_code == 400
    assert not accounts.find(store, target['user_id'])['disabled']
    assert not accounts.projects_for(store, target)
    assert client.post(path, json={**body, field: True}).json() == {field: True}
    assert client.post(path, json=body).status_code == 400
    row = next(a for a in client.get('/api/admin/accounts').json()['accounts'] if a['username'] == 'reader')
    assert row['disabled'] == (field == 'disabled')
    assert row['projects'] == ([project['project_id']] if field == 'granted' else [])
    assert client.post(path, json={**body, field: False}).json() == {field: False}


def test_admin_cannot_leave_lab_without_active_manager(portal):
    client, store, owner = portal
    second = client.post('/api/admin/account', json={**MEMBER, 'role': 'admin'}).json()['account']
    path = '/api/admin/status'
    assert client.post(path, json={'user_id': second['user_id'], 'disabled': True}).status_code == 200
    result = client.post(path, json={'user_id': owner['user_id'], 'disabled': True})
    assert result.status_code == 400 and '唯一' in result.json()['error']
    assert client.get('/api/admin/accounts').json()['current'] == owner['user_id']
    assert not accounts.find(store, owner['user_id'])['disabled']


def test_journal_listing_reads_only_current_metadata_despite_stale_pointer(portal, monkeypatch):
    client, store, owner = portal
    projects = [client.post('/api/research-project', json={'title': t}).json()['project_id'] for t in ('甲', '乙')]
    for pid in projects:
        for index, day in enumerate((7, 5, 7)):
            text = f'原文 {day} ' + ('已修订' if index == 2 else '初版')
            data = {'project_id': pid, 'title': '笔记', 'text': text, 'record_date': f'2026-11-0{day}'}
            assert client.post('/api/research-journal', json=data).status_code == 200
    store.put('research_journal_current', 'orphan', {'journal_id': 'missing'})
    get = store.get
    reads = []

    def watch(kind, key):
        if kind == 'research_journal':
            reads.append(key)
        return get(kind, key)

    monkeypatch.setattr(store, 'get', watch)
    response = client.get('/api/research-workspace')
    assert response.status_code == 200
    assert '原文' not in response.text and not reads
    for project in response.json()['projects']:
        rows = project['journals']
        assert [row['record_date'] for row in rows] == ['2026-11-05', '2026-11-07']
        snapshot = analysis_snapshot(store, owner, project['project_id'])
        assert [row['journal_id'] for row in rows] == snapshot['journal_versions']
        assert snapshot['batch']['records'][-1]['blocks'][0]['text'] == '原文 7 已修订'


def test_account_form_reports_actionable_errors_and_audits_metadata_only(portal):
    client, store, _ = portal
    create = '/api/admin/account'
    created = client.post(create, json=MEMBER).json()['account']
    for replacement, code in [({'username': 'UPPER'}, 'invalid_username'), ({'role': 'other'}, 'invalid_role'),
                              ({'display_name': ' '}, 'invalid_display_name'), ({'password': 'tiny'}, 'weak_password'),
                              ({'username': 'alternate'}, 'display_name_taken'), ({}, 'username_taken')]:
        response = client.post(create, json={**MEMBER, **replacement})
        assert response.status_code == 400 and response.json()['code'] == code
    new = {'user_id': created['user_id'], 'password': 'replacement-fixture'}
    assert client.post('/api/admin/password', json={**new, 'password': 'x'}).json()['code'] == 'weak_password'
    assert client.post('/api/admin/password', json=new).json()['changed']
    assert client.post('/api/logout', json={}).status_code == 200
    login = {'username': MEMBER['username'], 'password': new['password']}
    assert client.post('/api/login', json=login).status_code == 200
    assert client.post(create, json=MEMBER).status_code == 403
    assert client.get('/api/admin/accounts').status_code == 403
    with store.transaction() as db:
        audit = [json.loads(body) for body, in db.execute("SELECT body FROM audit WHERE run_id LIKE 'admin:%'")]
    assert {row['result'] for row in audit} == {'ok', 'denied', 'error'}
    assert not any(pw in json.dumps(audit) for pw in (new['password'], MEMBER['password']))


def test_project_brief_save_conflict_and_manual_preview_preconditions(portal):
    client, store, owner = portal
    pid = client.post('/api/research-project', json={'title': '讨论'}).json()['project_id']
    scope = identity([owner['user_id'], pid])
    store.put('understanding_state', 'v1', {'version': 'v1', 'items': []})
    store.put('understanding_head', scope, {'key': 'v1'})
    store.put('research_project_brief', scope, {'state_version': 'v1', 'policy': 'fixture', 'sections': [
        {'kind': 'goal', 'title': '目标', 'text': '先验', 'conditions': [], 'sources': []}]})
    url = '/api/research-project-brief'
    initial, = client.get('/api/research-workspace').json()['projects']
    payload = {'project_id': pid, 'version': initial['brief_edits_version'], 'edits': {'goal': '修订'}}
    assert client.post(url, json={**payload, 'edits': {'goal': '测'*501}}).status_code == 400
    assert client.post(url, json=payload).json()['generated_background'] == '目标：修订'
    assert client.post(url, json=payload).status_code == 409
    assert client.get('/api/research-workspace').json()['projects'][0]['generated_background'] == '目标：修订'
    manual = {'project_id': pid, 'action': 'project_understanding', 'analysis_mode': 'manual'}
    response = client.post('/api/recommendation-job', json=manual)
    assert response.status_code == 400 and '飞书' in response.json()['error']
    assert not store.list('recommendation_job')


def test_review_and_feedback_stay_bound_to_the_displayed_paper(portal):
    client, store, owner = portal
    paper = {'paper_id': 'p', 'paper_version': 'v1', 'versions': ['v1'], 'title': '原始分析'}
    event = {'event_id': 'e', 'user_id': owner['user_id'], 'mode': 'progress', 'status': 'completed',
             'date': '2026-11-05', 'input': {}, 'analyses': [], 'discovery': {'candidates': [paper],
             'recommendations': [{'paper_id': 'p'}]}}
    store.put('recommendation_event', 'e', event)
    page = '/api/recommendation-reading?event=e&paper=p'
    feedback = '/api/recommendation-feedback'
    fields = ('event_id', 'paper_id', 'paper_version', 'snapshot_version')
    context = client.get(page).json()['context']
    payload = {key: context[key] for key in fields}
    payload.update(feedback_id='102fb5d9-6f95-49f1-9f9d-12875024238f', action='relevant')
    paper['title'] = '更新分析'
    store.put('recommendation_event', 'e', event)
    stale = client.post(feedback, json=payload)
    assert stale.status_code == 409 and stale.json()['code'] == 'reading_snapshot_changed'
    assert not store.list('recommendation_feedback')
    payload['snapshot_version'] = client.get(page).json()['context']['snapshot_version']
    assert client.post(feedback, json=payload).json()['saved']
    assert client.post(feedback, json=payload).json()['reused']
    single, = client.get(page).json()['feedback']
    assert single['feedback_id'] == payload['feedback_id']


def test_direction_reports_reject_inconsistent_run_and_return_weekly_freshness(portal):
    from neuroei.directions import save_direction

    client, store, owner = portal
    user = owner['display_name']
    direction = save_direction(store, {'user_id': user, 'title': '机械跟踪',
                                       'questions': ['如何度量？'], 'public_queries': ['robot tracking']})
    did = direction['direction_id']
    run = {'run_id': 'task', 'direction_id': did, 'direction_version': direction['version'], 'user_id': user}
    store.put('direction_run', 'task', {**run, 'report_id': 'published'})
    store.put('direction_report', 'published', {**run, 'content': '当日结果'})
    report = '/api/direction-report?run=task'
    assert client.get(report).json()['content'] == '当日结果'
    store.put('direction_weekly', 'week', {**run, 'content': '本周结果'})
    assert client.get('/api/direction-weekly?id=week').json()['freshness']['is_stale'] is None
    assert client.get('/api/direction-feedback', params={'direction': did}).json()['feedback'] == []
    assert client.get('/api/media', params={'direction': did}).status_code == 200
    for mismatch in ({'run_id': 'another'}, {'direction_version': 'old'}):
        store.put('direction_report', 'published', {**run, **mismatch, 'content': '其他报告'})
        assert client.get(report).status_code == 400


def test_archive_reports_and_profile_sources_match_their_project(portal):
    client, store, _ = portal
    pid = 'project'
    source = {'block_id': 's', 'text': '研究依据'}
    store.put('active_profile', pid, {'key': 'project:v1'})
    store.put('approval', 'project:v1', {'reviewer': 'editor'})
    store.put('profile', 'project:v1', {'project_id': pid, 'version': 'v1', 'blocks': [source], 'facts': []})
    row = {'project_id': pid, 'report_id': 'r', 'date': '2026-11-07', 'kind': 'daily',
           'profile_version': 'v1', 'content': '# 研究结论'}
    store.put('report', 'r', row)
    store.put('report_latest', 'latest', {'report_id': 'r'})
    assert client.get('/legacy').status_code == 200
    listing = client.get('/api/state?project=project').json()
    assert [r['report_id'] for r in listing['reports']] == ['r'] and 'content' not in listing['reports'][0]
    url = '/api/report?project=project&id=r'
    assert client.get(url).json()['content'] == row['content']
    export = client.get(url+'&download=1')
    assert 'attachment' in export.headers['Content-Disposition'] and export.text == row['content']
    assert client.get('/api/report?project=other&id=r').status_code == 400
    source_url = '/api/project-source?project=project&version=v1&block=s'
    assert client.get(source_url).json() == source
    assert client.get(source_url+'2').status_code == 400
    store.put('profile', 'project:v1', {'project_id': 'other', 'version': 'v1', 'blocks': [source]})
    assert client.get(source_url).status_code == 400


def test_admin_backend_selection_keeps_the_prior_setting_on_failure(portal, monkeypatch):
    from neuroei import ai_backend
    from neuroei.llm import ModelUnavailable

    client, _, _ = portal
    selected = ['sol-high']

    def set_backend(name):
        if name == 'deepseek':
            raise ModelUnavailable('model_not_configured', 'fixture')
        selected.append(name)

    monkeypatch.setattr(ai_backend, 'selected', lambda: selected[-1])
    monkeypatch.setattr(ai_backend, 'set_selected', set_backend)
    url = '/api/admin/model-backend'
    assert client.get(url).json()['backend'] == 'sol-high'
    assert client.post(url, json={'backend': 'unknown'}).status_code == 400
    refused = client.post(url, json={'backend': 'deepseek'})
    assert refused.status_code == 503 and refused.json()['code'] == 'model_backend_unavailable'
    assert client.get(url).json()['backend'] == 'sol-high'
    assert client.post(url, json={'backend': 'sol-high'}).json()['backend'] == 'sol-high'


def test_task_cancellation_releases_busy_project_for_removal(portal, monkeypatch):
    client, store, owner = portal
    pid = client.post('/api/research-project', json={'title': '归档项目'}).json()['project_id']
    store.put('recommendation_job', 'queued', {'user_id': owner['user_id'], 'job_id': 'queued',
              'status': 'queued', 'snapshot': {'project_id': pid}})
    target = {'kind': 'project', 'target_id': pid}
    monkeypatch.setattr('neuroei.scope_deletion._answer', lambda: '12345')
    issued = client.post('/api/delete-challenge', json=target).json()
    image = client.get('/api/delete-challenge-image', params=issued)
    assert image.status_code == 200 and 'image/svg+xml' in image.headers['content-type']
    confirm = {**target, **issued, 'answer': '12345'}
    assert client.post('/api/delete-scope', json=confirm).status_code == 409
    cancel = '/api/recommendation-job-cancel'
    assert client.post(cancel, json={'job_id': 'missing'}).status_code == 403
    assert client.post(cancel, json={'job_id': 'queued'}).json()['status'] == 'canceled'
    assert client.post(cancel, json={'job_id': 'queued'}).status_code == 409
    assert client.post('/api/delete-scope', json=confirm).status_code == 200
    assert not client.get('/api/research-workspace').json()['projects']


def test_feishu_folder_errors_preserve_existing_selection(portal, monkeypatch):
    from neuroei import feishu_folders
    from neuroei.feishu_user_auth import FeishuAuthorizationRequired

    client, store, _ = portal
    pid = client.post('/api/research-project', json={'title': '飞书资料'}).json()['project_id']
    url = '/api/research-feishu-folder'
    preview = '/api/research-journal-preview'
    save = '/api/research-project-feishu'
    assert client.get(preview, params={'project_id': pid}).status_code == 400

    def browse(store, account, link):
        if link == 'expired':
            raise FeishuAuthorizationRequired('需要授权')
        if link == 'missing':
            raise feishu_folders.FolderUnavailable('不可用')
        return {'url': link, 'entries': [{'token': 'doc', 'readable': True, 'type': 'docx', 'parents': []}]}

    monkeypatch.setattr(feishu_folders, 'browse', browse)
    data = {'project_id': pid, 'feishu_folder': 'fixture', 'feishu_selection': ['doc']}
    assert client.get(url, params={'url': 'fixture'}).json()['entries'][0]['token'] == 'doc'
    assert client.post(save, json=data).json()['feishu']['selection'] == ['doc']
    assert client.get(preview, params={'project_id': pid, 'limit': 0}).status_code == 400
    for link, expected in (('expired', 409), ('missing', 400)):
        assert client.get(url, params={'url': link}).status_code == expected
        assert client.post(save, json={**data, 'feishu_folder': link}).status_code == 400
        assert store.get('research_project', pid)['feishu'] == {'url': 'fixture', 'selection': ['doc']}


def test_direction_suggestion_failures_allow_manual_recovery(portal, monkeypatch):
    from neuroei import direction_suggestions
    from neuroei.execution import WorkflowBusy
    from neuroei.llm import ModelFailure

    client, _, _ = portal
    pending = iter([WorkflowBusy(), ModelFailure('fixture', reason='model_timeout'), ModelFailure('fixture')])

    def unavailable(store, account, body):
        assert body == {'title': '样例'}
        raise next(pending)

    monkeypatch.setattr(direction_suggestions, 'suggest_direction', unavailable)
    for status, suffix in [(409, 'busy'), (504, 'timeout'), (503, 'unavailable')]:
        response = client.post('/api/direction-suggestions', json={'title': '样例'})
        assert response.status_code == status and response.json()['code'] == 'direction_suggestions_'+suffix
    assert client.post('/api/direction-run', json={}).json()['code'] == 'legacy_execution_disabled'
