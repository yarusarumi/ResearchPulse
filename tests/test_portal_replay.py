"""Replay laboratory portal actions against a private, temporary loopback server."""
import json
import re
import threading
from contextlib import closing
from types import SimpleNamespace

import httpx
import pytest
from test_desktop_codex_portal import codex_portal  # noqa: F401 - reuse isolated desktop fixture

from neuroei import accounts
from neuroei.portal import make_server
from neuroei.research_workspace import analysis_snapshot, identity
from neuroei.store import Store

MEMBER = {'username': 'reader', 'display_name': '读者', 'password': 'temporary-fixture'}


@pytest.fixture
def portal(tmp_path, monkeypatch, request):
    monkeypatch.setenv('NEUROEI_DATA_DIR', str(tmp_path))
    mode = getattr(request, 'param', None)
    monkeypatch.setattr('neuroei.account_email.SMTPMailer.configured', lambda: object() if mode == 'mail' else None)
    with closing(Store(tmp_path)) as store:
        owner = accounts.create(store, 'editor', '管理者', 'portal-fixture', 'admin')
        server = make_server(store, 0, legacy_execution_enabled=mode == 'legacy')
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
    assert client.get('/api/media-links', params={'direction': did}).json()['counts']['items'] == 0
    for kind, key, path in [('direction_report', 'published', report), ('direction_weekly', 'week',
                                                                       '/api/direction-weekly?id=week')]:
        store.put(kind, key, {**run, 'project_context': {'project_id': 'retired'}})
        store.put('deleted_research_scope', 'project:retired', {})
        assert client.get(path).status_code == 403
        store.put(kind, key, {**run, 'user_id': 'other'})
        assert client.get(path).status_code == 400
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


@pytest.fixture
def archive(portal):
    client, store, _ = portal
    store.put('active_profile', 'lab', {'key': 'lab:v2'})
    store.put('approval', 'lab:v2', {'reviewer': 'editor'})
    for version in ('v1', 'v2'):
        store.put('profile', f'lab:{version}', {'project_id': 'lab', 'version': version, 'facts': [],
                  'blocks': [], 'unresolved': [version]})
    paper = {'paper_id': 'p', 'version': 'v3', 'published': '2026-12-01', 'title': '控制',
             'sources': ['arxiv'], 'url': 'https://example.invalid/p'}
    store.put('pool', 'pool', {'project_id': 'lab', 'papers': [paper], 'sources': []})
    workflow = {'project_id': 'lab', 'profile_version': 'v1', 'run_id': 'day', 'pool_id': 'pool',
                'report_id': 'report', 'started_at': '2026-12-03T09:00:00Z', 'date': '2026-12-03',
                'recommendations': [{'paper_id': 'p'}], 'status': 'completed',
                'papers': [{'paper_id': 'p', 'version': 'v3', 'status': 'completed', 'analysis_id': 'analysis'}]}
    store.put('workflow', 'day', workflow)
    store.put('analysis', 'analysis', {'paper_id': 'p', 'paper_version': 'v3', 'profile_version': 'v1',
              'run_id': 'analysis', 'evidence': [], 'accepted_claims': [], 'code_revision': 'offline',
              'degraded_output': True, 'limitations': [], 'unanswered': []})
    return client, store, workflow


def test_archive_shows_the_selected_version_and_interrupted_reading(archive):
    client, store, workflow = archive
    url = '/api/analysis?workflow=day&paper=p'
    state = client.get('/api/state?workflow=day').json()
    assert state['profile']['unresolved'] == ['v1'] and state['profile']['active_version'] == 'v2'
    assert state['cards'][0]['degraded']
    assert client.get(url).json()['analysis']['run_id'] == 'analysis'
    assert client.get('/api/state?workflow=unknown').status_code == 400
    assert client.get('/api/analysis?workflow=day&paper=other').status_code == 400
    for status, reading in [('running', 'reading_pending'), ('failed', 'reading_interrupted')]:
        store.put('workflow', 'day', {**workflow, 'status': status, 'phase': 'read', 'current_paper': 'p', 'papers': []})
        assert client.get(url).json() == {'available': False, 'status': reading}
    store.put('workflow', 'day', {**workflow, 'papers': [{'paper_id': 'p', 'version': 'v2'}]})
    assert client.get(url).status_code == 400


@pytest.mark.parametrize('kind,key,change', [
    ('analysis', 'analysis', {'paper_version': 'v2'}),
    ('analysis', 'analysis', {'run_id': 'different'}),
    ('profile', 'lab:v1', {'project_id': 'other'}),
    ('pool', 'pool', {'project_id': 'other'}),
    ('pool', 'pool', {'papers': []})])
def test_archive_analysis_refuses_mismatched_identity(archive, kind, key, change):
    client, store, _ = archive
    store.put(kind, key, {**store.get(kind, key), **change})
    assert client.get('/api/analysis?workflow=day&paper=p').status_code == 400


def test_empty_recommendations_cannot_expose_another_projects_queries(archive):
    client, store, workflow = archive
    store.put('workflow', 'day', {**workflow, 'recommendations': []})
    store.put('pool', 'pool', {'project_id': 'other', 'papers': [],
              'sources': [{'source': 'arxiv', 'query': 'other-query', 'papers': []}]})
    response = client.get('/api/state?project=lab')
    assert response.status_code == 400 and 'other-query' not in response.text


def test_history_requires_the_profile_version_it_displays(archive):
    client, store, _ = archive
    store.put('profile', 'lab:v1', {**store.get('profile', 'lab:v1'), 'version': 'v3'})
    assert client.get('/api/state?workflow=day').status_code == 400


def test_stale_pointer_cannot_disable_the_whole_workspace(archive):
    client, store, _ = archive
    store.put('active_profile', 'stale', {'key': 'stale:v0'})
    store.put('active_profile', 'duplicate', {'key': 'lab:v2'})
    assert client.get('/api/me').json()['projects'] == ['lab']
    assert client.get('/api/state').json()['projects'] == [{'id': 'lab', 'version': 'v2'}]


def test_global_feishu_inspection_is_separate_from_member_project_grants(archive):
    client, store, _ = archive
    path = store.root / 'feishu-inputs' / 'inspection-latest.json'
    path.parent.mkdir(exist_ok=True)
    path.write_text('{', encoding='utf8')
    assert client.get('/api/state').json()['input_inspection']['status'] == 'inspection_file_unavailable'
    path.write_text('{"results":[{"wiki_node":"global-node"}]}', encoding='utf8')
    assert 'global-node' in client.get('/api/state').text
    member = client.post('/api/admin/account', json=MEMBER).json()['account']
    accounts.grant(store, 'lab', member['user_id'])
    client.post('/api/logout')
    assert client.post('/api/login', json={k: MEMBER[k] for k in ('username', 'password')}).status_code == 200
    assert client.get('/api/admin/model-backend').status_code == 403
    assert client.get('/api/state?project=other').status_code == 400
    state = client.get('/api/state').json()
    assert state['project'] == 'lab' and state['input_inspection'] is None
    accounts.revoke(store, 'lab', member['user_id'])
    assert client.get('/api/state').json()['projects'] == []
    assert client.get('/api/analysis?workflow=day&paper=p').status_code == 403


def test_archive_feedback_checks_report_and_reason_before_persisting(archive):
    client, store, _ = archive
    payload = {'workflow_id': 'day', 'report_id': 'report', 'paper_id': 'p', 'paper_version': 'v3',
               'profile_version': 'v1', 'action': 'fact_correction', 'reason': '应为匹配对照',
               'event_id': 'd97d7236-8efb-4ccd-8622-4338ef9875f2', 'user_id': 'other'}
    report = {'project_id': 'lab', 'profile_version': 'v1', 'workflow_id': 'day'}
    store.put('report', 'report', {**report, 'workflow_id': 'elsewhere'})
    assert client.post('/api/feedback', json=payload).status_code == 400
    store.put('report', 'report', report)
    assert client.post('/api/feedback', json={**payload, 'reason': '  '}).status_code == 400
    assert not store.list('feedback')
    assert client.post('/api/feedback', json=payload).json()['saved']
    assert store.get('feedback', payload['event_id'])['user_id'] == '管理者'


def test_session_and_password_failures_preserve_the_previous_login(portal):
    client, store, owner = portal
    assert '/legacy#members' in client.get('/').text
    assert client.get('/favicon.ico').status_code == 204
    path = '/api/password'
    form = {'current_password': 'portal-fixture', 'new_password': 'changed-passphrase'}
    for value, code in [({'current_password': ''}, 'wrong_password'), ({'new_password': 'x'}, 'weak_password'),
                        ({'new_password': 'x'*201}, 'weak_password')]:
        assert client.post(path, json={**form, **value}).json()['code'] == code
    assert client.post(path, content='{').json()['code'] == 'invalid_password'
    assert client.get('/api/me').json()['user']['user_id'] == owner['user_id']
    assert client.post(path, json=form).json()['relogin']
    assert client.get('/account/bind').headers['location'] == '/login?next=/account/bind'
    assert client.post('/api/account/bind/email', json={}).status_code == 401
    assert client.post('/api/account/register/email', json={}).status_code == 503
    for response in (client.post('/api/login'), client.post('/api/login', json=[])):
        assert response.status_code == 400
    login = {'username': 'editor', 'password': form['current_password']}
    assert client.post('/api/login', json=login).status_code == 401
    assert client.post('/api/login', json=login, headers={'X-Review-Token': 'stale'}).json()['code'] == 'stale_token'
    assert client.post('/api/login', json={**login, 'password': form['new_password']}).status_code == 200
    assert len(store.list('session')) == 1


def test_invalid_admin_targets_and_unavailable_backend_have_distinct_messages(portal, monkeypatch):
    from neuroei.llm import ModelUnavailable

    client, _, owner = portal
    data = {'user_id': owner['user_id'], 'password': 'x'*201}
    assert client.post('/api/admin/password', json=data).json()['code'] == 'weak_password'
    assert client.post('/api/admin/status', json={'user_id': 'unknown'}).json()['code'] == 'account_not_found'
    assert client.post('/api/admin/access', json=data).json()['code'] == 'project_not_found'
    assert client.post('/api/admin/account', json={**MEMBER, **data}).json()['code'] == 'weak_password'

    def unavailable():
        raise ModelUnavailable('model_not_configured', 'fixture')

    monkeypatch.setattr('neuroei.ai_backend.selected', unavailable)
    assert client.get('/api/admin/model-backend').status_code == 503


def test_daily_scope_selection_keeps_saved_model_when_codex_is_unavailable(portal, monkeypatch):
    client, _, account = portal
    path = '/api/daily-scope-model'
    monkeypatch.delenv('NEUROEI_AI_BACKEND_FILE', raising=False)
    monkeypatch.setenv('NEUROEI_CODEX_SCOPE_USERS', account['user_id'])
    monkeypatch.setattr('neuroei.daily_scope_backend.runner_ready', lambda: True)
    assert client.post(path, json={'backend': 'astra-high'}).json()['selected'] == 'astra-high'
    monkeypatch.setattr('neuroei.daily_scope_backend.runner_ready', lambda: False)
    failed = client.post(path, json={'backend': 'astra-medium'})
    assert failed.status_code == 400 and 'Codex' in failed.json()['error']
    assert client.get('/api/me').json()['daily_scope_settings']['selected'] == 'astra-high'
    monkeypatch.setenv('NEUROEI_CODEX_SCOPE_USERS', '')
    assert client.post(path, json={'backend': 'deepseek'}).status_code == 403


def test_feishu_disconnect_is_account_local_and_clears_preview(portal, monkeypatch):
    client, store, account = portal
    uid = account['user_id']
    path = '/api/feishu-oauth/disconnect'
    invalidations = []
    monkeypatch.setattr('neuroei.feishu_folders.invalidate_previews', invalidations.append)
    for user in (uid, 'other'):
        store.put('feishu_user_grant', user, {'user_id': user})
        store.put('feishu_oauth_state', user, {'user_id': user})
    failed = client.post(path, json={'user_id': 'other'})
    assert failed.status_code == 400 and '飞书' in failed.json()['error']
    assert invalidations == [] and len(store.list('feishu_user_grant')) == 2
    assert client.post(path, json={}).json() == {'connected': False, 'app_configured': False}
    assert invalidations == [uid]
    for kind in ('feishu_user_grant', 'feishu_oauth_state'):
        assert store.list(kind) == [{'user_id': 'other'}]


def test_delivery_history_and_workbench_filter_before_suggesting_questions(portal):
    client, store, account = portal
    active = {'user_id': account['user_id'], 'project_id': 'active', 'status': 'awaiting_review',
              'request': {'research_questions': []}}
    for key, changes in [('open', {}), ('completed', {'status': 'completed'}),
                         ('manual', {'trigger_details': {'selection': 'explicit_import'}}),
                         ('other', {'user_id': 'other'}), ('removed', {'project_id': 'removed'})]:
        store.put('recommendation_delivery', key, {**active, 'delivery_id': key, **changes})
    store.put('deleted_research_scope', 'project:removed', {})
    path = '/api/recommendation-deliveries'
    assert {r['delivery_id'] for r in client.get(path).json()['deliveries']} == {'open', 'manual', 'completed'}
    row, = client.get(path+'?view=workbench').json()['deliveries']
    assert row['delivery_id'] == 'open' and row['suggested_question_ids'] == []


@pytest.mark.parametrize('portal', ['legacy'], indirect=True)
def test_direction_dispatch_and_feedback_take_owner_from_session(portal, monkeypatch):
    from neuroei.directions import save_direction

    client, store, account = portal
    user = account['display_name']
    settings = save_direction(store, {'user_id': user, 'title': '反馈'})
    did = settings['direction_id']
    body = {'user_id': 'other', 'direction_id': did}
    url = '/api/direction-run'
    sent = []

    def enqueue(store, user, direction):
        sent.append((user, direction))
        return {'run_id': 'run'}

    monkeypatch.setattr('neuroei.direction_jobs.start_direction_job', enqueue)
    assert client.post(url, json={'direction_id': did}).status_code == 400
    assert client.post(url, json={**body, 'direction_id': None}).status_code == 400
    assert client.post(url, json=body).json()['run_id'] == 'run'
    assert sent == [(user, did)]
    ctx = {'user_id': user, 'direction_id': did, 'direction_version': settings['version'],
           'run_id': 'run', 'report_id': 'rep'}
    paper = {'paper_id': 'p', 'version': 'v1'}
    store.put('direction_run', 'run', {**ctx, 'recommendations': [paper], 'papers': [paper], 'pool_id': 'pool'})
    store.put('direction_report', 'rep', ctx)
    store.put('pool', 'pool', {'papers': [paper]})
    feedback = {**ctx, **body, 'event_id': '7c57887a-5b35-488a-bddf-a2867fa07453',
                'paper_id': 'p', 'paper_version': 'v1', 'action': 'relevant'}
    assert client.post('/api/direction-feedback', json=feedback).status_code == 200
    assert store.list('direction_feedback')[0]['user_id'] == user


def test_desktop_configuration_failures_keep_queue_empty(codex_portal, monkeypatch):  # noqa: F811
    origin, open_url, _, _, store = codex_portal
    with httpx.Client(base_url=origin, headers={'Origin': origin}, trust_env=False) as client:
        assert client.get('/desktop/open').status_code == 200
        assert client.post('/api/desktop/open').status_code == 401
        assert client.post('/api/desktop/open', json={'token': open_url.split('#')[1]}).status_code == 200
        assert client.get('/login').headers['location'] == '/'
        client.headers['X-Review-Token'] = re.search(r'<script nonce="([^"]+)"', client.get('/').text)[1]
        assert client.post('/api/password', json={}).status_code == 404
        assert client.get('/api/desktop/models').json()['backend'] == 'sol-high'
        probe = '/api/desktop/models/test'
        assert client.post(probe, json={}).status_code == 400
        monkeypatch.setattr('neuroei.desktop_models.probe', lambda _, backend: {'tested': backend})
        assert client.post(probe, json={'backend': 'sol-high'}).json()['tested'] == 'sol-high'
        retry = '/api/desktop/mail/retry'
        assert client.post(retry, json={}).status_code == 400
        monkeypatch.setattr('neuroei.project_daily_email.retry_desktop_report',
                            lambda _, account, job, profile: {'retried': job})
        assert client.post(retry, json={'job_id': 'last'}).json()['retried'] == 'last'
        monkeypatch.setattr('neuroei.recommendation_jobs.worker_status', lambda _: {'status': 'ready'})
        for configured, expected in [(False, '模型设置'), (True, '论文阅读组件')]:
            monkeypatch.setattr('neuroei.desktop.Desktop.model_configured', lambda self, value=configured: value)
            result = client.post('/api/recommendation-job', json={'action': 'recommend'})
            assert result.status_code == 409 and expected in result.json()['error']
        assert not store.list('recommendation_job')


def test_missing_or_invalid_project_settings_leave_workspace_unchanged(portal):
    client, store, _ = portal
    pid = client.post('/api/research-project', json={'title': '原始内容'}).json()['project_id']
    initial = store.get('research_project', pid)
    for action, data, message in [
            ('research-project-automation', {'email_enabled': True}, '本机版'),
            ('research-project-edit', {'title': ''}, '项目未保存'),
            ('recommendation-job', {'action': 'project_understanding_retry'}, '项目分析未提交'),
            ('recommendation-job', {'action': 'unknown'}, '任务未提交'),
            ('direction-suggestions', {'title': ''}, '方向名称')]:
        response = client.post('/api/'+action, json={'project_id': pid, **data})
        assert response.status_code == 400 and message in response.json()['error']
    assert store.get('research_project', pid) == initial
    assert not store.list('recommendation_job')


def test_project_member_requires_owner_for_feishu_line_selection(portal):
    client, store, _ = portal
    pid = client.post('/api/research-project', json={'title': '共享项目'}).json()['project_id']
    member = client.post('/api/admin/account', json=MEMBER).json()['account']
    accounts.grant(store, pid, member['user_id'])
    client.post('/api/logout')
    assert client.post('/api/login', json={k: MEMBER[k] for k in ('username', 'password')}).status_code == 200
    assert client.get('/api/research-journal-preview', params={'project_id': pid}).status_code == 403
    request = {'project_id': pid, 'title': '多组检索', 'questions': ['问题一', '问题二'], 'public_queries': ['test']}
    assert client.post('/api/direction', json=request).json()['code'] == 'query_planning_required'
    accounts.revoke(store, pid, member['user_id'])
    assert client.post('/api/direction', json=request).status_code == 403


def test_media_operations_keep_the_session_owner_on_each_import_route(portal, monkeypatch):
    from neuroei.directions import save_direction

    client, store, account = portal
    direction = save_direction(store, {'user_id': account['display_name'], 'title': '动态'})
    body = {'direction_id': direction['direction_id'], 'user_id': 'irrelevant'}
    link = 'https://mp.weixin.qq.com/s/public-demo'
    capture = {'format': 'neuroei-wechat-v1', 'status': 'ok', 'error': '', 'url': link, 'title': '公开样本',
               'author': '作者', 'published_text': '', 'text': '手工录入'}
    for fetch in ['fetch_youtube_feed', 'fetch_wechat_article']:
        monkeypatch.setattr('neuroei.media.'+fetch, lambda *_args, **_kwargs: {
            'items': [], 'error': None, 'status': 'empty', 'truncated': False})
    for route, payload in [('media-browser-import', {'capture': capture}), ('media-collect-article', {'url': link}),
                           ('media-collect', {'channel_id': 'UC' + 'a'*22})]:
        response = client.post('/api/'+route, json={**body, **payload})
        assert response.json()['user_id'] == account['display_name']
    rejected = client.post('/api/media-collect', json={**body, 'channel_id': ''})
    assert rejected.status_code == 400 and '来源' in rejected.json()['error']
    assert len(store.list('media_collection')) == 2


@pytest.mark.parametrize('portal', ['mail'], indirect=True)
def test_mail_errors_do_not_disclose_registration_state_or_change_binding(portal):
    from neuroei import account_email

    client, store, account = portal
    path = '/api/account/bind/email'
    body = {'email': 'example@example.invalid', 'password': 'portal-fixture'}
    assert client.post(path).status_code == 400
    assert client.post(path, content='{').status_code == 400
    assert client.post(path, json={**body, 'extra': 'value'}).status_code == 400
    assert client.post(path, json={**body, 'password': ''}).status_code == 400
    account_email.issue(store, 'bind', account=account, **body)
    assert client.post(path, json=body).status_code == 429
    assert client.post('/api/account/register/email', json={'email': body['email']}).status_code == 202
    assert len(store.list('account_mail_token')) == 1
    assert not accounts.find(store, account['user_id']).get('verified_email')


def test_startup_with_damaged_or_old_page_history_keeps_only_fresh_tokens(tmp_path, monkeypatch):
    from neuroei.portal import CSRF_TOKEN_TTL_SECONDS, csrf_tokens

    clock = 2*CSRF_TOKEN_TTL_SECONDS
    monkeypatch.setattr('neuroei.portal.time.time', lambda: clock)
    path = tmp_path / 'csrf-tokens.json'
    path.write_text(json.dumps([None, {'token': 'expired', 'at': 1}, {'token': 'open', 'at': clock-5},
                                {'token': '损坏', 'at': clock}, {'token': 'future', 'at': clock+10000}]), encoding='utf8')
    assert csrf_tokens(tmp_path, 'new') == {'new', 'open'}
    assert csrf_tokens(tmp_path, 'next') == {'new', 'open', 'next'}


def test_lab_startup_reports_missing_accounts_and_releases_store(tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace

    from neuroei import portal

    closed = []

    class TrialServer:
        server_port = 9000

        def serve_forever(self):
            raise KeyboardInterrupt

        def server_close(self):
            closed.append('server')

    def make_trial(store, port):
        close = store.close

        def record_close():
            close()
            closed.append('store')

        monkeypatch.setattr(store, 'close', record_close)
        return TrialServer()

    monkeypatch.setattr(portal, 'make_server', make_trial)
    monkeypatch.setenv('NEUROEI_BIND', '0.0.0.0')
    config = SimpleNamespace(data_dir=tmp_path)
    with pytest.raises(ValueError, match='Port'):
        portal.serve(config, 0)
    portal.serve(config, 9000)
    accounts_hint, launch, notice = map(json.loads, capsys.readouterr().out.splitlines())
    assert accounts_hint['accounts'] == 0 and launch['review_url'] == 'http://127.0.0.1:9000/'
    assert 'HTTPS' in notice['notice']
    assert closed == ['server', 'store']


def test_login_history_expires_without_discarding_recent_failures(monkeypatch):
    clock = iter([0] * 1001 + [30] * 5 + [61, 61, 90])
    monkeypatch.setattr(accounts, 'time', SimpleNamespace(monotonic=clock.__next__))
    throttle = accounts.LoginThrottle(window_seconds=60)
    for i in range(1001):
        throttle.record(f'member{i}', False)
    for _ in range(5):
        throttle.record('reader', False)
    assert throttle.allowed('member0')
    assert not throttle.allowed(' Reader ')
    assert throttle.allowed('reader')


def test_session_expiration_uses_absolute_time_and_revocation_is_scoped(tmp_path, monkeypatch):
    with closing(Store(tmp_path)) as store:
        owner = accounts.create(store, **MEMBER)
        token = accounts.create_session(store, owner)
        digest = accounts._token_digest(token)
        session = store.get('session', digest)
        monkeypatch.setattr(accounts, 'now', lambda: '2026-12-14T12:00:00+00:00')
        for expiry, valid in [('2026-12-14T08:01:00-04:00', True), ('2026-12-14T20:00:00+08:00', False),
                              ('unknown', False), (None, False), ('2026-12-15T00:00:00', False)]:
            store.put('session', digest, {**session, 'expires_at': expiry})
            assert accounts.resolve(store, token) == (owner if valid else None)
            assert bool(store.list('session')) == valid
        for overrides in ({'credential': 'old'}, {'user_id': 'removed'}):
            store.put('session', digest, {**session, 'expires_at': '2026-12-16T00:00:00Z', **overrides})
            assert accounts.resolve(store, token) is None
        accounts.create_session(store, owner)
        accounts.revoke_all(store, owner['user_id'])
        assert accounts.resolve(store, token) is None
        assert len(store.list('session')) == 1


def test_member_removal_clears_only_their_grants_and_reserves_old_name(tmp_path):
    with closing(Store(tmp_path)) as store:
        store.put('direction_version', 'previous', {'user_id': MEMBER['display_name']})
        with pytest.raises(ValueError, match='历史方向'):
            accounts.create(store, **MEMBER)
        reader = accounts.create(store, adopt_legacy=True, **MEMBER)
        other = accounts.create(store, 'other', '保留', MEMBER['password'])
        for account in (reader, other):
            accounts.grant(store, 'p', account['user_id'])
            accounts.create_session(store, account)
        uid = reader['user_id']
        accounts.set_disabled(store, uid, True)
        with pytest.raises(ValueError, match='停用'):
            accounts.authenticate(store, 'reader', MEMBER['password'])
        accounts.set_disabled(store, uid, False)
        accounts.create_session(store, reader)
        assert accounts.delete(store, uid)
        for kind in ('project_access', 'session'):
            assert [s['user_id'] for s in store.list(kind)] == [other['user_id']]
        with pytest.raises(ValueError, match='已删除'):
            accounts.create(store, **MEMBER)
        with pytest.raises(ValueError, match='账号不存在'):
            accounts.set_disabled(store, uid, True)
        with pytest.raises(ValueError, match='账号不存在'):
            accounts.set_password(store, uid, MEMBER['password'])
