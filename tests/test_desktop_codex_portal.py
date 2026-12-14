"""Desktop auth and model choices at the real local HTTP boundary."""
import os
import re
import subprocess
from pathlib import Path
from threading import Thread

import httpx
import pytest

from neuroei import desktop_models
from neuroei.desktop import Desktop
from neuroei.portal import make_server
from neuroei.store import Store


@pytest.fixture
def codex_portal(tmp_path, monkeypatch):
    def verify_literature(source, **_):
        if source['name'] != 'Robotics Fixture':
            raise ValueError('Crossref 没有返回匹配论文。')
        return {'title': 'Verified robotics sample', 'url': 'https://doi.org/10.1234/demo',
                'checked_at': '2026-12-03T00:00:00Z'}

    monkeypatch.setattr('neuroei.literature_source_verification.verify_source', verify_literature)
    desktop = Desktop(tmp_path)
    store = Store(desktop.store_path)
    desktop.initialize(store)
    launch_calls, saves = [], []

    def catalog(profile):
        assert profile == desktop.profile
        return {'installed': True, 'signed_in': bool(launch_calls),
                'models_incomplete': len(launch_calls) == 2, 'message': '只读取到部分 Codex 模型，请刷新列表。',
                'account_label': f'account-{len(launch_calls)}@example.test' if launch_calls else '',
                'quota': {'five_hour': {'remaining_percent': 80, 'resets_at': 1795100000},
                          'weekly': {'remaining_percent': 62.5, 'resets_at': None}},
                'models': [
            {'id': 'example-standard', 'label': 'Standard fixture', 'efforts': ['low', 'medium'],
             'default_effort': 'low', 'is_default': True, 'supports_images': False, 'supports_fast': True},
            {'id': 'example-strong', 'label': 'Strong fixture', 'efforts': ['medium', 'high'],
             'default_effort': 'medium', 'is_default': False, 'supports_images': True, 'supports_fast': False},
        ] if launch_calls else []}

    def login(profile):
        assert profile == desktop.profile
        launch_calls.append(profile)
        return {'started': True, 'message': '请在 OpenAI 页面完成登录。'}

    def save(profile, data):
        assert profile == desktop.profile
        saves.append(data)
        return {**settings, **data}

    settings = {'backend': 'sol-high', 'codex_installed': True, 'deepseek_configured': False,
                'fallback_enabled': False, 'codex_model': '', 'codex_effort': '', 'codex_image_workers': 4}
    monkeypatch.setattr(desktop_models, 'codex_catalog', catalog, raising=False)
    monkeypatch.setattr(desktop_models, 'start_codex_login', login, raising=False)
    monkeypatch.setattr(desktop_models, 'save', save)
    monkeypatch.setattr(desktop, 'model_settings', lambda: settings)
    launch_urls = []
    monkeypatch.setattr('neuroei.desktop.webbrowser.open', launch_urls.append)

    server = make_server(store, 0, desktop=desktop, legacy_execution_enabled=False)
    desktop.host = f'127.0.0.1:{server.server_port}'
    desktop.origin = 'http://' + desktop.host
    worker = Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        desktop.open_browser()
        yield desktop.origin, launch_urls[0], launch_calls, saves, store
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=5)
        store.close()


def test_codex_login_requires_local_session_and_csrf(codex_portal):
    origin, browser_url, calls, saves, store = codex_portal
    header = {'Origin': origin}
    login = '/api/desktop/codex/login'
    catalog = '/api/desktop/codex/models'
    with httpx.Client(base_url=origin, trust_env=False) as client:
        assert client.get(catalog).status_code == 401
        assert client.post(login, headers=header, json={}).status_code == 401
        session = client.post('/api/desktop/open', headers=header, json={'token': browser_url.split('#')[1]})
        assert session.status_code == 200
        page = client.get('/desktop/settings')
        assert page.status_code == 200
        header['X-Review-Token'] = re.search(r'<script nonce="([^"]+)"', page.text)[1]
        assert client.post(login, headers={'Origin': origin}, json={}).status_code == 403
        assert client.post(login, headers=header, json={'password': 'example'}).status_code == 400
        store.put('recommendation_job', 'test-running-job', {'status': 'processing'})
        assert client.post(login, headers=header, json={}).status_code == 409
        store.put('recommendation_job', 'test-running-job', {'status': 'completed'})
        assert not calls
        assert client.post(login, headers=header, json={}).json()['started']
        assert len(calls) == 1
        models = client.get(catalog).json()
        assert models['signed_in'] and [item['id'] for item in models['models']] == [
            'example-standard', 'example-strong']
        params = {'backend': 'sol-high', 'codex_model': 'example-strong', 'codex_effort': 'high'}
        assert client.post('/api/desktop/models', headers=header, json=params).json()['codex_model'] == 'example-strong'
        assert saves == [params]


def test_scoped_literature_settings_use_auth_and_saved_scope(codex_portal):
    origin, browser_url, _, _, store = codex_portal
    from neuroei import accounts
    from neuroei.directions import save_direction
    from neuroei.research_workspace import create_project

    owner = accounts.by_login(store, 'local-researcher')
    pid = create_project(store, owner, {'title': 'Source project'})['project_id']
    did = save_direction(store, {'user_id':owner['display_name'], 'title':'Paused direction',
                                 'enabled': False})['direction_id']
    endpoint = '/api/literature-preferences'
    project = {'scope_type':'project', 'scope_id':pid}
    direction = {'scope_type':'direction', 'scope_id':did}
    with httpx.Client(base_url=origin, trust_env=False) as client:
        assert client.get(endpoint, params=project).status_code == 401
        header = {'Origin':origin}
        assert client.post('/api/desktop/open', headers=header, json={'token':browser_url.split('#')[1]}).status_code == 200
        header['X-Review-Token'] = re.search(r'<script nonce="([^"]+)"', client.get('/desktop/settings').text)[1]
        result = client.post(endpoint, headers=header,
                             json={**project, 'kind':'journal', 'name':'Robotics Fixture'})
        assert result.status_code == 200, result.text
        source, = result.json()['sources']
        assert source['verification']['title'] == 'Verified robotics sample'
        assert client.get(endpoint, params=direction).json()['sources'] == []
        toggle = client.post(endpoint, headers=header, json={**direction, 'source_id':'arxiv', 'enabled':False})
        assert toggle.status_code == 200
        assert next(x for x in toggle.json()['builtins'] if x['id']=='arxiv')['enabled'] is False
        project_state = client.get(endpoint, params=project).json()
        assert next(x for x in project_state['builtins'] if x['id']=='arxiv')['enabled'] is True
        assert project_state['sources'] == [source]


@pytest.mark.process
@pytest.mark.skipif(os.environ.get('NEUROEI_BROWSER_TESTS') != '1', reason='opt-in desktop browser test')
def test_codex_login_and_model_picker_in_edge(codex_portal):
    _, browser_url, calls, saves, _ = codex_portal
    script = Path(__file__).with_suffix('.cjs')
    result = subprocess.run(['node', str(script), browser_url], capture_output=True, text=True, check=False,
                            encoding='utf-8', errors='replace', timeout=70)
    assert result.returncode == 0, result.stdout + result.stderr
    assert len(calls) == 2
    assert [entry['codex_model'] for entry in saves] == ['example-strong', '']
    assert [entry['codex_effort'] for entry in saves] == ['high', 'medium']
    assert [entry['codex_fast'] for entry in saves] == [False, True]
    assert [entry['codex_image_workers'] for entry in saves] == [4, 3]


def test_workbench_only_loads_authorized_journal_text_on_request(codex_portal):
    from neuroei import accounts

    origin, browser_url, _, _, store = codex_portal
    owner = accounts.by_login(store, 'local-researcher')
    journal = {'source_id': 'sample', 'blocks': [{'text': 'saved journal'}]}
    event = {'event_id': 'mine', 'user_id': owner['user_id'], 'project_id': None, 'mode': 'progress',
             'date': '2026-12-12', 'status': 'skipped', 'reason': 'no_update', 'analyses': [],
             'input': {'journal_input': {'records': [journal]}}}
    store.put('recommendation_event', 'mine', event)
    store.put('recommendation_event', 'other', {**event, 'event_id': 'other', 'user_id': 'another'})
    endpoint = '/api/recommendation-events'
    with httpx.Client(base_url=origin, trust_env=False) as client:
        session = client.post('/api/desktop/open', headers={'Origin': origin},
                              json={'token': browser_url.split('#')[1]})
        assert session.status_code == 200
        result = client.get(endpoint, params={'view': 'workbench'})
        assert 'saved journal' not in result.text
        row, = result.json()['events']
        assert row['input']['journal_input']['records'] == [{'source_id': 'sample', 'record_date': None}]
        assert client.get(endpoint, params={'journal': 'mine', 'index': 0}).json()['blocks'] == journal['blocks']
        for key, index in [('other', 0), ('mine', -1), ('mine', 1)]:
            assert client.get(endpoint, params={'journal': key, 'index': index}).status_code == 404
        assert client.get(endpoint).json()['events'][0]['input'] == event['input']


@pytest.fixture
def workbench(codex_portal):
    origin, browser_url, _, _, store = codex_portal
    with httpx.Client(base_url=origin, headers={'Origin': origin}, trust_env=False) as client:
        client.post('/api/desktop/open', json={'token': browser_url.split('#')[1]}).raise_for_status()
        page = client.get('/desktop/settings').raise_for_status()
        client.headers['X-Review-Token'] = re.search(r'<script nonce="([^"]+)"', page.text)[1]
        yield client, store


def test_workbench_keeps_displayed_papers_without_shipping_the_whole_pool(workbench):
    from neuroei import accounts

    client, store = workbench
    owner = accounts.by_login(store, 'local-researcher')
    candidates = [{'paper_id': 'chosen', 'abstract': 'Selected abstract', 'versions': ['v1'], 'paper_version': 'v1'},
                  {'paper_id': 'recovered', 'sources': [{'source': 'pubmed-exact:Example'}]},
                  {'paper_id': 'checking'}, {'paper_id': 'unfinished'}]
    candidates.extend({'paper_id': str(i), 'abstract': 'Unused text. ' * 100} for i in range(80))
    event = {'event_id': 'latest', 'user_id': owner['user_id'], 'project_id': None, 'mode': 'progress',
             'date': '2026-12-12', 'status': 'partial', 'analyses': [], 'input': {},
             'version_checks': [{'paper_id': 'checking'}], 'errors': [{'paper_id': 'unfinished'}],
             'discovery': {'recommendations': [{'paper_id': 'chosen'}], 'candidates': candidates,
                           'decisions': [{'paper_id': 'recovered', 'reason': 'ranking_cutoff'}]}}
    store.put('recommendation_event', 'latest', {**event, 'before_recovery': event})
    endpoint = '/api/recommendation-events'
    lean = client.get(endpoint, params={'view': 'workbench'}).raise_for_status()
    full = client.get(endpoint).raise_for_status()
    row, = lean.json()['events']
    for snapshot in (row, row['before_recovery']):
        assert snapshot['discovery']['candidates'] == candidates[:4]
        assert snapshot['discovery']['decisions'] == event['discovery']['decisions']
    assert full.json()['events'][0]['discovery']['candidates'] == candidates
    assert len(lean.content) < len(full.content) / 10


def test_desktop_project_edits_automation_and_journal_validation(workbench, monkeypatch):
    client, _ = workbench
    monkeypatch.setattr('neuroei.desktop_daily._windows_task', lambda *_: {'status': 'not_configured'})
    project = client.post('/api/research-project', json={'title': 'Tracking'}).raise_for_status().json()
    scope = {'project_id': project['project_id']}
    original = client.get('/api/research-project', params=scope).json()
    edit = {**original, 'background': 'Compare delayed observations'}
    client.post('/api/research-project-edit', json=edit).raise_for_status()
    assert client.post('/api/research-project-edit', json={**original, 'title': 'Other'}).status_code == 409
    automation = '/api/research-project-automation'
    assert client.post(automation, json={**scope, 'enabled': True}).json()['automation']['daily_start_date']
    monkeypatch.setattr('neuroei.desktop_mail.settings', lambda profile: {'configured': False})
    assert client.post(automation, json={**scope, 'email_enabled': True}).status_code == 400
    assert client.post(automation, json={**scope, 'email_enabled': 'true'}).status_code == 400
    journal = {**scope, 'title': 'Lab notes', 'record_date': '2025-11-08', 'text': 'Control group'}
    client.post('/api/research-journal', json=journal).raise_for_status()
    future = client.post('/api/research-journal', json={**journal, 'record_date': '2099-12-31'})
    assert future.status_code == 400 and '日报日期' in future.json()['error'] and '今天' in future.json()['error']
    updated, = client.get('/api/research-workspace').json()['projects']
    assert updated['title'] == 'Tracking' and len(updated['journals']) == 1
    assert not updated['automation'].get('email_enabled')
    assert client.post('/api/recommendation-job', json=[]).status_code == 400
    manual = client.post('/api/recommendation-job', json={'auto_email': True})
    assert manual.status_code == 400 and '项目设置' in manual.json()['error']


def test_desktop_direction_media_and_saved_report(workbench):
    client, _ = workbench
    data = {'title': '轨迹跟踪', 'questions': ['如何评估跟踪误差？'], 'public_queries': ['robot tracking'],
            'query_question_links': {'robot tracking': [1]}}
    client.post('/api/direction', json=data).raise_for_status()
    row, = client.get('/api/directions').json()['directions']
    assert row['query_question_links'] == data['query_question_links']
    article = {'direction_id': row['direction_id'], 'platform': 'wechat', 'kind': 'article', 'title': 'Control notes',
               'url': 'https://mp.weixin.qq.com/s/demo', 'content_scope': 'article_text', 'text': 'Observation'}
    result = client.post('/api/media', json=article).raise_for_status().json()
    assert client.post('/api/media', json=article).json()['reused']
    params = {'direction': row['direction_id']}
    assert 'Control notes' in client.get('/api/media-report', params=params).json()['content']
    version = client.get('/api/media-item', params={**params, 'id': result['version_id']}).raise_for_status()
    assert version.json()['text'] == article['text']
