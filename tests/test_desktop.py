"""Test the local browser entry without opening real project data or cloud services."""
import json
import os
import re
import sqlite3
from datetime import datetime
from io import BytesIO
from smtplib import SMTPAuthenticationError
from threading import Thread
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import httpx
import pytest

from neuroei import desktop, project_daily_schedule, recommendation_jobs, recommendation_worker
from neuroei.desktop import Desktop
from neuroei.portal import make_server
from neuroei.store import Store


def test_bge_installation_stages_are_read_only(tmp_path, monkeypatch):
    desktop = Desktop(tmp_path)
    monkeypatch.setattr(desktop, 'docling_paths', lambda: (tmp_path / 'packages', tmp_path / 'docling'))
    bge = tmp_path / 'models' / 'bge-m3'
    assert desktop.reader_state() == {'docling_installed': True, 'reader_installed': False, 'bge_stage': 'missing'}
    assert not bge.exists()
    cache = bge / '.cache' / 'huggingface' / 'download'
    cache.mkdir(parents=True)
    (cache / 'fixture.incomplete').touch()
    assert desktop.reader_state()['bge_stage'] == 'partial'
    (bge / 'pytorch_model.bin').touch()
    assert desktop.reader_state()['bge_stage'] == 'finishing'
    (bge / 'config.json').write_text('{}', encoding='ascii')
    (bge.parent / '.neuroei-bge-ready').touch()
    assert desktop.reader_state() == {'docling_installed': True, 'reader_installed': True, 'bge_stage': 'installed'}
    assert desktop.reader_paths()[1] == bge


def test_desktop_bootstrap_and_settings(tmp_path, monkeypatch):
    desktop = Desktop(tmp_path)
    monkeypatch.setattr(desktop, 'docling_paths', lambda: None)
    store = Store(desktop.store_path)
    desktop.initialize(store)
    server = make_server(store, 0, desktop=desktop, legacy_execution_enabled=False)
    desktop.host = f'127.0.0.1:{server.server_port}'
    desktop.origin = 'http://' + desktop.host
    browser_opens = []
    monkeypatch.setattr('neuroei.desktop.webbrowser.open', browser_opens.append)
    messages = []
    credentials = []

    class TestSMTP:
        def __init__(self, host, port, *, timeout, context):
            assert (host, port) == ('smtp.example.invalid', 465)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def login(self, address, code):
            if code == 'invalid-code-fixture':
                raise SMTPAuthenticationError(535, b'private upstream detail')
            credentials.append((address, code))

        def send_message(self, message):
            messages.append(message)

    monkeypatch.setattr('neuroei.account_email.smtplib.SMTP_SSL', TestSMTP)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        assert server.server_address[0] == '127.0.0.1'
        assert desktop.existing_instance()
        with httpx.Client(base_url=desktop.origin, trust_env=False) as client:
            assert client.get('/desktop/settings').status_code == 303
            assert client.get('/api/desktop/models').status_code == 401
            assert client.get('/api/desktop/reader-status').status_code == 401
            assert client.get('/desktop/mail').status_code == 303
            assert client.get('/api/desktop/mail').status_code == 401
            assert client.get('/api/desktop/instance', headers={'Host': 'other.test'}).status_code == 403
            assert client.get('/account/register').status_code == 404
            desktop.open_browser()
            launch_token = browser_opens[0].split('#')[1]
            body = {'token': launch_token}
            endpoint = '/api/desktop/open'
            assert client.post(endpoint, json=body, headers={'Origin': 'https://other.test'}).status_code == 403
            origin = {'Origin': desktop.origin}
            opened = client.post(endpoint, json=body, headers=origin)
            assert opened.status_code == 200
            assert 'HttpOnly; SameSite=Lax' in opened.headers['Set-Cookie']
            assert client.post(endpoint, json=body, headers=origin).status_code == 401
            assert not desktop.open_file.exists()
            assert '模型设置' in client.get('/').text
            assert '邮件设置' in client.get('/').text
            assert '绑定邮箱' not in client.get('/').text
            assert client.get('/api/me').json()['user']['role'] == 'member'
            assert client.get('/api/admin/accounts').status_code == 403
            page = client.get('/desktop/settings')
            assert page.status_code == 200 and '配置检查' in page.text
            assert client.get('/api/desktop/reader-status').json() == {
                'docling_installed': False, 'reader_installed': False, 'bge_stage': 'missing',
                'worker_status': 'unconfigured', 'recommendations_enabled': False}
            csrf = re.search(r'<script nonce="([^"]+)"', page.text)[1]
            key = 'test-local-api-key'
            state = client.post('/api/desktop/models', headers={**origin, 'X-Review-Token': csrf},
                                json={'backend': 'deepseek', 'deepseek_api_key': key})
            assert state.status_code == 200 and state.json()['deepseek_configured']
            assert key not in state.text and key not in (tmp_path / 'model-settings.json').read_text(encoding='utf-8')
            capability = client.get('/api/recommendation-jobs').json()['worker']
            assert capability['desktop'] and capability['model_configured']
            action = client.post('/api/recommendation-job', headers={**origin, 'X-Review-Token': csrf},
                                 json={'action': 'progress', 'auto_email': True})
            assert action.status_code == 400
            mail_page = client.get('/desktop/mail')
            assert mail_page.status_code == 200 and '发送测试邮件' in mail_page.text
            csrf = re.search(r'<script nonce="([^"]+)"', mail_page.text)[1]
            headers = {**origin, 'X-Review-Token': csrf}
            assert 'Science' in client.get('/api/source-capabilities').json()['journal_names']
            # A validation error must not wait for a second copy of a consumed POST body.
            bad_source = client.post('/api/literature-preferences', headers=headers, timeout=1.5,
                                     json={'kind': 'journal', 'name': 'Science', 'identifier': '2375-2548'})
            assert bad_source.status_code == 400 and 'ISSN' in bad_source.json()['error']
            address = 'my-inbox@example.invalid'
            code = 'synthetic-smtp-authorization-code'
            details = {'address': address, 'host': 'smtp.example.invalid', 'port': 465,
                       'security': 'ssl', 'authorization_code': code}
            assert client.post('/api/desktop/mail/test', json={}, headers=headers).status_code == 400
            assert client.post('/api/desktop/mail', json=details, headers=origin).status_code == 403
            state = client.post('/api/desktop/mail', json=details, headers=headers)
            assert state.status_code == 200 and state.json()['configured']
            assert 'authorization_code' not in state.json()
            assert code not in (tmp_path / 'mail-settings.json').read_text(encoding='utf-8')
            assert client.post('/api/desktop/mail/test', json={'address': 'other@example.invalid'},
                               headers=headers).status_code == 400
            assert client.post('/api/desktop/mail/test', json={}, headers=headers).json() == {'sent': True}
            assert credentials == [(address, code)]
            message, = messages
            assert message['From'] == message['To'] == address
            client.post('/api/desktop/mail', headers=headers, json={**details, 'authorization_code': 'invalid-code-fixture'}).raise_for_status()
            failed = client.post('/api/desktop/mail/test', json={}, headers=headers)
            assert failed.status_code == 400 and 'SMTP 登录失败' in failed.json()['error']
            assert 'private upstream detail' not in failed.text
            client.post('/api/desktop/mail', headers=headers, json={'remove': True}).raise_for_status()
            assert not client.get('/api/desktop/mail').json()['configured']
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
        store.close()


@pytest.mark.parametrize('reply', [b'[]', b'{}', b'{"instance":""}'])
def test_empty_local_identity_cannot_match_foreign_listener(tmp_path, monkeypatch, reply):
    app = Desktop(tmp_path)
    app.instance_file.touch()
    monkeypatch.setattr(desktop, 'build_opener', lambda *_: SimpleNamespace(open=lambda *a, **kw: BytesIO(reply)))
    assert not app.existing_instance()
    store = Store(app.store_path)
    try:
        app.initialize(store)
        assert app.instance()
    finally:
        store.close()


def test_broken_or_expired_launch_grants_fail_without_consumption(tmp_path, monkeypatch):
    app = Desktop(tmp_path)
    token = 'a' * 48
    monkeypatch.setattr(desktop.time, 'time', lambda: 100)
    for saved in ([], {}, {'expires': 100, 'token': token}, {'expires': 101, 'token': 'é' * 48},
                  {'expires': 'expired', 'token': token}, {'expires': 101, 'token': token}):
        app.open_file.write_text(json.dumps(saved), encoding='ascii')
        assert not app.redeem('é' * 48)
        assert not app.redeem('x')
        if saved != {'expires': 101, 'token': token}:
            assert not app.redeem(token)
        assert app.open_file.is_file()
    assert app.redeem(token)


def test_scheduler_recovers_after_busy_store_and_observes_beijing_cutoff(tmp_path, monkeypatch):
    app = Desktop(tmp_path)
    clock = iter(['2026-12-10T04:59', '2026-12-10T04:59', '2026-12-10T04:59',
                  '2026-12-10T04:59', '2026-12-10T05:00'])
    monkeypatch.setattr(desktop, 'datetime', SimpleNamespace(
        now=lambda zone: datetime.fromisoformat(next(clock)).replace(tzinfo=zone)))
    monkeypatch.setattr(app, 'model_settings', lambda: {'backend': 'sol-high', 'codex_installed': True})
    worker = Mock(side_effect=[{'status': 'ready', 'recommendations_enabled': False}] + [{'status': 'ready'}] * 3)
    monkeypatch.setattr(recommendation_jobs, 'worker_status', worker)
    schedule = Mock(side_effect=[sqlite3.OperationalError('database is locked'), {}, {}])
    monkeypatch.setattr(project_daily_schedule, 'run', schedule)
    app.scheduler(SimpleNamespace(is_set=Mock(side_effect=[False] * 5 + [True]), wait=lambda _: None))
    assert [call.kwargs for call in schedule.call_args_list] == [
        {'as_of': '2026-12-' + day + 'T05:00:00+08:00', 'email': None, 'retry_mail': True,
         'desktop_now': datetime.fromisoformat('2026-12-10T' + local + '+08:00')}
        for day, local in [('09', '04:59'), ('09', '04:59'), ('10', '05:00')]]


def test_worker_enables_retrieval_only_with_complete_local_artifacts(tmp_path, monkeypatch):
    monkeypatch.setattr(desktop.sys, 'executable', str(tmp_path/'bin'/'python.exe'))
    monkeypatch.setattr(desktop.sys, 'path', list(desktop.sys.path))
    app = Desktop(desktop.default_profile())
    launch = Mock()
    monkeypatch.setattr(recommendation_worker, 'main', launch)
    app.worker(None)
    assert '--fetch-fulltexts' not in launch.call_args.args[0]
    (tmp_path/'reader-packages').mkdir()
    (tmp_path/'reader-packages'/'.neuroei-ready').touch()
    (tmp_path/'models'/'docling').mkdir(parents=True)
    (tmp_path/'models'/'.neuroei-docling-ready').touch()
    models = app.profile/'models'
    (models/'bge-m3').mkdir(parents=True)
    (models/'bge-m3'/'config.json').touch()
    (models/'.neuroei-bge-ready').touch()
    app.worker(None)
    args = launch.call_args.args[0]
    assert args[args.index('--model-path')+1] == str(models/'bge-m3')
    assert args[args.index('--artifacts-path')+1] == str(tmp_path/'models'/'docling')
    assert '--fetch-fulltexts' in args


@pytest.mark.parametrize('background,existing', [(True, False), (False, False), (False, True), (True, True)])
def test_startup_reuses_instance_or_starts_one_isolated_worker_pair(tmp_path, monkeypatch, background, existing):
    monkeypatch.setattr(desktop.sys, 'platform', 'win32')
    monkeypatch.setattr(os, 'environ', {'FEISHU_APP_SECRET': 'inherited', 'NEUROEI_COOKIE_SECURE': '1'})
    monkeypatch.setattr(desktop.desktop_models, 'protect_secret', lambda _: 'fake')
    monkeypatch.setattr(desktop.desktop_models, 'unprotect_secret', lambda _: 'fixture')
    monkeypatch.setattr(Desktop, 'existing_instance', lambda _: existing)
    opened = Mock()
    monkeypatch.setattr(Desktop, 'open_browser', opened)
    threads = Mock()
    monkeypatch.setattr(desktop.threading, 'Thread', threads)
    server = MagicMock()
    server.serve_forever.side_effect = KeyboardInterrupt()
    monkeypatch.setattr(desktop, 'make_server', lambda *a, **kw: server)
    desktop.main(['--profile', str(tmp_path)] + ['--background'] * background)
    assert opened.call_count == int(not background)
    if existing:
        assert not threads.called and not server.serve_forever.called
        return
    assert 'FEISHU_APP_SECRET' not in os.environ and os.environ['NEUROEI_FEISHU_TOKEN_KEY'] == 'fixture'
    assert os.environ['NEUROEI_BIND'] == '127.0.0.1'
    assert [c.kwargs['name'] for c in threads.call_args_list] == ['research-worker', 'daily-scheduler']
    assert threads.return_value.start.call_count == 2
    assert all(c.kwargs['args'][0].is_set() for c in threads.call_args_list)


def test_busy_port_cannot_start_another_worker_or_open_a_grant(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(desktop.sys, 'platform', 'win32')
    opener = Mock()
    opener.open.side_effect = OSError('local listener unavailable')
    monkeypatch.setattr(desktop, 'build_opener', lambda *_: opener)
    monkeypatch.setattr(desktop, 'make_server', Mock(side_effect=OSError('port occupied')))
    with pytest.raises(SystemExit) as failure:
        desktop.main(['--profile', str(tmp_path)])
    assert failure.value.code == 2 and str(desktop.PORT) in capsys.readouterr().err
    assert not Desktop(tmp_path).open_file.exists()
