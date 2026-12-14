"""Verify the desktop Codex transport without logging in or using model credits."""
import json
import subprocess
import sys
from io import StringIO
from unittest.mock import MagicMock

import pytest

from neuroei import desktop_codex


@pytest.mark.process
def test_catalog_reads_active_account_and_all_visible_model_pages(tmp_path, monkeypatch):
    runner = tmp_path / 'codex.exe'
    runner.touch()
    fake = tmp_path / 'app_server.py'
    fake.write_text(
        """
import json, sys

def reply(request, result):
    print(json.dumps({'id': request['id'], 'result': result}), flush=True)

for line in sys.stdin:
    request = json.loads(line)
    method = request['method']
    params = request.get('params', {})
    if method == 'initialize':
        assert params['clientInfo']['name'] == 'neuroei-desktop'
        reply(request, {'userAgent': 'fixture'})
    elif method == 'initialized':
        assert 'id' not in request
    elif method == 'account/read':
        assert not params['refreshToken']
        reply(request, {'account': {'type': 'chatgpt', 'email': 'fixture@example.test',
                                    'credential': 'never-forward-this'}})
    elif method == 'model/list':
        assert params['includeHidden'] is False
        if 'cursor' not in params:
            data = [{'id': 'sku', 'model': 'example-main', 'displayName': 'Example',
                     'isDefault': True, 'inputModalities': ['text', 'image'],
                     'serviceTiers': [{'id': 'priority'}],
                     'supportedReasoningEfforts': [{'reasoningEffort': 'medium'},
                                                   {'reasoningEffort': 'xhigh'}],
                     'defaultReasoningEffort': 'xhigh'}]
            reply(request, {'data': data, 'nextCursor': 'page-2'})
        else:
            assert params['cursor'] == 'page-2'
            data = [{'model': 'example-secondary', 'inputModalities': ['text']},
                    {'model': 'unavailable', 'hidden': True},
                    {'model': 'audio-only', 'inputModalities': ['audio']},
                    {'model': '--option'}]
            reply(request, {'data': data, 'nextCursor': None})
    elif method == 'account/rateLimits/read':
        reply(request, {'accountId': 'never-forward-this', 'rateLimitsByLimitId': {
            'codex': {'primary': {'windowDurationMins': 300, 'usedPercent': 20, 'resetsAt': 1795100000},
                      'secondary': {'windowDurationMins': 10080, 'usedPercent': 37.5}}}})
""",
        encoding='utf-8',
    )
    launch = subprocess.Popen

    def fake_server(command, **kwargs):
        assert command[:4] == [str(runner), 'app-server', '--listen', 'stdio://']
        return launch([sys.executable, '-u', str(fake)], **kwargs)

    monkeypatch.setattr(desktop_codex.subprocess, 'Popen', fake_server)
    result = desktop_codex.catalog(runner)
    assert result['installed'] and result['signed_in']
    assert result['models'] == [
        {'id': 'example-main', 'label': 'Example', 'efforts': ['medium', 'xhigh'],
         'default_effort': 'xhigh', 'is_default': True, 'supports_images': True, 'supports_fast': True},
        {'id': 'example-secondary', 'label': 'example-secondary', 'efforts': [],
         'default_effort': None, 'is_default': False, 'supports_images': False, 'supports_fast': False},
    ]
    assert result['account_label'] == 'fixture@example.test'
    assert result['quota'] == {'five_hour': {'remaining_percent': 80, 'resets_at': 1795100000},
                               'weekly': {'remaining_percent': 62.5, 'resets_at': None}}
    assert 'never-forward-this' not in str(result)
    missing = desktop_codex.catalog(None)
    assert missing['models'] == [] and not missing['installed']


def test_browser_login_starts_only_one_official_subprocess(tmp_path, monkeypatch):
    runner = tmp_path / 'codex.exe'
    runner.touch()
    calls = []

    class Login:
        def poll(self):
            return None

        def wait(self, timeout):
            assert timeout == desktop_codex._LOGIN_TIMEOUT

    def start(command, **kwargs):
        calls.append((command, kwargs))
        return Login()

    monkeypatch.setenv('DEEPSEEK_API_KEY', 'private-api-key')
    monkeypatch.setattr(desktop_codex, '_login_process', None)
    monkeypatch.setattr(desktop_codex.subprocess, 'Popen', start)
    assert not desktop_codex.start_login(None)['started']
    assert desktop_codex.start_login(runner)['started']
    assert not desktop_codex.start_login(runner)['started']
    (command, options), = calls
    assert command == [str(runner), 'login']
    assert options['stdin'] == options['stdout'] == options['stderr'] == subprocess.DEVNULL
    assert 'DEEPSEEK_API_KEY' not in options['env']


@pytest.fixture
def app_server(tmp_path, monkeypatch):
    runner = tmp_path / 'codex.exe'
    runner.touch()
    process = MagicMock()
    process.__enter__.return_value = process
    process.poll.return_value = None
    monkeypatch.setattr(desktop_codex, 'runner_environment', dict)
    monkeypatch.setattr(desktop_codex.subprocess, 'Popen', lambda *a, **kw: process)
    monkeypatch.setattr('neuroei.codex_model_client.codex_login_ready', lambda _: False)

    def replay(*responses):
        process.stdin = StringIO()
        process.stdout = ['invalid', '[]', '{"method":"update"}'] + [
            json.dumps({'id': index, 'result': result}) for index, result in enumerate(responses, 1)]
        state = desktop_codex.catalog(runner)
        requests = [json.loads(line) for line in process.stdin.getvalue().splitlines()]
        return state, [row['method'] for row in requests]

    return replay


def test_catalog_keeps_valid_models_and_quota_despite_malformed_optional_fields(app_server):
    account = {'type': 'chatgpt', 'displayName': '  Lab  ', 'email': 'private@example.test'}
    models = [{'id': 'main', 'serviceTiers': True, 'supportedReasoningEfforts': 7,
               'additionalSpeedTiers': 'not-fast'},
              {'id': 'text', 'inputModalities': ['text'], 'additionalSpeedTiers': ['fast'],
               'supportedReasoningEfforts': [{'reasoningEffort': 'low'}] * 2,
               'defaultReasoningEffort': 'unsupported'}, {'id': 'hidden', 'hidden': True}]
    state, _ = app_server({}, {'account': account}, {'data': models}, {'rateLimits': {
        'primary': {'windowDurationMins': [], 'usedPercent': 99},
        'secondary': {'windowDurationMins': 10080, 'usedPercent': 40.5, 'resetsAt': -1}}})
    assert state['account_label'] == 'Lab' and 'private' not in str(state)
    main, text = state['models']
    assert not main['supports_fast'] and main['efforts'] == []
    assert text['supports_fast'] and text['default_effort'] == 'low' and text['efforts'] == ['low']
    assert state['quota'] == {'weekly': {'remaining_percent': 59.5, 'resets_at': None}}


def test_catalog_breaks_cursor_cycles_before_losing_quota_and_valid_pages(app_server):
    pages = [{'nextCursor': cursor, 'data': [{'id': cursor}]} for cursor in ('alpha', 'beta', 'alpha')]
    state, methods = app_server({}, {'account': {'type': 'chatgpt'}}, *pages, {'rateLimits': {
        'primary': {'windowDurationMins': 300, 'usedPercent': 100}}})
    assert methods.count('model/list') == 3 and methods[-1] == 'account/rateLimits/read'
    assert [row['id'] for row in state['models']] == ['alpha', 'beta']
    assert state['quota']['five_hour']['remaining_percent'] == 0
    assert state['models_incomplete'] and '部分' in state['message']


def test_quota_error_keeps_models_and_bad_catalog_is_distinct_from_no_models(app_server):
    account = {'account': {'type': 'chatgpt'}}
    state, _ = app_server({}, account, {'data': [{'id': 'ok'}, {'id': 'invalid name'}]}, None)
    assert [row['id'] for row in state['models']] == ['ok'] and state['quota'] == {}
    assert not state.get('models_incomplete')
    broken, _ = app_server({}, account, {'data': {}}, {})
    empty, _ = app_server({}, account, {'data': []}, {})
    assert broken['models_incomplete'] and '重试' in broken['message']
    assert not empty.get('models_incomplete') and '未返回' in empty['message']


def test_catalog_separates_non_chatgpt_account_from_interrupted_read(app_server, monkeypatch):
    state, methods = app_server({}, {'account': {'type': 'apiKey', 'name': 'private'}})
    assert not state['signed_in'] and not state['account_label'] and methods[-1] == 'account/read'
    unknown, _ = app_server({})
    assert not unknown['signed_in'] and '无法确认' in unknown['message']
    monkeypatch.setattr('neuroei.codex_model_client.codex_login_ready', lambda _: True)
    state, _ = app_server({})
    assert state['signed_in'] and not state['models'] and '重试' in state['message']


def test_login_rejects_directory_and_recovers_from_start_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(desktop_codex, '_login_process', None)
    monkeypatch.setattr(desktop_codex, 'runner_environment', dict)
    launch = MagicMock(side_effect=OSError('private path'))
    monkeypatch.setattr(desktop_codex.subprocess, 'Popen', launch)
    assert not desktop_codex.catalog(tmp_path)['installed']
    assert not desktop_codex.start_login(tmp_path)['started']
    launch.assert_not_called()
    runner = tmp_path / 'codex.exe'
    runner.touch()
    result = desktop_codex.start_login(runner)
    assert not result['started'] and 'private' not in result['message']
    launch.assert_called_once()


def test_login_timeout_stops_only_the_stalled_signin():
    process = MagicMock()
    process.poll.return_value = None
    process.wait.side_effect = [subprocess.TimeoutExpired('login', desktop_codex._LOGIN_TIMEOUT),
                                subprocess.TimeoutExpired('login', 3), -1]
    desktop_codex._watch_login(process)
    process.terminate.assert_called_once()
    process.kill.assert_called_once()
    assert process.wait.call_count == 3
