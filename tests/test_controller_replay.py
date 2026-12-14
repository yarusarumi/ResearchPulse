"""Linux controller argument, deployment and child boundaries replayed without a worker process."""
import json
from types import SimpleNamespace

import pytest

from neuroei import controller


@pytest.fixture
def settings():
    return {'controller_id': 'neuroei-server', 'project': 'lab', 'source_commit': '123abcdff',
                'controller_release': 'release-123abcd', 'reader_release': 'reader-v2', 'read_limit': 2}


@pytest.mark.parametrize('override', [
    {'bad': False}, {'controller_id': 'other'}, {'project': 'a/b'}, {'project': '--weekly'},
    {'source_commit': 'invalid'}, {'controller_release': '../123abcd'}, {'controller_release': 'abcd'},
    {'reader_release': ''}, {'reader_release': '--activate'}, {'read_limit': True}, {'read_limit': 6},
    {'publication_mode': 'publish'}, {'feishu_generated_upload_enabled': 0},
])
def test_invalid_controller_settings_never_reach_worker(settings, override):
    with pytest.raises(ValueError):
        controller.validate_settings(settings | override)


def test_plan_reads_windows_export_without_launching_or_exposing_environment(tmp_path, settings, monkeypatch, capsys):
    path = tmp_path / 'settings.json'
    monkeypatch.setenv('PREFECT_API_KEY', 'offline-secret')
    monkeypatch.setattr(controller, '_run', lambda *args: pytest.fail('unexpected launch'))
    args = ['--settings', str(path)]
    for value in (None, '{', '[]', '{}'):
        if value is not None:
            path.write_text(value, encoding='utf8')
        assert controller.main(args) == 2
        assert capsys.readouterr().err.startswith('controller:')
    path.write_text(json.dumps(settings), encoding='utf-8-sig')
    assert controller.main(args) == 0
    out = capsys.readouterr().out
    plan = json.loads(out)
    assert 'offline-secret' not in out and not plan['activate'] and not plan['active']
    assert plan['command'][3] == 'plan' and '--activate' not in plan['command']
    for extra in (['--activate'], ['serve', '--weekly']):
        assert controller.main(args + extra) == 2
        assert 'only valid' in capsys.readouterr().err


def test_deployment_is_checked_before_a_foreground_worker_is_started(settings, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(controller, 'ROOT', tmp_path)
    monkeypatch.setattr(controller, 'PLATFORM', 'win32')
    monkeypatch.setenv('PREFECT_API_KEY', 'offline-secret')
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '7')
    executed = []

    def child(command, *, cwd, env, check):
        assert not check and 'PREFECT_API_KEY' not in env and not env['CUDA_VISIBLE_DEVICES']
        assert env['NEUROEI_READER_BACKEND'] == 'server-local' and env['PREFECT_API_URL'] == controller.API_URL
        assert env['NEUROEI_CODE_REVISION'] == settings['source_commit']
        assert cwd == str(release) and env['PYTHONPATH'] == str(release/'src')
        executed.append(command)
        return SimpleNamespace(returncode=17)

    monkeypatch.setattr(controller.subprocess, 'run', child)
    path = tmp_path/'settings.json'
    path.write_text(json.dumps(settings), encoding='utf8')
    args = ['--settings', str(path)]
    release = tmp_path/'releases'/settings['controller_release']
    assert controller.main(args + ['once']) == 2 and 'Linux' in capsys.readouterr().err
    monkeypatch.setattr(controller, 'PLATFORM', 'linux')
    for item, error in [(release/'config.toml', 'config.toml'),
                        (release/'scripts'/'prefect_worker.py', 'prefect_worker.py'),
                        (tmp_path/'.orchestration-venv'/'bin'/'python', 'interpreter')]:
        assert controller.main(args + ['once']) == 2 and error in capsys.readouterr().err
        item.parent.mkdir(exist_ok=True, parents=True)
        item.touch()
    assert controller.main(args + ['once']) == 2 and 'reader' in capsys.readouterr().err
    assert not executed
    (tmp_path/'releases'/settings['reader_release']).mkdir()
    for extra in (['once', '--weekly'], ['serve', '--activate']):
        assert controller.main(args + extra) == 17
        assert executed[-1][3:] == [extra[0], '--config', str(release/'config.toml'), '--project', 'lab',
                                   '--reader-release', 'reader-v2', '--read-limit', '2', extra[1]]
    assert len(executed) == 2
