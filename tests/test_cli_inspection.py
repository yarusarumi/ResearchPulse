"""Local command boundaries with temporary projects and no model or remote dispatch."""
import json
from contextlib import closing
from types import SimpleNamespace

import pytest

from neuroei import cli, server_entry
from neuroei.bootstrap import build_seed_objects
from neuroei.config import Config
from neuroei.store import Store


@pytest.fixture
def saved(tmp_path, monkeypatch):
    monkeypatch.setenv('NEUROEI_DATA_DIR', str(tmp_path))
    with closing(Store(tmp_path)) as store:
        for name, version in [('active_profile', 'approved'), ('latest_profile', 'preview')]:
            key = 'lab:'+version
            store.put('profile', key, {'project_id': 'lab', 'version': version, 'facts': [], 'blocks': []})
            store.put('snapshot', key, {'project_id': 'lab'})
            store.put(name, 'lab', {'key': key})
        store.put('approval', 'lab:approved', {'reviewer': 'researcher', 'at': '2026-11-09T00:00:00Z'})
        store.put('pool', 'pool', {'pool_id': 'pool', 'project_id': 'lab', 'until': '2026-11-05',
                                   'papers': [], 'sources': []})
        yield store


def command(*args):
    cli.run(cli.parser().parse_args(args), Config())


def test_listing_runs_and_showing_a_profile_are_read_only(saved, capsys, monkeypatch):
    for key, started in [('a', '2026-11-05T23:00:00+08:00'), ('b', '2026-11-05T16:00:00+00:00')]:
        saved.put('run', key, {'run_id': key, 'started_at': started, 'status': 'completed'})
    monkeypatch.setattr(cli, 'FlashClient', lambda *_: pytest.fail('Inspection initialized a model client'))
    command('runs', '--limit', '1')
    row, = json.loads(capsys.readouterr().out)
    assert row['run_id'] == 'b'
    for flags, version in [([], 'approved'), (['--preview'], 'preview')]:
        command('project', 'show', '--project', 'lab', *flags)
        assert json.loads(capsys.readouterr().out)['version'] == version
    assert len(saved.list('run')) == 2


@pytest.mark.parametrize('limit', ['0', '-1'])
def test_nonpositive_limit_cannot_return_an_unbounded_history(saved, limit, monkeypatch):
    monkeypatch.setattr(cli, 'FlashClient', lambda *_: SimpleNamespace(calls=0, close=lambda: None))
    with pytest.raises(ValueError, match='limit'):
        command('runs', '--limit', limit)
    assert not saved.list('run')


def test_draft_validates_day_and_pool_before_ranking_and_keeps_failed_trace(saved, tmp_path, monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(cli, 'FlashClient', lambda *_: SimpleNamespace(calls=0, close=lambda: None))
    monkeypatch.setattr(cli, 'recommend', lambda *a: calls.append('rank') or [])
    flags = ('daily', '--project', 'lab', '--pool', 'pool', '--draft', '--date')
    for day in ('2026-11-04', '2026-02-30'):
        with pytest.raises(ValueError):
            command(*flags, day)
    assert not calls and not saved.list('report')
    assert all(row['status'] == 'failed' and not row['llm_requests'] for row in saved.list('run'))
    command(*flags, '2026-11-05')
    result = json.loads(capsys.readouterr().out)
    record = saved.get('report', result['report_id'])
    assert record['profile_version'] == 'approved' and record['status'] == 'draft'
    report, = (tmp_path/'reports').glob('daily-*.md')
    assert str(report) == result['path'] and report.read_text(encoding='utf-8') == record['content']


def test_seed_keeps_preview_separate_and_rejects_mismatched_pool_identity(saved):
    def seed():
        return {(kind, key): row for kind, key, row in build_seed_objects(saved, 'lab', 'pool')}

    result = seed()
    assert result['active_profile', 'lab'] == {'key': 'lab:approved'}
    assert result['latest_profile', 'lab'] == {'key': 'lab:preview'}
    assert ('approval', 'lab:preview') not in result
    saved.put('snapshot', 'lab:preview', {'project_id': 'other'})
    assert ('latest_profile', 'lab') not in seed() and ('profile', 'lab:preview') not in seed()
    saved.put('pool', 'pool', {'project_id': 'lab', 'pool_id': 'another'})
    with pytest.raises(ValueError, match='pool|Pool'):
        seed()


def test_server_plan_checks_combination_without_dispatch(monkeypatch, capsys):
    monkeypatch.setattr(server_entry, 'dispatch', lambda *_: pytest.fail('plan tried dispatch'))
    monkeypatch.delenv('NEUROEI_SSH_PASSWORD', raising=False)
    for extra, expected in [([], 'controlled-run'), (['--new-version'], 'workflow'),
                            (['--ranking-strategy', 'paperflow-experimental', '--interest-mapping', 'lab:v1'], 'workflow')]:
        assert server_entry.main(['plan', '--project', 'lab', '--date', '2024-02-29', *extra]) == 0
        plan = json.loads(capsys.readouterr().out)
        assert plan['task'] == expected and plan['date'] == '2024-02-29'
    for invalid in (['--date', '2025-02-29'], ['--read-limit', '0'], ['--mode', 'run'],
                    ['--ranking-strategy', 'paperflow-experimental'],
                    ['--ranking-strategy', 'paperflow-experimental', '--weekly', '--interest-mapping', 'lab:v1']):
        assert server_entry.main(['plan', *invalid]) == 2
        assert capsys.readouterr().err.startswith('server_entry:')


def test_cli_cannot_disable_the_only_active_administrator(saved, capsys):
    def admin(login):
        command('user', 'create', '--username', login, '--name', login.title(), '--role', 'admin',
                '--password', 'fake-offline-password')
        return json.loads(capsys.readouterr().out)

    first = admin('first')
    with pytest.raises(ValueError, match='管理员'):
        command('user', 'disable', '--username', 'first')
    assert saved.get('account', first['user_id'])['disabled'] is False
    admin('second')
    command('user', 'disable', '--username', 'first')
    capsys.readouterr()
    with pytest.raises(ValueError, match='管理员'):
        command('user', 'disable', '--username', 'second')
    command('user', 'delete', '--username', 'first')
    assert json.loads(capsys.readouterr().out)['deleted']
    command('user', 'list')
    remaining, = json.loads(capsys.readouterr().out)
    assert remaining['username'] == 'second' and not remaining['disabled']


def test_feedback_history_ignores_other_projects_before_validating_rows(saved, capsys):
    saved.put('feedback', 'unrelated', {'project_id': 'other', 'user_id': 'alice', 'action': 'old-format'})
    for action, day in [('relevant', '01'), ('irrelevant', '02'), ('later', '03')]:
        saved.put('feedback', day, {'project_id': 'lab', 'user_id': 'alice', 'paper_id': 'paper',
                                    'occurred_at': '2026-11-'+day+'T10:00:00+08:00', 'action': action})
    command('feedback-view', '--project', 'lab', '--user', 'alice', '--before', '2026-11-03T10:00:00+08:00')
    view = json.loads(capsys.readouterr().out)
    assert view['negative_paper_ids'] == ['paper'] and not view['positive_paper_ids']
    assert view['eligible_event_count'] == 2 and not view['other_channels']['later']
