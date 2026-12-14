"""Local command boundaries with temporary projects and no model or remote dispatch."""
import json
from contextlib import closing
from functools import partial
from types import SimpleNamespace

import httpx
import pytest

from neuroei import cli, html_reader, server_entry, workflow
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


def test_collect_retains_failed_and_empty_sources_and_ranks_only_latest_version(saved, monkeypatch, capsys):
    def respond(request):
        if request.url.host == 'eutils.ncbi.nlm.nih.gov':
            return httpx.Response(200, json={'esearchresult': {'count': '0', 'idlist': []}})
        if request.url.host == 'api.biorxiv.org':
            return httpx.Response(200, json={'messages': [{'status': 'error'}]})
        assert request.url.host == 'export.arxiv.org'
        entries = ''.join(f'<entry><id>https://arxiv.org/abs/2610.90001v{v}</id>'
                          '<title>Maze</title><published>2026-10-01</published></entry>' for v in (2, 10, 3))
        return httpx.Response(200, text=f'<feed xmlns="http://www.w3.org/2005/Atom">{entries}</feed>')

    monkeypatch.setattr(cli, 'Sources', partial(cli.Sources, transport=httpx.MockTransport(respond)))
    monkeypatch.setattr(cli, 'FlashClient', lambda *_: SimpleNamespace(calls=0, close=lambda: None))
    command('collect', '--project', 'lab', '--query', 'maze', '--since', '2026-10-01', '--until', '2026-11-05')
    pool, = [r for r in saved.list('pool') if r['pool_id'] != 'pool']
    assert [(s['source'], s['status']) for s in pool['sources']] == [
        ('arxiv', 'ok'), ('biorxiv', 'failed'), ('pubmed', 'empty')]
    assert len(saved.list('source_result')) == 3
    assert {p['version'] for p in pool['papers']} == {'v2', 'v3', 'v10'}
    capsys.readouterr()
    ranked = []
    monkeypatch.setattr(cli, 'recommend', lambda client, profile, papers, limit: ranked.extend(papers) or [])
    command('recommend', '--project', 'lab', '--pool', pool['pool_id'], '--preview')
    result = json.loads(capsys.readouterr().out)
    assert [paper.version for paper in ranked] == ['v10']
    assert result['profile_version'] == 'preview' and saved.get('ranking', result['run_id']) == result


@pytest.fixture
def paper():
    return {'paper_id': 'arxiv:2610.90001', 'version': 'v2', 'title': 'Maze', 'published': '2026-10-01',
            'sources': ['arxiv'], 'url': 'https://arxiv.org/abs/2610.90001v2'}


@pytest.mark.parametrize('encoding', ['utf-8', 'utf-8-sig'])
def test_local_imports_reach_authorization_and_evidence_checks(saved, tmp_path, monkeypatch, paper, encoding):
    monkeypatch.setattr(cli, 'FlashClient', lambda *_: SimpleNamespace(calls=0, close=lambda: None))
    path = tmp_path / '导出.json'
    path.write_text(json.dumps({'blocks': [{'document_id': 'unapproved'}]}), encoding=encoding)
    with pytest.raises(ValueError, match='outside allowlist'):
        command('project', 'import', '--project', 'lab', '--file', str(path))
    path.write_text(json.dumps({'paper': paper, 'evidence': []}), encoding=encoding)
    with pytest.raises(ValueError, match='Full-text evidence'):
        command('analyze', '--project', 'lab', '--evidence', str(path))
    assert not saved.list('analysis') and len(saved.list('profile')) == 2


def test_fetch_evidence_checks_project_version_and_overwrite_before_download(saved, tmp_path, monkeypatch, capsys, paper):
    target = tmp_path / '证据.json'
    saved.put('pool', 'pool', {**saved.get('pool', 'pool'), 'papers': [paper]})
    paths = []

    def respond(request):
        paths.append(request.url.path)
        body = ''.join(f'<div class="ltx_para" id="p{i}">测试段落 {i}</div>' for i in range(10))
        return httpx.Response(200, text=body, headers={'content-type': 'text/html'})

    monkeypatch.setattr(html_reader, 'fetch_arxiv_html',
                        partial(html_reader.fetch_arxiv_html, transport=httpx.MockTransport(respond)))
    flags = ('fetch-evidence', '--pool', 'pool', '--paper', paper['paper_id'], '--output', str(target))
    with pytest.raises(ValueError, match='another project'):
        command(*flags, '--project', 'other', '--version', 'v2')
    with pytest.raises(ValueError, match='Exactly one'):
        command(*flags, '--project', 'lab', '--version', 'v1')
    assert not target.exists() and not paths
    command(*flags, '--project', 'lab', '--version', 'v2')
    summary = json.loads(capsys.readouterr().out)
    raw = target.read_text(encoding='utf-8')
    assert summary['model_calls'] == 0 and summary['evidence_blocks'] == len(json.loads(raw)['evidence']) == 10
    assert '测试段落 9' in raw and '测试段落' not in str(summary)
    with pytest.raises(ValueError, match='already exists'):
        command(*flags, '--project', 'lab', '--version', 'v2')
    assert target.read_text(encoding='utf-8') == raw and paths == ['/html/2610.90001v2']


def test_workflow_only_starts_weekly_after_a_usable_daily_result(saved, monkeypatch, capsys):
    calls = []

    def daily(config, project, day, **kwargs):
        calls.append('daily')
        return {'status': status, 'synthesis': 'internal', 'recommendations': ['internal']}

    def weekly(config, project, day):
        calls.append('weekly')
        return {'report_id': 'week', 'path': 'week.md', 'llm_requests': 0}

    monkeypatch.setattr(workflow, 'run_daily', daily)
    monkeypatch.setattr(workflow, 'run_weekly', weekly)
    flags = ('workflow', '--project', 'lab', '--date', '2026-11-05', '--weekly')
    with pytest.raises(ValueError, match='Experimental'):
        command(*flags, '--ranking-strategy', 'paperflow-experimental')
    assert not calls
    status = 'failed'
    with pytest.raises(ValueError, match='resume'):
        command(*flags)
    assert json.loads(capsys.readouterr().out) == {'status': 'failed'}
    status = 'awaiting_remote_read'
    command(*flags)
    assert json.loads(capsys.readouterr().out) == {'status': 'awaiting_remote_read'}
    status = 'partial'
    command(*flags)
    output = capsys.readouterr().out
    assert 'internal' not in output and '"weekly_report_id": "week"' in output
    assert calls == ['daily', 'daily', 'daily', 'weekly']
