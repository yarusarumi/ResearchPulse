"""Local command boundaries with temporary projects and no model or remote dispatch."""
import base64
import json
from contextlib import closing
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock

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
    for invalid in (['--project', '../lab'], ['--date', '20250120'], ['--interest-mapping', 'lab/v2'],
                    ['--date', '2025-02-29'], ['--read-limit', '0'], ['--mode', 'run'],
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



@pytest.mark.parametrize('flags, pointer, mismatch', [
    ([], 'active_profile', {'project_id': 'elsewhere'}),
    (['--preview'], 'latest_profile', {'version': 'stale'}),
])
def test_stale_profile_pointer_cannot_show_another_project_or_version(saved, flags, pointer, mismatch, capsys):
    key = saved.get(pointer, 'lab')['key']
    saved.put('profile', key, {**saved.get('profile', key), **mismatch})
    with pytest.raises(ValueError, match='profile'):
        command('project', 'show', '--project', 'lab', *flags)
    assert not capsys.readouterr().out


def test_project_import_reuses_cached_preview_only_and_keeps_approval(saved, tmp_path, capsys, monkeypatch):
    from model_samples import replay_client

    requests = []

    def extract(system, payload):
        assert system.startswith('项目理解')
        block, = payload['blocks']
        requests.append(block['text'])
        return {'facts': [{'id': 'q', 'text': block['text'], 'kind': 'question',
                          'source_blocks': [block['block_id']]}], 'unresolved': []}

    monkeypatch.setattr(cli, 'FlashClient', lambda *_: replay_client(saved, extract, calls=1))
    source = tmp_path/'note.md'

    def load(text):
        source.write_text(text, encoding='utf-8-sig')
        command('project', 'import-md', '--project', 'lab', '--file', str(source))
        output = json.loads(capsys.readouterr().out)
        assert output['questions'] == 1
        return output['version']

    first = load('如何测量速度？')
    command('project', 'approve', '--project', 'lab', '--version', first, '--reviewer', 'reader')
    assert json.loads(capsys.readouterr().out)['approved'] == first
    second = load('如何比较精度？')
    command('project', 'changes', '--project', 'lab')
    diff = json.loads(capsys.readouterr().out)
    assert diff['from_version'] == first and diff['to_version'] == second and diff['requires_approval']
    assert load('如何测量速度？') == first and len(requests) == 2
    command('project', 'show', '--project', 'lab', '--preview')
    assert json.loads(capsys.readouterr().out)['version'] == first
    assert saved.get('active_profile', 'lab')['key'] == 'lab:'+first


def test_empty_or_ambiguous_import_is_rejected_before_model_dispatch(saved, tmp_path, monkeypatch):
    block = {'block_id': 'b1', 'document_id': 'paper', 'revision': 'v1', 'text': '问题'}
    config = Config(feishu={'allowed_document_ids': ['paper']})
    path = tmp_path/'export.json'
    monkeypatch.setattr(cli, 'FlashClient', lambda *_: SimpleNamespace(calls=0, close=lambda: None,
                        structured=lambda *args: pytest.fail('No source identity for an extraction')))
    for blocks in ([], [block, block]):
        path.write_text(json.dumps({'blocks': blocks}), encoding='utf8')
        args = cli.parser().parse_args(['project', 'import', '--project', 'lab', '--file', str(path)])
        with pytest.raises(ValueError, match='block'):
            cli.run(args, config)
    assert not saved.list('profile_chunk')


def test_account_prompt_reset_revokes_session_and_supports_explicit_project_access(saved, monkeypatch, capsys):
    import getpass

    from neuroei import accounts

    passwords = iter(['first', 'different', 'sample-password', 'sample-password'])
    monkeypatch.setattr(getpass, 'getpass', lambda _: next(passwords))
    create = ('user', 'create', '--username', 'reader', '--name', 'Reader')
    with pytest.raises(ValueError, match='一致'):
        command(*create)
    command(*create)
    member = json.loads(capsys.readouterr().out)
    account = accounts.authenticate(saved, 'reader', 'sample-password')
    assert member['user_id'] == account['user_id']
    accounts.create_session(saved, account)
    command('user', 'password', '--username', 'reader', '--password', 'changed-password')
    assert 'password' not in capsys.readouterr().out and not saved.list('session')
    assert accounts.authenticate(saved, 'reader', 'changed-password')['user_id'] == account['user_id']
    for extra, expected in [([], {'lab'}), (['--revoke'], set())]:
        command('user', 'access', '--username', 'reader', '--project', 'lab', *extra)
        assert accounts.projects_for(saved, account) == expected
        assert json.loads(capsys.readouterr().out)['granted'] == bool(expected)


def test_direction_and_media_round_trip_preserves_owner_and_reader_scope(saved, tmp_path, monkeypatch, capsys):
    from neuroei import media

    monkeypatch.setattr(cli, 'FlashClient', lambda *_: pytest.fail('No paid model required'))
    path = tmp_path/'input.json'
    path.write_text(json.dumps({'user_id': 'reader', 'title': '跟踪', 'enabled': False}), encoding='utf-8-sig')
    command('direction', 'save', '--file', str(path))
    did = json.loads(capsys.readouterr().out)['direction_id']
    command('direction', 'list', '--user', 'reader')
    assert json.loads(capsys.readouterr().out)['directions'][0]['direction_id'] == did
    scope = ('--user', 'reader', '--direction', did)
    url = 'https://mp.weixin.qq.com/s/demo'
    post = {'user_id': 'reader', 'direction_id': did, 'platform': 'wechat', 'kind': 'article', 'title': '视频跟踪',
                'url': url, 'content_scope': 'article_text', 'text': '公开示例'}
    path.write_text(json.dumps(post), encoding='utf-8-sig')
    command('media', 'import', '--file', str(path))
    original = json.loads(capsys.readouterr().out)
    command('media', 'list', *scope)
    assert json.loads(capsys.readouterr().out)['items'][0]['item_id'] == original['item_id']
    command('media', 'report', *scope)
    assert '公开示例' in capsys.readouterr().out
    command('media', 'links', *scope)
    assert '没有可对照的候选池' in capsys.readouterr().out
    monkeypatch.setattr(media, 'collect_media_article', lambda store, params: params)
    monkeypatch.setattr(media, 'collect_media_channel', lambda store, params: params)
    for action, flag, key, value in [('collect-wechat', '--url', 'url', url),
                                     ('collect-youtube', '--channel', 'channel_id', 'channel')]:
        command('media', action, *scope, flag, value)
        assert json.loads(capsys.readouterr().out) == {'user_id': 'reader', 'direction_id': did, key: value}


@pytest.mark.parametrize('period', ['daily', 'weekly'])
def test_direction_commands_surface_stopped_state_without_raw_model_payload(saved, monkeypatch, capsys, period):
    from neuroei import direction_weekly, direction_workflow

    def halted(config, user, direction, *dates, **kwargs):
        assert user == 'reader' and direction == 'direction'
        if period == 'weekly':
            assert not kwargs['allow_model'] and dates == ('2026-11-08',)
        else:
            assert kwargs['pool_id'] == 'pool' and kwargs['read_limit'] == 0
        return {'status': 'cancelled', 'synthesis': 'private-response'}

    monkeypatch.setattr(direction_workflow, 'run_direction_daily', halted)
    monkeypatch.setattr(direction_weekly, 'run_direction_weekly', halted)
    extra = ['--pool', 'pool', '--read-limit', '0'] if period == 'daily' else ['--until', '2026-11-08', '--reuse-only']
    with pytest.raises(ValueError, match='stopped'):
        command('direction', period, '--user', 'reader', '--id', 'direction', *extra)
    result = json.loads(capsys.readouterr().out)
    assert result['status'] == 'cancelled' and 'synthesis' not in result


def test_audit_checks_project_version_and_uses_no_client(saved, monkeypatch, capsys, paper):
    monkeypatch.setattr(cli, 'FlashClient', lambda *_: pytest.fail('audit must not use a model'))
    saved.put('analysis', 'example', {'verification_method': workflow.CACHED_ANALYSIS_METHOD,
              'profile_version': 'approved', 'paper_version': paper['version'], 'paper_id': paper['paper_id'],
              'accepted_claims': [], 'evidence': []})
    flags = ('audit-analysis', '--project', 'lab', '--analysis', 'example')
    with pytest.raises(ValueError, match='absent'):
        command(*flags)
    saved.put('pool', 'pool', {**saved.get('pool', 'pool'), 'papers': [paper]})
    command(*flags)
    output = json.loads(capsys.readouterr().out)
    assert output['analysis_id'] == 'example' and output['semantic_acceptance'] is False
    key = 'lab:approved'
    saved.put('profile', key, {**saved.get('profile', key), 'version': 'newer'})
    command(*flags)
    assert json.loads(capsys.readouterr().out)['issues'][0]['code'] == 'analysis_profile_version_mismatch'
    saved.put('profile', key, {**saved.get('profile', key), 'project_id': 'other'})
    with pytest.raises(ValueError, match='profile'):
        command(*flags)


def test_entrypoint_reports_sanitized_failure(saved, monkeypatch, capsys):
    import sys

    monkeypatch.setattr(cli, 'load_config', lambda *_: Config())
    monkeypatch.setattr(sys, 'argv', ['cli', 'serve', '--port', '8123'])

    def failed(_config, port):
        assert port == 8123
        raise OSError('private-body')

    monkeypatch.setattr('neuroei.portal.serve', failed)
    with pytest.raises(SystemExit) as stopped:
        cli.main()
    result = json.loads(capsys.readouterr().out)
    assert stopped.value.code == 1 and result['error_type'] == 'OSError'
    assert 'private-body' not in str(result)



def test_commands_require_exact_pool_identity_before_download_or_ranking(saved, paper, tmp_path, monkeypatch):
    saved.put('pool', 'pool', {**saved.get('pool', 'pool'), 'pool_id': 'another', 'papers': [paper]})
    monkeypatch.setattr(cli, 'FlashClient', lambda *_: SimpleNamespace(calls=0, close=lambda: None))
    monkeypatch.setattr(cli, 'recommend', lambda *args: pytest.fail('Mismatched pool sent to ranking'))
    monkeypatch.setattr(html_reader, 'fetch_arxiv_html', lambda *_: pytest.fail('Unexpected download'))
    flags = ('--pool', 'pool', '--project', 'lab')
    for command_args in [('recommend',), ('fetch-evidence', '--paper', paper['paper_id'], '--version', 'v2',
                                           '--output', str(tmp_path/'unused.json'))]:
        with pytest.raises(ValueError, match='pool'):
            command(*command_args, *flags)


def test_evidence_and_supplement_exports_keep_text_out_of_terminal(saved, paper, tmp_path, capsys, monkeypatch):
    from neuroei import pmc_reader, supplement_materials

    paper.update(paper_id='pmid:11', version='1', sources=['pubmed'])
    saved.put('pool', 'pool', {**saved.get('pool', 'pool'), 'papers': [paper]})
    payload = {'paper': paper, 'evidence': [{'text': 'example-body'}], 'url': 'https://example.invalid/1',
                   'section_context': {'private': 'example-context'}}
    path = tmp_path/'source.json'
    monkeypatch.setattr(pmc_reader, 'fetch_pmc_xml', lambda _: payload)
    command('fetch-evidence', '--pool', 'pool', '--project', 'lab', '--output', str(path),
            '--paper', 'pmid:11', '--version', '1')
    assert json.loads(path.read_text('utf8')) == payload
    assert 'example-body' not in capsys.readouterr().out

    def fetch(data, target, *, max_files, max_pages):
        assert data == payload and target == tmp_path and (max_files, max_pages) == (2, 3)
        return {'status': 'parsed_text', 'section_context': data['section_context'], 'evidence': data['evidence']}

    monkeypatch.setattr(supplement_materials, 'acquire_supplement_text', fetch)
    command('fetch-supplements', '--output-dir', str(tmp_path), '--evidence', str(path),
            '--max-files', '2', '--max-pages', '3')
    assert json.loads(capsys.readouterr().out) == {'status': 'parsed_text', 'model_calls': 0, 'evidence_blocks': 1}


def test_smoke_checks_identity_and_records_validation_error(saved, capsys, monkeypatch):
    replies = iter(['wrong', 'public-smoke-001'])

    def respond(client, prompt, *, system, **options):
        assert 'public-smoke-001' in prompt and system.startswith('兼容性样例') and options['json_mode']
        client.calls += 1
        return json.dumps({'ok': True, 'evidence_id': next(replies)})

    monkeypatch.setattr(cli.FlashClient, 'complete', respond)
    with pytest.raises(ValueError, match='incorrect'):
        command('model-smoke')
    command('model-smoke')
    result = json.loads(capsys.readouterr().out)
    assert result['structured_response']['evidence_id'] == 'public-smoke-001'
    assert sorted((row['status'], row['llm_requests']) for row in saved.list('run')) == [('completed', 1), ('failed', 1)]


def test_explicit_feedback_does_not_change_the_profile_or_contact_a_model(saved, monkeypatch, capsys):
    monkeypatch.setattr(cli.FlashClient, 'complete', lambda *a, **kw: pytest.fail('Feedback is not a model input'))
    flags = ('--project', 'lab', '--user', 'reader')
    command('feedback', *flags, '--paper', 'p1', '--action', 'relevant', '--at', '2026-11-08T12:00:00+08:00')
    assert not json.loads(capsys.readouterr().out)['learning_enabled']
    command('feedback-view', *flags, '--before', '2026-11-08T04:01:00Z')
    assert json.loads(capsys.readouterr().out)['positive_paper_ids'] == ['p1']
    assert saved.get('active_profile', 'lab')['key'] == 'lab:approved'
    with pytest.raises(ValueError, match='prohibits'):
        command('publish')


def test_authorized_sync_dispatch_and_updates_reject_unknown_nodes(saved, monkeypatch, capsys):
    from model_samples import replay_client

    config = Config(feishu={'allowed_document_ids': ['doc'], 'allowed_wiki_tokens': ['node']})
    paths = []

    def snapshot(adapter, document_id, headers):
        assert headers == {'Authorization': 'offline'} and document_id == 'doc'
        return {'blocks': [{'document_id': 'doc', 'block_id': 'b1', 'text': '问题', 'revision': '1'}], 'unread_items': []}

    def node(adapter, path, headers, **kwargs):
        paths.append(path)
        assert kwargs['params']['token'] == 'node'
        return {'node': {'node_token': 'node', 'obj_type': 'docx', 'obj_token': 'doc'}}

    def extract(system, payload):
        assert system.startswith('项目理解') and payload['blocks'][0]['block_id'] == 'b1'
        return {'facts': [{'id': 'q', 'kind': 'question', 'source_blocks': ['b1'], 'text': '问题'}], 'unresolved': []}

    monkeypatch.setattr(cli, 'FlashClient', lambda *_: replay_client(saved, extract, calls=1))
    monkeypatch.setattr(cli.Feishu, '_authenticate', lambda _: {'Authorization': 'offline'})
    monkeypatch.setattr(cli.Feishu, '_read_document', snapshot)
    monkeypatch.setattr(cli.Feishu, '_get', node)
    for source in ('doc', 'node'):
        cli.run(cli.parser().parse_args(['project', 'sync', '--project', 'lab', '--document', source]), config)
        assert json.loads(capsys.readouterr().out)['approval'] == 'pending'
    assert paths == ['/wiki/v2/spaces/get_node']
    saved.put('feishu_snapshot', 'sample', {'wiki_node_token': 'other'})
    with pytest.raises(ValueError, match='allowlist'):
        cli.run(cli.parser().parse_args(['project', 'update-inputs', '--project', 'lab',
                                         '--snapshot-key', 'sample']), config)
    assert sum(r['llm_requests'] for r in saved.list('run')) == 1



def test_first_run_inspection_and_frozen_evaluation_do_not_create_workspace(tmp_path, monkeypatch, capsys):
    from neuroei import evaluation

    root = tmp_path/'unused'
    monkeypatch.setenv('NEUROEI_DATA_DIR', str(root))
    monkeypatch.setenv('DEEPSEEK_API_KEY', 'offline-example')
    command('runs')
    assert json.loads(capsys.readouterr().out) == []
    command('doctor')
    info = json.loads(capsys.readouterr().out)
    assert info['credentials_present']['DEEPSEEK_API_KEY'] and 'offline-example' not in str(info)
    flags = []
    for label in ('review', 'mapping', 'benchmark', 'manifest'):
        path = tmp_path/(label + '.json')
        path.write_text(json.dumps(label), encoding='utf-8-sig')
        flags.extend(['--'+label, str(path)])
    monkeypatch.setattr(evaluation, 'evaluate_benchmark', lambda *items, k: [*items, k])
    command('evaluate-benchmark', *flags, '--profile-version', 'p1', '--k', '3')
    assert json.loads(capsys.readouterr().out) == ['benchmark', 'review', 'manifest', 'mapping', 'p1', 3]
    assert not root.exists()


def test_weekly_cli_returns_only_metadata_and_reuses_explicit_window(saved, monkeypatch, capsys):
    def weekly(config, project, day, *, since, new_version):
        assert project == 'lab' and (since, day) == ('2026-11-01', '2026-11-05') and new_version
        return {'report_id': 'example', 'content': 'private data', 'synthesis': 'example'}

    monkeypatch.setattr(workflow, 'run_weekly', weekly)
    command('weekly', '--project', 'lab', '--since', '2026-11-01', '--until', '2026-11-05', '--new-version')
    assert json.loads(capsys.readouterr().out) == {'report_id': 'example'}


@pytest.mark.parametrize('password', [None, ''])
def test_dispatch_requires_a_configured_secret(monkeypatch, password):
    monkeypatch.setattr(server_entry, 'dispatch', lambda *_: pytest.fail('unexpected dispatch'))
    if password is None:
        monkeypatch.delenv('NEUROEI_SSH_PASSWORD', raising=False)
    else:
        monkeypatch.setenv('NEUROEI_SSH_PASSWORD', password)
    assert server_entry.main([]) == 2


@pytest.mark.parametrize('outcome,expected,error', [
    ('connect', 3, 'SSHConnectionFailed'), ('timeout', 4, 'ObservationTimeout'),
    ('disconnect', 3, 'RemoteObservationFailed'), ('missing_exit', 3, 'RemoteObservationFailed'),
    ('complete', 7, None),
])
def test_server_dispatch_observes_once_and_closes_transport(monkeypatch, capsys, outcome, expected, error):
    client, stdin, channel = Mock(), Mock(), Mock()
    monkeypatch.setattr(server_entry.paramiko, 'SSHClient', lambda: client)
    monkeypatch.setenv('NEUROEI_SSH_PASSWORD', 'fixture-secret')
    client.exec_command.return_value = (stdin, SimpleNamespace(channel=channel), None)
    if outcome == 'connect':
        client.connect.side_effect = OSError('fixture-secret')
    if outcome == 'disconnect':
        stdin.write.side_effect = EOFError('fixture-secret')
    if outcome == 'timeout':
        monkeypatch.setattr(server_entry, 'OBSERVATION_TIMEOUT', 0)
    channel.recv_ready.side_effect = [False, True, True, False]
    channel.recv.side_effect = [b'don', b'e']
    channel.recv_stderr_ready.side_effect = [False, True, False, False]
    channel.recv_stderr.return_value = b'notice'
    channel.exit_status_ready.side_effect = [False, False, True]
    channel.recv_exit_status.return_value = -1 if outcome == 'missing_exit' else 7
    assert server_entry.main(['--mode', 'run', '--project', 'lab', '--weekly']) == expected
    logged = capsys.readouterr()
    assert 'fixture-secret' not in logged.err + logged.out
    client.close.assert_called_once()
    assert client.exec_command.call_count == int(outcome != 'connect')
    if error:
        assert json.loads(logged.err)['error_type'] == error
        return
    assert (logged.out, logged.err) == ('done', 'notice')
    stdin.channel.shutdown_write.assert_called_once()
    packet = stdin.write.call_args.args[0].split('printf %s ')[1].split()[0]
    program = base64.b64decode(packet).decode()
    assert 'fixture-secret' not in program
    assert '"project": "lab"' in program and '"weekly": true' in program


def test_discovery_demo_keeps_synthetic_output_distinct_and_closes_on_invalid_review(tmp_path, monkeypatch, capsys):
    from recommendation_samples import request

    from neuroei import discovery_demo as demo

    source = Mock(wraps=demo.FixtureSource())
    source.close = Mock()
    factory = Mock(return_value=source)
    monkeypatch.setattr(demo, 'DiscoverySources', factory)
    path = tmp_path / 'request.json'
    path.write_text(json.dumps(request()), encoding='utf-8-sig')

    def run(*flags):
        monkeypatch.setattr('sys.argv', ['demo', '--request', str(path), *map(str, flags)])
        demo.main()

    for flags in (('--live',), ('--model-path', tmp_path)):
        with pytest.raises(SystemExit, match='2'):
            run(*flags)
    run()
    output = json.loads(capsys.readouterr().out)
    assert output['audit']['verification_kind'] == 'synthetic_transport_no_model'
    factory.assert_not_called()
    live = ('--live', '--scratch', tmp_path)
    dest = tmp_path / 'out.json'
    run(*live, '--output', dest)
    assert json.loads(dest.read_text('utf-8'))['audit']['verification_kind'] == 'real_public_sources_no_model'
    assert source.coordination_dir == tmp_path
    source.close.assert_called_once()
    with pytest.raises(FileNotFoundError):
        run(*live, '--abstract-review', tmp_path / 'missing.json')
    assert factory.call_count == source.close.call_count
