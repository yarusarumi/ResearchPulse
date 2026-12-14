"""Exercise worker ownership, recovery and finalization against an isolated job store."""
import json
import sys
from contextlib import closing
from datetime import date
from types import SimpleNamespace

import httpx
import pytest
import test_job_lifecycle as lifecycle
from model_samples import replay_client
from recommendation_samples import empty, request, sample_candidate
from test_job_lifecycle import STAMP, delivery, two_papers

from neuroei import recommendation_jobs as jobs
from neuroei import recommendation_worker as worker
from neuroei.contracts import Candidate, RecommendationRequest
from neuroei.recommendation_events import run_event

project = lifecycle.project


@pytest.mark.parametrize('args,match', [
    (['--model-path', '.'], 'model-revision'),
    (['--max-model-calls', '1'], 'reading assets'),
    (['--wechat-sources'], 'web-fallback'),
    (['--model-path', '.', '--model-revision', 'v', '--fetch-fulltexts'], 'artifacts-path'),
    (['--recover-event', 'example'], 'user-id'),
    (['--recover-discovery-event', 'case', '--user-id', 'u'], 'reading assets'),
])
def test_incomplete_entrypoint_options_cannot_mutate_the_queue(project, monkeypatch, args, match, capsys):
    store, _, _ = project
    monkeypatch.setenv('NEUROEI_DESKTOP', '1')
    with pytest.raises(SystemExit) as status:
        worker.main(['--store', str(store.root), '--once', *args])
    assert status.value.code == 2 and match in capsys.readouterr().err
    assert not store.list('recommendation_worker')


def failed_search(store, owner, pid):
    req = delivery(store, owner, pid)
    runs = [{'source': name, 'status': 'failed', 'count': 0, 'query': 'robot control', 'truncated': False,
             'fetched_at': STAMP, 'coverage_complete': False} for name in ('arxiv', 'pubmed_exact', 'codex_web_recovery')]
    audit = {'official_source_plan': None, 'journal_source_plan': None,
             'source_overrides': {'web-fallback': True}, 'custom_venues': []}
    return run_event(store, req, user_id=owner['user_id'], projects=[pid],
                     discover=lambda r: {**empty(r), 'status': 'failed', 'source_runs': runs, 'audit': audit})


def test_explicit_cli_recovery_resumes_original_plan_and_synchronizes_only_its_job(project, monkeypatch, capsys):
    store, owner, pid = project
    event = failed_search(store, owner, pid)
    original = {'action': 'progress', 'user_id': owner['user_id'], 'job_id': 'old', 'status': 'failed',
                'reason': 'source_failed', 'event_id': event['event_id']}
    jobs.persist_job(store, original)
    canceled = {**original, 'job_id': 'canceled', 'status': 'canceled'}
    jobs.persist_job(store, canceled)
    manifest = store.root/'manifest.json'
    manifest.write_text('{}', encoding='utf-8-sig')
    encoder = SimpleNamespace(device='cpu')
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(set_num_threads=lambda _: None))
    monkeypatch.setattr('neuroei.readers.bge_cpu', lambda _: encoder)
    monkeypatch.setattr(worker.ai_backend, 'selected', lambda: 'deepseek')
    monkeypatch.setattr(worker.ai_backend, 'deepseek_key', lambda: 'offline')
    monkeypatch.setenv('DEEPSEEK_API_KEY', 'offline')

    def rediscover(req, sources, **kw):
        assert req['request_id'] == event['input']['request_id']
        assert kw['source_names'] == ('arxiv',)
        assert kw['ranker'].aliases == {} and kw['ranker'].encoder is encoder
        assert kw['web_fallback'].source_scoped
        return empty(req)

    monkeypatch.setattr(worker, 'discover_direction', rediscover)
    worker.main(['--store', str(store.root), '--model-path', str(store.root), '--model-revision', 'v',
                 '--aliases', str(manifest), '--fulltext-manifest', str(manifest), '--journal-sources',
                 '--recover-discovery-event', event['event_id'], '--user-id', owner['user_id'], '--web-fallback'])
    assert json.loads(capsys.readouterr().out)['status'] == 'completed'
    assert store.get('recommendation_job', 'old')['status'] == 'completed'
    assert store.get('recommendation_job', 'canceled') == canceled
    assert store.get('recommendation_discovery_revision', event['event_id']+':0') == event


def test_recovery_rejects_non_owner_before_reader_construction(project):
    store, owner, pid = project
    event = two_papers(store, owner, pid)
    store.put('recommendation_event', event['event_id'], {**event, 'user_id': 'different'})
    for uid in ('missing', owner['user_id']):
        with pytest.raises(PermissionError):
            worker.recover_readings(store, event['event_id'], uid,
                                    reader_factory=lambda job: pytest.fail('unauthorized reader opened'))


def test_recovery_closes_web_when_second_provider_cannot_start(project):
    store, owner, pid = project
    event = failed_search(store, owner, pid)
    task = jobs.enqueue(store, owner, {'action': 'discovery_recovery', 'event_id': event['event_id']})
    closed = []
    web = SimpleNamespace(should_stop=None, close=lambda: closed.append('closed'))

    def cannot_start(job):
        raise OSError('provider unavailable')

    run = worker.execution(store, sources=None, ranker_factory=lambda *args: None, reader_factory=lambda _: None,
                           web_factory=lambda *args: web, source_recovery_factory=cannot_start)
    with pytest.raises(OSError, match='unavailable'):
        run(task, owner)
    assert closed == ['closed']
    assert store.get('recommendation_event', event['event_id']) == event


@pytest.mark.parametrize('failure', [False, True])
def test_bounded_review_client_closed_even_if_fulltext_setup_fails(project, monkeypatch, failure):
    store, _, _ = project
    req = RecommendationRequest.model_validate({**request(), 'queries': ['maze']})
    paper = Candidate.model_validate({**sample_candidate(), 'abstract': 'Controlled maze experiments.'})
    clients, closed = [], []

    def reply(system, payload):
        assert 'ReviewBatch' in system and payload['papers'][0]['paper_id'] == paper.paper_id
        return {'papers': [{'paper_id': paper.paper_id, 'applicability': 'direct', 'coverage': 'core',
                            'applicability_reason': '明确测试迷宫', 'question_ids': ['q1'],
                            'method_quote': 'maze experiments', 'assumptions_quote': 'Controlled maze',
                            'condition_differences': '仅限迷宫', 'transfer_suggestion': '复核迷宫'}]}

    def factory(config, store, run, *, backend):
        if clients and failure:
            raise OSError('fulltext unavailable')
        assert backend == 'sol-high' and config.request_attempts == 1
        client = replay_client(store, reply, calls=config.max_calls_per_run)
        close = client.close
        client.close = lambda: (closed.append(run), close())
        clients.append(client)
        return client

    monkeypatch.setattr(worker.ai_backend, 'selected', lambda: 'sol-high')
    monkeypatch.setattr(worker.ai_backend, 'model_config', lambda config, backend: config)
    monkeypatch.setattr(worker.ai_backend, 'text_client', factory)

    def unavailable(*args, **kw):
        raise RuntimeError('offline encoder failed')

    encoder = SimpleNamespace(device='cpu', max_seq_length=512, encode=unavailable)
    ranker = worker.RequestRanker(store, encoder, aliases={'q1': ['maze']}, revision='v2', audit_ref='test',
                                  review_calls=1, fulltext_rescue=True)
    ranker.should_stop = lambda: False
    if failure:
        with pytest.raises(OSError, match='fulltext unavailable'):
            ranker(req, [paper])
        assert closed == ['discovery-review:test']
        return
    selected, = ranker(req, [paper])
    assert selected['paper_id'] == paper.paper_id
    assert ranker.paid_model_calls == 1 and ranker.review_errors[0]['stage'] == 'paperflow'
    assert all(c.should_stop is ranker.should_stop for c in clients)
    assert sorted(closed) == ['discovery-fulltext-review:test', 'discovery-review:test']


def test_web_budget_is_recorded_before_failed_transport_and_bound_to_owner(project, monkeypatch):
    store, _, _ = project
    req = request()
    job = {'user_id': req['user_id'], 'job_id': 'offline'}
    with pytest.raises(PermissionError):
        worker.configured_web_fallback(store, job, {**req, 'user_id': 'other'}, 'offline')

    def send(*args, **kwargs):
        with closing(store.connect()) as db:
            row, = db.execute("SELECT body FROM audit WHERE run_id='web-fallback:offline'").fetchall()
        entry = json.loads(row[0])
        assert entry['phase'] == 'before' and entry['user_id'] == job['user_id']
        assert entry['request_id'] == req['request_id'] and entry['used']['search'] == 1
        raise httpx.ReadTimeout('fixture')

    with closing(worker.configured_web_fallback(store, job, req, 'offline', search_limit=1)) as web:
        monkeypatch.setattr(web.http, 'stream', send)
        with pytest.raises(httpx.ReadTimeout):
            web.search('maze')
        from neuroei.discovery_web import WebBudgetExceeded
        with pytest.raises(WebBudgetExceeded):
            web.search('maze')


@pytest.mark.parametrize('count', [0, 2])
def test_attachment_only_overflow_must_not_be_reported_as_no_update(project, monkeypatch, count):
    store, owner, pid = project
    job = jobs.enqueue(store, owner, {'action': 'project_understanding', 'project_id': pid}, as_of=STAMP)
    job['snapshot'].update(feishu={'url': 'offline'}, feishu_manifest=[], feishu_attachment_continuation=True,
                           batch={'records': [], 'source_runs': []}, analysis_mode='imported')

    def folder(*args, **kwargs):
        assert kwargs['attachments_only']
        return {'records': [], 'source_runs': [{'source_id': 'feishu-folder:demo', 'status': 'read'}],
                'warnings': [f'feishu_attachments_over_limit:doc:{count}'] if count else []}

    monkeypatch.setattr('neuroei.feishu_folders.folder_batch', folder)
    result = worker.execute_understanding(store, job, owner, max_calls=0)
    assert result['reason'] == ('feishu_attachments_pending' if count else 'no_imported_update')
    assert result['status'] == ('partial' if count else 'skipped')
    assert store.get('recommendation_job', job['job_id'])['snapshot']['feishu_attachments_pending'] == count


@pytest.mark.parametrize(('limit', 'secondary', 'expected'), [
    (1, 'deepseek', 'deferred'), (2, 'deepseek', 'included'), (2, 'astra-high', 'unavailable')])
def test_daily_scope_date_review_reserves_an_analysis_call_and_never_substitutes_models(
        project, monkeypatch, limit, secondary, expected):
    store, owner, pid = project
    job = jobs.enqueue(store, owner, {'action': 'project_understanding', 'project_id': pid}, as_of=STAMP)
    snapshot = job['snapshot']
    snapshot.update(feishu={'url': 'offline'}, feishu_manifest=[{'token': 'doc', 'path': ['Private name']}],
                    batch={'records': [], 'source_runs': []}, background=None, analysis_mode='daily',
                    auto_dispatch=True, daily_scope_backend=secondary)
    monkeypatch.delenv('NEUROEI_AI_BACKEND_FILE', raising=False)
    monkeypatch.delenv('NEUROEI_CODEX_SCOPE_USERS', raising=False)
    monkeypatch.setattr(worker.ai_backend, 'selected', lambda: 'deepseek')

    def read_folder(*args, **kwargs):
        kwargs['on_image_progress'](1, 1, 1, 'doc')
        assert kwargs['image_day'] == date(2026, 11, 5)
        return {'records': [{'user_id': owner['user_id'], 'project_id': pid, 'source_id': 'feishu:doc',
                'record_date': None, 'available_at': STAMP, 'synced_at': STAMP, 'source_modified_at': STAMP,
                'blocks': [{'document_id': 'doc', 'block_id': 'a', 'section': 'Private name',
                            'revision': '1', 'text': '2026-11-05'}]}],
                'source_runs': [{'source_id': 'feishu-folder:demo', 'status': 'read'}]}

    def respond(system, payload):
        assert expected == 'included' and 'Private name' not in str(payload)
        assert payload['target_date'] == '2026-11-05'
        return {'decisions': [{'block_id': 'a', 'disposition': 'target', 'quote': '2026-11-05'}]}

    def process(store, batch, **kwargs):
        _, select = kwargs['model_selection']
        material, unresolved, deferred = select(batch.records, {}, date(2026, 11, 5))
        assert bool(material) == (expected == 'included')
        assert bool(unresolved) == bool(deferred) == (not material)
        assert kwargs['max_calls']() >= 1
        kwargs['on_progress'](1, 1)
        return {'understanding': {'run_id': 'done', 'status': 'completed', 'reason': 'done'},
                'review_required': True, 'deliveries': [{'request_id': 'ready'}]}

    client = replay_client(store, respond, calls=limit)
    monkeypatch.setattr(worker.ai_backend, 'text_client', lambda *a, **kw: client)
    monkeypatch.setattr('neuroei.feishu_folders.folder_batch', read_folder)
    monkeypatch.setattr('neuroei.recommendation_pipeline.progress', process)
    result = worker.execute_understanding(store, job, owner, max_calls=limit)
    assert result['_auto_review_requests'] == ['ready']
    assert client.calls == int(expected == 'included')
    assert snapshot['daily_text_blocks'] == int(expected == 'included')
    if expected == 'deferred':
        assert 'daily_scope_reviews' not in snapshot
    else:
        audit, = snapshot['daily_scope_reviews']
        assert audit['failure'] == ('scope_backend_unavailable' if secondary == 'astra-high' else None)
        assert audit['calls'] == client.calls
    assert job['work_observed']['reading_journal_images']['done'] == 1


@pytest.mark.parametrize('disable_crossref', [False, True])
def test_supplemental_queries_retain_enabled_custom_sources_with_default_settings(project, monkeypatch, disable_crossref):
    store, owner, pid = project
    req = delivery(store, owner, pid)
    source = {'id': 'extra', 'kind': 'preprint', 'name': 'bioRxiv', 'enabled': True}
    policy = {'sources': [source], 'overrides': {'crossref': False} if disable_crossref else {}}
    store.put('literature_scope_preferences', f"{owner['user_id']}:project:{pid}", policy)
    jobs.enqueue(store, owner, {'action': 'progress', 'request_id': req['request_id']})
    observed = []

    def capture(wire, sources, **kw):
        observed.append((tuple(kw['source_names']), tuple(sources.custom_venues)))
        return SimpleNamespace(model_dump=lambda **kw: empty(wire))

    def expand(wire, first, *, run, plan, **kw):
        assert plan.calls == 0 and not plan.should_stop()
        return run({**wire, 'queries': ['robot policy']}, 1)

    monkeypatch.setattr(worker, 'discover', capture)
    monkeypatch.setattr('neuroei.discovery_adaptive.expand_empty_discovery', expand)
    with closing(worker.DiscoverySources(max_results=2)) as sources:
        execute = worker.execution(store, sources=sources, ranker_factory=lambda *_: None, adaptive_search=True)
        assert jobs.process_one(store, execute=execute)['status'] == 'completed'
    first, supplemental = observed
    assert first[1] == ('custom-preprint:extra',) and ('crossref' in first[0]) != disable_crossref
    assert supplemental == first


def test_direction_retry_preserves_incomplete_wechat_provenance_and_closes_clients(project, monkeypatch):
    from neuroei import recommendation_pipeline as pipeline

    store, owner, pid = project
    setting = pipeline.save_direction_for_account(store, owner, {'title': 'Control', 'project_id': pid,
        'questions': ['How to improve robot control?'], 'public_queries': ['robot control']})
    did = setting['direction_id']
    account = {'id': 'feed', 'name': 'example', 'kind': 'wechat'}
    policy = {'sources': [account], 'overrides': {'crossref': False}}
    store.put('literature_scope_preferences', f"{owner['user_id']}:direction:{did}", policy)
    task = {'action': 'direction_daily', 'direction_id': did}
    queued = jobs.enqueue(store, owner, task, as_of=STAMP)
    assert jobs.enqueue(store, owner, task, as_of=STAMP) == queued
    closed = []
    article = {'url': 'https://offline.invalid/first', 'identifiers': ['doi:10.1234/example']}
    run = {'source': 'wechat:example', 'status': 'failed', 'query': 'robot control', 'count': 0,
           'truncated': False, 'error': 'unavailable', 'fetched_at': STAMP, 'coverage_complete': False}

    def lookup(wire, provider, *, accounts, **kw):
        assert [a['name'] for a in accounts] == ['example']
        assert not provider.should_stop()
        return [run], [article]

    def discover(wire, sources, **kw):
        assert tuple(kw['source_names']) == ('arxiv',)
        assert kw['media_gaps'] == [run]
        assert kw['media_leads'] == [{'source_ref': article['url'], 'identifiers': article['identifiers']}]
        return SimpleNamespace(model_dump=lambda **kw: {**empty(wire), 'audit': {'codex_wechat_articles': [article]}})

    def resource(name):
        return SimpleNamespace(close=lambda: closed.append(name))

    monkeypatch.setattr(worker, 'discover_wechat_accounts', lookup)
    monkeypatch.setattr(pipeline, 'discover', discover)
    execute = worker.execution(store, sources=None, ranker_factory=lambda *_: None,
        reader_factory=lambda *_: resource('reader'), custom_wechat_factory=lambda *_: resource('wechat'),
        source_recovery_factory=lambda *_: resource('provider'))
    first = jobs.process_one(store, execute=execute)
    assert first['status'] == 'partial'
    event = store.get('recommendation_event', first['event_id'])
    assert event['discovery']['warnings'] == ['wechat_account_source_incomplete']
    assert event['discovery']['audit']['wechat_account_articles'] == [article]
    assert event['discovery']['audit']['source_overrides'] == policy['overrides']
    assert sorted(closed) == ['provider', 'reader', 'wechat']
    retry = jobs.enqueue(store, owner, task, as_of=STAMP)
    assert retry['job_id'] != first['job_id'] and retry['snapshot']['retry_token'] == first['job_id']
    assert jobs.enqueue(store, owner, task, as_of=STAMP) == retry


def test_recovery_does_not_overwrite_other_project_history_even_with_same_event_link(project):
    store, owner, pid = project
    event = two_papers(store, owner, pid)
    other = {'job_id': 'other', 'event_id': event['event_id'], 'user_id': owner['user_id'],
             'snapshot': {'project_id': 'another'}, 'action': 'progress', 'status': 'partial',
             'reason': 'analysis_incomplete'}
    jobs.persist_job(store, other)

    class Reader:
        __call__ = staticmethod(lifecycle.finished)

        def close(self):
            pass

    result = worker.recover_readings(store, event['event_id'], owner['user_id'], reader_factory=lambda job: Reader())
    assert result['status'] == 'completed'
    assert store.get('recommendation_job', 'other') == other


@pytest.fixture
def journal_command(project, tmp_path, monkeypatch):
    from neuroei import recommendation_ingest as ingest

    store, owner, pid = project
    path = tmp_path / 'journal.json'
    record = {'user_id': owner['user_id'], 'project_id': pid, 'source_id': 'journal',
              'record_date': '2026-11-05', 'available_at': STAMP, 'synced_at': STAMP,
              'blocks': [{'document_id': 'manual', 'block_id': 'a', 'section': 'Test',
                          'revision': '1', 'text': 'Private notes for this project'}]}
    batch = {'records': [record], 'source_runs': [{'source_id': 'journal', 'status': 'read'}]}
    monkeypatch.delenv('DEEPSEEK_API_KEY', raising=False)

    def run(*extra, encoding='utf8', user_id=owner['user_id'], project_id=pid, target=store.root, as_of=STAMP):
        path.write_text(json.dumps(batch), encoding=encoding)
        monkeypatch.setattr(sys, 'argv', ['ingest', '--store', str(target), '--user-id', user_id,
            '--project-id', project_id, '--batch', str(path), '--as-of', as_of, *extra])
        ingest.main()
    return batch, run


def test_authorized_ingest_preview_and_model_boundary(project, journal_command, monkeypatch, capsys):
    from neuroei import recommendation_ingest as ingest

    store, _, _ = project
    batch, run = journal_command
    run('--validate-only', '--max-model-calls', '1', encoding='utf-8-sig')
    assert json.loads(capsys.readouterr().out) == {'status': 'validated_only', 'journal_records': 1, 'model_calls': 0}
    assert not store.list('recommendation_event')
    run()
    gate = json.loads(capsys.readouterr().out)
    assert gate['model_calls'] == 0 and store.get('recommendation_event', gate['event_id'])['reason'] == 'initialization_required'

    def reply(system, payload):
        assert payload['journals'][0]['source_id'] == batch['records'][0]['source_id']
        return {'reviews': [{'source_id': 'journal', 'decision': 'no_research_change', 'reason': 'No change'}],
                'items': [], 'needs': [], 'warnings': []}

    def client(config, db, run_id):
        assert config.max_calls_per_run == config.request_attempts == 1
        return replay_client(db, reply, calls=1)

    monkeypatch.setattr(ingest, 'FlashClient', client)
    monkeypatch.setenv('DEEPSEEK_API_KEY', 'offline')
    run('--bootstrap', '--max-model-calls', '1')
    result = json.loads(capsys.readouterr().out)
    assert result['model_calls'] == 1 and store.list('understanding_head')
    assert not store.list('recommendation_job')


@pytest.mark.parametrize('fault', ['missing_store', 'missing_owner', 'project', 'scope', 'authorization',
                                   'duplicate', 'naive_time', 'malformed'])
def test_invalid_batch_never_advances_to_a_model_or_exports_private_text(
        project, journal_command, fault, tmp_path, capsys):
    store, _, _ = project
    batch, run = journal_command
    settings = {'missing_store': {'target': tmp_path / 'missing'}, 'missing_owner': {'user_id': 'other'},
                'project': {'project_id': 'foreign'}, 'naive_time': {'as_of': '2026-11-06'}}
    if fault == 'scope':
        batch['records'][0]['user_id'] = 'other'
    elif fault == 'duplicate':
        batch['records'] *= 2
    elif fault == 'malformed':
        batch['records'][0]['blocks'][0]['text'] = {'private': 'Private notes'}
    flags = ['--max-model-calls', '1'] if fault == 'authorization' else ['--validate-only']
    with pytest.raises(SystemExit) as status:
        run(*flags, **settings.get(fault, {}))
    assert status.value.code == 2 and 'Private notes' not in capsys.readouterr().err
    assert not store.list('understanding_head') and not store.list('recommendation_event')


def test_direction_schedule_cli_rejects_absent_store_or_account_and_keeps_other_users_private(
        project, monkeypatch, capsys):
    from feishu_samples import member

    from neuroei import recommendation_schedule as scheduler

    store, owner, _ = project
    other = member(store, 'bob')
    payload = {'title': 'Test', 'questions': ['What control?'], 'public_queries': ['robot control']}
    for person in [owner, other]:
        lifecycle.pipeline.save_direction_for_account(store, person, payload)
    args = ['schedule', '--store', str(store.root), '--user-id', owner['user_id'], '--as-of', STAMP]
    for pos, value in [(2, str(store.root/'missing')), (4, 'missing')]:
        monkeypatch.setattr(sys, 'argv', [*args[:pos], value, *args[pos+1:]])
        with pytest.raises(SystemExit):
            scheduler.main()
    with pytest.raises(PermissionError):
        scheduler.schedule(store, {**owner, 'disabled': True}, as_of=STAMP)
    with pytest.raises(ValueError, match='Timezone'):
        scheduler.schedule(store, owner, as_of='2026-11-06')
    monkeypatch.setattr(sys, 'argv', [*args, '--enqueue'])
    scheduler.main()
    row, = json.loads(capsys.readouterr().out)['directions']
    assert row['status'] == 'queued' and len(store.list('recommendation_job')) == 1
    assert store.get('recommendation_job', row['job_id'])['user_id'] == owner['user_id']


@pytest.mark.parametrize('phase', ['bootstrap', 'edited', 'retry'])
def test_background_order_before_import_and_incomplete_signals(project, monkeypatch, phase):
    store, owner, pid = project
    job = jobs.enqueue(store, owner, {'action': 'project_understanding', 'project_id': pid}, as_of=STAMP)
    snapshot = job['snapshot']
    if phase == 'edited':
        store.put('understanding_head', lifecycle.identity([owner['user_id'], pid]), {'key': 'old'})
        store.put('understanding_state', 'old', {'sources': {}})
        snapshot.update(background_edited=True, feishu_attachments_pending=2)
    if phase == 'retry':
        snapshot.update(retry_phase='bootstrap', retry_run_id='failed')
    seen = []

    def process(store, batch, **kwargs):
        seen.append((kwargs.get('bootstrap', False), [r.source_id for r in batch.records], kwargs.get('retry_of')))
        if phase == 'retry':
            return {'understanding': {'status': 'failed', 'reason': 'analysis_failed', 'run_id': 'failed-again'}}
        return {'understanding': {'status': 'completed', 'reason': 'saved', 'image_analysis_pending': 1,
                                  'batch_gaps': {'missing': 1}}}

    monkeypatch.setattr('neuroei.recommendation_pipeline.progress', process)
    result = worker.execute_understanding(store, job, owner, max_calls=0)
    source = snapshot['background']['source_id']
    if phase == 'retry':
        assert seen == [(True, [source], 'failed')]
        assert result['understanding_phase'] == 'bootstrap' and result['understanding_run_id'] == 'failed-again'
    else:
        if phase == 'edited':
            assert seen == [(False, [source], None)] and result['reason'] == 'feishu_attachments_pending'
        else:
            assert seen == [(True, [source], None), (False, [], None)] and result['status'] == 'completed'
        assert snapshot['image_analysis_pending'] == 1 and snapshot['batch_gaps'] == {'missing': 1}


@pytest.mark.parametrize('phase', ['before', 'after', 'raise'])
def test_stop_during_image_import_releases_client_without_marking_loaded(project, monkeypatch, phase):
    store, owner, pid = project
    job = jobs.enqueue(store, owner, {'action': 'project_understanding', 'project_id': pid}, as_of=STAMP)
    job['snapshot'].update(feishu={'url': 'offline'}, feishu_manifest=[], background=None)
    closed = []
    client = SimpleNamespace(close=lambda: closed.append(True), config=SimpleNamespace(
        model='offline', reasoning_effort='high', max_concurrency=2))
    monkeypatch.setenv('NEUROEI_DESKTOP', '1')
    monkeypatch.setattr(worker.ai_backend, 'selected', lambda: 'offline')
    monkeypatch.setattr(worker.ai_backend, 'journal_image_client', lambda *a, **kw: client)

    def receive(*a, **kw):
        assert kw['sol_policy'] == 'codex-transcript-v1:offline:high' and kw['image_workers'] == 2
        assert kw['sol_image_reader'].keywords['client'] is client
        if phase == 'raise':
            raise OSError('offline')
        return {'records': [], 'source_runs': []}

    monkeypatch.setattr('neuroei.feishu_folders.folder_batch', receive)
    if phase == 'raise':
        with pytest.raises(OSError, match='offline'):
            worker.execute_understanding(store, job, owner, max_calls=2)
    else:
        result = worker.execute_understanding(store, job, owner, max_calls=2,
                                              should_stop=lambda: phase == 'before' or bool(closed))
        assert result['status'] == 'canceled'
    assert closed == ([] if phase == 'before' else [True])
    assert not job['snapshot'].get('feishu_loaded')


@pytest.mark.parametrize('kind', ['discovery', 'reading'])
def test_recovery_job_scope_checked_before_constructing_provider(project, kind):
    store, owner, pid = project
    event = (failed_search if kind == 'discovery' else two_papers)(store, owner, pid)
    task = {'action': kind+'_recovery', 'event_id': event['event_id']}
    job = jobs.enqueue(store, owner, task)
    job['snapshot']['project_id'] = 'different'
    jobs.persist_job(store, job)

    def forbidden(*args, **kwargs):
        pytest.fail('provider requested for a mismatched recovery snapshot')

    execute = worker.execution(store, sources=None, ranker_factory=forbidden, reader_factory=forbidden,
                               web_factory=forbidden)
    with pytest.raises(PermissionError):
        execute(job, owner)
    assert store.get('recommendation_event', event['event_id']) == event
    assert not store.get('recommendation_job', job['job_id']).get('event_id')


def test_recovery_replays_saved_source_plan_and_propagates_cancellation(project, monkeypatch):
    store, owner, pid = project
    event = failed_search(store, owner, pid)
    audit = event['discovery']['audit']
    audit.update(official_source_plan=['journal:A'], journal_source_plan=['journal:B'], custom_venues=['C'])
    store.put('recommendation_event', event['event_id'], event)
    job = jobs.enqueue(store, owner, {'action': 'discovery_recovery', 'event_id': event['event_id']})
    configured, closed = [], []
    sources = SimpleNamespace(configure_official_plan=configured.append, configure_journal_plan=configured.append,
                              configure_custom_venues=configured.append)
    ranker = worker.RequestRanker(store, None, revision='offline', audit_ref='offline')

    def resource(name):
        return SimpleNamespace(close=lambda: closed.append(name), should_stop=None)

    def rediscover(req, sources, **kwargs):
        assert configured == [['journal:A'], ['journal:B'], ['C']]
        assert kwargs['ranker'].should_stop is kwargs['web_fallback'].should_stop
        assert not kwargs['should_stop']()
        jobs.cancel(store, owner, job['job_id'])
        assert kwargs['ranker'].should_stop()
        return empty(req)

    monkeypatch.setattr(worker, 'discover_direction', rediscover)
    execute = worker.execution(store, sources=sources, source_planner=True, journal_planner=True,
                               ranker_factory=lambda *_: ranker, reader_factory=lambda *_: resource('reader'),
                               web_factory=lambda *_: resource('web'), source_recovery_factory=lambda *_: resource('codex'))
    outcome = jobs.process_one(store, execute=execute)
    assert outcome['status'] == 'canceled' and closed == ['reader', 'web', 'codex']


@pytest.mark.parametrize('reason', ['results', 'automation_disabled'])
def test_reconcile_committed_progress_sends_at_most_once(project, monkeypatch, reason):
    store, owner, pid = project
    req = delivery(store, owner, pid)
    job = jobs.enqueue(store, owner, {'action': 'progress', 'request_id': req['request_id'], 'auto_email': True})
    event = run_event(store, req, user_id=owner['user_id'], projects=[pid], discover=empty)
    event.update(status='completed' if reason == 'results' else 'skipped', reason=reason)
    store.put('recommendation_event', event['event_id'], event)
    job.update(status='processing', event_id=event['event_id'], started_at=STAMP)
    jobs.persist_job(store, job)
    sent = []
    monkeypatch.setattr('neuroei.project_daily_email.send_daily_report', lambda s, a, j: sent.append(j['event_id']))
    jobs.reconcile_interrupted(store)
    jobs.reconcile_interrupted(store)
    saved = store.get('recommendation_job', job['job_id'])
    assert saved['status'] == event['status'] and saved['reason'] == reason
    assert sent == ([event['event_id']] if reason == 'results' else [])
    assert 'automatic_followup' not in saved
