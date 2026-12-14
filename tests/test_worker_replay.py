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
