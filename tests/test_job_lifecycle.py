"""Replay user actions against saved queue checkpoints and explicit reading attempts."""
from contextlib import closing
from datetime import datetime, timedelta
from types import SimpleNamespace

import httpx
import pytest
from feishu_samples import member
from recommendation_samples import empty, request, sample_analysis, sample_candidate

from neuroei import recommendation_jobs as jobs
from neuroei import recommendation_pipeline as pipeline
from neuroei import recommendation_worker as worker
from neuroei.project_understanding import identity
from neuroei.recommendation_events import recover_analysis, run_event
from neuroei.research_workspace import create_project
from neuroei.store import Store

STAMP = '2026-11-06T12:00:00+08:00'


@pytest.fixture
def project(tmp_path):
    with closing(Store(tmp_path)) as store:
        owner = member(store)
        pid = create_project(store, owner, {'title': 'Test control', 'background': 'Initial setup'})['project_id']
        yield store, owner, pid


def delivery(store, owner, pid):
    req = {**request(), 'project_id': pid, 'user_id': owner['user_id'], 'queries': ['robot control']}
    store.put('recommendation_delivery', req['request_id'], {'request': req, 'request_id': req['request_id'],
        'project_id': pid, 'user_id': owner['user_id'], 'source_refs': {}, 'trigger_details': {}})
    return req


def test_cancel_before_claim_can_be_restarted_but_never_twice(project):
    store, owner, pid = project
    task = {'action': 'project_understanding', 'project_id': pid}
    queued = jobs.enqueue(store, owner, task)
    with pytest.raises(PermissionError):
        jobs.cancel(store, {'user_id': 'other'}, queued['job_id'])
    canceled = jobs.cancel(store, owner, queued['job_id'])
    assert jobs.member_job(canceled)['can_continue_import']
    resumed = jobs.enqueue(store, owner, task)
    assert resumed['job_id'] != canceled['job_id'] and jobs.enqueue(store, owner, task) == resumed


def test_cancel_queued_review_does_not_block_explicit_resubmission(project):
    store, owner, pid = project
    req = delivery(store, owner, pid)
    task = {'action': 'progress', 'request_id': req['request_id']}
    original = jobs.enqueue(store, owner, task)
    jobs.cancel(store, owner, original['job_id'])
    reopened = jobs.enqueue(store, owner, task)
    assert reopened['status'] == 'queued' and reopened['job_id'] != original['job_id']
    assert jobs.enqueue(store, owner, task) == reopened
    assert jobs.process_one(store, execute=lambda job, user: {'user_id': user['user_id'],
        'status': 'completed', 'event_id': 'new', 'reason': 'results'})['job_id'] == reopened['job_id']
    assert jobs.process_one(store, execute=None) is None


def test_manual_range_cannot_fall_back_to_full_project_after_unbinding(project):
    store, owner, pid = project
    store.put('understanding_head', identity([owner['user_id'], pid]), {'key': 'old'})
    payload = {'action': 'project_understanding', 'project_id': pid, 'analysis_mode': 'manual',
               'manual_selection': {'source_id': 's', 'revision': '1', 'line_start': 1, 'line_end': 1}}
    with pytest.raises(ValueError, match='飞书'):
        jobs.enqueue(store, owner, payload)
    assert not store.list('recommendation_job')


def test_progress_uses_comparable_history_and_only_matching_owner_events(project):
    store, owner, pid = project
    now = datetime.fromisoformat(STAMP)
    req = delivery(store, owner, pid)
    task = jobs.enqueue(store, owner, {'action': 'progress', 'request_id': req['request_id']})
    start = (now-timedelta(minutes=2)).isoformat()
    active = {**task, 'status': 'processing', 'started_at': start, 'event_id': 'active',
              'checkpoint': {'stage': 'searching', 'updated_at': start}}
    past = [{**active, 'status': 'completed', 'ended_at': STAMP,
             'started_at': (now-timedelta(minutes=duration)).isoformat()} for duration in (6, 8)]
    old = {**past[0], 'user_id': 'outsider', 'started_at': (now-timedelta(hours=2)).isoformat()}

    def projection(ready=True):
        return jobs.jobs_with_progress(store, [*past, old, active], worker_ready=ready, clock=now)[-1]['progress']

    event = {'status': 'processing', 'discovery': {'recommendations': [{}, {}]}, 'analyses': [{}], 'errors': []}
    store.put('recommendation_event', 'active', {**event, 'user_id': 'outsider'})
    assert projection()['stage'] == 'searching' and projection()['checkpoint_minutes'] == 2
    store.put('recommendation_event', 'active', {**event, 'user_id': owner['user_id']})
    assert projection() == {'stage': 'reading', 'done': 1, 'total': 2, 'percent': None, 'elapsed_minutes': 2,
                            'eta_status': 'estimated', 'eta_minutes': [4, 6]}
    assert projection(False)['eta_status'] == 'worker_unavailable' and 'eta_minutes' not in projection(False)


def two_papers(store, owner, pid, *, unresolved=False):
    req = delivery(store, owner, pid)
    req['max_recommendations'] = 2
    a = sample_candidate()
    b = {**a, 'paper_id': 'doi:second'}
    if unresolved:
        b.update(paper_version=None, versions=['metadata'])
    result = {**empty(req), 'candidates': [a, b], 'recommendations': [
        {'paper_id': item['paper_id'], 'question_ids': ['q1'], 'reason': 'fixture', 'basis': 'title',
         'ranking_basis': {}, 'source_refs': {'q1': req['research_questions'][0]['source_refs']}} for item in (a, b)]}
    return run_event(store, req, user_id=owner['user_id'], projects=[pid], discover=lambda req: result)


def finished(paper, req):
    return {**sample_analysis(), 'paper_id': paper['paper_id'], 'user_id': req['user_id'],
            'paper_version': paper['paper_version'], 'status': 'completed',
            'reading_scope': {'documents': ['source']}, 'warnings': []}


def test_canceled_recovery_stops_before_next_paper_and_preserves_completed_reading(project):
    store, owner, pid = project
    event = two_papers(store, owner, pid)
    task = {'action': 'reading_recovery', 'event_id': event['event_id']}
    job = jobs.enqueue(store, owner, task)
    calls = []

    class Reader:
        client = SimpleNamespace()

        def __call__(self, paper, req):
            calls.append(paper['paper_id'])
            if len(calls) == 1:
                jobs.cancel(store, owner, job['job_id'])
            return finished(paper, req)

        def close(self):
            self.closed = True

    reader = Reader()
    execute = worker.execution(store, sources=None, ranker_factory=None, reader_factory=lambda job: reader)
    assert jobs.process_one(store, execute=execute)['status'] == 'canceled'
    saved = store.get('recommendation_event', event['event_id'])
    assert len(calls) == 1 and reader.closed and reader.client.should_stop()
    assert saved['status'] == 'partial' and saved['reason'] == 'canceled' and len(saved['analyses']) == 1
    assert jobs.enqueue(store, owner, task)['job_id'] != job['job_id']
    assert jobs.process_one(store, execute=execute)['status'] == 'completed'
    assert calls == [sample_candidate()['paper_id'], 'doi:second']


def test_unresolvable_recommended_paper_cannot_be_counted_as_completed(project):
    store, owner, pid = project
    event = two_papers(store, owner, pid, unresolved=True)
    result = recover_analysis(store, event['event_id'], user_id=owner['user_id'], projects=[pid], analyze=finished)
    assert len(result['analyses']) == 1 and result['analyses'][0]['status'] == 'completed'
    assert result['status'] == 'partial' and result['reason'] == 'analysis_incomplete'


def test_failed_reader_setup_does_not_consume_a_retry_or_rewrite_earlier_attempt(project):
    store, owner, pid = project
    event = two_papers(store, owner, pid)
    task = {'action': 'reading_recovery', 'event_id': event['event_id']}
    jobs.enqueue(store, owner, task)

    def unavailable(job):
        raise OSError('service starting')

    def run(factory):
        execute = worker.execution(store, sources=None, ranker_factory=None, reader_factory=factory)
        return jobs.process_one(store, execute=execute)

    failed = run(unavailable)
    assert failed['reason'] == 'worker_failed'
    retry = jobs.enqueue(store, owner, task)
    assert retry['status'] == 'queued' and retry['job_id'] != failed['job_id']
    assert jobs.enqueue(store, owner, task)['job_id'] == retry['job_id']

    class Reader:
        __call__ = staticmethod(finished)

        def close(self):
            pass

    assert run(lambda job: Reader())['status'] == 'completed'
    assert store.get('recommendation_job', failed['job_id']) == failed


@pytest.mark.parametrize('failure', [RuntimeError, KeyboardInterrupt])
def test_failed_discovery_retry_preserves_the_original_source_plan(project, monkeypatch, failure):
    store, owner, pid = project
    req = delivery(store, owner, pid)
    runs = [{'source': name, 'status': 'failed', 'count': 0, 'query': 'robot control', 'truncated': False,
             'fetched_at': STAMP, 'coverage_complete': False} for name in ('arxiv', 'pubmed_exact')]
    audit = {'source_overrides': {'web-fallback': False}, 'custom_venues': ['fixture']}
    first = run_event(store, req, user_id=owner['user_id'], projects=[pid],
                      discover=lambda r: {**empty(r), 'status': 'failed', 'source_runs': runs, 'audit': audit})
    task = {'action': 'discovery_recovery', 'event_id': first['event_id']}
    calls = []

    def rediscover(request, sources, **options):
        current = next(j for j in store.list('recommendation_job') if j['status'] == 'processing')
        progress = jobs.jobs_with_progress(store, [current], worker_ready=True)[0]['progress']
        calls.append((options['source_names'], options['source_overrides'], sources.venues, progress['stage']))
        if len(calls) == 1:
            raise failure
        return empty(request)

    monkeypatch.setattr(worker, 'discover_direction', rediscover)
    sources = SimpleNamespace(configure_custom_venues=lambda names: setattr(sources, 'venues', names))
    run = worker.execution(store, sources=sources, ranker_factory=lambda *a: None,
                           reader_factory=lambda job: SimpleNamespace(close=lambda: None),
                           web_factory=lambda *a: pytest.fail('disabled web provider'))
    prior = jobs.enqueue(store, owner, task)
    if failure is KeyboardInterrupt:
        with pytest.raises(KeyboardInterrupt):
            jobs.process_one(store, execute=run)
        jobs.reconcile_interrupted(store)
    else:
        assert jobs.process_one(store, execute=run)['status'] == 'failed'
    saved = store.get('recommendation_event', first['event_id'])
    assert saved['discovery'] == first['discovery']
    assert jobs.enqueue(store, owner, task)['job_id'] != prior['job_id']
    assert jobs.process_one(store, execute=run)['status'] == 'completed'
    assert calls == [(('arxiv',), audit['source_overrides'], ['fixture'], 'searching')]*2
    assert store.get('recommendation_discovery_revision', first['event_id']+':0') == first


def test_cancellation_during_version_lookup_preserves_the_version_and_skips_reading(project):
    store, owner, pid = project
    event = two_papers(store, owner, pid, unresolved=True)
    calls = []

    def resolve(paper, req):
        return {**paper, 'paper_version': 'v2', 'versions': ['v2']}

    def read(paper, req):
        calls.append(paper['paper_id'])
        return finished(paper, req)

    read.resolve_version = resolve
    key = event['event_id']
    stopped = recover_analysis(store, key, user_id=owner['user_id'], projects=[pid], analyze=read,
        should_stop=lambda: bool(store.get('recommendation_event', key).get('version_checks')))
    assert stopped['reason'] == 'canceled' and calls == [sample_candidate()['paper_id']]
    assert stopped['version_checks'][0]['status'] == 'resolved'
    resumed = recover_analysis(store, key, user_id=owner['user_id'], projects=[pid], analyze=read)
    assert resumed['status'] == 'completed' and calls[-1] == 'doi:second'
    assert len(resumed['version_checks']) == 1


@pytest.mark.parametrize('outcome,reason', [
    ('wrong-paper', 'version_evidence_invalid'), ('unresolved', 'version_evidence_unavailable'),
    ('http', 'official_source_unavailable'), ('timeout', 'version_source_error'),
])
def test_recovery_rejects_unverified_versions_without_losing_valid_readings(project, outcome, reason):
    store, owner, pid = project
    event = two_papers(store, owner, pid, unresolved=True)

    def resolve(paper, req):
        if outcome == 'wrong-paper':
            return {**paper, 'title': 'Another study', 'paper_version': 'v2', 'versions': ['v2']}
        if outcome == 'http':
            httpx.Response(503, request=httpx.Request('GET', 'https://publisher.invalid')).raise_for_status()
        if outcome == 'timeout':
            raise TimeoutError
        return paper

    def read(paper, req):
        if paper['paper_id'] == 'doi:second':
            pytest.fail('unverified version reached reader')
        return finished(paper, req)

    read.resolve_version = resolve
    result = recover_analysis(store, event['event_id'], user_id=owner['user_id'], projects=[pid], analyze=read)
    assert result['status'] == 'partial' and result['version_checks'][0]['reason'] == reason
    if outcome == 'http':
        assert result['version_checks'][0]['http_status'] == 503
    assert result['discovery'] == event['discovery'] and len(result['analyses']) == 1
    assert result['errors'] == [{'paper_id': 'doi:second', 'reason': 'paper_version_unresolved'}]


def test_historical_report_does_not_hide_papers_recommended_in_a_later_window(project):
    store, owner, _ = project
    scope = {'user_id': owner['user_id'], 'direction_id': 'd', 'mode': 'direction_daily'}
    for name, stamp in [('past', '2026-11-04'), ('future', '2026-11-07')]:
        paper = {'paper_id': 'doi:10.1234/'+name}
        store.put('recommendation_event', name, {**scope, 'created_at': stamp+'T10:00:00+08:00',
                  'discovery': {'request_id': name, 'recommendations': [paper], 'candidates': [paper]}})
    keys = pipeline.direction_recommendation_history(store, {**scope, 'request_id': 'now', 'as_of': STAMP})
    assert keys == (('doi:10.1234/past', ''),)


@pytest.mark.parametrize('invalid', [True, 1.0])
def test_review_call_budget_requires_integer(project, invalid):
    with pytest.raises(ValueError):
        worker.RequestRanker(project[0], None, revision='v', audit_ref='example', review_calls=invalid)


def test_manual_range_must_be_exact_and_only_includes_selected_images(project, monkeypatch):
    store, owner, pid = project
    store.put('understanding_head', identity([owner['user_id'], pid]), {'key': 'old'})
    current = store.get('research_project', pid)
    store.put('research_project', pid, {**current, 'feishu': {'url': 'https://offline.invalid/folder'}})
    monkeypatch.setattr('neuroei.feishu_user_auth.current_grant_id', lambda *a: 'test')
    monkeypatch.setattr('neuroei.feishu_folders.manual_row', lambda *a: {'token': 'journal'})
    preview = {'line_count': 3, 'lines': [{'text': 'selected'}], 'revision': 'r', 'truncated': False,
               'name': 'journal', 'images': [{'after_line': n, 'block_id': str(n)} for n in (1, 2, 3)]}
    monkeypatch.setattr('neuroei.feishu_folders.manual_preview', lambda *a, **kw: preview)
    payload = {'action': 'project_understanding', 'project_id': pid, 'analysis_mode': 'manual'}
    selection = {'source_id': 'feishu:journal', 'revision': 'r', 'line_start': 2, 'line_end': 2}
    for invalid in ({'line_start': True}, {'line_end': 2.5}, {'line_end': None},
                    {'line_end': 4}, {'revision': 'old'}):
        with pytest.raises(ValueError):
            jobs.enqueue(store, owner, {**payload, 'manual_selection': {**selection, **invalid}})
    frozen = jobs.enqueue(store, owner, {**payload, 'manual_selection': selection})['snapshot']
    assert frozen['manual_selection'] == {**selection, 'image_block_ids': ['2'], 'name': 'journal'}


def test_manual_retry_obeys_recorded_budget_and_hides_internal_settings(project):
    store, owner, pid = project
    original = jobs.enqueue(store, owner, {'action': 'project_understanding', 'project_id': pid}, as_of=STAMP)
    original.update(status='failed', reason='model_budget_insufficient', event_id='blocked',
                    understanding_phase='incremental')
    jobs.persist_job(store, original)
    store.put('recommendation_event', 'blocked', {'project_id': pid, 'user_id': owner['user_id'],
              'input': {'required_calls': 3, 'allowed_calls': 1}})
    retry = {'action': 'project_understanding_retry', 'job_id': original['job_id']}
    for limit in (1, 3):
        store.put('recommendation_worker', 'current', {'status': 'ready', 'updated_at': jobs.now(),
                                                       'understanding_call_limit': limit})
        status = jobs.worker_status(store)
        card, = jobs.member_jobs(store, [original], status)
        assert card['retry_available'] == (limit >= 3)
        if limit < 3:
            with pytest.raises(ValueError, match='较少'):
                jobs.enqueue(store, owner, retry)
    new = jobs.enqueue(store, owner, retry)
    assert new['snapshot']['retry_call_limit'] == 3 and new['snapshot']['analysis_as_of'] == STAMP
    cards = jobs.member_jobs(store, [original, new], status)
    assert not cards[0]['retry_available']
    assert not {'retry_call_limit', 'understanding_model_config'} & cards[1]['snapshot'].keys()


def test_query_plan_versions_and_offline_question_gate(project, monkeypatch):
    from neuroei.contracts import Candidate, RecommendationRequest

    store, owner, pid = project
    links = {'robot control': [1], 'sensor fusion': [2]}
    payload = {'title': 'Offline planning', 'project_id': pid, 'questions': ['Control?', 'Sensing?'],
               'public_queries': list(links), 'query_question_links': links}
    saved = pipeline.save_direction_for_account(store, owner, payload)
    did = saved['direction_id']
    config = pipeline.saved_direction_configuration(store, owner, did)
    wire = pipeline.direction_request(config, as_of=STAMP, bootstrap=False)
    req = RecommendationRequest.model_validate(wire)
    assert req.constraints['query_question_ids']['robot control'] == [req.research_questions[0].id]
    with pytest.raises(ValueError, match='refresh'):
        pipeline.save_direction_for_account(store, owner, {**payload, 'direction_id': did,
            'query_question_links': {'sensor fusion': [1], 'robot control': [2]}, 'expected_query_version': 'old'})
    with pytest.raises(ValueError, match='question numbers'):
        pipeline.save_direction_for_account(store, owner, {**payload,
            'query_question_links': {'sensor fusion': [1, 1], 'robot control': [2]}})

    class Encoder:
        device, max_seq_length = 'cpu', 512

        def encode(self, texts, **kwargs):
            assert texts[-2:] == ['Control?', 'Sensing?'] and kwargs['normalize_embeddings']
            return SimpleNamespace(tolist=lambda: [[1.0, 0.0]] * len(texts))

    def fixed_scores(profile, papers, vectors, queries, mapping):
        assert len(vectors) == len(queries) == 2
        rows = [{'paper_id': p.paper_id, 'score': .9, 'topic_match_provenance': []} for p in papers]
        return {'upstream_pipeline': rows, 'scored': rows,
                'metadata': {'effective_weights': {'threshold_maybe_interested': .5}}}

    monkeypatch.setattr('neuroei.discovery_paperflow.score_paperflow', fixed_scores)
    ranker = worker.RequestRanker(store, Encoder(), revision='v', audit_ref='sample')
    supported = Candidate.model_validate({**sample_candidate(), 'title': 'Robot control', 'abstract':
        'We propose a new robot control policy. We evaluate our policy in three environments.'})
    irrelevant = supported.model_copy(update={'paper_id': 'doi:unrelated', 'title': 'Other', 'abstract': None})
    selected, = ranker(req, [irrelevant, supported])
    assert selected['paper_id'] == supported.paper_id and selected['question_ids'] == [req.research_questions[0].id]
    assert ranker.decisions[irrelevant.paper_id] == 'question_evidence_insufficient'
    assert ranker.embedding_runs[0]['status'] == 'completed' and ranker.paid_model_calls == 0
    with pytest.raises(ValueError, match='budget'):
        ranker(req, [supported])


def test_desktop_worker_without_reading_assets_preserves_the_queue(project, monkeypatch):
    store, owner, pid = project
    req = delivery(store, owner, pid)
    pending = jobs.enqueue(store, owner, {'action': 'progress', 'request_id': req['request_id']}, as_of=STAMP)
    blank = create_project(store, owner, {'title': 'Empty project'})
    analysis = jobs.enqueue(store, owner, {'action': 'project_understanding', 'project_id': blank['project_id']},
                            as_of='2026-11-06T12:01:00+08:00')
    monkeypatch.setenv('NEUROEI_DESKTOP', '1')
    monkeypatch.setattr(worker.ai_backend, 'selected', lambda: 'deepseek')
    worker.main(['--store', str(store.root), '--once', '--journal-sources'])
    assert store.get('recommendation_job', pending['job_id']) == pending
    assert store.get('recommendation_job', analysis['job_id'])['reason'] == 'no_imported_update'
    assert jobs.worker_status(store)['status'] == 'stopped'
