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
                    {'line_end': 4}, {'revision': 'old'}, {'line_start': 0}, {'line_end': 402}, {'extra': 1}):
        with pytest.raises(ValueError):
            jobs.enqueue(store, owner, {**payload, 'manual_selection': {**selection, **invalid}})
    from neuroei.feishu_folders import FolderUnavailable

    def unavailable(*a, **kw):
        raise FolderUnavailable('preview expired')

    task = {**payload, 'manual_selection': selection}
    for method in ('manual_preview', 'manual_row'):
        with monkeypatch.context() as context:
            context.setattr('neuroei.feishu_folders.'+method, unavailable)
            with pytest.raises(ValueError, match='preview expired'):
                jobs.enqueue(store, owner, task)
    with monkeypatch.context() as context:
        context.setitem(preview, 'truncated', True)
        with pytest.raises(ValueError):
            jobs.enqueue(store, owner, task)
    assert not store.list('recommendation_job')
    frozen = jobs.enqueue(store, owner, task)['snapshot']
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


@pytest.mark.parametrize('scope', ['user_id', 'project_id', 'direction_id'])
def test_cancel_cannot_change_unrelated_event_via_stale_checkpoint(project, scope):
    store, owner, pid = project
    req = delivery(store, owner, pid)
    job = jobs.enqueue(store, owner, {'action': 'progress', 'request_id': req['request_id']})
    job.update(event_id='stale', status='processing', started_at=STAMP)
    jobs.persist_job(store, job)
    other = {'event_id': 'stale', 'project_id': pid, 'user_id': owner['user_id'], 'direction_id': None,
             'reason': 'processing', 'status': 'processing', 'discovery': None, 'analyses': [], 'errors': []}
    other[scope] = 'another'
    store.put('recommendation_event', 'stale', other)
    jobs.cancel(store, owner, job['job_id'])
    assert store.get('recommendation_event', 'stale') == other
    jobs.reconcile_interrupted(store)
    assert store.get('recommendation_job', job['job_id'])['ended_at']


@pytest.mark.parametrize('scope', ['user_id', 'project_id', 'direction_id'])
def test_reconcile_quarantines_bad_checkpoint_and_continues_restoring_others(project, scope):
    store, owner, pid = project
    req = delivery(store, owner, pid)
    job = jobs.enqueue(store, owner, {'action': 'progress', 'request_id': req['request_id']})
    failed = {**job, 'job_id': '0', 'status': 'processing', 'started_at': STAMP,
              'event_id': 'bad', 'resume_event_id': 'bad'}
    jobs.persist_job(store, failed)
    jobs.persist_job(store, {**job, 'status': 'processing', 'started_at': STAMP, 'event_id': 'missing'})
    event = {'user_id': owner['user_id'], 'project_id': pid, 'direction_id': None, 'event_id': 'bad',
             'status': 'completed', 'reason': 'results'}
    event[scope] = 'another'
    store.put('recommendation_event', 'bad', event)
    jobs.reconcile_interrupted(store)
    saved = store.get('recommendation_job', failed['job_id'])
    assert saved['status'] == 'failed' and saved['reason'] == 'access_denied'
    assert not saved.get('event_id') and not saved.get('resume_event_id')
    assert store.get('recommendation_event', 'bad') == event
    recovered = store.get('recommendation_job', job['job_id'])
    assert recovered['status'] == 'queued' and not recovered.get('resume_event_id')


def test_delayed_progress_callback_cannot_erase_cancellation_completion(project):
    store, owner, pid = project
    queued = jobs.enqueue(store, owner, {'action': 'project_understanding', 'project_id': pid})
    running = {**queued, 'status': 'processing', 'started_at': STAMP}
    jobs.persist_job(store, running)
    jobs.cancel(store, owner, running['job_id'])
    jobs.reconcile_interrupted(store)
    saved = store.get('recommendation_job', running['job_id'])
    assert jobs.member_job(saved)['can_continue_import']
    jobs.save_job_progress(store, running, 'analyzing_journals', None, done=1, total=2)
    assert store.get('recommendation_job', running['job_id']) == saved
    assert running['status'] == 'canceled'


@pytest.mark.parametrize('failure', ['cancel', 'failed'])
def test_progress_can_be_submitted_again_when_worker_stops_before_event_creation(project, failure):
    store, owner, pid = project
    req = delivery(store, owner, pid)
    task = {'action': 'progress', 'request_id': req['request_id']}
    first = jobs.enqueue(store, owner, task)

    def before_event(job, account):
        job['event_id'] = 'reserved-but-not-created'
        jobs.persist_job(store, job)
        if failure == 'cancel':
            jobs.cancel(store, account, job['job_id'])
            assert jobs.enqueue(store, owner, task)['job_id'] == job['job_id']
        raise RuntimeError('reader startup')

    previous = jobs.process_one(store, execute=before_event)
    assert previous['status'] == ('canceled' if failure == 'cancel' else 'failed')
    retry = jobs.enqueue(store, owner, task)
    assert retry['job_id'] != first['job_id'] and retry['status'] == 'queued'
    assert jobs.enqueue(store, owner, task) == retry
    assert store.get('recommendation_job', first['job_id']) == previous


def test_worker_result_from_another_project_cannot_trigger_followup(project, monkeypatch):
    store, owner, pid = project
    req = delivery(store, owner, pid)
    jobs.enqueue(store, owner, {'action': 'progress', 'request_id': req['request_id'], 'auto_email': True})
    monkeypatch.setattr('neuroei.project_daily_email.send_daily_report',
                        lambda *_: pytest.fail('unrelated email handoff'))
    result = jobs.process_one(store, execute=lambda job, account: {
        'user_id': owner['user_id'], 'project_id': 'other', 'status': 'completed',
        'event_id': 'wrong', 'reason': 'results'})
    assert result['reason'] == 'access_denied' and not result.get('event_id')


def test_journal_estimates_require_comparable_samples_and_track_indeterminate_work(project):
    store, owner, pid = project
    clock = datetime.fromisoformat(STAMP)
    job = jobs.enqueue(store, owner, {'action': 'project_understanding', 'project_id': pid})
    checkpoint = {'stage': 'analyzing_journals', 'percent': None, 'done': 1, 'total': 3, 'document': 'one'}
    active = {**job, 'started_at': (clock - timedelta(minutes=3)).isoformat(),
              'status': 'processing', 'checkpoint': checkpoint}
    assert jobs.member_job(active)['work_observed']['analyzing_journals'] == {
        'done': 1, 'total': 3, 'document': 'one'}

    def history(duration):
        return {**active, 'status': 'completed', 'started_at': (clock - timedelta(minutes=duration)).isoformat(),
                'ended_at': STAMP}

    def eta(*samples):
        return jobs.jobs_with_progress(store, [*samples, active], worker_ready=True, clock=clock)[-1]['progress']

    wrong_size = {**history(4), 'checkpoint': {**checkpoint, 'total': 4}}
    assert eta(wrong_size, history(8), {**history(3), 'checkpoint': {}})['eta_status'] == 'insufficient_history'
    assert eta(history(1), history(2))['eta_status'] == 'beyond_history'
    assert eta(history(4), history(40))['eta_status'] == 'variable_history'
    assert eta(history(6), history(9))['eta_minutes'] == [3, 6]
    active['checkpoint'] = {**checkpoint, 'done': 0}
    assert eta(history(6), history(9))['eta_status'] == 'insufficient_history'


@pytest.mark.parametrize('bad_time', ['2026-11-06T12:00:00', 'broken'])
def test_invalid_timestamp_does_not_hide_other_jobs_or_enable_a_stale_worker(project, bad_time):
    store, owner, pid = project
    req = delivery(store, owner, pid)
    task = jobs.enqueue(store, owner, {'action': 'progress', 'request_id': req['request_id']})
    store.put('recommendation_worker', 'current', {'status': 'ready', 'updated_at': bad_time})
    assert jobs.worker_status(store)['status'] == 'offline'
    past = {**task, 'started_at': bad_time, 'ended_at': STAMP, 'status': 'completed'}
    active = {**task, 'started_at': bad_time, 'status': 'processing',
              'checkpoint': {'stage': 'searching', 'updated_at': bad_time}}
    history, running, queued = jobs.jobs_with_progress(store, [past, active, task], worker_ready=True)
    assert history == past and queued['progress']['stage'] == 'queued'
    assert running['progress']['stage'] == 'searching' and 'eta_minutes' not in running['progress']
    assert 'checkpoint_minutes' not in running['progress'] and 'elapsed_minutes' not in running['progress']


@pytest.mark.parametrize('snapshot,reason,status,error', [
    ({'image_analysis_pending': True}, 'image_analysis_pending', 'partial', '图片'),
    ({'batch_gaps': {'unprocessed': 2}}, 'extraction_partial', 'partial', '剩余日报'),
    ({}, 'feishu_documents_unavailable', 'partial', '重新读取'),
    ({'feishu': True, 'analysis_mode': 'daily'}, 'worker_failed', 'failed', '昨日'),
    ({'daily_scope_unverified': 1}, 'scope', 'partial', '日期标题'),
    ({}, 'worker_failed', 'failed', '恢复条件'),
])
def test_disabled_retry_in_project_card_is_also_rejected_by_worker_queue(project, snapshot, reason, status, error):
    store, owner, pid = project
    job = jobs.enqueue(store, owner, {'action': 'project_understanding', 'project_id': pid})
    job['snapshot'].update(snapshot)
    job.update(status=status, reason=reason, understanding_phase='incremental')
    jobs.persist_job(store, job)
    assert not jobs.member_jobs(store, [job], {})[0]['retry_available']
    with pytest.raises(ValueError, match=error):
        jobs.enqueue(store, owner, {'action': 'project_understanding_retry', 'job_id': job['job_id']})
    assert store.list('recommendation_job') == [job]


def test_explicit_retry_stays_owner_model_and_phase_bound(project):
    store, owner, pid = project
    job = jobs.enqueue(store, owner, {'action': 'project_understanding', 'project_id': pid})
    retry = {'action': 'project_understanding_retry', 'job_id': job['job_id']}
    with pytest.raises(PermissionError):
        jobs.enqueue(store, {'user_id': 'other'}, retry)
    with pytest.raises(ValueError, match='失败'):
        jobs.enqueue(store, owner, retry)
    job.update(status='failed', reason='model_not_configured')
    jobs.persist_job(store, job)
    assert not jobs.member_jobs(store, [job], {})[0]['retry_available']
    with pytest.raises(ValueError):
        jobs.enqueue(store, owner, retry)
    job.update(understanding_phase='incremental', understanding_run_id='old')
    job['snapshot']['understanding_model_config'] = {'model': 'other'}
    jobs.persist_job(store, job)
    assert not jobs.member_jobs(store, [job], {})[0]['retry_available']
    with pytest.raises(ValueError, match='方式'):
        jobs.enqueue(store, owner, retry)
    job['snapshot']['understanding_model_config'] = jobs.understanding_profile()
    jobs.persist_job(store, job)
    assert jobs.member_jobs(store, [job], {})[0]['retry_available']
    resumed = jobs.enqueue(store, owner, retry)
    assert resumed['snapshot']['retry_run_id'] == 'old'
    assert jobs.enqueue(store, owner, retry) == resumed


def test_canceled_queued_understanding_retry_does_not_consume_the_only_retry(project):
    store, owner, pid = project
    job = jobs.enqueue(store, owner, {'action': 'project_understanding', 'project_id': pid})
    job.update(status='failed', reason='model_not_configured', understanding_phase='incremental')
    jobs.persist_job(store, job)
    task = {'action': 'project_understanding_retry', 'job_id': job['job_id']}
    canceled = jobs.cancel(store, owner, jobs.enqueue(store, owner, task)['job_id'])
    assert jobs.member_jobs(store, [job, canceled], {})[0]['retry_available']
    retried = jobs.enqueue(store, owner, task)
    assert retried['status'] == 'queued' and retried['job_id'] != canceled['job_id']
    assert not jobs.member_jobs(store, [job, canceled, retried], {})[0]['retry_available']
    assert jobs.enqueue(store, owner, task) == retried


@pytest.fixture
def import_queue(project, monkeypatch):
    store, _, pid = project
    project_row = store.get('research_project', pid)
    store.put('research_project', pid, {**project_row, 'feishu': {'url': 'https://offline.invalid/folder'}})
    manifest = [{'token': 'journal', 'revision': '1'}]
    monkeypatch.setattr('neuroei.feishu_user_auth.current_grant_id', lambda *a: 'test')
    monkeypatch.setattr('neuroei.feishu_folders.freeze_folder', lambda *args: manifest)
    return {'action': 'project_understanding', 'project_id': pid}, manifest


@pytest.mark.parametrize('stage', ['attachments', 'journals', 'changed_source'])
def test_restart_schedules_only_unfinished_import_work_on_the_same_manifest(
        project, import_queue, monkeypatch, stage):
    store, owner, _ = project
    task, manifest = import_queue
    first = jobs.enqueue(store, owner, task, as_of=STAMP)
    save = jobs.persist_job

    def interrupted(store, job):
        save(store, job)
        if job['status'] == 'partial':
            raise SystemExit('crash before next batch was scheduled')

    def batch(job, account):
        if stage == 'journals':
            job['snapshot']['batch_gaps'] = {'stop_reason': 'model_budget_insufficient',
                                             'accepted': 1, 'unprocessed': 2}
            reason = 'extraction_partial'
        else:
            job['snapshot']['feishu_attachments_pending'] = 3
            reason = 'feishu_attachments_pending'
        return {'user_id': account['user_id'], 'status': 'partial', 'event_id': None, 'reason': reason}

    with monkeypatch.context() as crash:
        crash.setattr(jobs, 'persist_job', interrupted)
        with pytest.raises(SystemExit):
            jobs.process_one(store, execute=batch)
    if stage == 'changed_source':
        manifest[0]['revision'] = '2'
    jobs.reconcile_interrupted(store)
    jobs.reconcile_interrupted(store)
    active = [job for job in store.list('recommendation_job') if job['status'] == 'queued']
    if stage == 'changed_source':
        assert not active
        return
    resumed, = active
    assert resumed['created_at'] == STAMP and resumed['job_id'] != first['job_id']
    if stage == 'attachments':
        assert resumed['snapshot']['feishu_attachment_continuation']
        assert resumed['snapshot']['feishu_attachment_previous_pending'] == 3
        assert jobs.process_one(store, execute=batch)['status'] == 'partial'
        assert jobs.process_one(store, execute=None) is None


def test_explicit_retry_after_missing_documents_clears_attachment_only_mode(project, import_queue):
    store, owner, _ = project
    task, _ = import_queue
    queued = jobs.enqueue(store, owner, task, as_of=STAMP)
    queued['snapshot']['feishu_attachments_pending'] = 3
    jobs.persist_job(store, {**queued, 'status': 'partial', 'reason': 'feishu_attachments_pending'})
    second = jobs.enqueue(store, owner, task, as_of=STAMP)
    assert second['snapshot']['feishu_attachment_continuation']
    jobs.persist_job(store, {**second, 'status': 'partial', 'reason': 'feishu_documents_unavailable'})
    retry = jobs.enqueue(store, owner, task, as_of=STAMP)
    assert 'feishu_attachment_continuation' not in retry['snapshot']
    assert 'feishu_attachment_previous_pending' not in retry['snapshot']


@pytest.mark.parametrize('stage', ['images', 'brief'])
def test_explicit_import_continues_pending_images_or_truncated_brief_only_once(project, stage):
    store, owner, pid = project
    task = {'action': 'project_understanding', 'project_id': pid}
    first = jobs.enqueue(store, owner, task, as_of=STAMP)
    if stage == 'images':
        first.update(status='partial', reason='image_analysis_pending')
        first['snapshot']['image_analysis_pending'] = True
    else:
        first.update(status='completed', reason='results')
        first['snapshot']['project_brief_status'] = 'output_truncated'
    jobs.persist_job(store, first)
    second = jobs.enqueue(store, owner, task, as_of=STAMP)
    assert second['job_id'] != first['job_id'] and jobs.enqueue(store, owner, task, as_of=STAMP) == second
    jobs.persist_job(store, {**second, 'status': 'completed'})
    assert jobs.enqueue(store, owner, task, as_of=STAMP)['status'] == 'completed'


def test_queue_orders_different_timezones_by_instant_then_claims_only_once(project):
    from concurrent.futures import ThreadPoolExecutor

    store, owner, pid = project
    req = delivery(store, owner, pid)
    task = {'action': 'progress', 'request_id': req['request_id']}
    earlier = jobs.enqueue(store, owner, task, as_of=STAMP)
    later = jobs.enqueue(store, owner, {'action': 'project_understanding', 'project_id': pid},
                         as_of='2026-11-06T05:00:00Z')
    calls = []

    def complete(job, account):
        calls.append(job['job_id'])
        return {'status': 'completed', 'user_id': account['user_id'], 'event_id': None, 'reason': 'results'}

    def claim(_):
        with closing(Store(store.root)) as connection:
            return jobs.process_one(connection, execute=complete)

    assert claim(0)['job_id'] == earlier['job_id']
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(claim, range(2)))
    assert len([r for r in results if r]) == 1 and calls == [earlier['job_id'], later['job_id']]


@pytest.mark.parametrize('tamper', ['event_id', 'user_id', 'project_id', 'direction_id', 'discovery_user',
                                     'discovery_request', 'unknown_question', 'foreign_evidence'])
def test_recovery_must_recheck_saved_identity_and_evidence_before_claim(project, tamper):
    store, owner, pid = project
    event = two_papers(store, owner, pid)
    key = event['event_id']
    if tamper.startswith('discovery_'):
        field = tamper.split('_')[1] + '_id'
        event['discovery'][field] = 'other'
    elif tamper == 'unknown_question':
        event['discovery']['recommendations'][-1]['question_ids'] = ['unknown']
    elif tamper == 'foreign_evidence':
        event['discovery']['recommendations'][-1]['source_refs']['q1'] = ['foreign']
    else:
        event[tamper] = 'other'
    store.put('recommendation_event', key, event)
    with pytest.raises((PermissionError, ValueError)):
        recover_analysis(store, key, user_id=owner['user_id'], projects=[pid],
                         analyze=lambda *_: pytest.fail('unsafe reading'))
    assert not store.list('recommendation_revision')
    assert store.list('recommendation_event') == [event]


@pytest.mark.parametrize('tamper', ['request_id', 'unknown_question', 'foreign_evidence'])
def test_untrusted_discovery_never_becomes_a_checkpoint_or_starts_a_read(project, tamper):
    store, owner, pid = project
    event = two_papers(store, owner, pid)
    req = event['input']
    req['trigger']['version'] = 'v2'
    result = event['discovery']
    if tamper == 'request_id':
        result['request_id'] = 'foreign'
    elif tamper == 'unknown_question':
        result['recommendations'][-1]['question_ids'] = ['unknown']
    else:
        result['recommendations'][-1]['source_refs']['q1'] = ['foreign']
    failed = run_event(store, req, user_id=owner['user_id'], projects=[pid], discover=lambda _: result,
                       analyze=lambda *_: pytest.fail('validate all evidence before reading'))
    assert failed['status'] == 'failed' and failed['discovery'] is None


@pytest.mark.parametrize(('stage', 'completed'), [('start', 0), ('reading', 0), ('resolved', 0),
                                                ('after_read', 2), ('synthesized', 2)])
def test_cancellation_at_each_boundary_never_starts_the_next_stage(project, stage, completed):
    store, owner, pid = project
    event = two_papers(store, owner, pid)
    req = event['input']
    req['trigger']['version'] = 'v2'
    checks = {'start': 1, 'reading': 2, 'resolved': 3, 'after_read': 6, 'synthesized': 7}
    calls = 0

    def stop():
        nonlocal calls
        calls += 1
        return calls >= checks[stage]

    result = run_event(store, req, user_id=owner['user_id'], projects=[pid], discover=lambda _: event['discovery'],
                       analyze=finished, should_stop=stop, synthesize=lambda *_: {'status': 'completed'})
    assert result['reason'] == 'canceled' and result['warnings'] == ['canceled_by_user']
    assert len(result['analyses']) == completed
    assert ('synthesis' in result) == (stage == 'synthesized')
    assert store.get('recommendation_event', result['event_id']) == result


@pytest.mark.parametrize('payload', [
    {'action': 'progress'}, {'action': 'progress', 'request_id': 'x', 'auto_email': 'no'},
    {'action': 'direction_daily'}, {'action': 'reading_recovery'}, {'action': 'project_understanding'},
    {'action': 'project_understanding', 'project_id': '', 'auto_dispatch': 'yes'},
    {'action': 'project_understanding', 'project_id': '', 'analysis_mode': 'unknown'},
    {'action': 'project_understanding', 'project_id': '', 'analysis_mode': 'daily'},
    {'action': 'project_understanding_retry'}, {'action': 'unknown'},
])
def test_reject_invalid_job_before_persisting(project, payload):
    store, owner, pid = project
    if 'project_id' in payload:
        payload = {**payload, 'project_id': pid}
    with pytest.raises(ValueError):
        jobs.enqueue(store, owner, payload, as_of=STAMP)
    assert not store.list('recommendation_job')


@pytest.mark.parametrize('fault', ['foreign', 'missing', 'revoked', 'disabled'])
def test_resume_rechecks_event_before_skipping_or_executing(project, monkeypatch, fault):
    store, owner, pid = project
    req = delivery(store, owner, pid)
    job = jobs.enqueue(store, owner, {'action': 'progress', 'request_id': req['request_id']})
    event = {'status': 'processing', 'user_id': 'another', 'project_id': pid, 'event_id': 'foreign'}
    if fault != 'missing':
        store.put('recommendation_event', 'foreign', event)
    job.update(event_id='foreign', resume_event_id='foreign')
    store.put('recommendation_job', job['job_id'], job)
    if fault == 'revoked':
        monkeypatch.setattr(jobs.accounts, 'projects_for', lambda *_: set())
    elif fault == 'disabled':
        monkeypatch.setattr(jobs.accounts, 'find', lambda *_: None)
    else:
        monkeypatch.setattr(jobs, 'automatic_project_enabled', lambda *_: False)
    result = jobs.process_one(store, execute=lambda *_: pytest.fail('unauthorized execution'))
    if fault != 'missing':
        assert store.get('recommendation_event', 'foreign') == event
    assert result['status'] in {'failed', 'skipped'} and not result.get('event_id')
    assert not result.get('resume_event_id')


def test_reading_uses_only_bounded_named_journal_excerpts():
    from neuroei.recommendation_events import read_paper

    req = request()
    req['constraints']['_journal_advice_excerpts'] = {'injected': ['not a source']}
    quotes = {str(i): {'quote': str(i)*1000} for i in range(8)}
    req['research_questions'][0]['source_refs'] = ['absent', '1', '1', *list(quotes)[2:]]
    received = []

    def analyze(paper, scoped):
        received.append(scoped['constraints'].get('_journal_advice_excerpts'))
        return finished(paper, scoped)

    for sources in (quotes, None):
        read_paper(analyze, sample_candidate(), req, journal_sources=sources)
    assert received == [{'q1': [str(i)*800 for i in range(1, 7)]}, None]
    assert 'injected' in req['constraints']['_journal_advice_excerpts']


DIRECTION_INPUT = {'title': 'Fixture', 'questions': ['Control?', 'Vision?'],
                   'public_queries': ['robot control', 'machine vision'],
                   'query_question_links': {'robot control': [1], 'machine vision': [2]}}


@pytest.mark.parametrize('changes', [
    {'questions': ['Control?', 'Control?']},
    {'public_queries': ['robot control', 'robot control']},
    {'query_question_links': {'robot control': [1]}},
    {'query_question_links': {'robot control': [1], 'machine vision': [1]}},
    {'query_question_links': {'robot control': [True], 'machine vision': [2]}},
    {'public_queries': ['robot', 'machine vision'], 'query_question_links': {'robot': [1], 'machine vision': [2]}},
])
def test_invalid_query_map_never_publishes_direction(project, changes):
    store, owner, _ = project
    with pytest.raises(ValueError):
        pipeline.save_direction_for_account(store, owner, {**DIRECTION_INPUT, **changes})
    assert not store.list('direction_current')


def test_query_plan_cannot_be_cross_linked_between_same_owner_directions(project):
    store, owner, _ = project
    first, second = [pipeline.save_direction_for_account(store, owner, {**DIRECTION_INPUT, 'title': title})
                     for title in ('first', 'second')]
    left, right = [item['direction_id']+':'+item['version'] for item in (first, second)]
    store.put('direction_query_current', left, store.get('direction_query_current', right))
    with pytest.raises(ValueError, match='Query plan'):
        pipeline.saved_direction_configuration(store, owner, first['direction_id'])


@pytest.mark.parametrize(('changes', 'limit', 'message'), [
    ({}, 0, 'must be positive'), ({'reason': 'recovering'}, None, 'in progress'),
    ({'discovery': None}, None, 'No discovery checkpoint'),
])
def test_recovery_rejected_before_spending_an_attempt(project, changes, limit, message):
    store, owner, pid = project
    event = two_papers(store, owner, pid)
    event.update(changes)
    key = event['event_id']
    store.put('recommendation_event', key, event)
    with pytest.raises(ValueError, match=message):
        recover_analysis(store, key, user_id=owner['user_id'], projects=[pid], max_attempts=limit, analyze=finished)
    assert store.get('recommendation_event', key) == event
    assert not store.list('recommendation_revision')


def test_retry_after_one_reading_failed_only_repeats_the_failed_paper(project):
    store, owner, pid = project
    event = two_papers(store, owner, pid)
    first, second = [row['paper_id'] for row in event['discovery']['recommendations']]
    calls = []

    def read(paper, req):
        calls.append(paper['paper_id'])
        if len(calls) == 1:
            raise RuntimeError('offline')
        return finished(paper, req)

    def retry():
        return recover_analysis(store, event['event_id'], user_id=owner['user_id'], projects=[pid], analyze=read)

    partial = retry()
    assert partial['errors'] == [{'paper_id': first, 'reason': 'analysis_failed'}]
    complete = retry()
    assert complete['status'] == 'completed' and not complete['errors']
    assert retry() == complete and calls == [first, second, first]


@pytest.mark.parametrize('case', ['existing', 'missing', 'foreign', 'subset'])
def test_sync_returns_only_the_reviewed_request_without_rediscovery(project, monkeypatch, case):
    from neuroei.recommendation_events import event_id

    store, owner, pid = project
    req = delivery(store, owner, pid)
    if case == 'subset':
        run_event(store, req, user_id=owner['user_id'], projects=[pid], discover=empty)
        req['research_questions'][0]['id'] = 'alternate'
    if case != 'missing':
        event = run_event(store, req, user_id=owner['user_id'], projects=[pid], discover=empty)
        if case == 'foreign':
            store.put('recommendation_event', event_id(req), {**event, 'user_id': 'different'})
    monkeypatch.setattr(pipeline, 'understand', lambda *a, **kw: {
        'reason': 'repeated', 'request': req, 'dispatch_recommendation': False})

    def replay():
        return pipeline.progress(store, SimpleNamespace(records=[]), extractor=None, sources=None,
                                 user_id=owner['user_id'], project_id=pid, projects=[pid],
                                 as_of=STAMP, require_review=False)['event']

    if case == 'foreign':
        with pytest.raises(PermissionError):
            replay()
    else:
        assert replay() == (None if case == 'missing' else event)


@pytest.mark.parametrize('case', ['invalid_owner', 'background', 'missing_ref', 'authorized'])
def test_automatic_progress_checks_authorization_and_evidence_before_discovery(project, monkeypatch, case):
    store, owner, pid = project
    req = delivery(store, owner, pid)
    uid = owner['user_id']
    calls = []
    refs = {ref: {'quote': 'text'} for q in req['research_questions'] for ref in q['source_refs']}
    result = {'reason': 'background_context_saved' if case == 'background' else 'updated',
              'request': req, 'dispatch_recommendation': True, 'trigger_details': {},
              'source_refs': {} if case == 'missing_ref' else refs}
    batch = SimpleNamespace(records=[SimpleNamespace(user_id='another' if case == 'invalid_owner' else uid,
                                                     project_id=pid)])

    def discover(wire, *a, **kw):
        calls.append(wire['request_id'])
        return SimpleNamespace(model_dump=lambda **kw: empty(wire))

    monkeypatch.setattr(pipeline, 'understand', lambda *a, **kw: result)
    monkeypatch.setattr(pipeline, 'discover', discover)

    def dispatch():
        return pipeline.progress(store, batch, extractor=None, sources=None, user_id=uid, project_id=pid,
                                 projects=[pid], as_of=STAMP, require_review=False)['event']

    if case in ('invalid_owner', 'missing_ref'):
        with pytest.raises(PermissionError if case == 'invalid_owner' else ValueError):
            dispatch()
    elif case == 'background':
        assert dispatch() is None
    else:
        assert dispatch()['basis']['source_refs'] == refs
    assert calls == ([req['request_id']] if case == 'authorized' else [])


@pytest.mark.parametrize('operation', ['cancel', 'claim', 'reconcile', 'stale_worker'])
def test_inconsistent_job_key_cannot_replace_another_users_task(project, operation):
    store, owner, pid = project
    task = jobs.enqueue(store, owner, {'action': 'project_understanding', 'project_id': pid})
    other = {**task, 'job_id': 'other', 'user_id': 'other-user', 'status': 'completed'}
    store.put('recommendation_job', 'other', other)
    key = task['job_id']
    corrupt = {**task, 'job_id': 'other'}
    if operation == 'reconcile':
        corrupt['status'] = 'processing'
    store.put('recommendation_job', key, corrupt)
    if operation == 'cancel':
        with pytest.raises(PermissionError):
            jobs.cancel(store, owner, key)
    elif operation == 'stale_worker':
        with pytest.raises(PermissionError):
            jobs.persist_job(store, corrupt)
    else:
        if operation == 'claim':
            jobs.process_one(store, execute=lambda *_: pytest.fail('wrong task identifier'))
        else:
            jobs.reconcile_interrupted(store)
        rejected = store.get('recommendation_job', key)
        assert rejected['status'] == 'failed' and rejected['reason'] == 'access_denied'
    assert store.get('recommendation_job', 'other') == other


@pytest.mark.parametrize('checkpoint', ['missing', 'pending_retry', 'committed'])
def test_project_progress_handles_checkpoint_gaps_without_replaying_old_results(project, checkpoint):
    store, owner, pid = project
    event = two_papers(store, owner, pid)
    job = {'status': 'processing', 'user_id': owner['user_id'], 'job_id': 'active',
           'snapshot': {'project_id': pid}, 'action': 'progress', 'event_id': event['event_id']}
    if checkpoint == 'missing':
        job['event_id'] = 'not-created'
    elif checkpoint == 'pending_retry':
        job['action'] = 'discovery_recovery'
    result, = jobs.jobs_with_progress(store, [job], worker_ready=True)
    assert result['progress']['stage'] == ('finalizing' if checkpoint == 'committed' else 'preparing')


def test_automatic_followup_skips_other_projects_and_unavailable_imports(project, monkeypatch):
    store, owner, pid = project
    req = delivery(store, owner, pid)
    delivery_row = store.get('recommendation_delivery', req['request_id'])
    delivery_row['request']['constraints']['query_question_ids'] = {'robot control': ['q1']}
    store.put('recommendation_delivery', req['request_id'], delivery_row)
    store.put('recommendation_delivery', 'another', {**delivery_row, 'project_id': 'foreign'})
    job = jobs.enqueue(store, owner, {'action': 'project_understanding', 'project_id': pid})
    job.update(status='completed', automatic_followup={'request_ids': ['another', req['request_id']],
                                                      'continue_import': True})
    jobs.persist_job(store, job)
    original = jobs.enqueue

    def enqueue(store, owner, payload, **kw):
        if payload['action'] == 'project_understanding':
            raise ValueError('offline')
        return original(store, owner, payload, **kw)

    monkeypatch.setattr(jobs, 'enqueue', enqueue)
    jobs.reconcile_interrupted(store)
    jobs.reconcile_interrupted(store)
    queued, = [j for j in store.list('recommendation_job') if j['status'] == 'queued']
    assert queued['snapshot']['request']['request_id'] == req['request_id']
    assert 'automatic_followup' not in store.get('recommendation_job', job['job_id'])


@pytest.mark.parametrize('fault', ['missing_id', 'missing_event', 'foreign'])
def test_budget_retry_does_not_take_its_limit_from_an_unrelated_checkpoint(project, fault):
    store, owner, pid = project
    job = jobs.enqueue(store, owner, {'action': 'project_understanding', 'project_id': pid})
    job.update(reason='model_budget_insufficient')
    if fault != 'missing_id':
        job.update(event_id='previous')
    if fault == 'foreign':
        store.put('recommendation_event', 'previous', {'project_id': 'another', 'user_id': owner['user_id'],
                                                     'input': {'required_calls': 500}})
    assert jobs.understanding_budget_details(store, job) == {}
    assert jobs.retry_call_limit(store, job, {'understanding_call_limit': 5}) is None
