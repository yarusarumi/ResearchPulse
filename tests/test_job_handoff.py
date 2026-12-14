"""Replay the durable journal-to-review handoff without providers or external calls."""
import json
import runpy
import sys

import pytest
import test_job_lifecycle as lifecycle
from recommendation_samples import empty, request

from neuroei import recommendation_handoff as handoff
from neuroei import recommendation_jobs as jobs

project = lifecycle.project


@pytest.fixture
def pending(project):
    store, owner, pid = project
    uid = owner['user_id']
    scope = {'user_id': uid, 'project_id': pid}
    questions = [{'id': f'q{i}', 'priority': 2 if i == 2 else 1, 'description': f'Question {i}',
                  'source_refs': [f'r{i}']} for i in range(1, 7)]
    terms = {'Robot control': ['q1'], 'robot  control': ['q2'], 'sensing': ['q3'], 'dynamics': ['q4'],
             'motion': ['q5'], 'localization': ['q6']}
    gates = {qid: {'source_refs': [qid.replace('q', 'r')], 'query_refs': [term],
                   'all_of': [{'any_of': ['model']}, {'any_of': ['verification']}]}
             for term, (qid,) in terms.items()}
    req = {**request(), **scope, 'research_questions': questions, 'queries': list(terms),
           'constraints': {'query_question_ids': terms, 'question_evidence_gates': gates}}
    run = {**scope, 'request': req, 'status': 'completed', 'as_of': req['as_of'],
           'trigger_details': {'selection': 'explicit_import'},
           'source_refs': {q['source_refs'][0]: {'quote': f"evidence {q['id']}"} for q in questions}}
    store.put('understanding_run', 'run', run)
    return run


def test_interruption_between_delivery_and_ack_is_idempotent(project, pending, monkeypatch):
    store, owner, pid = project
    scope = {'user_id': owner['user_id'], 'project_id': pid, 'projects': [pid]}

    def crash(*args, **kwargs):
        raise SystemExit('receipt not yet committed')

    with monkeypatch.context() as stop:
        stop.setattr(handoff, 'acknowledge_recommendation_request', crash)
        with pytest.raises(SystemExit):
            handoff.receive_pending(store, **scope)
    saved, = store.list('recommendation_delivery')
    assert saved['status'] == 'awaiting_review' and not store.list('understanding_delivery')
    assert handoff.receive_pending(store, **scope) == [saved]
    assert handoff.receive_pending(store, **scope) == []
    assert store.list('understanding_delivery')[0]['event_id'] == saved['receipt_id']
    assert not store.list('recommendation_event')


@pytest.mark.parametrize('fault', ['project', 'missing_ref', 'replaced_ref'])
def test_receipt_rejects_changed_scope_or_unresolved_evidence_before_ack(project, pending, fault):
    store, owner, pid = project
    req = pending['request']
    if fault == 'project':
        req['project_id'] = 'also-granted'
    elif fault == 'missing_ref':
        pending['source_refs'].pop('r2')
    else:
        store.put('recommendation_delivery', req['request_id'],
                  {**pending, 'request_id': req['request_id'], 'source_refs': {'r2': {'quote': 'foreign'}}})
    store.put('understanding_run', 'run', pending)
    with pytest.raises((PermissionError, ValueError)):
        handoff.receive_pending(store, user_id=owner['user_id'], project_id=pid, projects=[pid, 'also-granted'])
    assert not store.list('understanding_delivery')
    if fault != 'replaced_ref':
        assert not store.list('recommendation_delivery')


@pytest.mark.parametrize('field', ['user_id', 'project_id', 'request_id'])
def test_stale_receipt_cannot_dispatch_or_queue_a_request(project, pending, field):
    store, owner, pid = project
    uid = owner['user_id']
    saved, = handoff.receive_pending(store, user_id=uid, project_id=pid, projects=[pid])
    key = saved['request_id']
    store.put('recommendation_delivery', key, {**saved, field: 'other'})
    with pytest.raises(PermissionError):
        jobs.enqueue(store, owner, {'action': 'progress', 'request_id': key})
    with pytest.raises(PermissionError):
        handoff.dispatch_reviewed(store, key, user_id=uid, projects=[pid],
                                  discover=lambda req: pytest.fail('unapproved discovery'))
    assert not store.list('recommendation_job') and not store.list('recommendation_event')


def test_initial_review_is_scoped_ranked_and_dispatches_only_approved_evidence(project, pending):
    store, owner, pid = project
    uid = owner['user_id']
    saved, = handoff.receive_pending(store, user_id=uid, project_id=pid, projects=[pid])
    assert not handoff.initial_review_questions(store, saved)
    scope = {'user_id': uid, 'project_id': pid}
    store.put('understanding_state', pending['request']['trigger']['version'], {**scope, 'parent_version': 'base'})
    parent = {**scope, 'reason': 'background_context_saved'}
    store.put('understanding_run', 'base', {**parent, 'project_id': 'other'})
    assert not handoff.initial_review_questions(store, saved)
    store.put('understanding_run', 'base', parent)
    assert handoff.initial_review_questions(store, saved) == ['q2', 'q3', 'q4', 'q5']
    task = {'action': 'progress', 'request_id': saved['request_id']}
    queued = jobs.enqueue(store, owner, task)
    questions = queued['snapshot']['review_question_ids']
    assert questions == ['q2', 'q3', 'q4', 'q5']
    with pytest.raises(ValueError, match='已经提交'):
        jobs.enqueue(store, owner, {**task, 'question_ids': ['q1']})

    def examine(req):
        assert req['queries'] == ['robot  control', 'sensing', 'dynamics', 'motion']
        assert set(req['constraints']['question_evidence_gates']) == set(questions)
        return empty(req)

    event = handoff.dispatch_reviewed(store, saved['request_id'], user_id=uid, projects=[pid],
                                      discover=examine, question_ids=questions)
    assert set(event['basis']['source_refs']) == {'r2', 'r3', 'r4', 'r5'}
    assert store.get('recommendation_delivery', saved['request_id'])['status'] == 'dispatched'
    assert store.get('recommendation_job', queued['job_id']) == queued


def test_invalid_explicit_review_never_silently_dispatches_all_questions(project, pending):
    store, owner, pid = project
    saved, = handoff.receive_pending(store, user_id=owner['user_id'], project_id=pid, projects=[pid])
    for selection in ([], ['q1', 'q1'], ['unknown'], [True], None):
        with pytest.raises(ValueError):
            jobs.enqueue(store, owner, {'action': 'progress', 'request_id': saved['request_id'],
                                        'question_ids': selection})
    assert not store.list('recommendation_job')
    saved['request']['constraints']['query_question_ids'].pop('sensing')
    scope = {'user_id': owner['user_id'], 'project_id': pid}
    store.put('understanding_state', pending['request']['trigger']['version'], {**scope, 'parent_version': 'base'})
    store.put('understanding_run', 'base', {**scope, 'reason': 'bootstrap_completed'})
    assert not handoff.initial_review_questions(store, saved)
    with pytest.raises(ValueError, match='检索词'):
        handoff.select_review_questions(saved['request'], ['q3'])


def test_handoff_cli_only_receives_pending_requests(project, pending, monkeypatch, capsys):
    store, owner, pid = project
    monkeypatch.delitem(sys.modules, handoff.__name__)
    argv = ['handoff', '--store', str(store.root), '--user-id', owner['user_id'], '--project-id', pid]
    monkeypatch.setattr(sys, 'argv', argv)
    for ids in ([pending['request']['request_id']], []):
        runpy.run_module(handoff.__name__, run_name='__main__')
        assert json.loads(capsys.readouterr().out) == {'received': len(ids), 'requests': ids,
                                                       'state': 'awaiting_review', 'model_calls': 0}
    argv[2] = str(store.root/'missing')
    with pytest.raises(SystemExit, match='2'):
        runpy.run_module(handoff.__name__, run_name='__main__')
    assert not (store.root/'missing').exists()
