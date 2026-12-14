from types import SimpleNamespace

import pytest
from recommendation_samples import empty, request

from neuroei.discovery import select_recommendations
from neuroei.discovery_adaptive import expand_empty_discovery
from neuroei.discovery_contract import Candidate, RecommendationRequest
from neuroei.discovery_reviewed_ranker import ReviewedPaperFlowRanker, order_reviewed_matches


def candidate(paper_id, title):
    return Candidate(paper_id=f'arxiv:{paper_id}', paper_version='v1', title=title,
                     authors=[], doi=None, arxiv_id=paper_id, venue=None, published_at=None,
                     date_basis=None, abstract=None, original_links=[f'https://arxiv.org/abs/{paper_id}v1'],
                     fulltext_links=[f'https://arxiv.org/pdf/{paper_id}v1'], sources=[], versions=['v1'])


def test_truncated_pilots_allow_targeted_search_despite_other_source_failures():
    req = request()
    query = 'robot memory manipulation'
    req['queries'] = [query]
    req['research_questions'] = [req['research_questions'][0]]
    req['constraints'] = {'query_question_ids': {query: ['q1']}}
    transfer = candidate('2608.11233', 'Recurrent Depth in Language Models')
    direct = candidate('2611.00001', 'Robot Memory for Manipulation')

    def recommendation(paper, applicability):
        return {'paper_id': paper.paper_id, 'question_ids': ['q1'],
                'applicability_review': {'applicability': applicability}}

    truncated = {'source': 'arxiv', 'query': query, 'status': 'partial', 'count': 10, 'truncated': True}
    failed = {'source': 'crossref', 'query': query, 'status': 'failed', 'count': 0, 'truncated': False}
    first = {**empty(req), 'status': 'partial', 'source_runs': [truncated, failed],
             'candidates': [transfer.model_dump(mode='json')],
             'recommendations': [recommendation(transfer, 'reference')],
             'audit': {'query_pilots': {query: {'hits': [], 'direct_question_ids': []}}}}
    followup = 'robot memory paired manipulation trials'
    calls = []

    def plan(context):
        calls.append('plan')
        assert context['query_targets'] == [{'seed': query, 'question_ids': ['q1']}]
        assert context['pilot_results'][query]['sources'] == [
            {'source': 'arxiv', 'count': 10, 'status': 'partial'},
            {'source': 'crossref', 'count': 0, 'status': 'failed'},
        ]
        return {'queries': [{'seed': query, 'query': followup}]}

    def run(next_req, count):
        calls.append('run')
        assert next_req['queries'][:count] == [followup]
        return {**empty(req), 'candidates': [direct.model_dump(mode='json')],
                'recommendations': [recommendation(direct, 'direct')]}

    result = expand_empty_discovery(req, first, plan=plan, run=run, strategy='per_question')
    assert calls == ['plan', 'run']
    assert result['recommendations'] == [recommendation(direct, 'direct')]
    assert result['source_runs'] == [truncated, failed]
    assert result['audit']['adaptive_search']['newly_covered_question_ids'] == ['q1']

    all_failed = {**first, 'source_runs': [{**truncated, 'count': 0}, failed]}
    assert expand_empty_discovery(req, all_failed, plan=plan, run=run, strategy='per_question') is all_failed
    assert calls == ['plan', 'run']


@pytest.mark.parametrize('evidence_version, expected_paper_id', [
    ('v1', 'arxiv:2611.00001'),
    ('v2', 'arxiv:2608.11233'),
])
def test_reference_does_not_fill_the_direct_fulltext_review_budget(evidence_version, expected_paper_id):
    req = RecommendationRequest.model_validate({**request(), 'max_recommendations': 1})
    direct = candidate('2611.00001', 'Robot Memory for Manipulation')
    reference = {'paper_id': 'arxiv:2608.11233', 'question_ids': ['q1'],
                 'applicability_review': {'applicability': 'reference'}}
    accepted = [reference]
    seed = {'paper_id': direct.paper_id, 'ranking_basis': {}}
    excerpt = 'The robot selected a target after receiving a delayed instruction.'
    evidence = {'scope': 'fulltext', 'paper_version': evidence_version, 'page_no': 3,
                'url': 'https://arxiv.org/pdf/2611.00001v1', 'text': excerpt, 'matched_text': excerpt}

    def fulltext_review(request, paper, remaining):
        assert paper == direct and remaining == {'q1'}
        return {'q1': [evidence]}, 'evidence_found'

    fulltext_review.client = SimpleNamespace(run_id='fixture-review')
    ranker = ReviewedPaperFlowRanker(SimpleNamespace(policy={}), {}, fulltext_review=fulltext_review)
    args = req, [seed], {direct.paper_id: direct}, accepted, {direct.paper_id: 'applicability_insufficient'}, {}
    statuses = ranker._rescue(*args)
    [selected] = select_recommendations(req, accepted)
    assert selected['paper_id'] == expected_paper_id
    if evidence_version == 'v1':
        assert statuses == {direct.paper_id: 'evidence_found'}
        assert selected['applicability_review']['applicability'] == 'direct'
        assert selected['matched_evidence'] == [evidence]
    else:
        assert statuses == {direct.paper_id: 'question_evidence_insufficient'}
        assert selected == reference

def test_public_query_breaks_ranking_ties_without_promoting_reference():
    query = 'binder clip'
    req = RecommendationRequest.model_validate({
        **request(), 'queries': [query], 'constraints': {'query_question_ids': {query: ['q1']}},
        'max_recommendations': 1,
    })
    papers = [
        candidate('2611.00001', 'Imitation learning on tableware'),
        candidate('2611.00002', 'Binder clip robot grasping'),
        candidate('2611.00003', 'Steel fatigue and coating tests carried out with a binder clip'),
        candidate('2611.00004', 'Force feedback in placement'),
        candidate('2611.00005', 'Robot navigation with lidar'),
        candidate('2611.00006', 'An instrument calibration procedure'),
        candidate('2611.00007', 'Improving visual tracking'),
    ]
    rows = [{'paper_id': paper.paper_id, 'question_ids': ['q1'],
             'applicability_review': {'applicability': 'reference' if index == 2 else 'direct'}}
            for index, paper in enumerate(papers)]
    lookup = {paper.paper_id: paper for paper in papers}
    selected = select_recommendations(req, order_reviewed_matches(req, rows, lookup))
    assert selected == [rows[1]]
    assert select_recommendations(req, order_reviewed_matches(req, [rows[2], rows[0]], lookup)) == [rows[0]]


@pytest.fixture
def pilot():
    req = request()
    req['queries'] = ['robot memory']
    req['max_recommendations'] = 3
    first = {**empty(req), 'source_runs': [{'source': 'arxiv', 'query': 'robot memory', 'status': 'empty',
                                           'count': 0, 'truncated': False}]}
    return req, first


def proposal(_):
    return {'queries': [{'seed': 'robot memory', 'query': 'delayed memory task'}]}


def add_match(result, pid, questions, kind='direct', coverage='core'):
    paper = candidate(pid, 'Study ' + pid).model_dump(mode='json')
    result['candidates'].append(paper)
    result['recommendations'].append({'paper_id': paper['paper_id'], 'question_ids': questions,
        'applicability_review': {'applicability': kind, 'coverage': coverage, 'decision': '选择对照',
                                 'experiment_quote': 'Measured delayed performance.'}})
    return result['recommendations'][-1]


@pytest.mark.parametrize('strategy', ['baseline', 'prompt_only', 'per_question'])
def test_one_bounded_followup_even_when_replayed_with_no_matches(pilot, strategy):
    req, first = pilot
    events = []

    def run(patched, count):
        assert patched['queries'][:count] == ['delayed memory task']
        return {**empty(req), 'status': 'partial', 'warnings': ['query_limit_truncated'],
                'source_runs': first['source_runs'], 'audit': {'paid_model_calls': 1, 'model_calls': 2}}

    result = expand_empty_discovery(req, first, plan=proposal, run=run, strategy=strategy,
                                    on_progress=events.append)
    assert events == ['planning_followup_search']
    assert result['status'] == 'completed' and result['audit']['paid_model_calls'] == 1
    assert not result['audit']['adaptive_search']['used_followup_recommendations']
    assert expand_empty_discovery(req, result, plan=proposal, run=run, strategy=strategy) is result


def test_failed_or_weak_pilot_keeps_the_existing_measured_comparison(pilot):
    req, first = pilot
    # Another public phrase for the same question triggered the second pass.
    first['audit']['query_pilots'] = {'robot memory': {'hits': [], 'direct_question_ids': []}}
    core = add_match(first, '2511.90001', ['q1'])
    contrast = add_match(first, '2511.90002', ['q1'], 'reference', 'complementary')
    second = empty(req)
    add_match(second, '2511.90003', ['q1'], 'reference', None)
    result = expand_empty_discovery(req, first, plan=proposal, run=lambda *_: second, strategy='per_question')
    assert result['recommendations'] == [core, contrast]
    assert result['audit']['adaptive_search']['uncovered_question_ids'] == []


def test_adaptive_priority_and_provenance_with_duplicate_candidates(pilot):
    req, first = pilot
    first_question, = req['research_questions']
    for key, priority in [('q2', 8), ('q3', 4)]:
        req['research_questions'].append(dict(first_question, id=key, priority=priority))
    req['max_recommendations'] = 2
    req['constraints'] = {'query_question_ids': {'robot memory': ['q2', 'q3']},
                          'question_evidence_gates': {'q1': {}, 'q2': {'query_refs': ['robot memory']}}}
    add_match(first, '2601.90001', ['q1'])
    add_match(first, '2601.90002', ['q1'])
    second = empty(req)
    winner = add_match(second, '2601.90003', ['q2'])
    other = add_match(second, '2601.90004', ['q3'])

    def run(patched, count):
        assert list(patched['constraints']['question_evidence_gates']) == ['q2']
        assert [q['id'] for q in patched['research_questions']] == ['q2', 'q3']
        return second

    merged = expand_empty_discovery(req, first, plan=proposal, run=run, strategy='per_question')
    assert merged['recommendations'] == [winner, other]
    assert merged['audit']['adaptive_search']['uncovered_question_ids'] == ['q1']
    second['recommendations'][0]['question_ids'].append('q3')
    second['candidates'][0].update(doi='10.1234/duplicate')
    first['candidates'][0].update(doi='10.1234/duplicate')
    merged = expand_empty_discovery(req, first, plan=proposal, run=run, strategy='per_question')
    assert merged['recommendations'] == [winner, first['recommendations'][1]]
    assert merged['candidates'][0] == second['candidates'][0]


@pytest.mark.parametrize('stage', ['original', 'followup', 'question'])
def test_scope_changes_do_not_cross_the_followup_boundary(pilot, stage):
    req, first = pilot
    second = empty(req)
    if stage == 'question':
        add_match(second, '2510.90001', ['not-a-requested-question'])
    else:
        (first if stage == 'original' else second)['user_id'] = 'other'
    with pytest.raises(ValueError, match='scope'):
        expand_empty_discovery(req, first, plan=proposal, run=lambda *_: second, strategy='per_question')


@pytest.mark.parametrize(('failure', 'expected'), [
    ('invalid', 'no_usable_queries'), ('plan', 'planning_failed'), ('lookup', 'search_failed'),
    ('cancel_plan', 'canceled'), ('cancel_lookup', 'canceled'), ('stop_before', 'canceled'), ('stop_after', 'canceled')])
def test_failed_and_canceled_followups_keep_the_first_result_and_cost(pilot, failure, expected):
    from neuroei.llm import ModelFailure

    req, first = pilot
    first['audit'] = {'paid_model_calls': 1, 'model_calls': 1}
    initial = add_match(first, '2610.90000', ['q1'], 'reference', None)
    stopped = False

    def plan(context):
        nonlocal stopped
        if failure == 'plan':
            raise ValueError('private')
        if failure == 'cancel_plan':
            raise ModelFailure('stopped', reason='canceled_by_user')
        if failure == 'invalid':
            return {'queries': [{'seed': 'robot memory', 'query': q}
                                for q in ['robot memory', 'unrelated learning', 'memory OR language']]}
        stopped = failure == 'stop_before'
        return proposal(context)

    def run(*_):
        nonlocal stopped
        assert not stopped
        if failure == 'cancel_lookup':
            raise ModelFailure('stopped', reason='canceled_by_user')
        if failure == 'lookup':
            raise OSError('private')
        stopped = True
        return {**empty(req), 'audit': {'paid_model_calls': 2, 'model_calls': 2}}

    plan.calls = 1
    result = expand_empty_discovery(req, first, plan=plan, run=run, should_stop=lambda: stopped)
    audit = result['audit']
    assert audit['adaptive_search']['status'] == expected
    assert result['recommendations'] == [initial] and 'private' not in str(audit)
    assert audit['paid_model_calls'] == (4 if failure == 'stop_after' else 2)


def test_public_followup_request_is_audited_without_sending_private_questions(tmp_path, monkeypatch, pilot):
    from contextlib import closing

    from model_samples import replay_client

    from neuroei import ai_backend
    from neuroei.discovery_adaptive import FlashQueryPlanner
    from neuroei.store import Store

    req, first = pilot

    def answer(system, payload):
        assert 'query_targets' in system and payload['query_targets'][0]['question_ids'] == ['q1']
        assert req['user_id'] not in str(payload)
        assert req['research_questions'][0]['description'] not in str(payload)
        return proposal(payload)

    with closing(Store(tmp_path)) as store:
        client = replay_client(store, answer, calls=1)
        monkeypatch.setattr(ai_backend, 'text_client', lambda *a, **kw: client)
        plan = FlashQueryPlanner(store, 'fixture')
        output = expand_empty_discovery(req, first, plan=plan, run=lambda *_: empty(req), strategy='per_question')
        assert plan.calls == 1 and output['audit']['paid_model_calls'] == 1
        assert output['audit']['adaptive_search']['searched_question_ids'] == ['q1']
