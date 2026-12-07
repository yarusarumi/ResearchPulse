from types import SimpleNamespace

import pytest

from neuroei.discovery import select_recommendations
from neuroei.discovery_adaptive import expand_empty_discovery
from neuroei.discovery_contract import Candidate, RecommendationRequest
from neuroei.discovery_reviewed_ranker import ReviewedPaperFlowRanker, order_reviewed_matches
from test_recommendation_events import empty, request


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
