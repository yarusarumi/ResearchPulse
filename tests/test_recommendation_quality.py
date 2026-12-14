"""Selection and evidence checks with frozen inputs at the ranking boundary."""
from types import SimpleNamespace

import pytest
from recommendation_samples import request

from neuroei.discovery import (
    already_recommended,
    candidate,
    merge,
    paper_history_keys,
    select_recommendations,
)
from neuroei.discovery_contract import RecommendationRequest
from neuroei.discovery_review import document_fingerprint, request_fingerprint
from neuroei.discovery_reviewed_ranker import ReviewedPaperFlowRanker, order_reviewed_matches
from neuroei.models import PaperRecord


def paper(pid, abstract='', version='metadata'):
    return PaperRecord(paper_id=pid, version=version, title='A study of repeatability',
                       abstract=abstract, published='', sources=['crossref:Journal'], url='https://doi.org/'+pid[4:])


def test_primary_evidence_precedes_partial_match_without_promoting_transfer():
    req = RecommendationRequest.model_validate(request())
    papers = {str(i): paper(str(i), 'Shared original experiment.') for i in range(3)}
    rows = [{'paper_id': pid, 'question_ids': ['q1'], 'applicability_review': {
        'applicability': 'reference' if pid == '0' else 'direct', 'coverage': 'partial' if pid == '1' else 'core'
    }} for pid in papers]
    assert order_reviewed_matches(req, rows, papers)[0] == rows[2]


def test_equivalent_metadata_retains_abstract_independently_of_arrival_order():
    bare = paper('doi:10.1234/alignment')
    rich = bare.model_copy(update={'abstract': 'Repeatability data.', 'sources': ['openalex:Journal']})
    for batch in ([bare, rich], [rich, bare]):
        group, = merge(batch)
        match = candidate(group)
        assert match.abstract == rich.abstract
        assert [s['source'] for s in match.sources if s['selected_document']] == rich.sources
    # Never move an older version's text to a newer record.
    old = paper('arxiv:2101.01234', 'Deprecated result.', 'v1')
    current = paper(old.paper_id, version='v2')
    assert candidate([current, old]).abstract is None


def test_pubmed_backfills_missing_abstract_without_overriding_original():
    original = paper('doi:10.1234/recovered', 'Publisher text.')
    backfill = original.model_copy(update={'abstract': 'PubMed text.', 'sources': ['pubmed-exact:Journal'],
                                           'url': 'https://a.test/'})
    assert candidate([backfill, original]).abstract == original.abstract
    assert candidate([original.model_copy(update={'abstract': ''}), backfill]).abstract == backfill.abstract


@pytest.mark.parametrize('key', ['official:https://jmlr.org/papers/v27/25-123.html', 'openalex:W12345'])
def test_verified_ids_without_dois_do_not_repeat_but_titles_alone_are_not_keys(key):
    match = candidate([paper(key)])
    history = paper_history_keys(match.model_dump(mode='json'))
    assert already_recommended(match, history)
    assert not already_recommended(candidate([paper(key+'1')]), history)


def test_limited_recommendations_cover_more_reviewed_questions_without_promoting_references():
    req = request()
    req['research_questions'].append(dict(req['research_questions'][0], id='q2', description='How does it scale?'))
    req = RecommendationRequest.model_validate({**req, 'max_recommendations': 2})
    rows = [{'paper_id': str(i), 'question_ids': [qid], 'applicability_review': {'applicability': kind}}
            for i, (qid, kind) in enumerate([('q1', 'direct'), ('q2', 'reference'), ('q1', 'direct'), ('q2', 'direct')])]
    assert select_recommendations(req, rows) == [rows[0], rows[3]]
    assert select_recommendations(req, rows[:3]) == [rows[0], rows[2]]
    assert select_recommendations(req, rows[1:2]) == [rows[1]]


def test_bootstrap_survey_counts_towards_method_coverage():
    req = SimpleNamespace(mode='direction_bootstrap', max_recommendations=2)
    rows = [{'paper_id': str(i), 'method_routes': [{'id': route}], 'review_like': i == 0}
            for i, route in enumerate(['retrieval', 'retrieval', 'recurrent'])]
    assert select_recommendations(req, rows) == [rows[0], rows[2]]


@pytest.mark.parametrize('bad_fields', [{}, {'method_quote': 'We compare two methods.', 'experiment_quote': 15},
                                         {'method_quote': 'We compare two methods.', 'method_routes': [{}]}])
def test_review_rejects_cut_numbers_locally_and_locates_the_valid_occurrence(bad_fields):
    req = RecommendationRequest.model_validate(request())
    text = '15 trials per policy. We compare two methods.'
    papers = [candidate([paper(f'doi:10.1234/{i}', abstract)])
              for i, abstract in enumerate([text, text+' 5 trials per policy were repeated.'])]
    quote = '5 trials per policy'
    review = {'schema_version': '1', 'audit_ref': 'fixture', 'request_id': req.request_id,
              'user_id': req.user_id, 'request_fingerprint': request_fingerprint(req), 'papers': [
                  {'paper_id': p.paper_id, 'paper_version': p.paper_version,
                   'document_fingerprint': document_fingerprint(p), 'applicability': 'direct',
                   'applicability_reason': 'controlled tests', 'question_ids': ['q1'], 'method_quote': quote,
                   'assumptions_quote': 'We compare two methods.', 'transfer_suggestion': 'repeat trials',
                   'condition_differences': 'different settings'} for p in papers]}
    review['papers'][0].update(bad_fields)

    def score(request, candidates):
        score.ranking_audit = [{'paper_id': p.paper_id, 'score': .8, 'score_rank': i, 'threshold': .5,
                                'stage': 'scored'} for i, p in enumerate(candidates, 1)]
        return []

    score.policy = {'test': 'frozen-scores'}
    rank = ReviewedPaperFlowRanker(score, review)
    selected = rank(req, papers)
    assert [row['paper_id'] for row in selected] == [papers[1].paper_id]
    assert rank.decisions[papers[0].paper_id] == 'review_evidence_invalid'
    assert selected[0]['matched_evidence'][0]['start'] == len(text)+1


@pytest.mark.parametrize(('limit', 'expected'), [(1, ['a']), (2, ['a', 'b']), (3, ['a', 'b', 'c']), (5, ['a', 'b', 'c'])])
def test_add_one_evidenced_comparison_after_primary_results_only(limit, expected):
    req = RecommendationRequest.model_validate({**request(), 'max_recommendations': limit})
    def match(pid, kind, coverage, decision='对比是否需要重训'):
        return {'paper_id': pid, 'question_ids': ['q1'], 'applicability_review': {
            'applicability': kind, 'coverage': coverage, 'decision': decision, 'experiment_quote': 'Measured contrast.'}}

    rows = [match('background', 'reference', None), match('a', 'direct', 'core'),
            match('weak', 'reference', 'complementary', '  '), match('c', 'reference', 'complementary'),
            match('b', 'direct', 'core'), match('d', 'reference', 'complementary')]
    assert [r['paper_id'] for r in select_recommendations(req, rows)] == expected
    assert rows[3]['applicability_review']['applicability'] == 'reference'


@pytest.mark.parametrize('fault', ['covered', 'wrong_question', 'no_experiment'])
def test_do_not_add_background_where_it_cannot_fill_an_evidence_gap(fault):
    req = RecommendationRequest.model_validate({**request(), 'max_recommendations': 3})
    core = {'question_ids': ['q1'], 'applicability_review': {'applicability': 'direct', 'coverage': 'core'}}
    ref = {'question_ids': ['q2' if fault == 'wrong_question' else 'q1'], 'applicability_review': {
        'applicability': 'reference', 'coverage': 'complementary', 'decision': '选择控制组',
        'experiment_quote': None if fault == 'no_experiment' else 'Measured contrast.'}}
    direct = [core]
    if fault == 'covered':
        direct.append({'question_ids': ['q1'], 'applicability_review': {'applicability': 'direct', 'coverage': 'partial'}})
    assert select_recommendations(req, [ref, *direct]) == direct
