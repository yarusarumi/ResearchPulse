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


@pytest.mark.parametrize('last_links', [['q3'], ['q2', 'q3']])
def test_last_slot_prefers_broader_coverage_then_question_priority(last_links):
    raw = request()
    first = raw['research_questions'][0]
    raw['research_questions'].extend(dict(first, id=qid, priority=priority)
                                     for qid, priority in [('q2', 2), ('q3', 5)])
    req = RecommendationRequest.model_validate({**raw, 'max_recommendations': 2})
    rows = [{'paper_id': str(i), 'question_ids': ids, 'applicability_review': {'applicability': 'direct'}}
            for i, ids in enumerate([['q1'], ['q2'], last_links])]
    assert select_recommendations(req, rows) == [rows[0], rows[2]]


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


def gated_request():
    raw = request()
    raw['research_questions'].append(dict(raw['research_questions'][0], id='q2', source_refs=['second']))
    raw['queries'] = ['memory', 'navigation']
    gates = {q['id']: {'source_refs': q['source_refs'], 'query_refs': [term],
                       'all_of': [{'any_of': ['delayed cue', 'long-term']}, {'any_of': [term]}]}
             for q, term in zip(raw['research_questions'], raw['queries'], strict=True)}
    raw['constraints'] = {'question_evidence_gates': gates,
                          'query_question_ids': {'memory': ['q1'], 'navigation': ['q2']}}
    return RecommendationRequest.model_validate(raw)


@pytest.mark.parametrize(('text', 'expected'), [
    ('Long‑term memory was tested.', ['q1']),
    ('Navigation with a delayed cue.', ['q2']),
    ('Memory and navigation with a delayed cue.', ['q1', 'q2']),
    ('Memory and navigation with delayed cues.', []),
])
def test_evidence_gate_keeps_only_question_links_with_all_concepts(text, expected):
    from neuroei.discovery_review import apply_abstract_review

    req = gated_request()
    doc = candidate([paper('doi:10.1234/nav', text)])
    item = {'paper_id': doc.paper_id, 'paper_version': doc.paper_version,
            'document_fingerprint': document_fingerprint(doc), 'question_ids': ['q1', 'q2'],
            'applicability': 'direct', 'applicability_reason': 'controlled tests',
            'method_quote': text, 'assumptions_quote': text, 'transfer_suggestion': 'repeat trials',
            'condition_differences': 'different settings'}
    review = {'schema_version': '1', 'audit_ref': 'fixture', 'request_id': req.request_id,
              'user_id': req.user_id, 'request_fingerprint': request_fingerprint(req), 'papers': [item]}
    rows, decisions = apply_abstract_review(req, [doc], [{'paper_id': doc.paper_id}], review)
    assert item['question_ids'] == ['q1', 'q2']
    if expected:
        row, = rows
        assert row['question_ids'] == row['applicability_review']['question_ids'] == list(row['source_refs']) == expected
    else:
        assert not rows and decisions == {doc.paper_id: 'question_evidence_insufficient'}


@pytest.mark.parametrize('invalid', [
    {'query_refs': ['navigation']}, {'source_refs': ['second']}, {'all_of': []},
    {'all_of': [{'any_of': ['long term']}, {'any_of': ['long-term']}]},
    {'all_of': [{'any_of': ['memory', 'Memory']}, {'any_of': ['depth']}]},
    {'all_of': [{'any_of': ['robot']}, {'any_of': ['depth']}]},
    {'all_of': [{'any_of': ['depth OR memory']}, {'any_of': ['memory']}]},
])
def test_reject_invalid_or_cross_question_requirements(invalid):
    from neuroei.discovery_gates import validate_question_gates

    req = gated_request()
    req.constraints['question_evidence_gates']['q1'].update(invalid)
    with pytest.raises(ValueError):
        validate_question_gates(req)


def test_publication_order_uses_absolute_time_when_sources_disagree_across_midnight():
    from neuroei.discovery import in_window, window

    req = RecommendationRequest.model_validate({**request(), 'mode': 'direction_daily', 'direction_id': 'test'})
    article = paper('doi:10.1234/midnight')
    late = article.model_copy(update={'published': '2026-11-01T16:15:00Z'})
    early = article.model_copy(update={'published': '2026-11-01T23:55:00+08:00'})
    for records in ([late, early], [early, late]):
        selected = candidate(records)
        assert selected.published_at == early.published
        assert in_window(selected, window(req), req.as_of) == (False, 'date_filtered')


@pytest.mark.parametrize(('published', 'reason'), [
    ('2026-08-04', 'date_filtered'), ('2026-08-05', None), ('2026-11-03', 'date_filtered'),
    ('2026-11-04', 'future_publication'), ('2026-11-02T08:00:00', 'publication_timezone_unknown'),
    ('2026-11-03T16:00:00Z', 'future_publication'), ('2026-02-29', 'publication_date_unverified'),
])
def test_rolling_range_respects_journal_date_precision(published, reason):
    from neuroei.discovery import in_window, window

    req = RecommendationRequest.model_validate({**request(), 'mode': 'direction_daily', 'direction_id': 'test',
        'constraints': {'window_policy': 'recent_90d'}})
    issue = paper('doi:10.1234/rolling').model_copy(update={'published': published})
    assert in_window(candidate([issue]), window(req), req.as_of) == (reason is None, reason)


@pytest.mark.parametrize('days', [True, 0, -1, 1.5])
def test_invalid_day_counts_cannot_silently_shorten_a_search(days):
    from neuroei.discovery import window

    req = RecommendationRequest.model_validate({**request(), 'mode': 'direction_daily', 'direction_id': 'test',
        'constraints': {'window_policy': 'recent_90d', 'window_days': days}})
    with pytest.raises(ValueError, match='window_days'):
        window(req)


@pytest.mark.parametrize(('description', 'fallback'), [
    ('只接受同一数据集上的联合消融，能分离主效应吗？', False),
    ('在同一批样本下直接比较增强方案，必须报告均值和方差。', False),
    ('要求同时干预噪声与规模，测量交互作用。', False),
    ('有没有在同一批次直接比较方法的实测？必须给出配对差值。', False),
    ('这次不接受间接证据。', False),
    ('在同一个测试集直接比较，不是必须报告准确率。', True),
    ('同一训练配置直接比较，必须报告不确定性。分开测也可以。', True),
    ('只接受同一语言的论文，请提供实现参考。', True),
    ('只接受直接证据，不考虑方法迁移。', False),
    ('Only accept a joint experiment with both controls.', False),
    ('不要求同时干预噪声和规模。', True),
    ('不要求联合实验，可用双方分别报告的结果。', True),
    ('只接受联合消融，不可分别举证。', False),
    ('不要求同测，两组可分别举证，必须报告各自预算。', True),
    ('优先看联合对照，单独评测也可参考。', True),
    ('每篇论文必须报告运行时间。', True),
    ('We do not require a joint experiment.', True),
    ('We do not only accept direct evidence.', True),
    ('只接受有独立重复的多因素实验。', False),
    ('分开测两个因素不算，需要有交互项。', False),
    ('分开测不算坏事，分别报告也可。', True),
    ('只接受双因素实验作主结论，背景也可参考。', True),
    ('仅接受同一篇文章报告两因素对照。', False),
])
def test_reference_fallback_respects_explicit_joint_evidence_requests(description, fallback):
    raw = request()
    raw['research_questions'][0]['description'] = description
    req = RecommendationRequest.model_validate(raw)
    ref = {'paper_id': 'one-factor', 'question_ids': ['q1'], 'applicability_review': {
        'applicability': 'reference', 'coverage': None}}
    assert select_recommendations(req, [ref]) == ([ref] if fallback else [])
    direct = {**ref, 'paper_id': 'tested', 'applicability_review': {'applicability': 'direct', 'coverage': 'core'}}
    assert select_recommendations(req, [ref, direct]) == [direct]


def test_rejected_single_factor_reference_reports_an_evidence_gap():
    from neuroei.discovery import discover
    from neuroei.discovery_demo import FixtureSource

    raw = request()
    raw['queries'] = ['controlled comparison']
    raw['research_questions'][0]['description'] = '只接受两个因素的联合实验。'

    def rank(_, papers):
        return [{'paper_id': papers[0].paper_id, 'question_ids': ['q1'], 'reason': '只测了单因素',
                 'basis': 'title', 'applicability_review': {'applicability': 'reference'}}]

    result = discover(raw, FixtureSource(), ranker=rank, source_names=('arxiv',))
    assert not result.recommendations and result.status == 'completed'
    assert result.decisions == [{'paper_id': result.candidates[0].paper_id, 'reason': 'question_evidence_insufficient'}]


def test_joint_requirement_does_not_erase_a_reference_for_an_open_question():
    raw = request()
    first = raw['research_questions'][0]
    first['description'] = '仅接受同一预算下的联合实验。'
    raw['research_questions'].append(dict(first, id='q2', description='还可以借鉴哪些评测方法？'))
    req = RecommendationRequest.model_validate(raw)
    refs = {'q1': ['A'], 'q2': ['B']}
    shared = {'paper_id': 'transfer', 'question_ids': list(refs), 'source_refs': refs,
              'applicability_review': {'applicability': 'reference', 'question_ids': list(refs)}}
    [result] = select_recommendations(req, [shared])
    assert result['question_ids'] == result['applicability_review']['question_ids'] == ['q2']
    assert result['source_refs'] == {'q2': ['B']}
    assert shared['question_ids'] == list(refs)


def test_explicit_focus_breaks_ties_only_for_direct_core_evidence():
    raw = request()
    raw['research_questions'][0]['description'] = '优先找验证标注偏差的方法，另外考察样本量。'
    req = RecommendationRequest.model_validate(raw)
    rows = [{'paper_id': str(i), 'question_ids': ['q1'], 'applicability_review': {
        'applicability': kind, 'coverage': coverage, 'applicability_reason': reason}}
        for i, (kind, coverage, reason) in enumerate([
            ('direct', 'core', '研究不同样本量的影响。'), ('reference', 'complementary', '验证标注偏差。'),
            ('direct', 'partial', '验证标注偏差。'), ('direct', 'core', '在同一数据上量化标注偏差。')])]
    ordered = order_reviewed_matches(req, rows, {})
    assert ordered[:2] == [rows[3], rows[0]]
    assert select_recommendations(req, ordered) == [rows[3]]
    for text in ('既比较标注偏差，也考察样本量。', '不优先找标注偏差的方法。'):
        req.research_questions[0].description = text
        assert order_reviewed_matches(req, rows, {})[:2] == [rows[0], rows[3]]
