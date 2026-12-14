"""Frozen human labels, synthesis source boundaries and rendered citations."""
import math
from contextlib import closing

import pytest
from model_samples import replay_client
from recommendation_samples import request, sample_analysis

from neuroei.evaluation import evaluate_benchmark
from neuroei.models import PaperRecord, ProjectFact, ProjectProfile
from neuroei.recommendation_synthesis import synthesize_recommendations
from neuroei.store import Store
from neuroei.synthesis import gate_synthesis, render_synthesis, synthesize
from neuroei.synthesis_audit import audit_scope, evidence_context


@pytest.fixture
def benchmark():
    mapping = {key: {'paper_id': 'paper-'+key, 'version': 'v1'} for key in 'abc'}
    common = {'pool_id': 'frozen', 'profile_version': 'profile'}
    review = {**common, 'human_review_attested': True, 'reviewer': 'fixture',
              'reviews': [dict(identity, sample_id=key, label_0_to_3=label)
                          for (key, identity), label in zip(mapping.items(), [3, 0, 2], strict=True)]}
    run = {**common, 'status': 'completed', 'methods': {'hybrid': {'status': 'completed',
           'ranking': [mapping['b'].copy(), mapping['a'].copy()]}, 'remote': {'status': 'unavailable'}}}
    return run, review, {**common, 'sample_mapping': mapping}, mapping, 'profile'


def test_fixed_pool_counts_missing_slots_and_waits_for_unlabelled_candidates(benchmark):
    output = evaluate_benchmark(*benchmark, k=3)
    methods = output['methods']
    assert not output['feedback_update_applied'] and methods['remote']['evaluation'] is None
    metrics = methods['hybrid']['evaluation']['metrics']
    assert metrics['precision_at_3'] == pytest.approx(1/3)
    assert metrics['recall_at_3_within_labelled_pool'] == 0.5
    assert metrics['ndcg_at_3'] == pytest.approx((7/math.log2(3)) / (7 + 3/math.log2(3)))
    benchmark[1]['reviews'][-1]['label_0_to_3'] = None
    pending = evaluate_benchmark(*benchmark)
    assert pending['labelled_count'] == 2 and pending['methods']['hybrid']['evaluation']['metrics'] is None


@pytest.mark.parametrize('conflict', ['profile', 'version', 'duplicate', 'bool_label', 'attestation'])
def test_rankings_and_labels_must_share_the_same_frozen_identity(benchmark, conflict):
    run, review, manifest, _, _ = benchmark
    if conflict == 'profile':
        manifest['profile_version'] = 'old'
    elif conflict == 'version':
        run['methods']['hybrid']['ranking'][0]['version'] = 'v2'
    elif conflict == 'duplicate':
        review['reviews'][1] = review['reviews'][0]
    elif conflict == 'bool_label':
        review['reviews'][0]['label_0_to_3'] = True
    else:
        review['human_review_attested'] = False
    with pytest.raises(ValueError):
        evaluate_benchmark(*benchmark)


@pytest.fixture
def profile():
    return ProjectProfile(project_id='demo', version='p1',
        facts=[{'id': 'q', 'kind': 'question', 'text': '如何评估？', 'source_blocks': ['b']}],
        blocks=[{'document_id': 'd', 'block_id': 'b', 'text': '评估', 'revision': '1'}])


def reading(key):
    paper = PaperRecord(paper_id=key, version='v2', title='Article '+key,
                        published='2026-10-01', sources=['arxiv'], url='https://example.invalid/'+key)
    identity = {'paper_id': key, 'paper_version': paper.version}
    text = 'We measured 15 trials.'
    evidence = {**identity, 'evidence_id': 'e', 'text': text, 'file': paper.url+'.pdf', 'page': 3}
    claim = {'claim': {'text': '共观察了15次。', 'kind': 'paper_fact', 'question_ids': ['q'], 'evidence_ids': ['e']},
             'verification': {'claim_index': 0, 'support': 'supported'},
             'grounding': {'supports': [{'evidence_id': 'e', 'quote': text}]}}
    return {'paper': paper, 'analysis': {**identity, 'run_id': key, 'profile_version': 'p1',
                                        'accepted_claims': [claim], 'evidence': [evidence]}}


@pytest.mark.parametrize('problem', ['different_version', 'partial_number', 'uncited_block', 'invalid_page',
                                     'empty_spans', 'unbound_block', 'wrong_profile', 'missing_verdict',
                                     'legacy_mismatch', 'flagged_table'])
def test_stale_or_misquoted_source_is_rejected_before_model_call(profile, problem):
    entry = reading('a')
    support = entry['analysis']['accepted_claims'][0]['grounding']['supports'][0]
    if problem == 'different_version':
        entry['analysis']['evidence'][0]['paper_version'] = 'v1'
    elif problem == 'partial_number':
        support['quote'] = '5 trials.'
    elif problem == 'invalid_page':
        entry['analysis']['evidence'][0]['page'] = 0
    elif problem == 'legacy_mismatch':
        item = entry['analysis']['accepted_claims'][0]
        item.pop('grounding')
        item['verification'].pop('support')
    elif problem == 'flagged_table':
        entry['analysis']['evidence'][0]['quality_flags'] = ['columns_misaligned']
    elif problem == 'empty_spans':
        entry['analysis']['accepted_claims'][0]['grounding']['supports'] = []
    elif problem == 'unbound_block':
        entry['analysis']['evidence'].append(dict(entry['analysis']['evidence'][0], evidence_id='other'))
        entry['analysis']['accepted_claims'][0]['claim']['evidence_ids'].append('other')
    elif problem == 'wrong_profile':
        entry['analysis']['profile_version'] = 'p2'
    elif problem == 'missing_verdict':
        entry['analysis']['accepted_claims'][0]['verification'].pop('support')
    else:
        support['evidence_id'] = 'unrelated'
    result = synthesize(None, profile, [entry], 'weekly')
    assert result['evidence_gaps'] and not result['claim_lookup']


def test_single_experiment_never_borrows_another_papers_result_or_unsupported_number(tmp_path, profile):
    def respond(system, payload):
        assert set(payload['claims']) == {'a#claim-0', 'b#claim-0'}
        scope = dict.fromkeys(['experiment', 'dataset', 'replicates', 'uncertainty', 'budget_control'], '本次未读取')
        result = {'category': 'conditional_result', 'claim_refs': ['a#claim-0'], 'question_ids': ['q'],
                  'conditions_and_limits': '未独立复现', 'experiment_scope': scope, 'text': '共观察了15次。'}
        return {'insights': [result, dict(result, claim_refs=['a#claim-0', 'b#claim-0']),
                             dict(result, text='共观察了5次。'), dict(result, experiment_scope={})], 'evidence_gaps': []}

    with closing(Store(tmp_path)) as store, closing(replay_client(store, respond, calls=1)) as client:
        result = synthesize(client, profile, [reading('a'), reading('b')], 'weekly')
    assert len(result['insights']) == 1 and len(result['excluded_insights']) == 3
    report = render_synthesis(result)
    assert 'a.pdf#page=3' in report and 'Article b' not in report
    assert report.count('### claim-') == 1 and '查看证据 1' in report


def test_gap_deduplication_retains_distinct_numeric_limits(profile):
    result = gate_synthesis({'insights': [{'category': 'open_question', 'conditions_and_limits': '15次未读取'}],
                             'evidence_gaps': ['15次未读取。', '5次未读取', '1.5未读取', '15未读取']}, profile)
    assert result['evidence_gaps'] == ['5次未读取', '1.5未读取', '15未读取']


def desktop_analysis(req, paper_id, text):
    identity = {'paper_id': paper_id, 'paper_version': 'v1'}
    record = {**identity, 'evidence_id': 'e1', 'document_id': 'doc', 'block_id': 'p1', 'text': text,
              'provenance': [{'page_no': n} for n in (False, True, 0, -1, 3)]}
    claim = {'claim_id': 'c1', 'kind': 'paper_conclusion', 'text': '测试了控制器。',
             'supports': [{'evidence_id': 'e1', 'quote': text}]}
    return {**sample_analysis(), **identity, 'user_id': req['user_id'], 'request_id': req['request_id'],
            'status': 'completed', 'claims': [claim], 'evidence': [record],
            'reading_scope': {'documents': ['doc']}, 'relevance_to_questions': {'q1': ['c1']}}


def test_desktop_summary_cannot_turn_a_cutoff_into_an_experimental_number(tmp_path):
    req = request()
    text = 'Tested control. ' * 31 + 'A 1512 trials.'
    boundary = 'Tested control. ' * 31 + '1200 trials.'
    analyses = [desktop_analysis(req, 'A', text), desktop_analysis(req, 'B', boundary)]
    sent = []

    def respond(system, payload):
        sent.append(payload['claims']['s1']['evidence'][0])
        sent.append(payload['claims']['s2']['evidence'][0])
        return {'insights': [{'question_id': 'q1', 'category': 'comparison', 'claim_refs': ['s1', 's2'],
                              'text': statement, 'conditions_and_limits': '条件不同'}
                             for statement in ['均测试了控制器。', '进行了15次试验。']]}

    with closing(Store(tmp_path)) as store, closing(replay_client(store, respond, calls=1)) as client:
        result = synthesize_recommendations(req, analyses, client)
    assert [i['text'] for i in result['insights']] == ['均测试了控制器。']
    assert sent[0]['pages'] == [3] and not sent[0]['quote'].endswith('15')
    assert sent[1]['quote'].endswith('1200')


def test_desktop_summary_ignores_stale_or_unbound_analyses_without_losing_valid_papers(tmp_path):
    req = request()
    valid = [desktop_analysis(req, key, 'Control study.') for key in ('A', 'B')]
    stale = {**valid[0], 'request_id': 'previous'}
    invalid = desktop_analysis(req, 'C', 'Control study.')
    invalid['evidence'][0]['paper_version'] = 'v9'

    def respond(system, payload):
        assert [r['paper_id'] for r in payload['claims'].values()] == ['A', 'B']
        return {'insights': [{'question_id': 'q1', 'category': 'comparison', 'claim_refs': ['s1', 's2'],
                              'text': '均测试了控制器。', 'conditions_and_limits': '条件不同'}]}

    with closing(Store(tmp_path)) as store, closing(replay_client(store, respond, calls=1)) as client:
        result = synthesize_recommendations(req, [stale, invalid, *valid], client)
        assert result['status'] == 'completed' and client.calls == 1


def test_seed_scope_compares_only_unambiguous_training_counts():
    contexts = evidence_context({'evidence': [
        {'evidence_id': 'a', 'block_id': 'T2', 'text': 'Mean and standard error over five random seeds.'},
        {'evidence_id': 'b', 'text': 'One training seed. Bootstrap across tasks.'},
        {'evidence_id': 'c', 'text': 'Maze uses three seeds. Grid uses five seeds.'},
        {'text': 'Not a citable record.'}]})
    multi = {'a': contexts['a']}
    for text in ['没有多种子实验', '仅采用一个训练种子', '进行了3个随机种子的训练']:
        issues = audit_scope(text, multi)
        assert len(issues) == 1 and 'mean and standard error over 5 seeds' in issues[0]
    for text in ['用了多个种子', '用了11个种子']:
        assert audit_scope(text, [contexts['b']])
    assert not audit_scope('使用五个种子', multi)
    assert not audit_scope('使用3个种子', [contexts['c']])
    assert not audit_scope('使用3个种子', [contexts['a'], contexts['b']])


def test_hypothesis_challenge_needs_a_cited_fact_supporting_the_counter_result(profile):
    profile.facts.append(ProjectFact(id='h', kind='hypothesis', text='观察不足十次', source_blocks=['b']))
    basis = {'hypothesis_id': 'h', 'hypothesis_prediction': '少于十次', 'paper_fact_ref': 'a',
             'counter_result': '共观察了15次。', 'comparable_conditions': '同一观察窗'}
    valid = {'category': 'hypothesis_challenge', 'claim_refs': ['a'], 'hypothesis_ids': ['h'],
             'challenge_basis': basis}
    challenges = [valid, dict(valid, hypothesis_ids=['q']), dict(valid, claim_refs=['b']),
                  dict(valid, challenge_basis=None)]
    challenges.extend(dict(valid, challenge_basis={**basis, field: value}) for field, value in [
        ('paper_fact_ref', 'other'), ('hypothesis_id', 'q'), ('comparable_conditions', ' '),
        ('counter_result', '共观察了5次。')])
    result = gate_synthesis({'insights': challenges, 'evidence_gaps': ['', '未复现', '未复现。'],
                             'claim_lookup': {'a': {'claim': {'kind': 'paper_fact', 'text': '共观察了15次。'}},
                                              'b': {'claim': {'kind': 'analogy'}}}}, profile)
    assert result['insights'] == [valid]
    assert len(result['excluded_insights']) == len(challenges) - 1
    assert len(result['evidence_gaps']) == 4 and result['evidence_gaps'][0] == '未复现'


def test_synthesis_methods_and_limitations_must_agree_before_rendering(tmp_path, profile):
    def respond(system, payload):
        method = {'category': 'transferable_method', 'claim_refs': ['a#claim-0'], 'question_ids': ['q'],
                  'conditions_and_limits': '仅限本任务；标准差未知', 'text': '使用LRC',
                  'method_steps': ['同一动作序列下比较观测编码和预测', '按时域计算潜坐标的 R² 并按方差加权']}
        return {'insights': [method, dict(method, method_steps=['只计算误差']),
                             dict(method, text='拟合高斯', method_steps=['标准差设为5']),
                             dict(method, text='论文未报告不确定性')], 'evidence_gaps': []}

    with closing(Store(tmp_path)) as store, closing(replay_client(store, respond, calls=1)) as client:
        result = synthesize(client, profile, [reading('a')], 'weekly')
    assert [i['text'] for i in result['insights']] == ['使用LRC']
    report = render_synthesis(result, context_kind='direction', profile=profile)
    assert '方差加权' in report and '拟合高斯' not in report and '关注问题：如何评估' in report
    assert len(result['excluded_insights']) == 3
