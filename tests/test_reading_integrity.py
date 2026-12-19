"""Cached evidence must support the exact quantity, including its sign and scale."""
import pytest
from recommendation_samples import sample_analysis

from neuroei.contracts import AnalysisResult
from neuroei.grounded import GroundedItem, grounding_check, repair_support_locations
from neuroei.models import EvidenceRecord
from neuroei.paper_analysis import ProviderReading, check_condition_supports, check_reading
from neuroei.paperqa_reading import explicit_table_ids, resolve_context_citations, source_chunks
from neuroei.quote_locations import locate_quote
from neuroei.reading_evidence_gaps import evidence_gaps


def provider(quote, eid='e1'):
    support = {'quote': quote, 'evidence_id': eid}
    return ProviderReading(claims=[{
        'claim_id': 'c1', 'kind': 'paper_conclusion', 'experimental': True, 'text': quote,
        'conditions': {'training': quote}, 'condition_supports': {'training': [support]},
        'supports': [support], 'sections': ['findings'], 'question_ids': ['q1']}],
        research_suggestions=[{'text': '复核训练设置', 'why': '检查适用范围', 'claim_ids': ['c1']}])


@pytest.mark.parametrize(('source', 'quote'), [
    ('15 training seeds, 5 runs', '5 training seeds'),
    ('−5 points', '5 points'),
    ('score of 1.25', 'score of 1'),
    ('step size 5e-4', 'step size 5'),
    ('1,500 samples', '500 samples'),
])
def test_truncated_number_invalidates_claim_condition_and_dependent_suggestion(source, quote):
    records = [{'evidence_id': 'e1', 'text': source}]
    output = provider(quote)
    checked, failures = check_condition_supports(output, [], records)
    assert not checked.claims and failures[0]['errors'][0]['reason'] == 'condition_quote_not_in_bound_block'
    accepted, rejected, sections = check_reading(output.as_reading(['q1']), records, ['q1'])
    assert not accepted and 'quote_not_in_bound_block' in rejected[0]['reasons']
    assert not sections['findings'] and not sections['relevance_to_questions']['q1']
    assert not sections['research_suggestions']
    assert sections['rejected_suggestions'][0]['reasons'] == ['invalid_supporting_claim']


@pytest.mark.parametrize(('extra', 'valid'), [
    ('', True), ('，δ > 0', True), ('，δ > 0.1', False), ('，下降 −1%', False), ('，窗口 10 步', False)])
def test_symbolic_metric_does_not_mask_unsupported_quantities(extra, valid):
    quote = 'Temporal ensembling smooths consecutive actions.'
    reading = provider(quote).as_reading(['q1'])
    reading.research_suggestions[0].proposed_parameters = {'metric': '‖a_t−a_{t−1}‖₂' + extra}
    _, _, sections = check_reading(reading, [{'evidence_id': 'e1', 'text': quote}], ['q1'])
    assert bool(sections['research_suggestions']) == valid


def test_context_mapping_and_saved_analysis_agree_on_exact_number():
    analysis = sample_analysis()
    quote = '5 training seeds'
    records = [{'evidence_id': key, 'text': text, 'document_id': 'pdf', 'block_id': key,
                'paper_id': analysis['paper_id'], 'paper_version': analysis['paper_version']}
               for key, text in [('e1', '15 training seeds.'), ('e2', '5 training\nseeds.')]]
    contexts = [{'context_id': 'ctx', 'source_ids': ['e1', 'e2']}]
    mapped, audit = resolve_context_citations(provider(quote, 'ctx').as_reading(['q1']), contexts, records)
    assert audit[0]['evidence_id'] == 'e2'
    analysis.update(evidence=records, claims=[mapped.claims[0].model_dump()])
    AnalysisResult.model_validate(analysis)
    analysis['claims'][0]['supports'][0]['evidence_id'] = 'e1'
    with pytest.raises(ValueError, match='Quote not in bound evidence'):
        AnalysisResult.model_validate(analysis)


def test_grounding_repairs_only_to_an_intact_quantity():
    quote = '5 training seeds'
    item = GroundedItem(claim={'text': '训练使用五个种子', 'kind': 'paper_fact', 'evidence_ids': ['e1'],
                               'question_ids': ['q1'], 'limitation': '仅本实验'},
                        supports=[{'evidence_id': 'e1', 'role': 'condition', 'quote': quote}])
    records = {key: EvidenceRecord(evidence_id=key, text=text, file='file', paper_id='p', paper_version='v1',
                                   block_id=key, page=1, parser_version='1')
               for key, text in [('e1', '15 training seeds'), ('e2', '5 training seeds')]}
    assert grounding_check(item, records)['reasons'] == ['quote_not_in_source']
    repaired, changes = repair_support_locations(item, records)
    assert changes[0]['to'] == 'e2' and not grounding_check(repaired, records)['reasons']


def test_migration_preserves_sentence_period_after_number():
    records = [{'block_id': 'a', 'text': 'Mean score 5.1.'},
               {'block_id': 'b', 'text': 'Mean score 5. Next trial.'}]
    assert locate_quote('Mean score 5', records)['block_ids'] == ['b']


def test_matching_table_number_preserves_separate_caption_and_supplement_scope():
    records = [{'label': label, 'text': text, 'evidence_id': key} for key, label, text in [
        ('caption', 'caption', 'Table 1'), ('ten', 'table', 'Table 10: Baselines'),
        ('supp', 'table', 'Supplementary Table 1: Protocol'), ('body', 'table', 'Table 1. Error rates')]]
    assert source_chunks(records)[0]['source_ids'] == ['caption']
    assert explicit_table_ids(records, '表1的错误率是多少？') == ['body']
    assert explicit_table_ids(records, '参考补充表1的训练设置。') == ['supp']
    assert explicit_table_ids(records, 'See Table 1.2 or Supplementary Table 1') == ['supp']


def test_legitimate_formula_kept_but_ocr_and_table_flags_cannot_create_facts_or_gaps():
    quote = 'Δ = −1.25e-4 mW'
    reading = provider(quote).as_reading(['q1'])
    source = {'evidence_id': 'e1', 'section': 'Limitations',
              'text': f'We did not evaluate other conditions. {quote}.'}
    accepted, rejected, _ = check_reading(reading, [source], ['q1'])
    assert len(accepted) == 1 and not rejected
    assert evidence_gaps({'evidence': [source]})[0]['kind'] == 'author_explicit'
    for change in ({'label': 'ocr_text'}, {'quality': {'quality_flags': ['columns_misaligned']}}):
        records = [{**source, **change}]
        assert not check_reading(reading, records, ['q1'])[0]
        assert not evidence_gaps({'evidence': records})


def test_scanned_page_cannot_supply_unverified_experimental_settings_through_a_method_claim():
    quote = 'The controller uses a recurrent state. Sampling duration: 30 seconds.'
    source = {'evidence_id': 'e1', 'text': quote, 'label': 'ocr_text'}
    draft = provider(quote)
    claim = draft.claims[0]
    claim.experimental, claim.sections, claim.text = False, ['methods'], '控制器使用循环状态。'
    claim.conditions.training = None
    draft.research_suggestions[0].proposed_parameters = {'duration': '30 seconds'}
    accepted, _, sections = check_reading(draft.as_reading(['q1']), [source], ['q1'])
    assert len(accepted) == 1 and sections['methods'] == ['c1']
    assert not sections['research_suggestions']
    assert sections['rejected_suggestions'][0]['reasons'] == ['ocr_requires_visual_verification_for_results']


@pytest.mark.parametrize(('how', 'reason'), [
    ('按论文的 20 秒窗口记录延迟。', 'suggestion_unit_conflicts_with_bound_quotes'),
    ('  ', 'empty_suggestion'),
])
def test_invalid_advice_is_separated_from_valid_claims(how, reason):
    quote = 'Our measurement used a 20 ms window.'
    reading = provider(quote).as_reading(['q1'])
    reading.research_suggestions[0].text = how
    accepted, rejected, sections = check_reading(reading, [{'evidence_id': 'e1', 'text': quote}], ['q1'])
    assert len(accepted) == 1 and not rejected
    assert not sections['research_suggestions']
    assert reason in sections['rejected_suggestions'][0]['reasons']


@pytest.mark.parametrize(('text', 'conflict'), [
    ('默认使用 5 个种子，Arcade 使用 2 个种子，Maze 采用 3 个种子。', False),
    ('通常使用 2 个种子，Arcade 使用 5 个种子。', True),
    ('Maze uses 2 seeds.', True),
    ('Arcade 使用 5 个训练种子。', True),
    ('每个任务采用多少种子尚不明确。', False),
])
def test_seed_counts_stay_bound_to_the_named_benchmark(text, conflict):
    quote = 'We used five seeds per benchmark, except for two seeds for Arcade and three seeds for Maze.'
    reading = provider(quote).as_reading(['q1'])
    reading.claims[0].text = text
    accepted, rejected, _ = check_reading(reading, [{'evidence_id': 'e1', 'text': quote}], ['q1'])
    assert bool(accepted) != conflict
    if conflict:
        assert 'seed_count_scope_conflict' in rejected[0]['reasons']


@pytest.mark.parametrize(('source', 'value'), [
    ('Latency is 20 ms.', '20 秒'), ('Power was 5 mW.', '5 MW'), ('Window is 1.5e-3 s.', '1.5e-3 ms'),
    ('Gain was 3 percent.', '3 个百分点')])
def test_condition_cannot_borrow_unit_from_another_field(source, value):
    output = provider(source)
    claim = output.claims[0]
    claim.conditions.training = value
    claim.supports[0] = claim.supports[0].model_copy(update={'evidence_id': 'other', 'quote': value})
    records = [{'evidence_id': 'e1', 'text': source}, {'evidence_id': 'other', 'text': value}]
    checked, failures = check_condition_supports(output, [], records)
    assert not checked.claims
    assert failures[0]['errors'] == [{'field': 'training', 'reason': 'condition_unit_conflicts_with_own_quotes'}]


def test_advice_must_preserve_exception_seed_counts():
    quote = 'We used five seeds per benchmark, except for two seeds for Arcade.'
    reading = provider(quote).as_reading(['q1'])
    advice = reading.research_suggestions[0]
    advice.why = 'Arcade 使用 5 个训练种子。'
    _, _, sections = check_reading(reading, [{'evidence_id': 'e1', 'text': quote}], ['q1'])
    assert not sections['research_suggestions']
    assert 'seed_count_scope_conflict' in sections['rejected_suggestions'][0]['reasons']


@pytest.mark.parametrize('literal', ['PPO', '   ', 'SAC'])
def test_comparator_needs_whole_name_not_part_of_another_method(literal):
    quote = 'We compared TRPPO with SACv2.'
    reading = provider(quote).as_reading(['q1'])
    reading.claims[0].comparator_literals = [literal]
    accepted, rejected, _ = check_reading(reading, [{'evidence_id': 'e1', 'text': quote}], ['q1'])
    assert not accepted and 'literal_missing_from_bound_quotes' in rejected[0]['reasons']


@pytest.mark.parametrize(('quote', 'text', 'comparison', 'expected'), [
    ('TRPPO versus SAC on games', 'PPO 优于 SAC', ('PPO', 'SAC', 0), 'comparison_label_not_in_same_source_span'),
    ('PPO versus SAC on games', 'TRPPO 优于 SAC', ('PPO', 'SAC', 0), 'comparison_label_not_in_claim'),
    ('PPO versus SAC on games', 'PPO 优于 SAC', ('PPO', 'PPO', 0), 'comparison_labels_identical'),
    ('PPO versus SAC on games', 'PPO 优于 SAC', ('PPO', 'SAC', 1), 'comparison_support_missing'),
    ('PPO versus SAC on games', 'PPO 优于 SAC', None, 'comparison_labels_required'),
    ('PPO versus SAC on games', 'PPO 优于 SAC', ('PPO', 'SAC', 0), None),
    ('Use absolute instead of relative actions on games', 'absolute actions 优于 relative actions',
     ('absolute actions', 'relative actions', 0), None),
])
def test_comparison_requires_same_span_and_exact_method_names(quote, text, comparison, expected):
    item = GroundedItem(claim={'text': text, 'kind': 'paper_fact', 'evidence_ids': ['e'],
                               'question_ids': ['q'], 'limitation': '仅此任务'},
                        supports=[{'evidence_id': 'e', 'role': 'control', 'quote': quote}],
                        comparison=dict(zip(('intervention', 'comparator', 'support_index'), comparison))
                        if comparison else None)
    evidence = EvidenceRecord(evidence_id='e', text=quote, file='f', paper_id='p', paper_version='v',
                              block_id='b', page=1, parser_version='1')
    assert grounding_check(item, {'e': evidence})['reasons'] == ([expected] if expected else [])


@pytest.mark.parametrize(('scope', 'error'), [
    ('none', 'solver_quality_scope_required'),
    ('solver_quality', 'solver_quality_not_grounded_in_solver_budget_span'),
    ('policy_optimization', 'policy_assumption_not_grounded'),
    ('dynamics_bound', 'dynamics_assumption_not_grounded'),
])
def test_assumption_must_come_from_an_applicable_condition(scope, error):
    spans = ['We use a solver.', 'The budget improves accuracy in a different experiment.']
    item = GroundedItem(claim={'text': '求解器假设随计算预算单调改善', 'kind': 'paper_fact', 'evidence_ids': ['e'],
                               'question_ids': ['q'], 'limitation': '仅此任务'},
                        supports=[{'evidence_id': 'e', 'role': 'condition', 'quote': s} for s in spans],
                        assumption_scope=scope)
    evidence = EvidenceRecord(evidence_id='e', text=' '.join(spans), file='f', paper_id='p', paper_version='v',
                              block_id='b', page=1, parser_version='1')
    assert grounding_check(item, {'e': evidence})['reasons'] == [error]


@pytest.mark.parametrize(('source', 'supported', 'inflated'), [
    ('.5%', '0.5%', '5%'), ('−.25 mW', '−0.25 mW', '25 mW'), ('.5e-2 s', '0.005 秒', '0.05 秒')])
def test_leading_decimal_and_sign_survive_claim_and_suggestion_validation(source, supported, inflated):
    quote = f'The reported value was {source}.'
    reading = provider(quote).as_reading(['q1'])
    reading.claims[0].text = supported
    reading.research_suggestions[0].why = inflated
    records = [{'evidence_id': 'e1', 'text': quote}]
    accepted, _, sections = check_reading(reading, records, ['q1'])
    assert len(accepted) == 1 and not sections['research_suggestions']
    assert 'suggestion_numbers_not_in_supporting_quotes' in sections['rejected_suggestions'][0]['reasons']
    reading.claims[0].text = inflated
    assert not check_reading(reading, records, ['q1'])[0]


@pytest.mark.parametrize('actual, valid', [('0.61', True), ('0.82', False)])
def test_method_quote_cannot_disable_table_column_check(actual, valid):
    table = '| Model | recall | precision |\n| --- | --- | --- |\n| A | 0.61 | 0.82 |'
    setup = 'Measured on held-out samples.'
    records = [{'evidence_id': 'e1', 'text': table}, {'evidence_id': 'e2', 'text': setup}]
    output = provider(table)
    claim = output.claims[0]
    claim.text = 'recall = ' + actual
    claim.conditions.training = setup
    claim.condition_supports['training'] = [claim.supports[0].model_copy(update={'quote': setup, 'evidence_id': 'e2'})]
    accepted, rejected, sections = check_reading(output.as_reading(['q1']), records, ['q1'])
    assert bool(accepted) == bool(sections['research_suggestions']) == valid
    if not valid:
        assert rejected[0]['reasons'] == ['claim_value_in_wrong_table_column']


def test_attached_conditions_cannot_borrow_the_default_seed_count_for_an_exception():
    quote = 'We used five training seeds per benchmark, except for two random seeds for Arcade.'
    output = provider(quote)
    output.claims[0].conditions.training = 'Arcade 使用 5 个训练种子。'
    records = [{'evidence_id': 'e1', 'text': quote}]
    checked, failures = check_condition_supports(output, [], records)
    assert not checked.claims and failures[0]['errors'] == [{'field': 'training', 'reason': 'seed_count_scope_conflict'}]
    output.claims[0].conditions.training = 'Arcade 使用 2 个种子。'
    assert check_condition_supports(output, [], records)[0].claims


@pytest.mark.parametrize(('text', 'why', 'accepted'), [
    ('H 预测 ΔD < 0 时 ΔT < 0；瓶颈转移允许 ΔD < 0 而耗时增加。', '比较读写量和耗时。', True),
    ('若 ΔT > 0 且 ΔD < 0，则不支持假设。', '需在同一设备复测。', True),
    ('论文报告 ΔT > 0。', '检查计时口径。', False),
    ('若 ΔT > 0.5，则继续。', '未定阈值。', False),
    ('若 ΔT > 0 毫秒，则继续。', '检查计时口径。', False),
    ('若 ΔT > 0 且测得 19 次。', '检查计时口径。', False),
    ('若 ΔT > 0，则复测。', '原文假设 ΔT > 0。', False),
])
def test_proposed_directional_predictions_do_not_excuse_unsourced_measurements(text, why, accepted):
    quote = 'We measured runtime.'
    reading = provider(quote).as_reading(['q1'])
    reading.research_suggestions[0].text = text
    reading.research_suggestions[0].why = why
    _, _, sections = check_reading(reading, [{'evidence_id': 'e1', 'text': quote}], ['q1'])
    assert bool(sections['research_suggestions']) is accepted
