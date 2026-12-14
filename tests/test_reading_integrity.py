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
