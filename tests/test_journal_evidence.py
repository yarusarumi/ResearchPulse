"""The same journal evidence must be safe to re-open, condense and cite after replay."""
import json
from contextlib import closing
from types import SimpleNamespace

import pytest

from neuroei import project_understanding as state
from neuroei import project_understanding_spans as spans
from neuroei.feishu_image_ocr import OCR_SECTION
from neuroei.store import Store

STAMP = '2026-11-01T10:00:00+08:00'


def record(text):
    return state.JournalRecord.model_validate({'user_id': 'u', 'project_id': 'p', 'source_id': 's',
        'record_date': STAMP[:10], 'available_at': STAMP, 'synced_at': STAMP,
        'blocks': [{'document_id': 's', 'block_id': 'b', 'text': text, 'revision': '1'}]})


def item(key, quote, **extra):
    return {'id': key, 'kind': 'result', 'epistemic': 'recorded', 'text': quote, 'conditions': [],
            'occurred_on': None, 'citations': [{'source_id': 's', 'block_id': 'b', 'quote': quote}], **extra}


def draft(*items, review='research_change', needs=()):
    return state.UnderstandingExtraction.model_validate({'items': list(items), 'needs': list(needs), 'warnings': [],
        'reviews': [{'source_id': 's', 'decision': review, 'reason': 'Fixture'}]})


def test_needs_context_cannot_turn_ambiguous_material_into_a_correction():
    entry = record('提高了 4%，对照条件未记录。')
    raw = draft(item('a', '提高了 4%', relation='corrects', target_ids=['previous']), review='needs_context')
    checked = state._validate_extraction(raw, [entry], [{'id': 'previous'}])
    changed, = checked.items
    assert (changed.epistemic, changed.kind) == ('unconfirmed', 'observation')
    assert changed.relation == 'add' and not changed.target_ids
    assert raw.items[0].epistemic == 'recorded' and raw.reviews[0].decision == 'needs_context'


def test_unconfirmed_results_round_trip_through_saved_batch():
    raw = draft(item('a', '性能下降', epistemic='inference'))
    checked = state._validate_extraction(raw, [record('性能下降')], [])
    restored = state.UnderstandingExtraction.model_validate_json(checked.model_dump_json())
    assert (restored.items[0].kind, restored.items[0].epistemic) == ('observation', 'unconfirmed')


def test_filter_invalid_journal_evidence_before_proposing_searches():
    entry = record('用 15 seeds 复测，增量为 −3%。\n计划验证 3 个条件。\n将全部样本进行了复核。')
    need = {'question_id': 'q', 'description': '如何分析结果？', 'priority': 'high', 'queries': ['random seeds'],
            'change_item_ids': ['a', 'b'], 'constraints': [], 'next_decision': '复核统计'}
    raw = draft(item('a', '5 seeds'), item('b', '3%'), item('c', '计划验证 3 个条件。'),
                item('d', '将全部样本进行了复核。'), needs=[need])
    checked = state._validate_extraction(raw, [entry], [])
    assert [(row.id, row.kind) for row in checked.items] == [('c', 'plan'), ('d', 'result')]
    assert not checked.needs and 'need_dropped_without_items:q' in checked.warnings


def test_quote_repair_requires_a_unique_exact_original_inside_the_excerpt():
    original = record('前文 结论\n样本\u00a0数量\n重复\u00a0记录，重复\u00a0记录')
    shown = record('样本\u00a0数量\n重复\u00a0记录，重复\u00a0记录')
    raw = draft(item('a', '样本 数量'), item('b', '重复 记录'), item('c', '前文 结论'), item('d', '不存在'))
    restored, audit = state._resolve_source_quotes(raw, [shown], [original])
    assert [x.get('reason', x['status']) for x in audit] == ['resolved', 'ambiguous_source_span',
        'source_span_outside_supplied_excerpt', 'no_match']
    assert raw.items[0].citations[0].quote == '样本 数量'
    assert restored.items[0].citations[0].quote == '样本\u00a0数量'
    assert [row.id for row in state._validate_extraction(restored, [shown], []).items] == ['a']


def test_condensed_history_preserves_correction_pair_and_local_citation_indexes(monkeypatch):
    monkeypatch.setattr(spans, 'MAX_UNDERSTANDING_INPUT_CHARS', 1400)
    monkeypatch.setattr(spans, 'PRIOR_CONTEXT_ROLLUP_AT', 1100)
    monkeypatch.setattr(spans, 'PRIOR_CONTEXT_ROLLUP_TARGET', 700)
    prior = []
    for i in range(35):
        row = item(str(i), 'tracking' if i < 2 else 'other evidence '*12, kind='method',
                   relation='corrects' if i == 1 else 'add', target_ids=['0'] if i == 1 else [])
        row['citations'][0].update(source_id='s'+str(i), record_date=STAMP[:10], source_modified_at=None)
        prior.append(row)
    encoded, _, audit = spans._fit_model_input({'prior_items': prior}, history_query=['tracking'])
    assert len(encoded) <= 1400 and audit['archived_quotes'] > 0 and audit['item_selection']['omitted_items'] > 0
    projected = json.loads(encoded)
    rows = [dict(zip(projected['prior_item_columns'], values, strict=True)) for values in projected['prior_items']]
    assert [r['id'] for r in rows[:2]] == ['0', '1']
    for row in rows:
        index, = row['citations']
        ref, block, quote = projected['prior_citations'][index]
        assert projected['prior_sources'][ref][0] == 's'+row['id'] and block == 'b'
        if row['id'] in ('0', '1'):
            assert quote == 'tracking'


def test_long_record_chunking_preserves_intervals_and_unread_images(monkeypatch):
    monkeypatch.setattr(spans, 'MAX_SPANS', 2)
    entry = record('first\nfig.png\nsecond\nthird\nfourth')
    chunks = spans._plan_journal_chunks([entry], 1000)
    assert len(chunks) == 2
    pieces = [spans._project_sources(group, [entry]) for group in chunks]
    assert [m['text'] for _, unread, _ in pieces for m in unread] == ['fig.png']
    assert ''.join(group[0].blocks[0].text for group in chunks) == entry.blocks[0].text
    for table, _, _ in pieces:
        for part in table:
            assert entry.blocks[0].text[part['source_char_start']:part['source_char_end']] == part['text']
    with pytest.raises(state.UnderstandingContextBudgetExceeded):
        spans._plan_journal_chunks([entry], 10)


def test_discarded_text_citation_cannot_confirm_or_correct_an_image_readout():
    entry = record('准确率提高 8%')
    entry.blocks[0].section = OCR_SECTION + ' / table.png'
    row = item('a', '准确率提高 8%', relation='corrects', target_ids=['previous'])
    row['citations'].append({'source_id': 's', 'block_id': 'missing', 'quote': '正文'})
    checked = state._validate_extraction(draft(row), [entry], [{'id': 'previous'}])
    observation, = checked.items
    assert (observation.kind, observation.epistemic) == ('observation', 'unconfirmed')
    assert observation.relation == 'add' and not observation.target_ids


def replay(tmp_path, records, extract, **kwargs):
    batch = state.JournalBatch(records=records, source_runs=[{'source_id': 's', 'status': 'read'}])
    with closing(Store(tmp_path)) as store:
        return state.understand(store, SimpleNamespace(extract=extract), batch, user_id='u', project_id='p',
                                as_of=STAMP, imported_at=STAMP, **kwargs)


@pytest.mark.parametrize('new_text,review,active', [
    ('15 seeds', 'research_change', False),
    ('已移除旧的结果。', 'no_research_change', False),
    ('5  seeds', 'no_research_change', True),
])
def test_incremental_sources_preserve_only_still_supported_claims(tmp_path, new_text, review, active):
    initial = replay(tmp_path, [record('5 seeds')], lambda _: draft(item('initial', '5 seeds')))
    changed = replay(tmp_path, [record(new_text)], lambda _: (
        draft(item('updated', new_text)) if review == 'research_change' else draft(review=review)))
    with closing(Store(tmp_path)) as store:
        original = store.get('understanding_state', initial['run_id'])
        current = store.get('understanding_state', changed['run_id'])
    old, = original['items']
    assert old['id'] in original['coverage']['result'] and not original['superseded_ids']
    assert (old['id'] in current['coverage']['result']) == active
    assert (old['id'] in current['sources']['s']['item_ids']) == active
    assert current['items'][0]['source_refs'][0]['quote'] == '5 seeds'


def test_repeated_quote_locator_uses_the_valid_number_boundary(tmp_path):
    source = record('15 seeds, retry with 5 seeds')
    result = replay(tmp_path, [source], lambda _: draft(item('sample', '5 seeds')))
    with closing(Store(tmp_path)) as store:
        fact, = store.get('understanding_state', result['run_id'])['items']
    assert fact['source_refs'][0]['quote_char_start'] == source.blocks[0].text.rindex('5 seeds')


def test_quotation_at_chunk_edge_cannot_turn_15_into_5(tmp_path):
    source = record('前' * 332 + '15 seeds')

    def extract(payload):
        if payload['journals'][0]['blocks'][0]['text'].startswith('前'):
            return draft(review='no_research_change')
        return draft(item('sample', '5 seeds'))

    result = replay(tmp_path, [source], extract, chunk_chars=999)
    assert result['status'] == 'partial' and result['failed_batches'][0]['code'] == 'no_usable_evidence'
    with closing(Store(tmp_path)) as store:
        assert not store.get('understanding_state', result['run_id'])['items']


def test_published_request_is_replayed_until_durable_receipt(tmp_path):
    need = {'question_id': 'q', 'description': '评估复现性', 'priority': 'high', 'queries': ['trial'],
            'change_item_ids': ['a'], 'constraints': [], 'next_decision': '复核统计'}
    result = replay(tmp_path, [record('5 seeds')], lambda _: draft(item('a', '5 seeds'), needs=[need]))
    scope = {'user_id': 'u', 'project_id': 'p'}
    request = result['request']['request_id']
    with closing(Store(tmp_path)) as store:
        run, = state.pending_recommendation_requests(store, **scope)
        assert run['request']['request_id'] == request
        assert not state.pending_recommendation_requests(store, user_id='other', project_id='p')
        with pytest.raises(ValueError, match='belong'):
            state.acknowledge_recommendation_request(store, user_id='u', project_id='other',
                                                     request_id=request, event_id='event')
        for _ in range(2):
            state.acknowledge_recommendation_request(store, **scope, request_id=request, event_id='event')
        assert not state.pending_recommendation_requests(store, **scope)


def test_repeated_question_across_chunks_keeps_strongest_priority_and_distinct_evidence(tmp_path):
    entry = record('第一批数据' + '。'*328 + '第二批数据')
    need = {'question_id': 'q', 'description': '如何验证？', 'priority': 'low', 'queries': [' trial ', 'trial'],
            'change_item_ids': ['a', 'b'], 'constraints': [], 'next_decision': '复核统计'}

    def extract(payload):
        quote = payload['journals'][0]['blocks'][0]['text'][:5]
        if payload['prior_items']:
            need['priority'] = 'high'
        return draft(item('a', quote), item('b', quote, kind='method'),
                     needs=[need, {**need, 'question_id': '  ', 'description': '  '}])

    result = replay(tmp_path, [entry], extract, chunk_chars=999, project_context='评估复现性')
    assert result['model_calls'] == 2
    question, = result['request']['research_questions']
    assert question['priority'] == 3 and question['description'].count('如何验证？') == 1
    assert len(question['source_refs']) == len(result['source_refs']) == 2
    assert result['request']['queries'] == ['trial']
    assert result['request']['constraints']['query_question_ids'] == {'trial': ['q']}


def test_manual_excerpt_does_not_reintroduce_future_image_evidence(tmp_path):
    image = record('下一天的图片')
    image.source_id = 's:image:img'
    image.available_at = state.aware_datetime('2026-11-02T10:00:00+08:00')
    seen = []

    def extract(payload):
        seen.extend(row['source_id'] for row in payload['journals'])
        return draft(item('a', '当前数据'))

    selection = {'source_id': 's', 'revision': '1', 'line_start': 1, 'line_end': 1, 'image_block_ids': ['img']}
    result = replay(tmp_path, [record('当前数据'), image], extract, manual_selection=selection)
    assert seen == ['s']
    assert 'excluded_future_records:1' in result['warnings']
    assert 'manual_selection_images_missing:1' in result['warnings']


def test_model_context_accepts_history_with_only_persisted_refs_and_keeps_source_dates():
    history = item('original', '尝试 A 方法', kind='method')
    history['source_refs'] = history.pop('citations')
    history['source_refs'][0].update(record_date='2025-01-10', locator={'internal': 'private'})
    history['state_status'] = 'superseded'
    payload = state.model_payload({'journals': [], 'prior_items': [history], 'instruction': 'system',
                                   'project_context': '原始研究背景'})
    row, = payload['prior_items']
    assert row['state_status'] == 'superseded' and row['citations'][0]['record_date'] == '2025-01-10'
    assert payload['project_context'] == '原始研究背景' and 'instruction' not in payload
    assert 'private' not in str(payload)
