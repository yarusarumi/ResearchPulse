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
        with pytest.raises(ValueError, match='durable'):
            state.acknowledge_recommendation_request(store, **scope, request_id=request, event_id='  ')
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


@pytest.mark.parametrize('groups', [
    [['retrieval']], [[''], ['calibration']], [['long context'], ['LONG   context']],
    [['Neural   Network'], ['ablation']], [['success\trate'], ['variance']],
    [['a', 'b', 'c', 'd', 'e'], ['metric']],
])
def test_invalid_concepts_drop_only_the_optional_proposal(groups):
    need = {'question_id': 'q', 'description': '如何复测？', 'priority': 'high', 'queries': ['repeatability'],
            'change_item_ids': ['a'], 'constraints': [], 'next_decision': '复测', 'evidence_concept_groups': groups}
    raw = draft(item('a', '性能下降'), needs=[need, need, {**need, 'question_id': 'r', 'queries': [' ']}])
    checked = state._validate_extraction(raw, [record('性能下降')], [])
    only, = checked.needs
    assert only.evidence_concept_groups is None and only.queries == ['repeatability']
    assert {'invalid_evidence_gate_proposal:q', 'duplicate_question_dropped:q',
            'need_dropped_without_queries:r'} <= set(checked.warnings)


def test_concept_proposals_remain_auditable_and_cannot_silently_restrict_search(tmp_path):
    quote = '准备比较分段边界对模型长文检索准确率估计的影响。'
    groups = [['segment boundary', 'chunking'], ['long context']]
    need = {'question_id': 'q', 'description': quote, 'priority': 'high', 'queries': ['context', ' context '],
            'change_item_ids': ['a'], 'constraints': [], 'next_decision': '复核', 'method_needed': '滑窗对照',
            'evidence_concept_groups': groups}
    result = replay(tmp_path, [record(quote)], lambda _: draft(item('a', quote), needs=[need]))
    proposal = result['need_details'][0]['evidence_gate_proposal']
    assert not proposal['automatic_gate'] and proposal['query_refs'] == ['context']
    assert proposal['all_of'] == [{'any_of': group} for group in groups]
    assert proposal['source_refs'] == list(result['source_refs'])
    assert 'question_evidence_gates' not in result['request']['constraints']
    assert 'need_copies_source:q' in result['warnings']


@pytest.mark.parametrize('relation', ['corrects', 'contradicts'])
def test_planned_recheck_cannot_retire_a_recorded_result(tmp_path, relation):
    initial = replay(tmp_path, [record('实验通过。')], lambda _: draft(item('a', '实验通过。')))
    with closing(Store(tmp_path)) as store:
        old, = store.get('understanding_state', initial['run_id'])['items']
    quote = '计划重新验证实验结论。'
    result = replay(tmp_path, [record('实验通过。\n' + quote)], lambda _: draft(
        item('b', quote, relation=relation, target_ids=[old['id'], 'unknown'])))
    with closing(Store(tmp_path)) as store:
        before, after = state.current_items(store.get('understanding_state', result['run_id']))
    assert before['state_status'] == 'recorded_candidate'
    assert after['kind'] == 'plan' and after['relation'] == 'add' and not after['target_ids']


@pytest.mark.parametrize('new_header,retained', [
    ('|组别|准确率|', True), ('|组别|错误率|', False), ('|组别|准确率|\n|---|---|\n注释', False)])
def test_revising_a_table_header_rechecks_the_meaning_of_unchanged_rows(tmp_path, new_header, retained):
    row = '|对照组|85%|'
    body = '\n|---|---|\n' + row
    initial = replay(tmp_path, [record('|组别|准确率|' + body)], lambda _: draft(item('a', row)))
    changed = replay(tmp_path, [record(new_header + body + '\n修订')], lambda _: draft(review='no_research_change'))
    with closing(Store(tmp_path)) as store:
        old, = store.get('understanding_state', initial['run_id'])['items']
        updated = store.get('understanding_state', changed['run_id'])
    assert old['source_refs'][0]['table_header'] == '|组别|准确率|\n|---|---|'
    assert (old['id'] in updated['coverage']['result']) == retained


@pytest.mark.parametrize('change,why', [
    ({'source_id': ''}, 'invalid'), ({'revision': 'old'}, 'stale'), ({'source_id': 'other'}, 'source_missing'),
    ({'line_start': True}, 'invalid'), ({'line_end': 3}, 'out_of_range'),
])
def test_manual_selection_rejects_stale_or_ambiguous_input_before_extraction(tmp_path, change, why):
    selection = {'source_id': 's', 'line_start': 1, 'line_end': 1, 'revision': '1', **change}
    result = replay(tmp_path, [record('一行')], lambda _: pytest.fail('unexpected call'), manual_selection=selection)
    assert result['reason'] == 'manual_selection_' + why


def test_failed_extraction_retry_binds_the_input_and_replays_only_one_success(tmp_path):
    source = record('校准通过。')
    failed = replay(tmp_path, [source], lambda _: draft(item('a', '错引原文')))
    assert failed['status'] == 'failed'
    key = failed['run_id']
    with pytest.raises(ValueError, match='Retry source'):
        replay(tmp_path, [record('内容变更')], lambda _: pytest.fail('unexpected call'), retry_of=key)
    done = replay(tmp_path, [source], lambda _: draft(item('a', '校准通过。')), retry_of=key)
    again = replay(tmp_path, [source], lambda _: pytest.fail('duplicate extraction'), retry_of=key)
    assert done['status'] == 'completed' and again['reused'] and not again['dispatch_recommendation']
    assert again['run_id'] == done['run_id']
    with pytest.raises(ValueError, match='original retry input'):
        replay(tmp_path, [record('另一个版本')], lambda _: pytest.fail('unexpected call'), retry_of=key)


def test_manual_excerpt_preserves_original_line_breaks_and_leaves_other_blocks_for_import(tmp_path):
    entry = record('实验条件\r\n完成采集\r\n')
    other = entry.blocks[0].model_copy(update={'block_id': 'other', 'text': '未核对数据'})
    entry.blocks.append(other)
    selection = {'source_id': 's', 'revision': '1', 'line_start': 1, 'line_end': 2}
    result = replay(tmp_path, [entry], lambda _: draft(item('a', '完成采集')), manual_selection=selection)
    assert result['status'] == 'completed'

    def inspect(payload):
        block, = payload['journals'][0]['blocks']
        assert block['block_id'] == 'other'
        return draft(item('b', '未核对数据', citations=[{'block_id': 'other', 'source_id': 's', 'quote': '未核对数据'}]))

    updated = replay(tmp_path, [entry], inspect)
    assert updated['status'] == 'completed'
    with closing(Store(tmp_path)) as store:
        saved = store.get('understanding_state', updated['state_version'])
    assert len(saved['coverage']['result']) == 2 and not saved.get('incomplete_sources')


def test_manual_partial_block_cannot_hide_the_rest_of_the_same_document(tmp_path):
    entry = record('对照完成\n另一组还需核验')
    selection = {'source_id': 's', 'revision': '1', 'line_start': 1, 'line_end': 1}
    replay(tmp_path, [entry], lambda _: draft(item('a', '对照完成')), manual_selection=selection)
    updated = replay(tmp_path, [entry], lambda _: draft(item('b', '另一组还需核验', kind='plan')))
    assert updated['status'] == 'completed'
    with closing(Store(tmp_path)) as store:
        current = store.get('understanding_state', updated['state_version'])
        assert current['coverage']['result'] and current['coverage']['plan']
    replay(tmp_path, [entry], lambda _: draft(review='no_research_change'), manual_selection=selection)
    stable = replay(tmp_path, [entry], lambda _: pytest.fail('previously reviewed lines were reset'))
    assert stable['reason'] == 'no_changed_imported_journals'


def test_withdrawn_evidence_resolves_only_the_related_dispute():
    rows = [item('a', '甲'), item('b', '乙'), item('c', '丙', relation='contradicts', target_ids=['a', 'b'])]
    data = {'items': [{**row, 'relation': row.get('relation', 'add')} for row in rows], 'superseded_ids': ['a']}
    assert [row['state_status'] for row in state.current_items(data)] == ['superseded', 'contested', 'contested']
    data['superseded_ids'].append('b')
    assert state.current_items(data)[2]['state_status'] == 'recorded_candidate'


def test_incomplete_review_cannot_hide_a_source_or_confirm_a_result(tmp_path):
    def extract(_):
        raw = draft(item('a', '结论'))
        raw.reviews[0].source_id = 'wrong'
        return raw

    result = replay(tmp_path, [record('结论')], extract)
    assert result['status'] == 'failed' and 'missing_review:s' in result['validation_error']
    with closing(Store(tmp_path)) as store:
        assert not store.items('understanding_head')


def test_review_validation_keeps_only_in_scope_items_with_consistent_dates():
    source = record('本轮准确率')
    shadow = source.model_copy(update={'source_id': 'shadow'})
    extra = {'source_id': 'shadow', 'block_id': 'b', 'quote': '本轮准确率'}
    invalid = dict(extra, source_id='wrong')
    raw = draft(item('a', '本轮准确率', occurred_on='2026-12-10', target_ids=['old']),
                item('a', '本轮准确率'), item('b', '本轮准确率', citations=[extra, invalid]))
    raw.reviews.extend([raw.reviews[0], raw.reviews[0].model_copy(update={
        'source_id': 'shadow', 'decision': 'no_research_change'})])
    resolved, audit = state._resolve_source_quotes(raw, [source, shadow], [source, shadow])
    assert audit[0]['reason'] == 'source_or_block_not_supplied'
    checked = state._validate_extraction(resolved, [source, shadow], [])
    valid, = checked.items
    assert valid.id == 'a' and not valid.target_ids and valid.occurred_on is None
    assert {'duplicate_review:s', 'duplicate_item_dropped:a', 'future_observation_cleared:a'} <= set(checked.warnings)


def span_reader(**options):
    return spans.SpanSelectingUnderstandingExtractor(SimpleNamespace(
        config=SimpleNamespace(request_attempts=1, schema_repair_attempts=0), **options))


def test_image_transcript_chunks_keep_independent_locations_and_obey_span_limit(monkeypatch):
    def image(source):
        row = record('单位为毫秒\n \n')
        return row.model_copy(update={'source_id': source, 'blocks': [row.blocks[0].model_copy(update={
            'document_id': source, 'section': OCR_SECTION + ' / table.png'})]})

    reader = span_reader()
    pictures = [image(key) for key in ('A', 'B')]
    notes = record('结论尚待验证')
    assert reader.plan_chunks([*pictures, notes], [], 3000) == [[notes], pictures]
    table, unread = spans.build_span_table(pictures, pictures)
    assert not unread and {s['source_id'] for s in table} == {'A', 'B'}
    assert len({s['evidence_span_id'] for s in table}) == 2
    with pytest.raises(ValueError, match='ambiguous IDs'):
        spans.build_span_table([pictures[0]] * 2, pictures)
    monkeypatch.setattr(spans, 'MAX_SPANS', 1)
    assert reader.plan_chunks(pictures, [], None) == [[pictures[0]], [pictures[1]]]
    with pytest.raises(ValueError, match='bounded'):
        spans.build_span_table(pictures, pictures)
    row = notes.model_copy(update={'blocks': [notes.blocks[0], *[notes.blocks[0].model_copy(
        update={'block_id': key, 'text': text}) for key, text in [('b2', '第二条'), ('b3', '三\n四')]]]})
    chunks = reader.plan_chunks([row], [], None)
    assert [group[0].blocks[0].text.strip() for group in chunks] == ['结论尚待验证', '第二条', '三', '四']


def test_span_selection_one_repair_preserves_exact_occurrence_and_provenance():
    entry = record('结论不确定\n结论不确定')
    calls = []

    def complete(payload, **options):
        calls.append((payload, options))
        if len(calls) == 1:
            raise spans.ModelFailure('partial', reason='output_truncated')
        result = draft(item('new', '结论不确定')).model_dump(mode='json')
        result['items'][0]['citations'] = [{'span_id': 's002'}]
        return json.dumps(result)

    reader = span_reader(complete=complete, remaining=lambda: 1)
    payload = {'prior_items': []}
    with pytest.raises(ValueError, match='preparation'):
        reader.extract(payload)
    reader.prepare_sources([entry], [entry])
    selected = reader.extract(payload).items[0]
    assert len(calls) == 2 and calls[0][0] == calls[1][0] and calls[1][1]['thinking_enabled'] is False
    audit = reader.provider_audit
    assert audit['provider_repair_attempts'][0]['rejection'] == 'output_truncated'
    citation = selected.citations[0]
    locate = reader.citation_location
    assert locate(selected.id, citation, entry)['quote_char_start'] == 6
    with pytest.raises(ValueError, match='citation location'):
        locate('other', citation, entry)
    with pytest.raises(ValueError, match='source/version'):
        locate(selected.id, citation, record('不同的后续版本'))
    audit['conversions'][0]['source_char_start'] = 0
    with pytest.raises(ValueError, match='provenance'):
        locate(selected.id, citation, entry)
    audit['span_table'].pop()
    with pytest.raises(ValueError, match='source span'):
        locate(selected.id, citation, entry)
    for originals in ([entry], []):
        with pytest.raises(ValueError):
            reader.prepare_sources([record('结论不确定')], originals)
        assert reader.provider_audit['status'] == 'source_table_rejected' and reader.model_journals is None


@pytest.mark.parametrize(('failure', 'remaining', 'status'), [
    ('model_empty_content', 0, 'provider_failed'), ('model_timeout', 1, 'provider_failed'),
    (None, 0, 'provider_schema_rejected')])
def test_invalid_or_failed_selection_stops_at_budget_and_preserves_status(failure, remaining, status):
    entry = record('记录')
    calls = []

    def complete(payload, **_):
        calls.append(payload)
        if failure:
            raise spans.ModelFailure('unavailable', reason=failure)
        return 'invalid'

    reader = span_reader(complete=complete, remaining=lambda: remaining)
    reader.prepare_sources([entry], [entry])
    with pytest.raises(spans.ModelFailure if failure else ValueError):
        reader.extract({'prior_items': []})
    assert len(calls) == 1 and reader.provider_audit['status'] == status


def test_revised_source_is_rechecked_before_the_model_sees_active_claims(tmp_path):
    entry = record('方法 A 胜率 85%\n保持条件不变')
    entry.blocks[0].section = '离线回放'
    replay(tmp_path, [entry], lambda _: draft(item('a', '方法 A 胜率 85%'), item('b', '保持条件不变')))
    prior = []

    def review(payload):
        prior.extend(i['state_status'] for i in payload['prior_items'])
        return draft(review='no_research_change')

    entry.blocks[0].text = '方法 A 胜率 58%\n保持条件不变'
    replay(tmp_path, [entry], review)
    assert prior == ['superseded', 'recorded_candidate']
    prior.clear()
    entry.blocks[0].section = '线上试验'
    result = replay(tmp_path, [entry], review)
    assert prior == ['superseded', 'superseded']
    with closing(Store(tmp_path)) as store:
        assert not store.get('understanding_state', result['run_id'])['coverage']['result']


@pytest.mark.parametrize('replacement', [True, False])
def test_corrected_findings_cannot_drive_a_search_from_an_earlier_chunk(tmp_path, replacement):
    entry = record('初步判断' + '。' * 329 + '修正结论')

    def extract(payload):
        prior = payload['prior_items']
        quote = '修正结论' if prior else '初步判断'
        need = {'question_id': 'q', 'description': quote, 'priority': 'low' if prior else 'high',
                'change_item_ids': ['a'], 'queries': [quote], 'constraints': [quote], 'next_decision': quote}
        relation = {'relation': 'corrects', 'target_ids': [prior[0]['id']]} if prior else {}
        return draft(item('a', quote, **relation), needs=[need] if replacement or not prior else [])

    result = replay(tmp_path, [entry], extract, chunk_chars=999)
    assert 'need_superseded:q' in result['warnings']
    if not replacement:
        assert not result['request'] and not result['dispatch_recommendation'] and not result['source_refs']
        return
    request = result['request']
    question, = request['research_questions']
    assert question['priority'] == 1 and '初步判断' not in question['description']
    assert request['queries'] == request['constraints']['experimental_conditions'] == ['修正结论']
    assert request['constraints']['query_question_ids'] == {'修正结论': ['q']}
    assert len(result['source_refs']) == len(result['need_details']) == 1


def test_frequent_topic_mentions_do_not_hide_project_goals_or_unresolved_conflicts(monkeypatch):
    monkeypatch.setattr(spans, 'MAX_UNDERSTANDING_INPUT_CHARS', 1550)
    prior = [item(str(i), 'calibration update', relation='add', target_ids=[]) for i in range(30)]
    prior[0].update(text='project scope', kind='goal')
    prior[1].update(text='earlier result', state_status='contested')
    prior[2].update(text='disputed result', state_status='contested', relation='contradicts', target_ids=['1'])
    for row in prior:
        row['citations'][0].update(source_id=row['id'], record_date=STAMP[:10], source_modified_at=None)
    encoded, _, audit = spans._fit_model_input({'prior_items': prior}, history_query=['calibration'])
    payload = json.loads(encoded)
    assert audit['item_selection']['omitted_items'] > 0
    assert len(encoded) <= 1550
    assert {'0', '1', '2', '29'} <= {row[payload['prior_item_columns'].index('id')] for row in payload['prior_items']}
