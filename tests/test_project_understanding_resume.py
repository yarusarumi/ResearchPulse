"""Recover a durable import checkpoint using the next normal project analysis request."""
import json
from contextlib import closing
from types import SimpleNamespace
from typing import ClassVar

import pytest

from neuroei import project_understanding as state
from neuroei.config import LLMConfig
from neuroei.feishu_image_ocr import OCR_SECTION
from neuroei.llm import ModelUnavailable
from neuroei.project_understanding import JournalBatch, identity, understand
from neuroei.store import Store

FIRST = '2026-11-19T12:00:00+08:00'
LATER = '2026-11-20T12:00:00+08:00'


def journal_batch(stamp, first_revision='1'):
    return JournalBatch.model_validate({'records': [
        {'user_id': 'owner', 'project_id': 'project', 'source_id': source,
         'record_date': '2026-11-18', 'available_at': stamp, 'synced_at': stamp,
         'blocks': [{'document_id': source, 'block_id': source + '-text',
                     'revision': first_revision if source == 'journal-a' else '1',
                     'text': '采集样本。补做对照后，再次记录：采集样本。'}]}
        for source in ('journal-a', 'journal-b', 'journal-c')
    ], 'source_runs': [{'source_id': 'feishu-folder:example', 'status': 'read'}]})


class Extractor:
    audit_ref = 'fixture-audit'
    extraction_settings: ClassVar = {'model': 'fixture'}

    def __init__(self, interrupt=None):
        self.calls = []
        self.interrupt = interrupt

    def plan_chunks(self, records, prior_items, chunk_chars):
        return [[record] for record in records]

    def extract(self, payload):
        journal, = payload['journals']
        source = journal['source_id']
        self.calls.append(source)
        self.provider_audit = {'status': 'fixture', 'source': source}
        if source == self.interrupt:
            raise SystemExit('simulate process interruption before saving current batch')
        if source == 'journal-b':
            assert payload['prior_items'][0]['source_refs'][0]['source_id'] == 'journal-a'
        return {'items': [{'id':'fact', 'kind':'method', 'text':'完成采集',
            'epistemic':'recorded', 'conditions':[], 'occurred_on':None,
            'citations':[{'source_id':source, 'block_id':source+'-text', 'quote':'采集样本。'}]}],
            'needs':[], 'reviews':[{'source_id':source,'decision':'research_change','reason':'记录采集步骤'}],
            'warnings':[]}

    def citation_location(self, item_id, citation, source):
        text = source.blocks[0].text
        start = text.rindex(citation.quote)
        return {'quote_char_start': start, 'quote_char_end': start + len(citation.quote)}


@pytest.mark.parametrize('first_revision, expected_calls', [
    ('1', ['journal-b', 'journal-c']),
    ('2', ['journal-a', 'journal-b', 'journal-c']),
])
def test_resumes_only_valid_batches_and_keeps_exact_citations(tmp_path, first_revision, expected_calls):
    def run(store, extractor, stamp, revision):
        return understand(store, extractor, journal_batch(stamp, revision), user_id='owner',
                          project_id='project', as_of=stamp, imported_at=stamp)

    with closing(Store(tmp_path)) as store:
        original = Extractor(interrupt='journal-b')
        with pytest.raises(SystemExit):
            run(store, original, FIRST, '1')
        assert original.calls == ['journal-a', 'journal-b']
        assert not store.items('understanding_head')
        (run_id, resume), = store.items('understanding_resume')
        first_artifact, = resume['batches'].values()
        assert first_artifact['artifact'] == run_id + ':0'

    with closing(Store(tmp_path)) as reopened:
        extractor = Extractor()
        result = run(reopened, extractor, LATER, first_revision)
        assert result['status'] == 'completed' and result['run_id'] == run_id
        assert extractor.calls == expected_calls and result['model_calls'] == len(expected_calls)
        assert result.get('resumed_batches', 0) == 3 - len(expected_calls)
        assert len(result['provider_audit_refs']) == 3
        head = reopened.get('understanding_head', identity(['owner', 'project']))
        refs = [item['source_refs'][0] for item in reopened.get('understanding_state', head['key'])['items']]
        assert [ref['source_id'] for ref in refs] == ['journal-a', 'journal-b', 'journal-c']
        assert refs[0]['quote_char_start'] == len('采集样本。补做对照后，再次记录：')
        assert refs[0]['locator']['revision'] == first_revision


def test_fully_saved_batches_can_finish_after_repeated_interruption(tmp_path):
    def run(store, extractor, should_stop=None):
        return understand(store, extractor, journal_batch(FIRST), user_id='owner',
                          project_id='project', as_of=FIRST, imported_at=FIRST, should_stop=should_stop)

    def interrupt_before_publication():
        checkpoints = iter((False, False, False))

        def stop():
            try:
                return next(checkpoints)
            except StopIteration:
                raise SystemExit('simulate interruption before publishing project state') from None

        return stop

    with closing(Store(tmp_path)) as store:
        first = Extractor()
        second = Extractor()
        for extractor in (first, second):
            with pytest.raises(SystemExit):
                run(store, extractor, interrupt_before_publication())
        assert len(first.calls) == 3 and not second.calls
        result = run(store, Extractor())
        assert result['status'] == 'completed'
        assert result['resumed_batches'] == 3 and result['model_calls'] == 0


def test_import_resumes_only_unprocessed_sources_after_call_limit(tmp_path):
    with closing(Store(tmp_path)) as store:
        for stamp, expected in [(FIRST, ['journal-a']), (LATER, ['journal-b', 'journal-c'])]:
            extractor = Extractor()
            result = understand(store, extractor, journal_batch(stamp), user_id='owner', project_id='project',
                                as_of=stamp, imported_at=stamp, max_calls=len(expected))
            assert extractor.calls == expected
            saved = store.get('understanding_state', result['run_id'])
            if stamp == FIRST:
                assert result['status'] == 'partial' and result['batch_gaps']['unprocessed'] == 2
                assert set(saved['incomplete_sources']) == {'journal-b', 'journal-c'}
            else:
                assert result['status'] == 'completed' and not saved['incomplete_sources']
                assert len(saved['coverage']['method']) == 3
        skipped = understand(store, Extractor(), journal_batch(LATER), user_id='owner', project_id='project',
                             as_of=LATER, imported_at=LATER)
        assert skipped['reason'] == 'no_changed_imported_journals'


def test_import_can_restart_when_quota_returns_before_any_batch_finished(tmp_path):
    class QuotaExhausted(Extractor):
        def extract(self, payload):
            raise ModelUnavailable('model_quota_exhausted', 'Fixture quota')

    def run(store, extractor):
        return understand(store, extractor, journal_batch(FIRST), user_id='owner',
                          project_id='project', as_of=FIRST, imported_at=FIRST)

    with closing(Store(tmp_path)) as store:
        first = run(store, QuotaExhausted())
        assert first['status'] == 'failed' and first['failure_code'] == 'model_quota_exhausted'
        assert not store.items('understanding_head')
    with closing(Store(tmp_path)) as reopened:
        extractor = Extractor()
        resumed = run(reopened, extractor)
        assert resumed['status'] == 'completed'
        assert extractor.calls == ['journal-a', 'journal-b', 'journal-c']
        assert reopened.get('understanding_run', first['run_id'])['status'] == 'failed'


def analyze(store, extractor, batch, **options):
    return understand(store, extractor, batch, user_id='owner', project_id='project', as_of=FIRST, **options)


@pytest.mark.parametrize('change,reason', [
    ('wrong_user', 'source_identity_mismatch'), ('duplicate', 'multiple_versions_in_batch'),
    ('failed', 'source_read_failure'), ('partial', 'feishu_documents_unavailable'),
    ('uninitialized', 'bootstrap_required'), ('missing_model', 'model_not_configured'),
    ('no_budget', 'model_budget_insufficient'), ('oversize', 'source_block_exceeds_input_budget'),
])
def test_import_rejects_ambiguous_or_unavailable_material_before_call(tmp_path, change, reason):
    batch = journal_batch(FIRST)
    options = {'imported_at': FIRST}
    if change == 'wrong_user':
        batch.records[0].user_id = 'other'
    elif change == 'duplicate':
        batch.records.append(batch.records[0])
    elif change in ('failed', 'partial'):
        batch.source_runs[0].status = change
        batch.source_runs[0].error = 'feishu_documents_unavailable'
        batch.records.clear()
    elif change == 'uninitialized':
        options.clear()
    elif change == 'no_budget':
        options['max_calls'] = lambda: 0
    elif change == 'oversize':
        options['chunk_chars'] = 20
    with closing(Store(tmp_path)) as store:
        result = analyze(store, None, batch, **options)
        assert result['reason'] == reason
        assert not store.items('understanding_attempt') and not store.items('understanding_head')


def test_no_time_travel_or_reinitialization_of_saved_history(tmp_path):
    batch = journal_batch(FIRST)
    with closing(Store(tmp_path)) as store:
        with pytest.raises(ValueError, match='Timezone-aware'):
            analyze(store, None, batch, imported_at=FIRST[:19])
        with pytest.raises(ValueError, match='after as_of'):
            analyze(store, None, batch, imported_at=LATER)
        initial = analyze(store, Extractor(), batch, bootstrap=True)
        with pytest.raises(ValueError, match='already initialized'):
            analyze(store, None, batch, bootstrap=True)
        with pytest.raises(ValueError, match='backwards'):
            understand(store, None, batch, user_id='owner', project_id='project', as_of='2026-11-18T12:00:00+08:00')
        assert store.get('understanding_head', identity(['owner', 'project']))['key'] == initial['run_id']


@pytest.mark.parametrize('after', [0, 3])
def test_cancellation_does_not_poison_later_import(tmp_path, after):
    batch = journal_batch(FIRST)
    extractor = Extractor()
    with closing(Store(tmp_path)) as store:
        result = analyze(store, extractor, batch, imported_at=FIRST, should_stop=lambda: len(extractor.calls) == after)
        assert result['batch_gaps']['stop_reason'] == 'canceled_by_user'
        assert not result['dispatch_recommendation']
        resumed = analyze(store, Extractor(), batch, imported_at=FIRST)
        assert resumed['status'] == ('skipped' if after else 'completed')


@pytest.mark.parametrize('where', ['plan', 'replan', 'extract'])
def test_context_exhaustion_preserves_completed_batches(tmp_path, where):
    class Bounded(Extractor):
        def plan_chunks(self, records, prior_items, chunk_chars):
            if where == 'plan' or (where == 'replan' and prior_items):
                raise state.UnderstandingContextBudgetExceeded('limit')
            return super().plan_chunks(records, prior_items, chunk_chars)

        def extract(self, payload):
            if where == 'extract' and self.calls:
                raise state.UnderstandingContextBudgetExceeded('limit')
            return super().extract(payload)

    with closing(Store(tmp_path)) as store:
        result = analyze(store, Bounded(), journal_batch(FIRST), imported_at=FIRST)
        if where == 'plan':
            assert result['reason'] == 'model_context_budget_exceeded' and not store.items('understanding_attempt')
        else:
            assert result['status'] == 'partial' and result['batch_gaps']['unprocessed'] == 2
            resumed = analyze(store, Extractor(), journal_batch(FIRST), imported_at=FIRST)
            assert resumed['status'] == 'completed' and resumed['model_calls'] == 2


@pytest.mark.parametrize('cause', ['budget', 'context'])
def test_manual_image_deferral_does_not_lose_text_or_claim_unread_evidence(tmp_path, cause):
    class Bounded(Extractor):
        def plan_chunks(self, records, prior_items, chunk_chars):
            if prior_items and cause == 'context':
                raise state.UnderstandingContextBudgetExceeded('history')
            return super().plan_chunks(records, prior_items, chunk_chars)

    batch = journal_batch(FIRST)
    text, image = batch.records[:2]
    image.source_id = text.source_id + ':image:img'
    image.blocks[0].section = OCR_SECTION + ' / plot.png'
    selection = {'source_id': text.source_id, 'revision': '1', 'line_start': 1, 'line_end': 1,
                 'image_block_ids': ['img']}
    with closing(Store(tmp_path)) as store:
        result = analyze(store, Bounded(), batch, imported_at=FIRST, manual_selection=selection,
                         max_calls=1 if cause == 'budget' else 3)
        assert result['status'] == 'partial' and result['image_analysis_pending'] == 1
        saved = store.get('understanding_state', result['state_version'])
        assert list(saved['sources']) == [text.source_id]
        assert [ref['source_id'] for ref in result['trigger_details']['sources']] == [text.source_id]


def test_replanning_for_growing_history_never_exceeds_the_per_request_budget(tmp_path):
    class Dynamic(Extractor):
        def plan_chunks(self, records, prior_items, chunk_chars):
            if not prior_items:
                return [records[:1], records[1:]]
            return super().plan_chunks(records, prior_items, chunk_chars)

    progress = []
    with closing(Store(tmp_path)) as store:
        extractor = Dynamic()
        result = analyze(store, extractor, journal_batch(FIRST), bootstrap=True, max_calls=2,
                         on_progress=lambda done, total: progress.append((done, total)))
        assert extractor.calls == ['journal-a'] and progress == [(0, 2)]
        assert result['status'] == 'partial' and result['required_calls'] == 3
        assert result['batch_gaps']['stop_reason'] == 'model_budget_insufficient'


def test_model_adapter_projects_only_evidence_and_pins_transport_budget(tmp_path):
    client = SimpleNamespace(config=LLMConfig(), run_id='fixture')
    with pytest.raises(ValueError, match='bounded extraction'):
        state.FlashUnderstandingExtractor(client)

    def structured(prompt, schema, system):
        body = json.loads(prompt)
        journal, = body['journals']
        assert set(journal['blocks'][0]) == {'block_id', 'section', 'text'}
        assert 'user_id' not in journal and 'project_id' not in journal
        assert system == state.INSTRUCTION and schema == state.UnderstandingExtraction
        return schema.model_validate({'items': [], 'needs': [], 'warnings': [], 'reviews': [
            {'source_id': journal['source_id'], 'decision': 'no_research_change', 'reason': '无新记录'}]})

    client.config = LLMConfig(request_attempts=1, schema_repair_attempts=0)
    client.structured = structured
    with closing(Store(tmp_path)) as store:
        result = analyze(store, state.FlashUnderstandingExtractor(client), journal_batch(FIRST), imported_at=FIRST,
                         chunk_chars=590)
        assert result['status'] == 'completed' and result['model_calls'] == 3


def test_deleting_the_last_unprocessed_block_finalizes_the_saved_import(tmp_path):
    entry = journal_batch(FIRST).records[0]
    original = entry.blocks[0]
    entry.blocks.append(original.model_copy(update={'block_id': 'removed', 'text': '待删除'}))
    batch = JournalBatch(records=[entry], source_runs=[{'source_id': 'feishu-folder:example', 'status': 'read'}])
    with closing(Store(tmp_path)) as store:
        first = analyze(store, Extractor(), batch, imported_at=FIRST, manual_selection={
            'source_id': entry.source_id, 'revision': '1', 'line_start': 1, 'line_end': 1})
        assert first['status'] == 'completed'
        batch.records[0].blocks = [original]
        second = analyze(store, Extractor(), batch, imported_at=FIRST)
        assert second['status'] == 'completed' and second['model_calls'] == 0
        final = store.get('understanding_state', second['state_version'])
        assert not final['incomplete_sources'] and len(final['coverage']['method']) == 1
        assert analyze(store, Extractor(), batch, imported_at=FIRST)['status'] == 'skipped'


def test_unverified_scope_is_not_published_and_deferred_blocks_remain_readable(tmp_path):
    batch = journal_batch(FIRST)
    record, others = batch.records[0], batch.records[1:]
    batch.records = [record]
    record.source_id = 'feishu:document'
    record.blocks.append(record.blocks[0].model_copy(update={'block_id': 'later', 'text': '下一工作日'}))
    with closing(Store(tmp_path)) as store:
        def choose(records, priors, yesterday):
            assert str(yesterday) == '2026-11-18' and not priors
            return [], [record.source_id], {}
        rejected = analyze(store, None, batch, bootstrap=True, model_selection=('daily', choose))
        assert rejected['reason'] == 'feishu_daily_scope_unverified' and not store.items('understanding_head')
        batch.records += others[:1]
        def select(records, priors, yesterday):
            reduced = record.model_copy(update={'blocks': record.blocks[:1]})
            return [reduced], [others[0].source_id], {record.source_id: ['later']}
        extractor = Extractor()
        extractor.extract = lambda _: {'items': [], 'needs': [], 'warnings': [], 'reviews': [
            {'source_id': record.source_id, 'decision': 'no_research_change', 'reason': '无变化'}]}
        partial = analyze(store, extractor, batch, bootstrap=True, model_selection=('daily', select))
        assert partial['status'] == 'partial' and partial['reason'] == 'feishu_daily_scope_unverified'
        saved = store.get('understanding_state', partial['state_version'])
        assert list(saved['sources']) == [record.source_id]
        assert saved['sources'][record.source_id]['deferred_dated_blocks'] == ['later']
