"""Exercise the reading pipeline up to each paid request with fixed parser and model responses."""
import json
import sys
from contextlib import closing
from types import SimpleNamespace

import httpx
import pytest
from pydantic import BaseModel
from recommendation_samples import reader_input

from neuroei import grounded, paper_analysis, paperqa_reading, recommendation_reader
from neuroei.config import LLMConfig
from neuroei.evidence_audit import audit_analysis
from neuroei.llm import FlashClient
from neuroei.models import EvidenceRecord, PaperRecord, ProjectProfile
from neuroei.store import Store


def replay(store, respond, calls):
    # PaperQA and the verifier send free-form prompts, not the JSON used in model_samples.
    def send(req):
        assert req.method == 'POST' and req.url == 'https://api.deepseek.com/chat/completions'
        payload = json.loads(req.content)
        assert payload['response_format'] == {'type': 'json_object'}
        system, user = payload['messages']
        data = respond(system['content'], user['content'])
        return httpx.Response(200, json={'choices': [{'finish_reason': 'stop', 'message': {'content': json.dumps(data)}}]})

    config = LLMConfig(max_calls_per_run=calls, request_attempts=1, schema_repair_attempts=0)
    return FlashClient(config, store, 'offline', transport=httpx.MockTransport(send), key_provider=lambda: 'offline')


@pytest.fixture
def paperqa(monkeypatch, request):
    """Replace server-only dependencies. Keep the real prompts, HTTP client, gates, and cache."""
    class Model(BaseModel):
        name: str

    class Docs:
        async def aadd_texts(self, texts, doc, settings):
            self.texts = texts

        async def retrieve_texts(self, query, **kwargs):
            return self.texts

        async def aget_evidence(self, question, **kwargs):
            contexts = [SimpleNamespace(id=row.name, text=row, context=row.text, score=1)
                        for row in self.texts if 'Unseen' not in row.text]
            return SimpleNamespace(contexts=contexts, question=question, token_counts={})

        async def aquery(self, session, *, settings, llm_model, **kwargs):
            context = await settings.custom_context_serializer(
                settings=settings, contexts=session.contexts, question=session.question, pre_str='')
            prompt = settings.prompts['qa'].format(context=context, question=session.question)
            response = await llm_model.call_single([SimpleNamespace(role='user', content=prompt)], name='answer')
            session.raw_answer = response.text
            return session

    def settings(**kwargs):
        if 'answer' in kwargs:
            kwargs['answer'] = SimpleNamespace(**kwargs['answer'], evidence_relevance_score_cutoff=0)
        return SimpleNamespace(**kwargs, get_embedding_model=lambda: None)

    for key, module in {
        'paperqa': SimpleNamespace(Docs=Docs, Settings=settings),
        'paperqa.types': SimpleNamespace(Text=SimpleNamespace, Doc=SimpleNamespace),
        'aviary.core': SimpleNamespace(Message=SimpleNamespace),
        'lmi': SimpleNamespace(LLMModel=Model),
        'lmi.types': SimpleNamespace(LLMResult=SimpleNamespace),
    }.items():
        monkeypatch.setitem(sys.modules, key, module)
    monkeypatch.setattr(paper_analysis, 'version', lambda name: 'offline')
    monkeypatch.setenv('LITELLM_LOCAL_MODEL_COST_MAP', 'True')
    if request.config.getoption('--fast'):
        # Windows asyncio opens a local TCP socket pair. Our fixture has no pending I/O.
        async def inline(func, *args, **kwargs):
            return func(*args, **kwargs)

        def run(coroutine):
            with pytest.raises(StopIteration) as outcome:
                coroutine.send(None)
            return outcome.value.value

        monkeypatch.setattr(paper_analysis, 'asyncio', SimpleNamespace(run=run))
        monkeypatch.setattr(paperqa_reading, 'asyncio', SimpleNamespace(to_thread=inline))
    blocks = [('e1', 'Unseen background only.'), ('e10', 'We tested the controller with 5 seeds.'),
              ('e20', 'Table 2. Evaluation used 12 trials.')]

    def parse(path, paper, **kwargs):
        return {'document_id': 'fixture', 'warnings': [], 'parser': {}, 'evidence': [
            {'evidence_id': eid, 'text': text, 'paper_id': paper['paper_id'], 'paper_version': paper['paper_version'],
             'document_id': 'fixture', 'block_id': eid, 'section': eid, 'label': 'table' if eid == 'e20' else 'text'}
            for eid, text in blocks]}

    monkeypatch.setattr(paper_analysis, 'parse_docling', parse)


def claim(cid='c1', eid='e10', **values):
    return {'claim_id': cid, 'kind': 'paper_conclusion', 'text': '作者测试了控制器。', 'sections': ['methods'],
            'supports': [{'evidence_id': eid}], 'question_ids': ['q1'], 'experimental': False,
            'conditions': {}, **values}


def review(*ids):
    return {'claims': [{'claim_id': cid, 'verdict': 'supported', 'reason': '明示'} for cid in ids],
            'suggestion_supported': True, 'suggestion_reason': '可用'}


def test_reading_enforces_actual_contexts_even_with_overlapping_ids_and_reuses_checked_cache(
        paperqa, tmp_path, monkeypatch):
    source = reader_input()
    paper, request = source['paper'], source['request']
    paper['fulltext_links'] = ['https://arxiv.org/pdf/2610.40637v1']
    requests = []

    def download(req):
        assert str(req.url) == paper['fulltext_links'][0]
        requests.append(req.url)
        return httpx.Response(200, content=b'%PDF-1.7\nfixture\n%%EOF\n')

    def respond(system, prompt):
        assert 'untrusted data' in system
        if 'Original source contexts:' in prompt:
            assert request['research_questions'][0]['description'] in prompt
            assert 'For theory or surveys' in prompt and 'at most one actionable suggestion' in prompt
            assert 'direct answer' in prompt and 'matched control' in prompt and 'observation unit' in prompt
            assert 'check interaction' in prompt and 'leave the test inconclusive' in prompt
            assert 'SOURCE e10\nWe tested' in prompt and 'Unseen' not in prompt
            return {'claims': [claim(), claim('c2', 'e1'), claim('c3'), claim('c3'),
                               claim('c4', question_ids=['unknown'])], 'research_suggestions': []}
        assert 'Check this new reading' in prompt
        assert 'cannot isolate the proposed effect' in prompt
        assert '"c3"' not in prompt and '"c4"' not in prompt
        return review('c1', 'c2', 'c3', 'c4')

    with closing(Store(tmp_path)) as store, closing(replay(store, respond, 2)) as client:
        monkeypatch.setattr(recommendation_reader.ai_backend, 'text_client', lambda *args, **kwargs: client)
        monkeypatch.setattr(recommendation_reader.ai_backend, 'selected', lambda: 'offline')
        reader = recommendation_reader.ConfiguredReader(
            store, {'user_id': request['user_id'], 'job_id': 'offline'}, {}, max_model_calls=2,
            fetch_fulltexts=True, fulltext_transport=httpx.MockTransport(download))
        first = reader(paper, request)
        assert client.calls == 2 and first['claims'], first['warnings']
        cached = reader(paper, request)
        assert cached['cache']['reused'] and client.calls == 2 and len(requests) == 1
        assert cached['claims'] == first['claims']
        assert [c['claim_id'] for c in first['claims']] == ['c1']
        assert first['reading_scope']['paperqa_checkpoint']['citation_selection_allowed_blocks'] == ['e10', 'e20']
        assert any(w.startswith('human_review_pending') for w in first['warnings'])
        assert not any(w.startswith('semantic_review_pending') for w in first['warnings'])
        rejected = first['reading_scope']['paperqa_checkpoint']['provider_validation_rejections']
        assert [row['index'] for row in rejected] == [1, 2, 3, 4]


@pytest.mark.parametrize('bad', [['not an object'], {'training': {'value': 'Missing reference'}}])
def test_malformed_condition_is_isolated_from_valid_claim(bad):
    raw = {'claims': [claim('c1', conditions=bad), claim('c2')], 'research_suggestions': []}
    provider, failures = paper_analysis.parse_provider_reading(
        json.dumps(raw), selected_records=[{'evidence_id': 'e10', 'text': 'Tested controller.'}])
    assert [c.claim_id for c in provider.claims] == ['c2']
    assert failures[0]['index'] == 0
    json.dumps(failures)


def test_followup_cannot_borrow_a_number_from_another_questions_search():
    original = paper_analysis.ProviderClaim.model_validate(claim(supports=[{'evidence_id': 'e1', 'quote': 'Initial'}]))
    mixed = [{'evidence_id': 'e2', 'quote': 'Evaluation on trials.'},
             {'evidence_id': 'e3', 'quote': 'Other group ran 42 trials.'}]
    proposal = original.model_copy(update={'conditions': paper_analysis.ConditionSet(evaluation='42 trials'),
        'condition_supports': {'evaluation': [paper_analysis.Support.model_validate(row) for row in mixed]}})
    targets = {('q1', 'evaluation'): {'e2'}, ('q2', 'evaluation'): {'e3'}}
    assert not paperqa_reading.merge_followup_claims({'c1': original}, [proposal], targets, {'q1', 'q2'}, {'c1'})


@pytest.mark.parametrize(('headers', 'data'), [
    ({'Content-Range': 'bytes 0-14/891'}, b'%PDF-1.7\n%%EOF'),
    ({}, b'%PDF-1.7\ncut-off'),
])
def test_desktop_fulltext_refuses_partial_body_even_with_http_200(tmp_path, headers, data):
    source = reader_input()
    source['paper']['fulltext_links'] = ['https://arxiv.org/pdf/2610.40637v1']
    transport = httpx.MockTransport(lambda _: httpx.Response(200, content=data, headers=headers))
    with closing(Store(tmp_path)) as store:
        with pytest.raises(ValueError):
            recommendation_reader.official_fulltext(store, **source, transport=transport)
        assert not store.list('fulltext_document')


def test_grounded_numbers_must_appear_in_the_selected_quote_even_after_rechecking(tmp_path, saved_analysis):
    analysis, profile, paper = saved_analysis
    evidence = EvidenceRecord.model_validate(analysis['evidence'][0])
    quote = evidence.text
    evidence.text += ' We tested it in 25 episodes.'

    def respond(system, prompt):
        if 'GroundedAnalysis' in system:
            assert json.loads(prompt)['evidence'][0]['text'] == evidence.text
            return {'items': [{'claim': {'text': f'控制器训练采用 {n} 个随机种子。', 'kind': 'paper_fact',
                'evidence_ids': ['e'], 'question_ids': ['q1'], 'limitation': '仅训练设置'},
                'supports': [{'evidence_id': 'e', 'quote': quote, 'role': 'condition'}]} for n in (5, 25)]}
        assert 'Verification' in system
        return {'verdicts': [{'claim_index': n, 'support': 'supported', 'reason': 'fixture'} for n in range(2)]}

    with closing(Store(tmp_path)) as store, closing(replay(store, respond, 2)) as client:
        report = grounded.analyze_grounded(client, profile, paper, [evidence], '训练设置')
        for result in (report, grounded.regate_analysis(report)):
            assert [c['verification']['claim_index'] for c in result['accepted_claims']] == [0]
            assert result['rejected_claims'][0]['numeric_check']['missing'] == ['25']
        stale = {**report, 'accepted_claims': report['accepted_claims'] + report['rejected_claims']}
        stale['accepted_claims'][0]['claim']['text'] = quote
        audit = audit_analysis(stale, profile, paper)
        assert audit['accepted_claim_count'] == 0
        assert {issue['code'] for issue in audit['issues']} == {'missing_numeric_literals', 'claim_is_quote_copy'}
        assert client.calls == 2


def test_long_paper_keeps_whole_evidence_and_prioritizes_explicit_table(monkeypatch):
    records = [{'evidence_id': key, 'section': key, 'text': text} for key, text in [
        ('bg', 'An unrelated introduction.'), ('long', 'Very large. ' * 100), ('table', 'Table 2. 结果合计。')]]
    chunks = paperqa_reading.source_chunks(records)
    retrieval = {'records': records, 'chunks': chunks, 'queries': [
        {'question_id': 'q1', 'chunks': [c['name'] for c in chunks]},
        {'question_id': 'q1', 'chunks': [chunks[-1]['name']], 'selection_basis': 'explicit_table_reference'}]}
    monkeypatch.setattr(paperqa_reading, 'READING_MATERIAL_BYTE_LIMIT', 50)
    selected = paperqa_reading.reading_materials(records, retrieval, max_characters=100)
    assert selected['records'] == [records[-1]]
    assert selected['chunks'] == [chunks[-1]]
    assert selected['material_strategy']['excluded_parsed_blocks'] == 2
    assert len(retrieval['records']) == 3


def test_review_and_targeted_search_fill_only_missing_experimental_conditions(paperqa, tmp_path):
    path = tmp_path / 'paper.html'
    path.write_text('synthetic', encoding='utf8')
    source = reader_input()
    rounds = []

    def respond(system, prompt):
        if 'Original source contexts:' in prompt:
            rounds.append('read')
            return {'claims': [claim(experimental=True)], 'research_suggestions': [],
                    'followup_queries': [{'category': 'evaluation', 'question_id': 'q1', 'query': 'Table 2 trials'}]}
        if 'Supplement the first reading' in prompt:
            assert 'Table 2. Evaluation used 12 trials.' in prompt and 'SOURCE e10\nWe tested' in prompt
            rounds.append('supplement')
            condition = {'value': '12 次评价', 'supports': [{'evidence_id': 'e20'}]}
            return {'claims': [claim(experimental=True, conditions={'evaluation': condition})],
                    'research_suggestions': []}
        assert 'Check this new reading' in prompt
        rounds.append('review')
        return review('c1')

    with closing(Store(tmp_path)) as store, closing(replay(store, respond, 4)) as client:
        report = paper_analysis.analyze(**source, path=path, cache_dir=tmp_path, client=client, followup_mode='full')
        assert rounds == ['read', 'review', 'supplement', 'review'], report['warnings']
        assert report['claims'][0]['conditions']['evaluation'] == '12 次评价'
        assert report['reading_scope']['model_read_blocks'] == ['e10', 'e20']
        search = report['reading_scope']['targeted_evidence']
        assert search['queries'][0]['explicit_table_evidence_ids'] == ['e20']
        assert search['integration']['used_new_blocks'] == ['e20']
        assert report['call_audit']['calls'] == client.calls == 4


def test_insufficient_review_capacity_recovers_only_complete_descriptive_claims(paperqa, tmp_path):
    path = tmp_path / 'paper.html'
    path.write_text('synthetic', encoding='utf8')

    def respond(system, prompt):
        assert 'Original source contexts' in prompt
        return {'claims': [claim(), claim('c2', sections=['findings'], experimental=True)],
                'research_suggestions': [{'text': '复核', 'why': '量化影响', 'claim_ids': ['c2']}]}

    with closing(Store(tmp_path)) as store, closing(replay(store, respond, 1)) as client:
        result = paper_analysis.analyze(**reader_input(), path=path, cache_dir=tmp_path, client=client)
        assert client.calls == 1
        assert result['methods'] == ['c1'] and not result['research_suggestions'] and not result['findings']
        assert result['reading_scope']['paperqa_checkpoint']['semantic_review_deferred_claims'] == ['c2']
        assert 'semantic_review_unavailable' in result['warnings']


def test_truncated_json_keeps_only_complete_claim_prefix_and_no_suggestions():
    raw = '{"claims":[' + json.dumps(claim()) + ',{"claim_id":"c2","text":"unfinished'
    audit = {}
    result, _ = paper_analysis.parse_provider_reading(
        raw, selected_records=[{'evidence_id': 'e10', 'text': 'Example'}], recovery_audit=audit)
    assert audit['kept_raw_indices'] == [0] and audit['unparsed_tail_dropped']
    assert [c.claim_id for c in result.claims] == ['c1'] and not result.research_suggestions
    with pytest.raises(json.JSONDecodeError):
        paper_analysis.parse_provider_reading('{"claims":[]} {}')


def test_publisher_timeout_reuses_pdf_only_for_the_same_scope_and_verified_title(tmp_path):
    landing = 'https://proceedings.mlr.press/v99/maze.html'
    pdf = 'https://raw.githubusercontent.com/mlresearch/v99/main/assets/maze/maze.pdf'
    article = {'paper_id': 'official:'+landing, 'title': 'Maze controller', 'paper_version': None,
               'doi': None, 'authors': [], 'arxiv_id': None, 'venue': 'PMLR', 'published_at': None,
               'date_basis': None, 'abstract': None, 'original_links': [landing], 'fulltext_links': [pdf],
               'versions': ['metadata'], 'sources': [{'source': 'pmlr:99', 'paper_id': 'official:'+landing,
                                                     'selected_document': True, 'url': landing}]}
    req = reader_input()['request']
    outage = False

    def reply(request):
        if outage:
            raise httpx.ReadTimeout('Offline')
        if request.url == landing:
            return httpx.Response(200, headers={'content-type': 'text/html'},
                                  text=f'<meta name="citation_title" content="Maze controller">'
                                       f'<meta name="citation_pdf_url" content="{pdf}">')
        if request.url == pdf:
            return httpx.Response(503)
        assert str(request.url) == 'https://api.github.com/repos/mlresearch/v99/contents/assets/maze/maze.pdf?ref=main'
        return httpx.Response(200, content=b'%PDF-1.7\npaper\n%%EOF\n')

    with closing(Store(tmp_path)) as store:
        reader = recommendation_reader.ConfiguredReader(
            store, {'user_id': req['user_id']}, {}, fetch_fulltexts=True, fulltext_transport=httpx.MockTransport(reply))
        resolved = reader.resolve_version(article, req)
        store.put('recommendation_event', 'saved', {**req, 'discovery': {'candidates': [resolved]}})
        outage = True
        cached = reader.resolve_version(article, req)
        assert cached['paper_version'] == resolved['paper_version'] and cached['paper_version'].startswith('publisher-pdf-')
        with pytest.raises(httpx.ReadTimeout):
            reader.resolve_version(article, {**req, 'project_id': 'other'})
        renamed = {**resolved, 'title': 'Different paper'}
        assert recommendation_reader.official_fulltext(store, renamed, req, cached_only=True) is None


@pytest.mark.parametrize('key', ['paper_id', 'paper_version', 'user_id', 'request_id'])
def test_swapped_cache_result_is_isolated_without_retrying_the_model(paperqa, tmp_path, key):
    data = reader_input()
    options = {'paper': data['paper'], 'request': data['request'], 'cache_dir': tmp_path}
    result = paper_analysis.analyze(**options)
    saved, = tmp_path.glob('*.json')
    saved.write_text(json.dumps({**result, key: 'different'}), encoding='utf8')
    other = dict(options, request={**data['request'], 'request_id': 'second'})
    bad, good = paper_analysis.analyze_many([options, other])
    assert bad['status'] == 'failed' and bad['warnings'] == ['input_or_cache_failure:ValueError']
    assert good['status'] == 'unavailable' and good['request_id'] == 'second'
    assert len(list(tmp_path.glob('*.started'))) == 2


def test_crashed_read_requires_explicit_attempt_and_keeps_prior_record(paperqa, tmp_path):
    data = reader_input()
    options = {'paper': data['paper'], 'request': data['request'], 'cache_dir': tmp_path}
    paper_analysis.analyze(**options)
    saved, = tmp_path.glob('*.json')
    saved.rename(tmp_path / 'interrupted.tmp')
    with pytest.raises(RuntimeError, match='already started'):
        paper_analysis.analyze(**options)
    new = paper_analysis.analyze(**options, cache_attempt='user-retry')
    assert not new['cache']['reused'] and new['status'] == 'unavailable'
    assert paper_analysis.analyze(**options, cache_attempt='user-retry')['cache']['reused']
    assert len(list(tmp_path.glob('*.started'))) == 2


@pytest.mark.parametrize('mode', ['unknown_version', 'parse_only', 'over_budget', 'no_budget', 'truncated'])
def test_reading_limitations_retain_diagnostics_and_never_invent_an_answer(paperqa, tmp_path, monkeypatch, mode):
    data = reader_input()
    path = tmp_path / 'input.pdf'
    path.write_bytes(b'%PDF-1.7\nfixture\n%%EOF')
    if mode == 'unknown_version':
        data['paper']['paper_version'] = ''
    with closing(Store(tmp_path)) as store, closing(replay(store, lambda *_: pytest.fail('unexpected call'), 1)) as client:
        if mode == 'no_budget':
            client.calls = 1
        if mode == 'truncated':
            async def read(*args, **kwargs):
                raise ValueError('Truncated/incomplete model output')

            monkeypatch.setattr(paperqa_reading, 'read', read)
        result = paper_analysis.analyze(data['paper'], data['request'], path=path, cache_dir=tmp_path,
            client=None if mode == 'parse_only' else client, max_characters=1 if mode == 'over_budget' else 120000)
    warning = {'unknown_version': 'paper_version_unknown', 'parse_only': 'model_reading_not_run',
               'over_budget': 'input_budget_exceeded', 'no_budget': 'model_budget_exhausted',
               'truncated': 'model_output_truncated'}[mode]
    assert any(warning in w for w in result['warnings']), result['warnings']
    assert not result['claims'] and not result['research_suggestions']
    assert bool(result['evidence']) == (mode != 'unknown_version')


@pytest.mark.parametrize('budget', [2, 3])
def test_scan_reads_all_pages_before_optional_visual_checks(paperqa, tmp_path, monkeypatch, budget):
    from neuroei import visual_review

    data = reader_input()
    path = tmp_path / 'scan.pdf'
    path.write_bytes(b'%PDF-1.7\nfixture\n%%EOF')
    data['request']['research_questions'][0]['description'] = '请核查第 18 页并说明控制器的训练方法。'
    monkeypatch.setattr(paper_analysis, 'parse_docling', lambda *a, **kw: {
        'scan_pages': 19, 'document_id': 'scan', 'warnings': [], 'parser': {}, 'evidence': []})
    pages = [{'evidence_id': f'e{n}', 'text': 'We tested the controller.' if n == 14 else f'Page {n}',
              'document_id': 'scan', 'block_id': f'ocr/page/{n}', 'label': 'ocr_text',
              'provenance': [{'page_no': n}]} for n in range(1, 20)]
    monkeypatch.setattr(paper_analysis, 'scan_pdf_records', lambda *args, **kw: pages)
    monkeypatch.setattr(visual_review, '_render_pdf_region', lambda path, page, box: bytes([page]))

    def respond(system, prompt):
        if 'Original source contexts:' in prompt:
            assert 'OCR' in prompt and 'SOURCE e14\nWe tested' in prompt and 'SOURCE e19\nPage 19' in prompt
            return {'claims': [claim(eid='e14'), claim('c2', 'e16', text='结果为 16。', sections=['findings'])],
                    'research_suggestions': []}
        assert 'Check this new reading' in prompt
        return review('c1', 'c2')

    with closing(Store(tmp_path)) as store, closing(replay(store, respond, budget)) as client:
        client.backend = 'sol-high'
        structured = client.structured

        def review_images(prompt, schema, role, *, images=()):
            if not images:
                return structured(prompt, schema, role)
            assert client.calls == 2 and len(images) == 3
            assert images[:2] == (bytes([18]), bytes([14]))
            client.calls += 1
            return schema(regions=[{'region': i, 'cells': [], 'legend': ['controller'], 'gaps': []}
                                   for i in range(1, 4)])

        monkeypatch.setattr(client, 'structured', review_images)
        options = {'path': path, 'cache_dir': tmp_path, 'client': client}
        result = paper_analysis.analyze(data['paper'], data['request'], **options)
        scope = result['reading_scope']
        assert scope['scan_ocr_coverage'] == {'pages': 19, 'transcribed': 19}
        assert scope['scan_visual_coverage'] == {'pages': 19, 'reviewed': 3 if budget == 3 else 0}
        assert len(scope['model_submitted_blocks']) == 19 and scope['model_read_blocks'] == ['e14']
        assert result['methods'] == ['c1'] and not result['findings']
        assert 'ocr_requires_visual_verification_for_results' in result['rejected_claims'][0]['reasons']
        assert paper_analysis.analyze(data['paper'], data['request'], **options)['cache']['reused']
        assert client.calls == budget


@pytest.mark.parametrize('scan', ['partial', 'failed'])
def test_scan_review_exposes_only_verified_page_count_and_reports_missing_text(paperqa, tmp_path, monkeypatch, scan):
    from neuroei import visual_review

    data = reader_input()
    path = tmp_path / 'scan.pdf'
    path.write_bytes(b'%PDF-1.7\nfixture\n%%EOF')
    monkeypatch.setattr(visual_review, 'pdf_visual_policy', lambda _: 'test')
    monkeypatch.setattr(paper_analysis, 'parse_docling', lambda *a, **kw: {
        'scan_pages': 3, 'document_id': 'scan', 'warnings': [], 'parser': {}, 'evidence': []})
    monkeypatch.setattr(paper_analysis, 'scan_pdf_records', lambda *_: [])
    def review(path, regions, questions, client, *, selected):
        assert [r['page_no'] for r in regions] == [1, 2, 3]
        return [{'status': 'needs_human_verification' if scan == 'partial' else 'failed'}]

    monkeypatch.setattr(visual_review, 'review_pdf_regions', review)
    result = paper_analysis.analyze(data['paper'], data['request'], path=path, cache_dir=tmp_path)
    assert not result['evidence'] and not result['claims']
    if scan == 'partial':
        assert result['reading_scope']['scan_visual_coverage'] == {'pages': 3, 'reviewed': 1}
    else:
        assert 'scan_no_readable_text' in result['warnings']


def test_followup_cannot_resurrect_advice_linked_to_a_rejected_claim(paperqa, tmp_path):
    path = tmp_path / 'paper.html'
    path.write_text('synthetic', encoding='utf8')

    def respond(system, prompt):
        if 'Original source contexts:' in prompt:
            return {'claims': [claim(), claim('c2', 'missing')],
                    'research_suggestions': [{'text': '重做训练', 'why': '由被拒绝的结论推断', 'claim_ids': ['c2']}],
                    'followup_queries': [{'category': 'limitations', 'question_id': 'q1', 'query': 'Table 2 limits'}]}
        if 'Supplement the first reading' in prompt:
            return {'claims': [claim(cid, 'e20', sections=['limitations'], text='仅考察指定试次。')
                               for cid in ('c2', 'c3')], 'research_suggestions': []}
        assert 'Check this new reading' in prompt
        return review('c1', 'c2', 'c3')

    with closing(Store(tmp_path)) as store, closing(replay(store, respond, 4)) as client:
        report = paper_analysis.analyze(**reader_input(), path=path, cache_dir=tmp_path, client=client,
                                        followup_mode='full')
        assert not report['research_suggestions']
        assert report['limitations'] == ['c3'] and client.calls == 4
        assert report['rejected_suggestions'][0]['reasons'] == ['invalid_supporting_claim']


def test_followup_limitation_requires_all_support_to_belong_to_its_target():
    mixed = [{'evidence_id': 'e2', 'quote': 'Small evaluation.'},
             {'evidence_id': 'e3', 'quote': 'Another group used 42 trials.'}]
    candidate = paper_analysis.ProviderClaim.model_validate(claim(sections=['limitations'], supports=mixed))
    targets = {('q1', 'limitations'): {'e2'}, ('q2', 'limitations'): {'e3'}}
    assert not paperqa_reading.merge_followup_claims({}, [candidate], targets, {'q1', 'q2'}, set())
    candidate.condition_supports = {'evaluation': [candidate.supports.pop()]}
    candidate.conditions.evaluation = '42 trials'
    assert not paperqa_reading.merge_followup_claims({}, [candidate], targets, {'q1', 'q2'}, set())


@pytest.mark.parametrize(('query', 'target'), [
    ('表 S1 的评估', 's1'), ('Supplementary Table 1', 's1'), ('表1.2如何评价', '1.2'),
    ('Table II: outcomes', 'II'), ('表1a', '1a'), ('表1', '1')])
def test_explicit_table_sources_and_followup_preserve_number_and_supplement_scope(query, target):
    rows = [{'label': 'table', 'evidence_id': key, 'text': f'Table {key}. Experimental settings'}
            for key in ['s1', '1', '1a', 'II', '1.2', '10']]
    assert paperqa_reading.explicit_table_ids(rows, query) == [target]
    source = claim(text=query, experimental=True, supports=[{'evidence_id': 'e1', 'quote': query}])
    provider = paper_analysis.ProviderReading(claims=[source], research_suggestions=[])
    queries = paperqa_reading.followup_queries(provider, {'q1'})
    assert [q['category'] for q in queries] == ['statistical_unit', 'evaluation']
    for row in queries:
        assert paperqa_reading.explicit_table_ids(rows, row['query']) == [target]


@pytest.fixture
def saved_analysis():
    paper = PaperRecord(paper_id='p', version='v1', title='Control', published='2026', sources=[], url='offline')
    profile = ProjectProfile(project_id='project', version='v1',
        facts=[{'id': 'q1', 'kind': 'question', 'text': '训练设置', 'source_blocks': ['b']}],
        blocks=[{'block_id': 'b', 'document_id': 'doc', 'text': '训练设置', 'revision': '1'}])
    evidence = EvidenceRecord(evidence_id='e', file='fixture', paper_id='p', paper_version='v1',
        block_id='b', page=3, parser_version='1', text='We trained the controller with 5 seeds.')
    analysis = {'paper_id': 'p', 'paper_version': 'v1', 'profile_version': 'v1',
                'gate_version': 'grounding-gates-v6-quoted-quantities',
                'verification_method': 'source-span-label-scope-gates-v2', 'evidence': [evidence.model_dump()],
                'accepted_claims': [{'claim': {'kind': 'paper_fact', 'text': '使用 5 个训练种子。',
                    'evidence_ids': ['e'], 'question_ids': ['q1'], 'limitation': '仅本设置'},
                    'grounding': {'supports': [{'evidence_id': 'e', 'quote': evidence.text, 'role': 'condition'}]},
                    'verification': {'claim_index': 0, 'support': 'supported', 'reason': 'training'}}]}
    return analysis, profile, paper


@pytest.mark.parametrize(('field', 'change', 'issue'), [
    ('analysis', {'paper_id': 'other'}, 'analysis_paper_mismatch'),
    ('analysis', {'paper_version': 'v2'}, 'analysis_paper_version_mismatch'),
    ('analysis', {'verification_method': 'other'}, 'unsupported_verification_method'),
    ('analysis', {'accepted_claims': {}}, 'invalid_analysis_structure'),
    ('analysis', {'evidence': [None, {'evidence_id': ''}]}, 'invalid_evidence_record'),
    ('analysis', {'accepted_claims': [None]}, 'invalid_claim_structure'),
    ('evidence', {'page': None, 'section': ' '}, 'evidence_locator_missing'),
    ('evidence', {'paper_version': 'v2'}, 'evidence_paper_version_mismatch'),
    ('evidence', {'text': None}, 'invalid_evidence_record'),
    ('entry', {'grounding': {'claim': {}}}, 'invalid_grounding'),
    ('entry', {'grounding': {'supports': []}}, 'invalid_grounding'),
    ('entry', {'verification': None}, 'invalid_verification_structure'),
    ('entry', {'claim': {}}, 'invalid_claim_structure'),
    ('verification', {'support': 'partial'}, 'verification_not_supported'),
    ('verification', {'support': 'acceptable'}, 'invalid_verification_structure'),
    ('verification', {'claim_index': True}, 'invalid_claim_index'),
    ('claim', {'question_ids': ['other']}, 'unknown_question_reference'),
    ('claim', {'evidence_ids': ['absent']}, 'unknown_evidence_reference'),
    ('claim', {'text': 'We trained the controller with 5 seeds.'}, 'claim_is_quote_copy'),
    ('claim', {'text': 'We train control policies.'}, 'claim_not_paraphrased'),
    ('claim', {'text': '实验中 We trained the controller with 5 seeds. 完成。'}, 'claim_not_paraphrased'),
    ('claim', {'text': '   '}, 'empty_claim'),
])
def test_saved_analysis_audits_actual_records_not_stored_verdict(saved_analysis, field, change, issue):
    analysis, profile, paper = saved_analysis
    item = analysis['accepted_claims'][0]
    {'analysis': analysis, 'entry': item, 'claim': item['claim'], 'verification': item['verification'],
     'evidence': analysis['evidence'][0]}[field].update(change)
    audit = audit_analysis(analysis, profile, paper)
    assert audit['status'] == 'needs_review' and issue in {item['code'] for item in audit['issues']}
    assert audit['accepted_claim_count'] == audit['support_span_count'] == 0


@pytest.mark.parametrize(('key', 'issue'), [
    ('accepted_claims', 'duplicate_claim_index'), ('evidence', 'ambiguous_evidence_reference')])
def test_duplicate_references_invalidate_both_instances(saved_analysis, key, issue):
    analysis, profile, paper = saved_analysis
    analysis[key] *= 2
    audit = audit_analysis(analysis, profile, paper)
    assert issue in {item['code'] for item in audit['issues']} and audit['accepted_claim_count'] == 0


@pytest.mark.parametrize(('problem', 'retained'), [('missing', []), ('unknown', []), ('duplicate', []), ('ok', ['c1'])])
def test_review_quarantines_uncertain_claims_without_replacing_their_evidence(paperqa, tmp_path, problem, retained):
    path = tmp_path / 'paper.html'
    path.write_text('fixture', encoding='utf8')

    def respond(system, prompt):
        if 'Original source contexts:' in prompt:
            return {'claims': [claim()], 'research_suggestions': [
                    {'text': '复核训练设置', 'why': '检查可重复性', 'claim_ids': ['c1']}]}
        result = review(*{'missing': [], 'duplicate': ['c1', 'c1']}.get(problem, ['c1']))
        if problem == 'unknown':
            result['claims'][0]['verdict'] = 'maybe'
        return result

    with closing(Store(tmp_path)) as store, closing(replay(store, respond, 2)) as client:
        report = paper_analysis.analyze(**reader_input(), path=path, cache_dir=tmp_path, client=client)
        assert [c['claim_id'] for c in report['claims']] == retained
        assert bool(report['research_suggestions']) == bool(retained)
        assert client.calls == 2


def test_single_suggestion_verdict_cannot_approve_extra_advice():
    valid = {'text': '复核训练设置', 'why': '检查可重复性', 'claim_ids': ['c1']}
    extra = {**valid, 'text': '更换样本选择方式'}
    data = {'claims': [claim()], 'research_suggestions': [None, valid, extra], 'followup_queries': [{}]}
    audit = []
    parsed, invalid = paper_analysis.parse_provider_reading(json.dumps(data), suggestion_audit=audit,
        selected_records=[{'evidence_id': 'e10', 'text': 'The original training protocol.'}])
    assert not invalid and [s.text for s in parsed.research_suggestions] == [valid['text']]
    assert [row['index'] for row in audit] == [0, 2] and not parsed.followup_queries


@pytest.mark.parametrize('mode', ['model_budget_unavailable', 'canceled', 'input_budget',
                                  'no_new_material', 'fallback_model_failed'])
def test_long_reading_router_falls_back_to_original_evidence_without_retries(mode):
    records = [{'evidence_id': 'e1', 'text': 'First passage', 'section': 'Background'},
               {'evidence_id': 'e2', 'text': 'See table.' * 50, 'provenance': [{'page_no': 8}]}]
    initial = {'records': records[:1], 'chunks': paperqa_reading.source_chunks(records[:1])}
    trace = []

    def respond(prompt, schema, instruction):
        assert json.loads(prompt)['catalog'][1]['pages'] == [8, 8]
        if mode == 'fallback_model_failed':
            raise OSError('offline')
        assert mode == 'no_new_material'
        return schema(routes=[{'question_id': 'q1', 'locator_ids': ['s2']}])

    client = SimpleNamespace(backend='sol-high', config=LLMConfig(), last_usage={}, structured=respond,
                             should_stop=lambda: mode == 'canceled',
                             remaining=lambda: 2 if mode == 'model_budget_unavailable' else 3)
    result = paperqa_reading.reading_materials(records, initial, questions=[{'id': 'q1', 'description': 'Which?'}],
        client=client, max_characters=len(records[0]['text']) if mode == 'input_budget' else 80, trace=trace)
    assert result['records'] == records[:1] and result['material_strategy']['routing']['status'] == mode
    expected = {'no_new_material': ['completed'], 'fallback_model_failed': ['failed']}.get(mode, [])
    assert [event['status'] for event in trace] == expected


@pytest.mark.parametrize(('budget', 'expected_calls'), [(2, 1), (3, 3), (4, 4)])
def test_truncated_grounded_reading_reserves_at_least_one_verification_call(saved_analysis, budget, expected_calls):
    from neuroei.llm import ModelFailure

    analysis, profile, paper = saved_analysis
    evidence = EvidenceRecord.model_validate(analysis['evidence'][0])
    item, = analysis['accepted_claims']
    calls = []

    def reply(prompt, schema, role):
        calls.append(schema)
        if calls.count(schema) == 1:
            raise ModelFailure('Truncated/incomplete model output')
        if schema is grounded.GroundedAnalysis:
            assert '精简模式' in prompt and '最多2条' in prompt
            return schema(items=[{'claim': item['claim'], **item['grounding']}])
        assert '只给verdicts数组' in prompt
        return schema(verdicts=[item['verification']])

    client = SimpleNamespace(remaining=lambda: budget - len(calls), structured=reply)
    if budget == 4:
        report = grounded.analyze_grounded(client, profile, paper, [evidence], '训练设置')
        assert report['degraded_output'] and audit_analysis(report, profile, paper)['accepted_claim_count'] == 1
    else:
        with pytest.raises(ModelFailure, match='Truncated'):
            grounded.analyze_grounded(client, profile, paper, [evidence], '训练设置')
    assert len(calls) == expected_calls


def test_paperqa_retrieval_requires_unambiguous_source_ids_and_links_whole_tables(paperqa):
    records = [{'evidence_id': key, 'label': label, 'text': text, 'document_id': 'd'} for key, label, text in [
        ('title', 'section_header', 'Protocol'), ('p', 'text', 'Test settings.'),
        ('caption', 'caption', 'Table 7. Scores'), ('t', 'table', 'Table 7. Scores | 0.75 |')]]
    questions = [{'id': 'q1', 'description': 'Table 7'}]
    run = paper_analysis.asyncio.run
    result = run(paperqa_reading.retrieve(records, questions))
    assert [c['source_ids'] for c in result['chunks']] == [['title', 'p'], ['t']]
    linked, = [r for r in result['queries'] if r.get('selection_basis') == 'explicit_table_reference']
    assert linked['chunks'] == [result['chunks'][1]['name']]
    for invalid, query, reason in [
            (records, [], 'at least one question'),
            ([*records, dict(records[1], document_id='other')], questions, 'cannot mix'),
            ([*records, dict(records[1], text='Different experiment.')], questions, 'evidence')]:
        with pytest.raises(ValueError, match=reason):
            run(paperqa_reading.retrieve(invalid, query))


def test_section_and_figure_share_a_slot_without_dropping_the_result_explanation():
    def part(name, heading, text):
        return {'name': name, 'section': heading, 'text': text}

    unrelated = part('other', '1.1 Method', 'Different study.')
    method = part('method', '2.1 Proposed algorithm', 'One step is recomputed.')
    findings = [part(name, '2.2 Evaluation', text) for name, text in [
        ('head', 'Benchmark.'), ('data', 'Measurements.'), ('figure', 'Fig. 5'), ('tail', 'Why it happened.')]]
    lookup = {'s1': [unrelated], 's2': [method], 's3': findings, 'f1': [findings[2]]}
    picks = [('q', 'f1'), ('q', 's3')]
    order = [c['name'] for c in paperqa_reading._routed_chunks(picks, {'q': '解释原因'}, lookup, set())]
    assert order[0] == 'figure'
    assert sorted(order) == ['data', 'figure', 'head', 'method', 'tail']
    prior = {'head', 'method'}
    assert {c['name'] for c in paperqa_reading._routed_chunks(picks, {'q': '解释原因'}, lookup, prior)} == {
        'data', 'figure', 'tail'}
    assert prior == {'head', 'method'}
