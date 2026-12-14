"""Exercise model request construction and response validation with no live credentials."""
import json
from contextlib import closing
from types import SimpleNamespace

import httpx
import pytest
from model_samples import replay_client
from recommendation_samples import empty, request, sample_analysis

from neuroei import codex_model_client, discovery_fulltext_review, recommendation_reader
from neuroei.config import LLMConfig
from neuroei.discovery_contract import Candidate, RecommendationRequest
from neuroei.discovery_review import apply_abstract_review
from neuroei.discovery_review_provider import FlashAbstractReviewer, replay_abstract_review
from neuroei.llm import ModelFailure
from neuroei.paper_analysis import check_reading, parse_provider_reading
from neuroei.paperqa_reading import reading_materials, source_chunks
from neuroei.recommendation_events import run_event
from neuroei.recommendation_synthesis import synthesize_recommendations
from neuroei.store import Store


def synthetic_papers():
    return [Candidate(paper_id='arxiv:' + number, arxiv_id=number, paper_version='v1', versions=['v1'],
                      title=title, abstract=f'We evaluate predictive control in {title}.',
                      fulltext_links=[f'https://arxiv.org/pdf/{number}v1'], original_links=[], sources=[],
                      authors=[], doi=None, venue=None, published_at=None, date_basis=None)
            for number, title in [('2610.90001', 'simulated mazes'), ('2610.90002', 'physical mazes')]]


@pytest.mark.parametrize('fault,reason', [
    ('timeout', 'model_timeout'), (402, 'model_balance_insufficient'), (429, 'model_service_unavailable'),
    ('broken_json', None),
])
def test_review_failure_cannot_be_replayed_as_an_empty_recommendation(tmp_path, fault, reason):
    def fail(system, payload):
        assert payload['papers'] and payload['questions']
        if fault == 'timeout':
            raise httpx.ReadTimeout('fixture')
        if fault == 'broken_json':
            return httpx.Response(200, text='{')
        return httpx.Response(fault)

    with closing(Store(tmp_path)) as store, closing(replay_client(store, fail, calls=1)) as client:
        reviewer = FlashAbstractReviewer(client, max_calls=1)
        with pytest.raises(ModelFailure) as error:
            reviewer(RecommendationRequest.model_validate(request()), synthetic_papers())
        assert error.value.reason == reason
        assert client.calls == 1 and reviewer.decision is None and reviewer.audit[0]['status'] == 'failed'


def test_abstract_replay_binds_each_paper_and_refuses_stale_inputs(tmp_path):
    req = RecommendationRequest.model_validate(request())
    papers = synthetic_papers()
    first, second = papers

    def review(system, payload):
        assert 'ReviewBatch' in system and payload['questions'] == request()['research_questions']
        assert [p['abstract'] for p in payload['papers']] == [p.abstract for p in papers]
        # A quote from the first paper cannot justify a recommendation for the second.
        return {'papers': [{'paper_id': p.paper_id, 'applicability': 'direct', 'question_ids': ['q1'],
                            'applicability_reason': '使用预测控制', 'method_quote': 'predictive control',
                            'assumptions_quote': 'simulated mazes', 'condition_differences': '仅模拟环境',
                            'transfer_suggestion': '测试未见迷宫'} for p in papers]}

    with closing(Store(tmp_path)) as store, closing(replay_client(store, review, calls=1)) as client:
        reviewer = FlashAbstractReviewer(client, max_calls=1)
        result = reviewer(req, papers)
        assert [e['paper_id'] for e in result['paper_errors']] == [second.paper_id]
        rows, _ = apply_abstract_review(req, papers, [{'paper_id': p.paper_id} for p in papers], result)
        assert [r['paper_id'] for r in rows] == [first.paper_id]
        assert replay_abstract_review(req, papers, reviewer.audit[0]) == result
        changed = first.model_copy(update={'abstract': 'Revised abstract'})
        with pytest.raises(ValueError, match='input mismatch'):
            replay_abstract_review(req, [changed, second], reviewer.audit[0])
        assert client.calls == 1


def test_json_escaped_math_still_requires_exact_source_and_numeric_boundaries(tmp_path):
    req = RecommendationRequest.model_validate(request())
    papers = [p.model_copy(update={'abstract': r'In mazes, we obtain 15$\times$ speedup.'})
              for p in synthetic_papers()]

    def review(system, payload):
        return {'papers': [{'paper_id': p.paper_id, 'applicability': 'direct', 'question_ids': ['q1'],
                            'applicability_reason': '加速测试', 'method_quote': 'In mazes',
                            'assumptions_quote': 'In mazes, we obtain', 'experiment_quote': n + r'$\\times$ speedup',
                            'condition_differences': '仅迷宫', 'transfer_suggestion': '对照实验'}
                           for p, n in zip(papers, ['15', '5'], strict=True)]}

    with closing(Store(tmp_path)) as store, closing(replay_client(store, review, calls=1)) as client:
        reviewer = FlashAbstractReviewer(client, max_calls=1)
        result = reviewer(req, papers)
        assert result['papers'][0]['experiment_quote'] == r'15$\times$ speedup'
        assert [e['paper_id'] for e in result['paper_errors']] == [papers[1].paper_id]
        assert replay_abstract_review(req, papers, reviewer.audit[0]) == result
        assert json.loads(reviewer.raw_output)['papers'][0]['experiment_quote'] == r'15$\\times$ speedup'


def test_pdf_evidence_through_saved_synthesis(tmp_path, monkeypatch):
    req = RecommendationRequest.model_validate({**request(), 'max_recommendations': 2})
    question = req.research_questions[0]
    papers = synthetic_papers()
    pages = {p.title: f'The controller was tested in {p.title}.' for p in papers}
    monkeypatch.setattr(recommendation_reader, 'official_fulltext', lambda store, paper, req: paper['title'])
    monkeypatch.setattr(discovery_fulltext_review, '_selected_pages', lambda title, stop: {3: pages[title]})

    def respond(system, payload):
        if 'FulltextReview' in system:
            assert payload['questions'] == [{'id': 'q1', 'description': question.description}]
            quote = pages[payload['title']]
            assert payload['pages'] == [{'page_no': 3, 'text': quote}]
            return {'supports': [{'question_id': 'q1', 'page_no': n, 'quote': quote} for n in (3, 7)]}
        assert 'Synthesis' in system and payload['questions'] == {'q1': question.description}
        for key, paper in zip(('s1', 's2'), papers, strict=True):
            claim = payload['claims'][key]
            assert claim['paper_id'] == paper.paper_id
            evidence, = claim['evidence']
            assert evidence['pages'] == [3] and evidence['quote'] == pages[paper.title]
        return {'insights': [{'question_id': 'q1', 'category': 'comparison', 'claim_refs': ['s1', 's2'],
                              'text': text, 'conditions_and_limits': '实验环境不同'}
                             for text in ('模拟和实体迷宫都测试了控制器。', '控制成功率提升了 42%。')]}

    with closing(Store(tmp_path)) as store, closing(replay_client(store, respond, calls=3)) as client:
        reviewer = discovery_fulltext_review.FulltextCandidateReviewer(store, client)
        raw = req.model_dump(mode='json')
        recommendations = [{'paper_id': p.paper_id, 'question_ids': ['q1'], 'basis': 'abstract',
                            'ranking_basis': {}, 'reason': 'fixture', 'source_refs': {'q1': question.source_refs}}
                           for p in papers]
        discovery = {**empty(raw), 'candidates': [p.model_dump() for p in papers],
                     'recommendations': recommendations}

        def analyze(paper, _):
            refs, status = reviewer(req, Candidate.model_validate(paper), ['q1'])
            assert status == 'evidence_found'
            ref, = refs['q1']
            # Replay PaperQA output at the native claim parser, including a non-submitted block.
            record = {'evidence_id': 'e1', 'text': ref['text'], 'provenance': [{'page_no': ref['page_no']}],
                      'paper_id': paper['paper_id'], 'paper_version': ref['paper_version'],
                      'document_id': ref['url'], 'block_id': 'paragraph'}
            claims = [{'claim_id': cid, 'text': '控制器在迷宫中接受测试。', 'kind': 'paper_conclusion',
                       'sections': ['findings'], 'question_ids': ['q1'], 'experimental': True,
                       'conditions': {}, 'supports': [{'evidence_id': eid}]}
                      for cid, eid in [('c1', 'e1'), ('c2', 'missing')]]
            reading, invalid = parse_provider_reading(json.dumps({'claims': claims, 'research_suggestions': []}),
                                                      selected_records=[record])
            assert [row['index'] for row in invalid] == [1]
            accepted, rejected, sections = check_reading(reading.as_reading(['q1']), [record], {'q1'})
            assert not rejected and sections['findings'] == ['c1']
            return {**sample_analysis(), **sections, 'paper_id': paper['paper_id'], 'status': 'completed',
                    'paper_version': ref['paper_version'], 'claims': accepted, 'evidence': [record],
                    'reading_scope': {'documents': [ref['url']]}, 'warnings': []}

        event = run_event(store, raw, user_id=req.user_id, projects=[req.project_id],
                          discover=lambda _: discovery, analyze=analyze,
                          synthesize=lambda r, a: synthesize_recommendations(r, a, client))
        assert client.calls == 3
        saved = store.get('recommendation_event', event['event_id'])['synthesis']
        assert saved['status'] == 'partial'
        insight, = saved['insights']
        assert insight['text'] == '模拟和实体迷宫都测试了控制器。'
        assert [r['paper_id'] for r in insight['references']] == [p.paper_id for p in papers]


def test_codex_long_paper_adds_only_requested_material_that_fits(tmp_path, monkeypatch):
    questions = request()['research_questions']
    blocks = [{'evidence_id': 'intro', 'section': 'Introduction', 'text': 'Controller overview.'},
              {'evidence_id': 'table', 'section': 'Evaluation', 'label': 'table',
               'text': 'Held-out test results.', 'provenance': [{'page_no': 5}]},
              {'evidence_id': 'appendix', 'section': 'Appendix', 'text': 'Long appendix. ' * 100}]
    initial = {'records': blocks[:1], 'chunks': source_chunks(blocks[:1])}

    def run(prompt, schema, images):
        assert schema['title'] == 'SectionRouting' and not images
        _, user = json.loads(prompt.split('\n\n', 1)[1])
        payload = json.loads(user['content'])
        assert payload['questions'] == {'q1': questions[0]['description']}
        table, = [e for e in payload['catalog'] if e['kind'] == 'table']
        assert table['pages'] == [5, 5] and table['id'] == 'f1'
        return '{"routes":[{"question_id":"q1","locator_ids":["unknown","f1","s3"]}]}', {}

    monkeypatch.setattr(codex_model_client, 'codex_login_ready', lambda _: True)
    with closing(Store(tmp_path)) as store:
        client = codex_model_client.CodexModelClient(LLMConfig(request_attempts=1, schema_repair_attempts=0),
                                                     store, 'routing', runner=tmp_path / 'offline.exe')
        monkeypatch.setattr(client, '_run', run)
        selected = reading_materials(blocks, initial, client=client, questions=questions, max_characters=80)
        assert selected['records'] == blocks[:2] and client.calls == 1
        assert selected['material_strategy']['routing']['locators'] == {'q1': ['f1', 's3']}


@pytest.mark.parametrize("malformed", [False, True])
def test_codex_review_uses_strict_output_once_and_never_executes_json_expressions(tmp_path, monkeypatch, malformed):
    from neuroei.recommendation_worker import discovery_review_config

    papers = synthetic_papers()
    def run(prompt, schema, images):
        assert not images and 'complementary' in prompt
        assert schema['required'] == ['papers'] and not schema['additionalProperties']
        item = schema['$defs']['ReviewItem']
        assert set(item['required']) == set(item['properties'])
        if malformed:
            return '{"papers": ["text".replace("x", "y")]}', {}
        return json.dumps({'papers': [{'paper_id': p.paper_id, 'applicability': 'insufficient',
                                       'applicability_reason': '需要更多信息'} for p in papers]}), {}

    monkeypatch.setattr(codex_model_client, 'codex_login_ready', lambda _: True)
    with closing(Store(tmp_path)) as store:
        client = codex_model_client.CodexModelClient(discovery_review_config(), store, 'review',
                                                      runner=tmp_path / 'offline.exe')
        monkeypatch.setattr(client, '_run', run)
        reviewer = FlashAbstractReviewer(client, max_calls=1, max_tokens=client.config.max_tokens)
        req = RecommendationRequest.model_validate(request())
        if malformed:
            with pytest.raises(ModelFailure, match='Invalid Codex response'):
                reviewer(req, papers)
            assert reviewer.decision is None
        else:
            assert reviewer(req, papers) == replay_abstract_review(req, papers, reviewer.audit[0])
        assert client.calls == 1


@pytest.mark.parametrize(('page', 'quote'), [
    ('15 trials were run on the robot.', '5 trials were run on the robot.'),
    ('The mean latency decreased by 0.35 ms.', 'The mean latency decreased by 0.3'),
    ('−15 percent change in the reward.', '15 percent change in the reward.'),
])
def test_fulltext_support_must_not_cut_through_a_number(page, quote):
    excerpt = discovery_fulltext_review._exact_excerpt
    assert excerpt(page, quote) is None
    # A later valid source span with a wrapped line must still be usable.
    wrapped = quote.replace(' ', '\n', 1)
    assert excerpt(page + '\n' + wrapped, quote) == wrapped


def test_page_budget_never_sends_a_partial_measurement(tmp_path, monkeypatch):
    import pypdf

    path = tmp_path / 'eligible.pdf'
    path.write_bytes(b'fixture')
    prefix = 'We collected this many samples: '
    page = SimpleNamespace(extract_text=lambda: prefix + '12345 samples.')
    monkeypatch.setattr(pypdf, 'PdfReader', lambda stream: SimpleNamespace(pages=[page] * 34))
    monkeypatch.setattr(discovery_fulltext_review, 'MAX_PAGE_INPUT_BYTES', (len(prefix)+2)*32)
    pages = discovery_fulltext_review._selected_pages(path, None)
    assert list(pages) == [*range(1, 25), *range(27, 35)]
    assert set(pages.values()) == {prefix.strip()}
    assert discovery_fulltext_review._selected_pages(path, lambda: True) == {}


def test_small_batch_reuses_only_the_identical_source_payload_and_never_caches_a_bad_reply(tmp_path):
    from neuroei.discovery_review_provider import AbstractReviewProvider

    req = RecommendationRequest.model_validate(request())
    paper = synthetic_papers()[0]
    seen = []

    def respond(system, payload):
        doc, = payload['papers']
        seen.append(doc['original_links'])
        return {'papers': [{'paper_id': doc['paper_id'] if len(seen) == 1 else 'foreign',
                            'applicability': 'insufficient', 'applicability_reason': 'No control group.'}]}

    with closing(Store(tmp_path)) as store, closing(replay_client(store, respond, calls=2)) as client:
        with pytest.raises(ValueError, match='enabled'):
            AbstractReviewProvider(client)
        with pytest.raises(ValueError, match='budget'):
            AbstractReviewProvider(client, enabled=True, max_calls=3)
        reviewer = AbstractReviewProvider(client, enabled=True)
        with pytest.raises(ValueError, match='1..8'):
            reviewer.review(req, [])
        before = reviewer.review(req, [paper])
        before['papers'].clear()
        assert reviewer.review(req, [paper])['papers'][0]['paper_id'] == paper.paper_id
        paper.original_links.append('https://arxiv.org/abs/2610.90001v1')
        with pytest.raises(ValueError, match='identity'):
            reviewer.review(req, [paper])
        with pytest.raises(RuntimeError, match='budget'):
            reviewer.review(req, [paper])
        assert seen == [[], paper.original_links]
        assert [row['status'] for row in reviewer.audit] == ['completed', 'failed']


@pytest.mark.parametrize('version', ['not-verified', 'publisher-pdf-sha256:' + 'a'*64,
                                      'open-pdf-sha256:' + 'b'*64, 'pmc-pdf-sha256:' + 'c'*64])
def test_pdf_url_without_a_matching_acquisition_receipt_is_not_evidence(version):
    paper = synthetic_papers()[0].model_copy(update={'paper_id': 'doi:10.1234/example',
        'doi': '10.1234/example', 'arxiv_id': None, 'paper_version': version, 'versions': [version],
        'fulltext_links': ['https://example.invalid/fake.pdf']})
    assert discovery_fulltext_review.verified_pdf_url(paper) is None


@pytest.mark.parametrize('page', [True, '1', 1.0])
def test_only_an_integer_can_identify_a_pdf_page(page):
    with pytest.raises(ValueError):
        discovery_fulltext_review.FulltextSupport(question_id='q1', page_no=page,
                                                  quote='An original page with a controlled experiment.')


@pytest.mark.parametrize(('problem', 'expected'), [
    ('canceled', 'not_attempted'), ('unsaved', 'source_unverified'), ('missing', 'no_readable_pages'),
    ('error', 'source_unavailable'), ('timeout', 'model_timeout'),
])
def test_fulltext_recovery_distinguishes_unverified_unavailable_and_model_errors(monkeypatch, problem, expected):
    req = RecommendationRequest.model_validate(request())
    paper = synthetic_papers()[0]
    if problem == 'unsaved':
        paper.versions.clear()

    def fetch(store, record, request):
        assert problem not in ('canceled', 'unsaved')
        if problem == 'error':
            raise OSError('unavailable')
        return 'file' if problem == 'timeout' else None

    def timeout(*args):
        assert problem == 'timeout'
        raise ModelFailure('timed out', reason='model_timeout')

    monkeypatch.setattr(recommendation_reader, 'official_fulltext', fetch)
    monkeypatch.setattr(discovery_fulltext_review, '_selected_pages', lambda *args: {1: 'Example method'})
    reviewer = discovery_fulltext_review.FulltextCandidateReviewer(None, SimpleNamespace(structured=timeout),
                                                                    should_stop=lambda: problem == 'canceled')
    assert reviewer(req, paper, {'q1'}) == ({}, expected)


def test_paperqa_bridge_shares_the_client_budget_and_restores_environment(tmp_path, monkeypatch):
    import os

    from neuroei.bridge import paperqa_bridge

    url, key = 'NEUROEI_PQA_BRIDGE_URL', 'NEUROEI_PQA_BRIDGE_KEY'
    monkeypatch.setenv(url, 'previous')
    monkeypatch.delenv(key, raising=False)

    def reply(system, payload):
        assert system == 'read text' and payload == {'page': 3}
        return {'ok': True}

    body = {'model': 'openai/deepseek-flash', 'messages': [
        {'role': 'system', 'content': 'read text'}, {'role': 'user', 'content': '{"page": 3}'}],
        'response_format': {'type': 'json_object'}, 'max_tokens': 512}
    with (
        closing(Store(tmp_path)) as store, closing(replay_client(store, reply, calls=1)) as client,
        paperqa_bridge(client), httpx.Client(trust_env=False) as http,
    ):
        endpoint = os.environ[url] + '/chat/completions'
        assert http.post(endpoint, json=body).status_code == 401
        http.headers['Authorization'] = 'Bearer ' + os.environ[key]
        response = http.post(endpoint, json=body)
        assert json.loads(response.json()['choices'][0]['message']['content']) == {'ok': True}
        assert response.json()['usage'] == client.last_usage
        exhausted = http.post(endpoint, json=body)
        assert exhausted.status_code == 400 and client.calls == 1
        assert 'read text' not in exhausted.text and os.environ[key] not in exhausted.text
    assert os.environ[url] == 'previous' and key not in os.environ


def test_paperqa_rejects_out_of_contract_inputs_before_spending_budget():
    import os

    from neuroei.bridge import paperqa_bridge

    attempted = []
    client = SimpleNamespace(config=SimpleNamespace(max_tokens=2048),
                             complete=lambda *a, **kw: attempted.append(kw))
    body = {'model': 'deepseek-flash', 'messages': [{'role': 'user', 'content': 'sample'}]}
    with paperqa_bridge(client), httpx.Client(trust_env=False) as http:
        url = os.environ['NEUROEI_PQA_BRIDGE_URL']
        http.headers['Authorization'] = 'Bearer ' + os.environ['NEUROEI_PQA_BRIDGE_KEY']
        assert http.post(url + '/other', json=body).status_code == 400
        assert http.post(url + '/chat/completions', content=b'').status_code == 400
        for bad in [{'stream': True}, {'model': 'other'}, {'tools': ['search']}, {'messages': []},
                    {'max_tokens': -1}, {'max_tokens': False}, {'max_tokens': 0},
                    {'messages': [{'role': 'assistant', 'content': '', 'tool_calls': [{'id': 'x'}]}]}]:
            assert http.post(url + '/chat/completions', json={**body, **bad}).status_code == 400
    assert not attempted


def test_failed_bridge_start_does_not_leave_a_stale_route(monkeypatch):
    import os
    import threading

    from neuroei.bridge import paperqa_bridge

    def fail(_):
        raise RuntimeError('thread unavailable')

    monkeypatch.setenv('NEUROEI_PQA_BRIDGE_KEY', 'original')
    monkeypatch.delenv('NEUROEI_PQA_BRIDGE_URL', raising=False)
    monkeypatch.setattr(threading.Thread, 'start', fail)
    with pytest.raises(RuntimeError, match='thread unavailable'), paperqa_bridge(None):
        pytest.fail('bridge did not start')
    assert 'NEUROEI_PQA_BRIDGE_URL' not in os.environ
    assert os.environ['NEUROEI_PQA_BRIDGE_KEY'] == 'original'
