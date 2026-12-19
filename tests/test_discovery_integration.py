"""Replay raw index responses and the third-party ranking boundary without a model."""
import json
import sys
from contextlib import closing
from types import SimpleNamespace

import httpx
import pytest
from model_samples import replay_client
from recommendation_samples import request

from neuroei.discovery import discover
from neuroei.discovery_citations import CitationExpansion, arxiv_landing_record
from neuroei.discovery_paperflow import PaperFlowSemanticRanker
from neuroei.discovery_review_provider import FlashAbstractReviewer
from neuroei.discovery_reviewed_ranker import ReviewedPaperFlowRanker
from neuroei.discovery_sources import DiscoverySources
from neuroei.discovery_web import DeepSeekWeb
from neuroei.store import Store

QUERY = 'ti:control'
ABSTRACT = 'We propose a control policy for manipulation. We evaluate it on four tasks.'


def atom(pid='2610.90001', title='Learning a control policy', updated='2026-10-12T10:00:00Z'):
    return f"""<entry><id>https://arxiv.org/abs/{pid}v2</id><title>{title}</title>
        <published>2026-10-10T10:00:00Z</published><updated>{updated}</updated>
        <summary>{ABSTRACT}</summary></entry>"""


def feed(*entries):
    return httpx.Response(200, text='<feed xmlns="http://www.w3.org/2005/Atom">'+''.join(entries)+'</feed>')


def source(reply):
    return closing(DiscoverySources(transport=httpx.MockTransport(reply)))


def wire(**options):
    return {**request(), 'queries': [QUERY], **options}


@pytest.mark.parametrize(('updated', 'reason'), [
    ('bad-date', 'version_time_unverified'),
    ('2026-12-01T10:00:00', 'version_time_unverified'),
    ('2026-12-01T10:00:00Z', 'version_after_as_of'),
])
def test_invalid_revision_is_local_to_one_paper(updated, reason):
    with source(lambda _: feed(atom(), atom('2610.90002', 'Unverified revision', updated))) as src:
        result = discover(wire(max_recommendations=0), src, source_names=('arxiv',))
    assert {d['paper_id']: d['reason'] for d in result.decisions} == {
        'arxiv:2610.90001': 'recommendation_limit_zero', 'arxiv:2610.90002': reason}
    assert result.status == 'partial'


def test_one_shot_inputs_survive_fingerprinting(tmp_path):
    lead = {'source_ref': 'offline-news', 'identifiers': [{'kind': 'arxiv', 'value': '2610.90001v2'}]}
    history = [('arxiv:2610.90001', 'v2')]

    def resolve(req):
        assert req.url.params['id_list'] == '2610.90001v2'
        return feed(atom())

    with source(resolve) as src, closing(Store(tmp_path)) as store:
        result = discover(wire(queries=[]), src, store=store, media_leads=iter([lead]),
                          known_ids=iter(['arxiv:2610.90002']), previously_recommended=iter(history))
        replay = discover(wire(queries=[]), src, store=store, media_leads=[lead],
                          known_ids=['arxiv:2610.90002'], previously_recommended=history)
    assert replay == result
    assert [d['reason'] for d in result.decisions] == ['already_recommended_in_direction', 'not_discovered']


def test_failed_sources_do_not_poison_a_retry(tmp_path):
    replies = iter([httpx.Response(200, text='<html>unavailable</html>'), feed(atom())])
    with source(lambda _: next(replies)) as src, closing(Store(tmp_path)) as store:
        def search():
            return discover(wire(max_recommendations=0), src, source_names=('arxiv',), store=store)

        assert search().status == 'failed'
        recovered = search()
        assert len(recovered.candidates) == 1
        assert search() == recovered


def test_index_outage_and_web_timeout_keep_successful_source(tmp_path, monkeypatch):
    from neuroei.discovery_codex import CodexSourceRecovery
    from neuroei.llm import ModelFailure

    attempts, searches, arxiv = [], [], []

    def reply(req):
        if req.url.host == 'export.arxiv.org':
            arxiv.append(req.url.params['search_query'])
            return feed(atom())
        attempts.append(req.url.host)
        return httpx.Response(503 if req.url.host == 'api.crossref.org' else 429)

    def timeout(payload, *_):
        searches.append(json.loads(payload))
        raise ModelFailure('not for logs', reason='model_timeout')

    with source(reply) as src, closing(Store(tmp_path)) as store, closing(
        CodexSourceRecovery(store, 'offline', backend='sol-high', runner=None)
    ) as recovery:
        monkeypatch.setattr(recovery.client, 'structured', timeout)
        result = discover(wire(queries=[QUERY, QUERY, 'ti:robot'], max_recommendations=0), src,
                          source_names=('arxiv', 'crossref'), source_recovery=recovery)
    assert result.status == 'partial' and [p.paper_id for p in result.candidates] == ['arxiv:2610.90001']
    assert attempts == ['api.crossref.org', 'api.openalex.org']
    assert arxiv == [QUERY, 'ti:robot']
    first, second, web = result.source_runs[-3:]
    assert 'journal-article:HTTP 503' in first['error'] and 'OpenAlex:HTTP 429' in first['error']
    assert 'RuntimeError' not in second['error'] and not second['effective_requests']
    assert len(searches) == len(searches[0]) == 1 and searches[0][0]['source'] == 'crossref'
    assert web['status'] == 'failed' and web['error'] == 'model_timeout'


@pytest.fixture
def upstream(tmp_path, monkeypatch):
    # The real adapter builds the profile, calls the pinned package API and gates its output.
    (tmp_path/'scoring_weights.yaml').write_text('threshold_maybe_interested: 0.5', encoding='utf8')
    package = SimpleNamespace(
        __file__='upstream.py', profile_updater=SimpleNamespace(__file__='updater.py'),
        CONFIG_PATH='unconfigured', extract_topics_from_text=lambda title, abstract: [],
        canonicalize_direction_terms=lambda topics, **kw: topics, estimate_quality_score=lambda _: .8,
        calculate_paper_score=lambda paper, profile, weights: paper['embedding'][0],
        load_scoring_weights=lambda: {'threshold_maybe_interested': .5},
    )

    def sort(papers, profile, weights):
        assert profile['interest_vector'] == [1., 0.]
        assert profile['topic_weights'] == {'neuroei-q0': 1.}
        return [SimpleNamespace(paper=p, score=p['embedding'][0], category='primary') for p in papers]

    package.sort_and_categorize = sort
    monkeypatch.setitem(sys.modules, 'deployments.feishu.daily-push-agent.main', package)
    monkeypatch.setitem(sys.modules, 'config.direction_lexicon', SimpleNamespace(__file__=str(tmp_path/'lexicon.py')))
    return package


def ranker(**limits):
    def encode(texts, **options):
        assert texts[-1] == request()['research_questions'][0]['description']
        assert options['normalize_embeddings']
        return SimpleNamespace(tolist=lambda: [[1., 0.] for _ in texts])

    return PaperFlowSemanticRanker(SimpleNamespace(device='cpu', max_seq_length=512, encode=encode),
                                   {'q1': ['control policy']}, model_revision='fixture',
                                   embedding_audit_ref='frozen-vectors', **limits)


@pytest.mark.parametrize('stage', ['score', 'sort', 'threshold'])
def test_nonfinite_scoring_never_passes_the_cutoff(upstream, stage):
    if stage == 'threshold':
        upstream.load_scoring_weights = lambda: {'threshold_maybe_interested': float('nan')}
    elif stage == 'score':
        upstream.calculate_paper_score = lambda *args: float('nan')
    else:
        upstream.sort_and_categorize = lambda papers, *_: [
            SimpleNamespace(paper=papers[0], score=float('nan'), category='primary')]
    with source(lambda _: feed(atom())) as src:
        result = discover(wire(), src, source_names=('arxiv',), ranker=ranker())
    assert not result.recommendations
    assert result.decisions[0]['reason'] == 'ranking_failed'
    assert result.status == 'partial'


def test_parallel_indexes_to_citation_and_real_ranking_adapter(upstream, monkeypatch):
    def reply(req):
        if req.url.host == 'export.arxiv.org':
            return feed(atom())
        if req.url.host == 'api.crossref.org':
            rows = [] if 'proceedings-article' in req.url.params['filter'] else [
                {'DOI': '10.1234/irrelevant', 'title': ['Numerical analysis of convection']}]
            return httpx.Response(200, json={'message': {'total-results': len(rows), 'items': rows}})
        if req.url.path == '/html/2610.90001v2':
            return httpx.Response(200, text="""<meta name="citation_arxiv_id" content="2610.90001v2">
                <li class="ltx_bibitem" id="B1">Perception arXiv:2603.90002</li>
                <li class="ltx_bibitem" id="B2">Navigation arXiv:2602.90003</li>""")
        assert req.url.path == '/abs/2603.90002'
        return httpx.Response(200, text="""<meta name="citation_arxiv_id" content="2603.90002v1">
            <meta name="citation_title" content="Sensor fusion for navigation">
            <div class="submission-history">[v1] Mon, 2 Mar 2026 12:00:00 UTC</div>""")

    steps = []
    expand = CitationExpansion(max_resolutions=1)
    monkeypatch.setattr(expand, 'get', lambda sources, url: sources.get(url))
    with source(reply) as src:
        result = discover(wire(mode='direction_bootstrap', direction_id='simulation'), src, ranker=ranker(),
                          citation_expander=expand, on_progress=lambda stage, **kw: steps.append(stage))
    assert [r['source'] for r in result.source_runs] == [
        'arxiv', 'crossref', 'arxiv-bibliography', 'citation-original-metadata']
    assert 'citation_identifier_limit_truncated' in result.warnings
    assert steps[-2:] == ['screening', 'ranking']
    cited = next(p for p in result.candidates if p.paper_id == 'arxiv:2603.90002')
    assert cited.sources[0]['citation_origins'][0]['locator'] == 'B1'
    selected, = result.recommendations
    assert selected['paper_id'] == 'arxiv:2610.90001'
    assert selected['source_refs'] == {'q1': ['offline-fixture:q1']}
    assert len(result.audit['ranking_audit']) == 3
    assert result.audit['embedding_runs'][0]['status'] == 'completed'
    assert upstream.CONFIG_PATH == 'unconfigured'


def test_mixed_abstract_quality_survives_the_entire_search_and_cache_roundtrip(tmp_path, upstream):
    def respond(system, payload):
        assert 'ReviewBatch' in system
        assert [p['abstract'] for p in payload['papers']] == [ABSTRACT, ABSTRACT]
        return {'papers': [
            {'paper_id': paper['paper_id'], 'applicability': 'direct', 'question_ids': ['q1'],
             'applicability_reason': '搭建操控任务', 'method_quote': 'control policy',
             'assumptions_quote': 'four tasks' if i == 0 else 'ten tasks',
             'condition_differences': '未报告硬件差异', 'transfer_suggestion': '复现实验任务'}
            for i, paper in enumerate(payload['papers'])]}

    def indexed(_):
        return feed(atom(), atom('2610.90002', 'Sensor fusion and manipulation'))

    with closing(Store(tmp_path)) as store, closing(replay_client(store, respond, calls=1)) as client:
        reviewed = ReviewedPaperFlowRanker(ranker(), FlashAbstractReviewer(client, max_calls=1))
        with source(indexed) as src:
            first = discover(wire(), src, source_names=('arxiv',), ranker=reviewed, store=store)
        cached = discover(wire(), src, source_names=('arxiv',), ranker=reviewed, store=store)
        assert client.calls == 1
    assert first == cached and first.status == 'partial'
    assert [r['paper_id'] for r in cached.recommendations] == ['arxiv:2610.90001']
    assert cached.audit['review_errors'][0]['paper_id'] == 'arxiv:2610.90002'
    assert cached.audit['query_pilots'][QUERY]['direct_question_ids'] == ['q1']


def test_search_failure_uses_only_fetched_evidence_and_enforces_embedding_budget():
    url = 'https://arxiv.org/abs/2610.90001v2'

    def web_reply(req):
        if req.url.path.endswith('/search'):
            return httpx.Response(200, json={'results': [{'url': url, 'summary': 'Unverified snippet'}]})
        assert json.loads(req.content) == {'url': url}
        content = ('arXiv:2610.90001v2\nSubmitted on 10 Oct 2026, last revised 12 Oct 2026\n'
                   'Abstract: '+ABSTRACT+'\nSubjects: Robotics')
        return httpx.Response(200, json={'title': '[2610.90001v2] Robot control', 'content': content})

    web = DeepSeekWeb('fixture', enabled=True, source_scoped=True, transport=httpx.MockTransport(web_reply))
    with closing(web), source(lambda _: httpx.Response(200, text='<html/>')) as src:
        result = discover(wire(queries=['robot control']), src, source_names=('arxiv',),
                          ranker=ranker(max_input_characters=1), web_fallback=web)
    paper, = result.candidates
    assert paper.abstract == ABSTRACT and paper.sources[0]['page_evidence']['url'] == url
    assert result.audit['web_fallback_runs'][0]['primary_source_run_index'] == 0
    assert result.audit['model_calls'] == 0
    assert result.decisions[0]['reason'] == 'embedding_budget_insufficient'


def test_cancel_on_rank_notification_skips_the_encoder(tmp_path):
    stages = []
    scorer = ranker()
    with source(lambda _: feed(atom())) as src, closing(Store(tmp_path)) as store:
        result = discover(wire(), src, source_names=('arxiv',), ranker=scorer, store=store,
                          on_progress=lambda stage, **_: stages.append(stage), should_stop=lambda: 'ranking' in stages)
        assert not store.list('discovery_result_v1')
    assert 'canceled_by_user' in result.warnings and not result.recommendations
    assert scorer.model_calls == 0


def test_daily_window_uses_beijing_midnight_and_rejects_unverified_rolling_ranges():
    def respond(req):
        assert req.url.params['sortBy'] == 'submittedDate'
        before = atom(updated='2026-11-02T08:00:00Z').replace('2026-10-10T10:00:00Z', '2026-11-01T16:00:00Z')
        after = atom('2610.90002', 'Transfer to new robots', '2026-11-03T08:00:00Z').replace(
            '2026-10-10T10:00:00Z', '2026-11-02T16:00:00Z')
        return feed(before, after)

    req = wire(mode='direction_daily', direction_id='simulation', max_recommendations=0)
    with source(respond) as src:
        result = discover(req, src, source_names=('arxiv',))
        assert [r['reason'] for r in result.decisions] == ['date_filtered', 'recommendation_limit_zero']
        req.update(constraints={'window_policy': 'recent_90d'},
                   publication_window={'since': '2026-11-02T00:00:00+08:00',
                                       'until': '2026-11-03T00:00:00+08:00', 'date_basis': 'published_at'})
        with pytest.raises(ValueError, match='rolling range'):
            discover(req, src, source_names=('arxiv',))


def test_duplicate_media_mentions_do_not_consume_the_distinct_paper_budget():
    targets = ['2610.90001v2'] * 10 + ['2610.90002v2']
    leads = [{'source_ref': f'article-{i}', 'identifiers': [{'kind': 'arxiv', 'value': pid}]}
             for i, pid in enumerate(targets)]
    calls = []

    def lookup(req):
        key = req.url.params['id_list']
        calls.append(key)
        return feed(atom(key[:-2], 'Original research' if key == targets[0] else 'Later comparison'))

    with source(lookup) as src:
        result = discover(wire(queries=[], max_recommendations=0), src, media_leads=leads)
    assert calls == [targets[0], targets[-1]]
    assert 'media_identifier_limit_truncated' not in result.warnings
    assert len(result.candidates) == 2
    refs = {s['source'] for s in result.candidates[0].sources if s['source'].startswith('media_lead:')}
    assert refs == {f'media_lead:article-{i}' for i in range(10)}


def test_media_lookup_failure_preserves_other_hits_and_limits_unique_requests():
    leads = [{'source_ref': 'article', 'identifiers': [
        {'kind': 'arxiv', 'value': f'2610.{i:05d}v2'} for i in range(1, 12)]}]

    def lookup(req):
        if req.url.params['id_list'] == '2610.00001v2':
            return httpx.Response(200, text='<broken')
        return feed(atom('2610.00002')) if req.url.params['id_list'] == '2610.00002v2' else feed()

    with source(lookup) as src:
        result = discover(wire(queries=[], max_recommendations=0), src, media_leads=leads)
    assert 'media_identifier_limit_truncated' in result.warnings
    assert len(result.source_runs) == 10 and result.source_runs[0]['status'] == 'failed'
    assert result.candidates[0].paper_id == 'arxiv:2610.00002'


def test_pubmed_exact_recovery_binds_metadata_before_using_the_index_page(monkeypatch):
    from neuroei import discovery_pubmed_exact as pubmed
    from neuroei.discovery_journals import plan_journal_sources

    monkeypatch.setattr(pubmed, 'time', SimpleNamespace(monotonic=lambda: 0, sleep=lambda _: None))
    doi = '10.1126/scirobotics.fixture'
    title = 'Navigation by visual memory'
    req = wire(queries=[doi, 'visual memory'], max_recommendations=0)
    calls = []

    def reply(request):
        path = request.url.path
        calls.append(path)
        if path.endswith('/showFeed'):
            return httpx.Response(503)
        if path.endswith('esearch.fcgi'):
            assert doi in request.url.params['term']
            return httpx.Response(200, json={'esearchresult': {'count': '1', 'idlist': ['42']}})
        assert path.endswith('efetch.fcgi') and request.url.params['id'] == '42'
        xml = f"""<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>42</PMID><Article>
        <ArticleTitle>{title}</ArticleTitle><Journal><ISSN>2470-9476</ISSN></Journal>
        <PublicationTypeList><PublicationType>Journal Article</PublicationType></PublicationTypeList>
        <ArticleDate DateType="Electronic"><Year>2026</Year><Month>10</Month><Day>23</Day></ArticleDate>
        </Article><MedlineJournalInfo><NlmUniqueID>101733136</NlmUniqueID></MedlineJournalInfo></MedlineCitation>
        <PubmedData><ArticleIdList><ArticleId IdType="doi">{doi}</ArticleId></ArticleIdList></PubmedData>
        </PubmedArticle></PubmedArticleSet>"""
        return httpx.Response(200, text=xml, headers={'content-type': 'application/xml'})

    def fetch(request):
        assert json.loads(request.content)['url'] == 'https://pubmed.ncbi.nlm.nih.gov/42/'
        return httpx.Response(200, json={'title': title, 'content':
            f'# {title}\nScience Robotics 2026\nDOI: {doi}\nPMID: 42\n## Abstract\n{ABSTRACT}\n## References\nOther.'})

    web = DeepSeekWeb('offline', enabled=True, source_scoped=True, transport=httpx.MockTransport(fetch))
    with closing(web), source(reply) as src:
        src.configure_journal_plan(plan_journal_sources(req, pubmed_exact=True))
        result = discover(req, src, source_names=['journal:Science Robotics'], web_fallback=web)
    paper, = result.candidates
    assert paper.abstract == ABSTRACT and paper.published_at == '2026-10-23'
    assert len(calls) == 3 and web.used['fetch'] == 1
    indices = [r for r in result.source_runs if r['source'] == 'pubmed_exact']
    assert [r['search_lanes'][0]['cache_hit'] for r in indices] == [False, True]
    assert [len(r['effective_requests']) for r in indices] == [2, 0]
    assert all(r['search_lanes'][0]['index_page_runs'][0]['status'] == 'completed' for r in indices)


@pytest.mark.parametrize(('fault', 'expected'), [
    ('no_doi', 'skipped'), ('limit', 'failed'), ('bad_search', 'failed'), ('same_id', 'failed')])
def test_exact_index_refuses_ambiguous_results_and_respects_cooldown(fault, expected):
    from neuroei.discovery_pubmed_exact import recover_exact

    def reply(request):
        if fault == 'limit':
            return httpx.Response(429)
        if request.url.path.endswith('esearch.fcgi'):
            return httpx.Response(200, json={'esearchresult': {
                'count': '1' if fault == 'bad_search' else '2', 'idlist': ['123', '123']}})
        return httpx.Response(200, text='<PubmedArticleSet/>', headers={'content-type': 'application/xml'})

    with source(reply) as src:
        inputs = [] if fault == 'no_doi' else ['10.1126/scirobotics.fixture']
        papers, audit = recover_exact(src, 'Science Robotics', inputs)
        assert not papers and audit['status'] == expected
        if fault == 'limit':
            assert audit['http_status'] == 429
            assert recover_exact(src, 'Science Robotics', inputs)[1]['error'] == 'RuntimeError'
            assert len(src.request_log) == 1


@pytest.mark.parametrize('fault', ['duplicate', 'question', 'basis', 'version', 'evidence_question', None])
def test_selection_requires_valid_ranked_identity_and_attributed_pdf_evidence(fault):
    def reviewed(req, papers):
        doc, = papers
        text = 'The policy was evaluated under delayed control.'
        evidence = {'scope': 'fulltext', 'text': text, 'matched_text': text,
                    'question_id': 'q9' if fault == 'evidence_question' else 'q1',
                    'paper_version': 'v9' if fault == 'version' else doc.paper_version,
                    'page_no': 2, 'url': doc.fulltext_links[0]}
        row = {'paper_id': doc.paper_id, 'question_ids': ['q9' if fault == 'question' else 'q1'],
               'reason': 'Verified on page 2', 'basis': 'pdf' if fault == 'basis' else 'fulltext',
               'matched_evidence': [evidence]}
        return [row, row] if fault == 'duplicate' else [row]

    with source(lambda _: feed(atom())) as src:
        result = discover(wire(), src, source_names=('arxiv',), ranker=reviewed)
    if fault:
        assert not result.recommendations and result.status == 'partial'
        assert result.decisions[0]['reason'] == 'ranking_failed'
    else:
        assert result.recommendations[0]['matched_evidence'][0]['page_no'] == 2


def test_invalid_media_id_does_not_discard_the_next_valid_reference():
    leads = [{'source_ref': 'article', 'identifiers': [
        {'kind': 'doi', 'value': ['bad']}, {'kind': 'arxiv', 'value': '2610.90001v2'}]}]
    with source(lambda _: feed(atom())) as src:
        result = discover(wire(queries=[], max_recommendations=0), src, media_leads=leads)
    assert result.candidates[0].paper_id == 'arxiv:2610.90001'
    assert result.status == 'partial'


def test_bibliography_round_robin_retains_provenance_and_isolates_poisoned_pages(monkeypatch):
    monkeypatch.setattr('neuroei.discovery_citations.time.sleep', lambda delay: None)
    docs = [{'query': QUERY, 'url': f'https://arxiv.org/abs/2610.0000{i}v1'} for i in range(1, 6)]
    refs = [('2601.123456', 'invalid'), ('2601.00001', 'known'), ('2601.00002', 'other'),
            ('2601.00003', 'control navigation'), ('2601.00004', 'control'), ('2601.00005', 'navigation')]
    html = ''.join(f'<li class="ltx_bibitem" id="B{i}">{label} arXiv:{pid}</li>'
                   for i, (pid, label) in enumerate(refs))
    calls = []

    def get(url):
        path = httpx.URL(url).path
        calls.append(path)
        if path == '/html/2610.00001v1':
            return httpx.Response(200, text=html)
        if path == '/html/2610.00002v1':
            return httpx.Response(200, text='No references')
        if path == '/html/2610.00003v1':
            return httpx.Response(200, text='<meta name="citation_arxiv_id" content="2610.00003v2">'+html)
        if path == '/html/2610.00004v1':
            return httpx.Response(200, text=html, request=httpx.Request('GET', url[:-1]+'2'))
        return httpx.Response(200, text=f"""<meta name="citation_arxiv_id" content="{path.split('/')[-1]}v1">
            <meta name="citation_title" content="Control">
            <div class="submission-history">[v1] Mon, 2 Mar 2026 12:00:00 UTC</div>"""
            if path == '/abs/2601.00005' else 'challenge')

    expand = CitationExpansion(max_documents=4, max_resolutions=2, known_ids=['arxiv:2601.00001'],
                               question_aliases={'q1': ['control'], 'q2': ['navigation']})
    result = expand([*docs[:1], *docs], SimpleNamespace(get=get))
    assert result['cached_identifiers_not_refetched'] == ['2601.00001']
    assert result['scheduled_identifiers'] == ['2601.00003', '2601.00005']
    assert result['unscheduled_identifiers'] == ['2601.00004', '2601.00002']
    assert result['truncated'] and result['unscheduled_documents'] == docs[-1:]
    assert len(calls) == 6 and [p.paper_id for p in result['papers']] == ['arxiv:2601.00005']
    runs = result['source_runs']
    assert runs[1]['warning'] == 'no_explicit_arxiv_references'
    assert [r['error'] for r in runs[2:5]] == ['ValueError'] * 3
    assert runs[-1]['citation_origins'][0]['locator'] == 'B5'


def test_arxiv_history_requires_unambiguous_page_identity_and_selected_revision():
    page = """<meta name="citation_arxiv_id" content="2601.00001v2"><meta name="citation_title" content="Control">
        <div class="submission-history"><strong>[v2]</strong> Mon, 2 Mar 2026 12:00:00 UTC</div>"""
    for ident in ('doi:10.404/invalid', '2601.00002', '2601.00001v2'):
        with pytest.raises(ValueError):
            arxiv_landing_record(page, ident)
    valid = page.replace('<strong>', '[v1] Mon, 2 Feb 2026 12:00:00 UTC <strong>')
    assert arxiv_landing_record(valid, '2601.00001').version == 'v2'
    with pytest.raises(ValueError, match='mismatch'):
        arxiv_landing_record(valid + '<meta name="citation_arxiv_id" content="2601.00002v2">', '2601.00001')
    with pytest.raises(ValueError, match='one-hop'):
        CitationExpansion(max_resolutions=11)
