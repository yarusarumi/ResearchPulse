"""Small in-memory provider responses, replayed through the production discovery adapters."""
from contextlib import closing

import httpx
import pytest
from recommendation_samples import request

from neuroei.discovery import candidate
from neuroei.discovery_journals import parse_journal_detail, plan_journal_sources, verify_journal_document
from neuroei.discovery_official_plan import plan_official_sources
from neuroei.discovery_proceedings import verify_official_document
from neuroei.discovery_pubmed_exact import parse_exact_xml
from neuroei.discovery_sources import DiscoverySources
from neuroei.sources import Sources


def citation(**fields):
    return ''.join(f'<meta name="citation_{name}" content="{value}">' for name, value in fields.items())


@pytest.mark.parametrize('journal,landing,doi', [
    ('Nature', 'https://www.nature.com/articles/s41586-026-12345-1', '10.1038/s41586-026-12345-1'),
    ('Cell', 'https://www.cell.com/cell/fulltext/S0092-8674(26)12345-6', '10.1016/j.cell.2026.10.001'),
    ('Science Robotics', 'https://www.science.org/doi/10.1126/scirobotics.test', '10.1126/scirobotics.test'),
])
def test_feed_replays_only_verified_papers_and_refilters_each_query(journal, landing, doi):
    plan = plan_journal_sources({**request(), 'queries': ['motor control', 'optics']})
    calls = []
    pdf = {'Nature': landing+'.pdf', 'Science Robotics': 'https://www.science.org/doi/epdf/'+doi,
           'Cell': landing.replace('/fulltext/', '/pdf/')+'.pdf'}[journal]
    page = citation(title='Motor control', doi=doi, journal_title=journal, article_type='Research Article',
                    online_date='2026-10-02', publication_date='2026-11-01', pdf_url=pdf)

    def reply(req):
        calls.append(str(req.url))
        if str(req.url) == plan['feeds'][journal]:
            xml = f'<rss><item><title>Motor control</title><link>{landing}</link><doi>{doi}</doi></item></rss>'
            return httpx.Response(200, text=xml, headers={'Content-Type': 'application/rss+xml'})
        assert str(req.url) == landing
        return httpx.Response(200, text=page, headers={'Content-Type': 'text/html'})

    with closing(DiscoverySources(journal_plan=plan, transport=httpx.MockTransport(reply))) as adapter:
        def collect(query):
            return adapter.collect('journal:' + journal, query, '2026-10-01', '2026-11-02')

        run = collect('motor control')
        paper, = run.papers
        assert run.truncated and paper.doi == doi and paper.published == '2026-10-02'
        selected = candidate([paper], adapter.fulltext_candidates)
        assert verify_journal_document(selected, page, landing)['pdf_url'] == pdf
        selected.original_links.clear()
        with pytest.raises(ValueError, match='landing mismatch'):
            verify_journal_document(selected, page, landing)
        assert not collect('optics').papers and adapter.lane_runs[0]['cache_hit']
        assert calls == [plan['feeds'][journal], landing]
        plan['feeds'].pop(journal)
        plan['source_names'].remove('journal:' + journal)
        adapter.configure_journal_plan(plan)
        assert collect('motor control').status == 'failed' and len(calls) == 2


@pytest.mark.parametrize('source,href,pdf', [
    ('pmlr:267', 'example.html', 'example/example.pdf'),
    ('neurips:2025', 'hash/example-Abstract.html', 'file/example-Paper.pdf'),
    ('official-rss:21', 'p001.html', 'p001.pdf'),
])
def test_proceedings_link_belongs_to_selected_paper(source, href, pdf):
    def reply(req):
        if not req.url.path.endswith('.html'):
            return httpx.Response(200, text=f'<a href="{href}">Motor control</a>')
        page = citation(title='Motor control', publication_date='2025', conference_title='Example',
                        pdf_url='https://unrelated.invalid/other.pdf')
        return httpx.Response(200, text=page + citation(pdf_url=pdf if not href.startswith('hash/') else '../' + pdf))

    with closing(DiscoverySources(transport=httpx.MockTransport(reply))) as adapter:
        run = adapter.collect(source, 'motor control', '2025-01-01', '2026-11-01')
        paper, = run.papers
        assert not paper.published  # A conference year cannot establish a specific publication day.
        link, = adapter.fulltext_candidates[paper.paper_id]
        assert link == paper.url.removesuffix(href) + pdf


def test_pubmed_recovery_keeps_only_the_exact_requested_journal():
    doi = '10.1126/scirobotics.test'
    def article(pmid, issn):
        return f"""<PubmedArticle><MedlineCitation><PMID>{pmid}</PMID><Article>
            <ArticleTitle>Motor control</ArticleTitle><Journal><ISSN>{issn}</ISSN></Journal>
            <PublicationTypeList><PublicationType>Journal Article</PublicationType></PublicationTypeList>
            <Abstract><AbstractText>Motor control abstract</AbstractText></Abstract></Article>
            <MedlineJournalInfo><NlmUniqueID>101733136</NlmUniqueID></MedlineJournalInfo></MedlineCitation>
            <PubmedData><ArticleIdList><ArticleId IdType="doi">{doi}</ArticleId></ArticleIdList></PubmedData>
            </PubmedArticle>"""

    xml = '<PubmedArticleSet>' + article('1', '0036-8075') + article('2', '2470-9476') + '</PubmedArticleSet>'
    papers, errors = parse_exact_xml(xml, 'Science Robotics', [doi], ['1', '2'])
    assert [p.url for p in papers] == ['https://pubmed.ncbi.nlm.nih.gov/2/']
    assert errors[0]['reason'] == 'journal_identity_mismatch'


def test_arxiv_replay_preserves_version_and_expands_query_window():
    def reply(req):
        assert 'submittedDate:[202610010000 TO 202610042359]' in req.url.params['search_query']
        return httpx.Response(200, text="""<feed xmlns="http://www.w3.org/2005/Atom"><entry>
            <id>https://arxiv.org/abs/2610.00001v3</id><title>Motor control</title>
            <published>2026-10-02T12:00:00Z</published><updated>2026-10-03T12:00:00Z</updated>
            </entry></feed>""")

    with closing(DiscoverySources(transport=httpx.MockTransport(reply))) as adapter:
        run = adapter.collect('arxiv', 'ti:control', '2026-10-02', '2026-10-03')
        paper, = run.papers
        assert paper.paper_id == 'arxiv:2610.00001' and paper.version == 'v3' and paper.is_preprint


@pytest.mark.parametrize('data', [
    [], {'messages': [None], 'collection': []}, {'messages': [{'total': None}], 'collection': []},
    {'messages': [{'total': -1}], 'collection': []}, {'messages': [{'total': '2'}], 'collection': {}},
])
def test_invalid_biorxiv_envelopes_fail_without_caching(data):
    with closing(Sources(transport=httpx.MockTransport(lambda req: httpx.Response(200, json=data)))) as src:
        result = src.collect('biorxiv', 'motor', '2026-10-01', '2026-10-03')
        assert result.status == 'failed' and not src._biorxiv_pages


def test_biorxiv_missing_version_date_leaves_visible_gap(monkeypatch):
    calls = []
    def reply(req):
        cursor = int(req.url.path.split('/')[-2])
        calls.append(cursor)
        item = {'title': 'Robot control', 'doi': f'10.1101/example{cursor}', 'version': '1',
                'authors': 'A', 'abstract': 'Testing', 'date': [None, 'Unknown', '2026-10-01'][cursor]}
        return httpx.Response(200, json={'messages': [{'total': '3'}], 'collection': [item]})
    monkeypatch.setattr('neuroei.sources.time.sleep', lambda _: None)
    with closing(Sources(transport=httpx.MockTransport(reply))) as src:
        for query in ('robot control', 'testing'):
            result = src.collect('biorxiv', query, '2026-10-01', '2026-10-03')
            assert [p.doi for p in result.papers] == ['10.1101/example2']
            assert result.status == 'partial'
        assert calls == [0, 1, 2]


@pytest.mark.parametrize(('response', 'status'), [
    ({}, 'failed'), ({'errorlist': {'fieldnotfound': ['missing']}}, 'failed'),
    ({'warninglist': 'ignored'}, 'failed'), ({'warninglist': {'outputmessages': 'term ignored'}}, 'failed'),
    ({'warninglist': {'outputmessages': ['No items found.']}}, 'empty'),
])
def test_pubmed_differentiates_a_failed_search_from_an_empty_window(response, status):
    def reply(req):
        assert req.url.path.endswith('/esearch.fcgi')
        data = {'esearchresult': {'count': 0, 'idlist': [], **response}} if response else {}
        return httpx.Response(200, json=data)
    with closing(Sources(transport=httpx.MockTransport(reply))) as src:
        assert src.collect('pubmed', 'motor', '2026-10-01', '2026-10-03').status == status


@pytest.mark.parametrize(('failure', 'status'), [('first', 'ok'), ('core', 'partial'), ('both', 'failed')])
def test_arxiv_fallback_preserves_error_state_and_distinguishes_weak_empty_result(failure, status):
    queries = []
    def reply(req):
        query = req.url.params['search_query']
        queries.append(query)
        if len(queries) == 1 and failure != 'core':
            return httpx.Response(400)
        if 'all:evaluation' in query or '"' in query:
            return httpx.Response(200, text='<feed xmlns="http://www.w3.org/2005/Atom"/>')
        if failure != 'first':
            return httpx.Response(404)
        return httpx.Response(200, text="""<feed xmlns="http://www.w3.org/2005/Atom">
            <entry><id>https://arxiv.org/abs/2610.00001v3</id><title>Robot control</title></entry></feed>""")
    with closing(Sources(transport=httpx.MockTransport(reply))) as src:
        result = src.collect('arxiv', 'robot control learning evaluation', '2026-10-01', '2026-10-03')
        assert result.status == status and 'all:robot AND all:control' in queries[-1]


def test_public_source_stops_after_retry_delay_without_spending_another_attempt(monkeypatch):
    delays = []
    monkeypatch.setattr('neuroei.sources.time.sleep', delays.append)
    with closing(Sources(transport=httpx.MockTransport(lambda req: httpx.Response(503)))) as src:
        src.source_stop_requested = lambda: bool(delays)
        with pytest.raises(RuntimeError, match='stopped'):
            src.get('https://example.invalid/metadata')
        assert len(delays) == 1 and delays[0] > 0


def test_planned_volume_preserves_good_records_and_budget_across_queries():
    plan = plan_official_sources({**request(), 'queries': ['motor control', 'navigation']})
    plan['detail_limit_per_volume'] = 3
    index = ''.join(f'<p class="title">Motor control navigation</p><a href="{slug}.html">abs</a>'
                    for slug in ['https://[invalid', 'archived/mirror', 'bad', 'empty', 'valid', 'z'])
    page = citation(title='Motor control navigation', publication_date='2026/02/30', pdf_url='valid/valid.pdf')
    page += '<div class="abstract">Learning <em>navigation</em></div>'
    calls = []

    def reply(req):
        path = req.url.path
        calls.append(path)
        if path.endswith('bad.html'):
            return httpx.Response(200, text=page)
        html = {'/v306/': index, '/v306/valid.html': page}.get(path, 'challenge')
        return httpx.Response(200, text=html, headers={'Content-Type': 'text/html; charset=UTF-8'})

    with closing(DiscoverySources(official_plan=plan, transport=httpx.MockTransport(reply))) as adapter:
        def collect(query, source='pmlr:306'):
            return adapter.collect(source, query, '2026-01-01', '2026-11-01')

        run = collect('motor control')
        assert run.status == 'partial' and run.truncated and 'bad.html' in run.error and 'empty.html' in run.error
        paper, = run.papers
        assert not paper.published and paper.abstract == 'Learning navigation'
        assert collect('navigation').papers == [paper] and adapter.lane_runs[0]['cache_hit']
        assert collect('unplanned').status == 'failed'
        for invalid in ('pmlr:abc', 'neurips:1901', 'official-rss:1'):
            assert collect('navigation', invalid).status == 'failed'
        assert calls == ['/v306/', '/v306/bad.html', '/v306/empty.html', '/v306/valid.html']
        selected = candidate([paper], adapter.fulltext_candidates)
        assert verify_official_document(selected, page, paper.url)['pdf_url'].endswith('/valid/valid.pdf')
        for changed, reason in [(page.replace('Motor', 'Other'), 'identity mismatch'),
                                (page + citation(title='Other'), 'Conflicting official titles'),
                                (page + citation(doi='10.1234/a') + citation(doi='10.1234/b'), 'Conflicting official DOI'),
                                (page.replace('valid.pdf', 'other.pdf'), 'PDF candidate')]:
            with pytest.raises(ValueError, match=reason):
                verify_official_document(selected, changed, paper.url)
        selected.original_links.clear()
        with pytest.raises(ValueError, match='landing mismatch'):
            verify_official_document(selected, page, paper.url)


def test_rejected_feed_and_volume_do_not_repeat_or_escape_plan():
    queries = ['navigation', 'control']
    official = plan_official_sources({**request(), 'queries': queries})
    journal = plan_journal_sources({**request(), 'queries': queries})
    calls = []

    def reply(req):
        calls.append(req.url.host)
        return httpx.Response(200, text='login', headers={'Content-Type': 'text/html-fake'})

    with closing(DiscoverySources(official_plan=official, journal_plan=journal,
                                  transport=httpx.MockTransport(reply))) as adapter:
        with pytest.raises(ValueError, match='official source plan'):
            adapter.configure_official_plan(dict(official, detail_limit_per_volume=10))
        with pytest.raises(ValueError, match='journal source plan'):
            adapter.configure_journal_plan(dict(journal, feeds={'Nature': 'https://unrelated.invalid'}))
        with pytest.raises(ValueError, match='not enabled'):
            adapter.collect('unknown', 'navigation', '2026-01-01', '2026-02-01')
        for source in ('journal:Nature', 'pmlr:306'):
            for query in queries:
                run = adapter.collect(source, query, '2026-01-01', '2026-02-01')
                assert run.status == 'failed' and run.error and not run.papers
        assert calls == ['www.nature.com', 'proceedings.mlr.press']


def test_journal_omissions_are_distinct_from_transport_and_publisher_failures():
    plan = plan_journal_sources({**request(), 'queries': ['motor control']})
    base = 'https://www.nature.com/articles/'
    ids = ['d41586-1', 'comment', 'challenge', 'wrong', 'missing', 'ok']
    xml = '<rss>'+''.join(f'<item><link>{base}{slug}</link><title>Motor control</title>'
                         f'<type>{"News" if slug == "comment" else "Article"}</type></item>' for slug in ids)+'</rss>'

    def reply(req):
        if str(req.url) == plan['feeds']['Nature']:
            return httpx.Response(200, text=xml, headers={'Content-Type': 'application/rss+xml'})
        slug = req.url.path.split('/')[-1]
        assert slug in ids[2:]
        if slug == 'missing':
            return httpx.Response(404)
        html = citation(title='Motor control' if slug != 'wrong' else 'Different', doi='10.1038/'+slug,
                        journal_title='Nature', article_type='Article', online_date='2026-10-02T12:00:00',
                        publication_date='2026-02-31')
        html += '<section id="abstract"><p>One<br>two</p></section>'
        return httpx.Response(200, text='challenge' if slug == 'challenge' else html,
                              headers={'Content-Type': 'text/html'})

    with closing(DiscoverySources(journal_plan=plan, transport=httpx.MockTransport(reply))) as adapter:
        run = adapter.collect('journal:Nature', 'motor control', '2026-10-01', '2026-11-02')
        assert run.status == 'partial' and 'JournalMetadataUnavailable' in run.error and '404' in run.error
        paper, = run.papers
        assert paper.abstract == 'One two' and not paper.published and paper.url == base+'ok'
        assert adapter.lane_runs[0]['metadata_omitted'] == 3
        assert adapter.lane_runs[0]['metadata_exclusions'][-1]['reason'] == 'Journal article identity mismatch'


def test_journal_rejects_disputed_identity_abstract_and_nonresearch_material():
    url = 'https://www.nature.com/articles/example'
    page = citation(title='Motor control', journal_title='Nature', doi='10.1038/example', article_type='Article')
    for changed, reason in [(page + citation(title='Other'), 'Conflicting journal identity'),
                            (page.replace('/example', '/other'), 'canonical article path'),
                            (page.replace('Article', 'Comment'), 'classification'),
                            (page + '<p id="abstract">A</p><p id="abstract">B</p>', 'Conflicting original')]:
        with pytest.raises(ValueError, match=reason):
            parse_journal_detail(changed, url, 'Nature')
    for bad in (url+'?other', url.replace('https:', 'http:'), 'https://www.nature.com:bad/articles/example'):
        with pytest.raises(ValueError, match='URL not verified'):
            parse_journal_detail(page, bad, 'Nature')
