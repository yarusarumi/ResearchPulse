"""Metadata identity, publication dates and primary-source recovery against cached formats."""
from contextlib import closing

import httpx
import pytest
from recommendation_samples import request

from neuroei.discovery import candidate
from neuroei.discovery_journals import plan_journal_sources, verify_journal_document
from neuroei.discovery_pubmed_exact import known_dois, recover_index_abstract
from neuroei.discovery_sources import DiscoverySources
from neuroei.discovery_web import DeepSeekWeb
from neuroei.journals import collect_journal
from neuroei.sources import Sources

WINDOW = ('2026-10-01', '2026-10-31')
LANDING = 'https://www.nature.com/articles/s41586-026-12345-1'
DOI = '10.1038/s41586-026-12345-1'


def test_atom_link_and_exact_doi_match_without_substring_noise():
    queries = ['AI in medicine', 'control', DOI]
    plan = plan_journal_sources({**request(), 'queries': queries})
    html = f"""<meta name="citation_title" content="Motor control">
        <meta name="citation_doi" content="{DOI}">
        <meta name="citation_journal_title" content="Nature">
        <meta name="citation_article_type" content="Research Article">
        <meta name="citation_online_date" content="2026-10-01T00:20:00+02:00">
        <meta name="citation_publication_date" content="2026/10/08">
        <meta name="citation_pdf_url" content="{LANDING}.pdf">
        <section id="abstract"><p>Motor control</p><p>in robots.</p></section>"""
    def reply(req):
        if str(req.url) == plan['feeds']['Nature']:
            return httpx.Response(200, headers={'Content-Type': 'application/atom+xml'}, text=f"""
                <feed xmlns="http://www.w3.org/2005/Atom"><entry><title>Motor control</title>
                    <link rel="alternate" href="{LANDING}"/><link rel="self" href="https://example.invalid"/>
                    <identifier>urn:uuid:example</identifier></entry>
                    <entry><title>Brain signals in humans</title><link href="{LANDING}a"/></entry></feed>""")
        assert str(req.url) == LANDING
        return httpx.Response(200, text=html, headers={'Content-Type': 'text/html'})

    with closing(DiscoverySources(journal_plan=plan, transport=httpx.MockTransport(reply))) as src:
        assert not src.collect('journal:Nature', queries[0], *WINDOW).papers
        paper, = src.collect('journal:Nature', queries[1], *WINDOW).papers
        assert src.collect('journal:Nature', DOI, *WINDOW).papers == [paper]
        assert paper.published == '2026-10-01T00:20:00+02:00'
        assert paper.abstract == 'Motor control in robots.'
        selected = candidate([paper], src.fulltext_candidates, src.official_evidence)
        assert verify_journal_document(selected, html, LANDING)['pdf_url'] == LANDING+'.pdf'
        with pytest.raises(ValueError, match='Single official PDF'):
            verify_journal_document(selected, html.replace('.pdf', '.pdf?other'), LANDING)
        src.configure_journal_plan({**plan, 'queries': [DOI]})
        assert src.collect('journal:Nature', DOI, *WINDOW).papers[0].doi == DOI


def test_failed_feed_replays_exact_pubmed_search_then_verifies_citation_page(monkeypatch):
    monkeypatch.setattr('neuroei.discovery_pubmed_exact.time.sleep', lambda _: None)
    plan = plan_journal_sources({**request(), 'queries': ['control']}, pubmed_exact=True)
    xml = f"""<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>321</PMID>
        <Article><ArticleTitle>Motor control</ArticleTitle><Journal><ISSN>0028-0836</ISSN></Journal>
        <ArticleDate DateType="Electronic"><Year>2026</Year><Month>10</Month><Day>2</Day></ArticleDate>
        <PublicationTypeList><PublicationType>Journal Article</PublicationType></PublicationTypeList>
        </Article><MedlineJournalInfo><NlmUniqueID>0410462</NlmUniqueID></MedlineJournalInfo></MedlineCitation>
        <PubmedData><ArticleIdList><ArticleId IdType="doi">{DOI}</ArticleId></ArticleIdList></PubmedData>
        </PubmedArticle></PubmedArticleSet>"""
    def reply(req):
        if req.url.host == 'www.nature.com':
            return httpx.Response(200, text='<html>Retry later</html>', headers={'Content-Type': 'text/xml'})
        if req.url.path.endswith('esearch.fcgi'):
            assert req.url.params['term'] == f'"{DOI}"[aid]'
            return httpx.Response(200, json={'esearchresult': {'count': '1', 'idlist': ['321']}})
        if req.url.path.endswith('efetch.fcgi'):
            assert req.url.params['id'] == '321'
            return httpx.Response(200, text=xml, headers={'Content-Type': 'text/xml'})
        assert req.url.path.endswith('fetch')
        return httpx.Response(200, json={'title': 'Motor control', 'content': citation})

    transport = httpx.MockTransport(reply)
    with closing(DiscoverySources(journal_plan=plan, transport=transport)) as src:
        src.journal_doi_leads = (DOI,)
        assert src.collect('journal:Nature', 'control', *WINDOW).status == 'failed'
        (paper,), audit, cached = src.journal_recovery
        assert audit['status'] == 'completed' and not cached and paper.published == '2026-10-02'
        assert known_dois([f'See doi: {DOI}.'], 'Nature') == [DOI]
    with closing(DeepSeekWeb('fixture', enabled=True, transport=transport)) as web:
        citation = f'# Motor control\nNature. 2026\nPMID: 321\nDOI: {DOI}\n## Abstract\nMotor study.\n## Similar articles'
        recovered, audit = recover_index_abstract(paper, web)
        assert recovered.abstract == 'Motor study.' and audit['status'] == 'completed'
        citation = citation.replace('321', '322')
        assert recover_index_abstract(paper, web)[0] is paper


def test_pubmed_rejects_unrequested_pmids_and_never_uses_a_reference_doi(monkeypatch):
    monkeypatch.setattr('neuroei.sources.time.sleep', lambda _: None)

    def reply(req):
        if req.url.path.endswith('esearch.fcgi'):
            return httpx.Response(200, json={'esearchresult': {'count': '2', 'idlist': ['51', '52'],
                                                               'querytranslation': '"motor"[Title]'}})
        def article(pmid):
            return f"""<PubmedArticle><MedlineCitation><PMID>{pmid}</PMID><Article>
                <ArticleTitle>Motor control</ArticleTitle></Article></MedlineCitation><PubmedData>
                <ReferenceList><Reference><ArticleIdList><ArticleId IdType="doi">10.1234/cited</ArticleId>
                </ArticleIdList></Reference></ReferenceList></PubmedData></PubmedArticle>"""
        return httpx.Response(200, text='<PubmedArticleSet>'+article(51)+article(99)+'</PubmedArticleSet>')

    with closing(Sources(transport=httpx.MockTransport(reply))) as src:
        result = src.collect('pubmed', 'motor control', *WINDOW)
        assert result.status == 'partial'
        paper, = result.papers
        assert paper.paper_id == 'pubmed:51' and paper.doi is None


@pytest.mark.parametrize('search', [{}, {'count': '1', 'idlist': []}, {'count': 0, 'idlist': ['1']},
                                    {'warninglist': {'phrasesignored': ['motor']}}, {'querytranslation': '"2026"[dp]'}])
def test_incomplete_pubmed_search_never_looks_like_a_healthy_empty_window(search):
    def reply(req):
        assert req.url.path.endswith('esearch.fcgi')
        return httpx.Response(200, json={'esearchresult': search})
    with closing(Sources(transport=httpx.MockTransport(reply))) as src:
        assert src.collect('pubmed', 'motor', *WINDOW).status == 'failed'


def test_registry_online_publication_precedes_window_even_if_print_date_is_recent():
    def reply(req):
        if req.url.host == 'www.cell.com':
            return httpx.Response(403)
        if 'type:proceedings-article' in req.url.params['filter']:
            return httpx.Response(200, json={'message': {'items': [], 'total-results': 0}})
        row = {'DOI': '10.1234/example', 'title': ['Motor control'], 'container-title': ['Cell'],
               'type': 'journal-article', 'ISSN': ['0092-8674'], 'published-print': {'date-parts': [[2026, 10, 3]]}}
        old = dict(row, DOI='10.1234/old', **{'published-online': {'date-parts': [[2025, 9, 8]]}})
        return httpx.Response(200, json={'message': {'items': [old, row], 'total-results': 2}})

    transport = httpx.MockTransport(reply)
    with closing(Sources(transport=transport)) as src:
        results = [src.collect('crossref', 'motor', *WINDOW), collect_journal('Cell', *WINDOW, transport)]
    for result in results:
        assert [p.doi for p in result.papers] == ['10.1234/example']
        assert result.status == 'partial'


def test_biorxiv_reuses_valid_page_skips_other_platform_and_keeps_missing_metadata_visible():
    calls = []
    def reply(req):
        calls.append(req.url.path)
        row = {'title': 'Robot control', 'doi': '10.1101/example', 'server': 'bioRxiv',
               'date': '2026-10-01', 'version': '2', 'abstract': 'Motor study', 'authors': 'A; B'}
        items = [dict(row, server='medRxiv', doi='10.1101/med'), row]
        return httpx.Response(200, json={'messages': [{'status': 'ok', 'total': 2}], 'collection': items})

    with closing(Sources(transport=httpx.MockTransport(reply))) as src:
        for term in ('robot control', 'motor'):
            result = src.collect('biorxiv', term, *WINDOW)
            assert [(p.doi, p.version) for p in result.papers] == [('10.1101/example', 'v2')]
            assert result.status == 'partial'
        assert src.collect('biorxiv', 'robot OR motor', *WINDOW).status == 'failed'
        assert len(calls) == 1


def test_biorxiv_empty_status_is_a_recoverable_failure():
    transport = httpx.MockTransport(lambda req: httpx.Response(200, json={'messages': [], 'collection': []}))
    with closing(Sources(transport=transport)) as src:
        assert src.collect('biorxiv', 'motor', *WINDOW).status == 'failed'


def test_rss_update_date_does_not_qualify_as_an_original_publication():
    xml = f"""<feed xmlns="http://www.w3.org/2005/Atom">
        <entry><title>Old results</title><updated>2026-10-03</updated><link href="{LANDING}a"/></entry>
        <entry><title>Control</title><published>2026-10-02</published><link href="{LANDING}"/>
        <identifier>https://doi.org/{DOI}</identifier><author><name>A</name></author>
        <summary>Robot control</summary></entry>
        <entry><title>Archived</title><pubDate>Wed, 15 Oct 2025 12:00:00 +0000</pubDate>
        <link href="{LANDING}b"/></entry></feed>"""
    transport = httpx.MockTransport(lambda req: httpx.Response(200, text=xml))
    result = collect_journal('Nature', *WINDOW, transport)
    assert result.status == 'partial' and result.truncated
    paper, = result.papers
    assert (paper.doi, paper.published, paper.authors) == (DOI, '2026-10-02', ['A'])


def test_arxiv_expands_only_valid_empty_atom_feeds():
    expressions = []
    def reply(req):
        expressions.append(req.url.params['search_query'].split(')')[0])
        if 'invalid' in expressions[-1]:
            return httpx.Response(200, text='<html>Unavailable</html>')
        record = '' if 'learning' in expressions[-1] else """
            <entry><id>https://arxiv.org/abs/2610.01234v3</id><title>Robot control</title>
            <published>2026-10-03T00:00:00Z</published><updated>2026-10-04T00:00:00Z</updated></entry>"""
        return httpx.Response(200, text=f'<feed xmlns="http://www.w3.org/2005/Atom">{record}</feed>')

    with closing(Sources(transport=httpx.MockTransport(reply))) as src:
        result = src.collect('arxiv', 'robot control learning evaluation', *WINDOW)
        assert result.status == 'empty' and len(expressions) == 3
        paper, = src.collect('arxiv', 'robot control', *WINDOW).papers
        assert paper.version == 'v3' and paper.is_preprint
        assert src.collect('arxiv', 'ti:invalid', *WINDOW).status == 'failed'


def test_missing_biorxiv_metadata_does_not_hide_the_remaining_results():
    row = {'title': 'Robot control', 'date': '2026-10-01', 'authors': 'Example', 'doi': '10.1101/example',
           'version': 1, 'abstract': 'Motor study'}
    data = {'messages': [{'status': 'ok', 'total': 2}], 'collection': [dict(row, doi=None), row]}
    with closing(Sources(transport=httpx.MockTransport(lambda req: httpx.Response(200, json=data)))) as src:
        result = src.collect('biorxiv', 'motor', *WINDOW)
        assert result.status == 'partial' and [p.version for p in result.papers] == ['v1']


def test_arxiv_identifier_lookup_preserves_explicit_version_and_rejects_wrong_record():
    calls = []
    def reply(req):
        calls.append(req.url.params['id_list'])
        return httpx.Response(200, text="""<feed xmlns="http://www.w3.org/2005/Atom">
            <entry><id>https://arxiv.org/abs/2610.01234v2</id><title>Motor control</title></entry></feed>""")

    with closing(DiscoverySources(transport=httpx.MockTransport(reply))) as src:
        assert src.resolve('arxiv', '2610.01234v2')[0].version == 'v2'
        assert calls == ['2610.01234v2']
        assert src.resolve('arxiv', '2610.01234')[0].version == 'v2'
        assert not src.resolve('arxiv', '2610.01234v1')
        assert not src.resolve('arxiv', '2610.99999')
        with pytest.raises(ValueError):
            src.parse_arxiv('<html>Unavailable</html>')
