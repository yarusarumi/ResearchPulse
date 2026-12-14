"""Small in-memory provider responses, replayed through the production discovery adapters."""
from contextlib import closing

import httpx
import pytest
from recommendation_samples import request

from neuroei.discovery_journals import plan_journal_sources
from neuroei.discovery_pubmed_exact import parse_exact_xml
from neuroei.discovery_sources import DiscoverySources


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

    def reply(req):
        calls.append(str(req.url))
        if str(req.url) == plan['feeds'][journal]:
            xml = f'<rss><item><title>Motor control</title><link>{landing}</link><doi>{doi}</doi></item></rss>'
            return httpx.Response(200, text=xml, headers={'Content-Type': 'application/rss+xml'})
        assert str(req.url) == landing
        page = citation(title='Motor control', doi=doi, journal_title=journal, article_type='Research Article',
                        online_date='2026-10-02', publication_date='2026-11-01')
        return httpx.Response(200, text=page, headers={'Content-Type': 'text/html'})

    with closing(DiscoverySources(journal_plan=plan, transport=httpx.MockTransport(reply))) as adapter:
        def collect(query):
            return adapter.collect('journal:' + journal, query, '2026-10-01', '2026-11-02')

        run = collect('motor control')
        paper, = run.papers
        assert run.truncated and paper.doi == doi and paper.published == '2026-10-02'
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
