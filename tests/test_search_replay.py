"""Bounded discovery and reader identity checks over synthetic arXiv records."""
from contextlib import closing
from copy import deepcopy

import httpx
import pytest
from recommendation_samples import request

from neuroei.discovery import candidate
from neuroei.discovery_citations import CitationExpansion, select_citing_documents
from neuroei.discovery_contract import RecommendationRequest
from neuroei.discovery_queries import recall_variant
from neuroei.discovery_sources import DiscoverySources
from neuroei.reader_identity import validate_reader_result


def test_concept_search_to_one_hop_citation_and_versioned_reading(monkeypatch):
    query = 'Robot demonstrations learning control'
    assert recall_variant(query)['planned_query'] == 'robotic demonstration'
    req = RecommendationRequest.model_validate({**request(), 'mode': 'direction_bootstrap',
                                                'direction_id': 'simulation', 'queries': [query]})
    expressions = []

    def respond(req):
        if req.url.host == 'export.arxiv.org':
            expression = req.url.params['search_query']
            expressions.append(expression)
            entry = '' if 'cat:cs.RO' not in expression else """
                <entry><id>https://arxiv.org/abs/2610.90001v2</id><title>Maze transfer</title>
                <published>2026-10-12T10:00:00Z</published><updated>2026-10-13T10:00:00Z</updated></entry>"""
            return httpx.Response(200, text=f'<feed xmlns="http://www.w3.org/2005/Atom">{entry}</feed>')
        if req.url.path == '/html/2610.90001v2':
            return httpx.Response(200, text="""
                <meta name="citation_arxiv_id" content="2610.90001v2">
                <p>Body mentions arXiv:2601.99999</p>
                <li class="ltx_bibitem" id="B1">Cached arXiv:2602.90001</li>
                <li class="ltx_bibitem" id="B2">Maze arXiv:2603.90001 <a href="/abs/2603.90001">link</a></li>
                <li class="ltx_bibitem" id="B3">Later 10.48550/arXiv.2604.90001</li>""")
        assert req.url.path == '/abs/2603.90001'
        return httpx.Response(200, text="""
            <meta name="citation_arxiv_id" content="2603.90001">
            <meta name="citation_title" content="Verified maze protocol">
            <div class="submission-history">[v1] Mon, 2 Mar 2026 12:00:00 UTC
            <strong>[v2]</strong> Tue, 3 Mar 2026 12:00:00 UTC</div>""")

    with closing(DiscoverySources(transport=httpx.MockTransport(respond), concept_categories=['cs.RO'])) as src:
        src.discovery_mode = req.mode
        parent, = src.collect('arxiv', query, '1900-01-01', '2026-11-03').papers
        assert any(query in expression for expression in expressions)
        concept, = [expr for expr in expressions if 'cat:cs.RO' in expr]
        assert 'ti:"robot demonstrations"' in concept and 'abs:"robots demonstrations"' in concept
        rows = [{'paper_id': parent.paper_id, 'question_ids': ['q1'], 'ranking_basis': {}}]
        documents = select_citing_documents(req, [candidate([parent])], rows)
        expand = CitationExpansion(known_ids=['arxiv:2602.90001'], max_resolutions=1)
        monkeypatch.setattr(expand, 'get', lambda sources, url: sources.get(url))  # No provider pacing.
        result = expand(documents, src)
    assert result['cached_identifiers_not_refetched'] == ['2602.90001']
    assert result['truncated'] and result['unscheduled_identifiers'] == ['2604.90001']
    cited, = result['papers']
    assert cited.title == 'Verified maze protocol' and cited.version == 'v2'
    assert cited.published.startswith('2026-03-02') and cited.updated.startswith('2026-03-03')
    origin, = result['source_runs'][-1]['citation_origins']
    assert (origin['citing_paper_id'], origin['locator']) == (parent.paper_id, 'B2')

    # A legacy result may recover its identity only from the exact stored input.
    job = {'job_id': 'job-' + 'a' * 32, 'paper': cited.model_dump(), 'budget': 2, 'code_revision': 'offline',
           'profile': {'project_id': 'maze', 'version': 'p1', 'queries': req.queries}}
    saved = deepcopy(job)
    analysis = {'run_id': job['job_id'], 'paper_id': cited.paper_id, 'paper_version': 'v2', 'profile_version': 'p1'}
    legacy = {'job_id': job['job_id'], 'status': 'completed', 'llm_requests': 2, 'analysis': analysis}
    restored = validate_reader_result(legacy, saved, job)
    assert restored['paper_version'] == 'v2' and 'paper_version' not in legacy
    with pytest.raises(ValueError, match='analysis identities'):
        validate_reader_result({**restored, 'analysis': {**analysis, 'paper_version': 'v1'}}, saved, job)
    with pytest.raises(ValueError, match='within budget'):
        validate_reader_result({**restored, 'llm_requests': 3}, saved, job)
    saved['profile']['queries'] = ['another task']
    with pytest.raises(ValueError, match='not identical'):
        validate_reader_result(legacy, saved, job)
