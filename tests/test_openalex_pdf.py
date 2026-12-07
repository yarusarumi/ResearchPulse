from contextlib import closing

import httpx

from neuroei.recommendation_reader import ConfiguredReader, official_fulltext
from neuroei.store import Store


DOI = '10.1109/tro.2024.1234567'
TITLE = 'A Test of Robotic Grasping'
ARXIV = '2403.04934'
PDF = b'%PDF-1.7\npublic-copy fixture\n%%EOF\n'


def test_crossref_paper_downloads_and_keeps_a_pinned_public_copy(tmp_path, monkeypatch):
    paper = {'paper_id': 'doi:'+DOI, 'doi': DOI, 'title': TITLE, 'paper_version': None,
             'original_links': ['https://doi.org/'+DOI], 'versions': [],
             'fulltext_links': [], 'sources': []}
    context = {'request_id': 'qa-request', 'user_id': 'test', 'project_id': None, 'direction_id': 'example'}
    requests = []
    monkeypatch.setenv('NEUROEI_OPENALEX_API_KEY', 'test-key-not-sent-to-repository')

    def respond(req):
        url = str(req.url)
        requests.append(req.url.path)
        if req.url.host == 'pmc.ncbi.nlm.nih.gov':
            return httpx.Response(200, json={'status': 'ok', 'records': [{'doi': DOI}]})
        if req.url.host == 'api.openalex.org':
            assert req.headers['Authorization'] == 'Bearer test-key-not-sent-to-repository'
            location = {'is_oa': True, 'version': 'submittedVersion',
                        'landing_page_url': 'http://arxiv.org/abs/'+ARXIV,
                        'pdf_url': 'https://arxiv.org/pdf/'+ARXIV}
            return httpx.Response(200, json={'doi': 'https://doi.org/'+DOI, 'title': TITLE,
                                             'best_oa_location': location, 'locations': [location]})
        assert 'Authorization' not in req.headers
        if url == 'https://arxiv.org/abs/'+ARXIV:
            html = (f'<meta name="citation_title" content="{TITLE}">'
                    f'<meta property="og:url" content="https://arxiv.org/abs/{ARXIV}v2">'
                    f'<meta name="citation_pdf_url" content="https://arxiv.org/pdf/{ARXIV}">')
            return httpx.Response(200, text=html, headers={'content-type': 'text/html'})
        assert url == 'https://arxiv.org/pdf/'+ARXIV+'v2'
        return httpx.Response(200, content=PDF, headers={'content-type': 'application/pdf'})

    with closing(Store(tmp_path)) as store:
        reader = ConfiguredReader(store, {'job_id': 'qa-job', 'user_id': 'test'}, {},
                                  fetch_fulltexts=True, open_access_fallback=True,
                                  fulltext_transport=httpx.MockTransport(respond))
        resolved = reader.resolve_version(paper, context)
        assert resolved['paper_id'] == paper['paper_id']
        assert resolved['original_links'] == paper['original_links']
        assert resolved['paper_version'].startswith('open-pdf-sha256:')
        assert resolved['fulltext_links'] == ['https://arxiv.org/pdf/'+ARXIV+'v2']
        assert official_fulltext(store, resolved, context, cached_only=True).read_bytes() == PDF
        assert official_fulltext(store, resolved, {**context, 'user_id': 'different'}, cached_only=True) is None
    assert len(requests) == 4


def test_an_open_index_link_is_not_used_when_arxiv_title_differs(tmp_path):
    paper = {'paper_id': 'doi:'+DOI, 'doi': DOI, 'title': TITLE, 'paper_version': None,
             'versions': [], 'fulltext_links': [], 'sources': []}
    context = {'request_id': 'qa-request', 'user_id': 'test'}

    def respond(req):
        if req.url.host == 'pmc.ncbi.nlm.nih.gov':
            return httpx.Response(200, json={'status': 'ok', 'records': [{'doi': DOI}]})
        if req.url.host == 'api.openaire.eu':
            return httpx.Response(200, json={'results': []})
        if req.url.host == 'api.openalex.org':
            location = {'is_oa': True, 'version': 'submittedVersion',
                        'landing_page_url': 'https://arxiv.org/abs/'+ARXIV,
                        'pdf_url': 'https://arxiv.org/pdf/'+ARXIV}
            return httpx.Response(200, json={'doi': DOI, 'title': TITLE, 'best_oa_location': location})
        assert req.url.path == '/abs/'+ARXIV
        return httpx.Response(200, text='<meta name="citation_title" content="A Different Paper">',
                              headers={'content-type': 'text/html'})

    with closing(Store(tmp_path)) as store:
        reader = ConfiguredReader(store, {'job_id': 'qa-job', 'user_id': 'test'}, {},
                                  fetch_fulltexts=True, open_access_fallback=True,
                                  fulltext_transport=httpx.MockTransport(respond))
        assert reader.resolve_version(paper, context) == paper
        assert not store.list('fulltext_document')
