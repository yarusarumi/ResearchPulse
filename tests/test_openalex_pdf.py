from contextlib import closing

import httpx
import pytest

from neuroei import openalex_pdf as oa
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


SPRINGER = '10.1007/s12345-026-00001-x'
LANDING = 'https://arxiv.org/abs/' + ARXIV
PREPRINT = 'https://arxiv.org/pdf/' + ARXIV


def verified_copy(proof, doi=DOI):
    version = 'open-pdf-sha256:' + '1'*64
    identity = {'paper_id': 'doi:'+doi, 'paper_version': version}
    receipt = {**identity, 'source': 'open-access-pdf', 'url': proof['pdf_url'], 'metadata_verification': proof}
    return {**identity, 'doi': doi, 'title': TITLE, 'versions': [version], 'sources': [receipt]}


@pytest.mark.parametrize('repository', ['springer', 'dnb'])
def test_published_pdf_requires_the_same_catalogue_record_through_reuse(repository):
    paper = {'title': TITLE, 'doi': SPRINGER}
    doc = '123456789X'
    url = ('https://d-nb.info/'+doc+'/34' if repository == 'dnb' else
           'https://link.springer.com/content/pdf/'+SPRINGER+'.pdf')

    def serve(req):
        if repository == 'dnb':
            assert req.url.host == 'services.dnb.de' and req.url.params['query'] == f'num="{SPRINGER}"'
            marc = f"""<record xmlns="http://www.loc.gov/MARC21/slim">
                <controlfield tag="001">{doc}</controlfield>
                <datafield tag="024"><subfield code="a">https://doi.org/{SPRINGER}</subfield></datafield>
                <datafield tag="245"><subfield code="a">{TITLE}</subfield></datafield>
                <datafield tag="506"><subfield code="u">http://purl.org/coar/access_right/c_abf2</subfield></datafield>
                <datafield tag="856"><subfield code="u">{url}</subfield></datafield></record>"""
            xml = '<collection>'+marc.replace('c_abf2', 'closed')+marc.replace('001', '002')+marc+'</collection>'
            return httpx.Response(200, text=xml, headers={'content-type': 'application/xml'})
        if req.url.host == 'api.openalex.org':
            location = {'is_oa': True, 'version': 'publishedVersion', 'pdf_url': url}
            return httpx.Response(200, json={**paper, 'locations': [None, {**location, 'pdf_url': PREPRINT},
                                                {**location, 'pdf_url': 'https://example.invalid/test.pdf'}, location]})
        assert str(req.url) == 'https://link.springer.com/article/'+SPRINGER
        return httpx.Response(200, headers={'content-type': 'text/html'}, text=(
            f'<meta name="citation_title" content="{TITLE}"><meta name="citation_doi" content="{SPRINGER}">'
            f'<meta name="citation_pdf_url" content="{url}">'))

    with httpx.Client(transport=httpx.MockTransport(serve)) as client:
        proof, = (oa.dnb_locations if repository == 'dnb' else oa.open_locations)(client, paper)
        verified = oa.verify_landing(client, paper, proof)
    assert verified['repository'] == repository
    wire = verified_copy(verified, SPRINGER)
    assert oa.verified_open_pdf_url(wire) == url
    assert oa.verified_open_pdf_url({**wire, 'versions': []}) is None
    verified['landing_url'] += 'wrong'
    assert oa.verified_open_pdf_url(wire) is None


@pytest.mark.parametrize('content', [b'<!DOCTYPE record><record/>', b'<record>'])
def test_unusable_catalogue_records_do_not_supply_public_copies(content):
    data = httpx.MockTransport(lambda req: httpx.Response(200, content=content, headers={'content-type': 'text/xml'}))
    with httpx.Client(transport=data) as client, pytest.raises(ValueError, match='DNB'):
        list(oa.dnb_locations(client, {'title': TITLE, 'doi': SPRINGER}))


def test_unusable_primary_metadata_does_not_block_the_next_public_index(tmp_path):
    paper = {'paper_id': 'doi:'+DOI, 'title': TITLE, 'doi': DOI, 'paper_version': None,
             'versions': [], 'fulltext_links': [], 'sources': []}

    def serve(req):
        if req.url.host == 'pmc.ncbi.nlm.nih.gov':
            return httpx.Response(200, json={'status': 'ok', 'records': []})
        if req.url.host == 'api.openalex.org':
            return httpx.Response(200, json={'doi': DOI, 'title': TITLE, 'locations': None})
        if req.url.host == 'api.openaire.eu':
            entry = {'mainTitle': TITLE, 'originalIds': [DOI, 'oai:arXiv.org:'+ARXIV]}
            return httpx.Response(200, json={'results': [{'originalIds': None}, {**entry, 'mainTitle': 'Other'}, entry]})
        if str(req.url) == LANDING:
            return httpx.Response(200, headers={'content-type': 'text/html'}, text=(
                f'<meta name="citation_title" content="{TITLE}"><meta property="og:url" content="{LANDING}v1">'
                f'<meta name="citation_arxiv_id" content="{ARXIV}">'))
        assert str(req.url) == PREPRINT+'v1'
        return httpx.Response(200, content=PDF, headers={'content-type': 'application/pdf'})

    with closing(Store(tmp_path)) as store:
        reader = ConfiguredReader(store, {'job_id': 'job', 'user_id': 'u'}, {}, fetch_fulltexts=True,
                                  open_access_fallback=True, fulltext_transport=httpx.MockTransport(serve))
        result = reader.resolve_version(paper, {'user_id': 'u', 'request_id': 'r', 'project_id': 'p',
                                                'direction_id': None})
        assert oa.verified_open_pdf_url(result) == PREPRINT+'v1'
        assert result['sources'][-1]['metadata_verification']['index'] == 'OpenAIRE'


@pytest.mark.parametrize('field,value', [('og:url', LANDING), ('citation_pdf_url', PREPRINT+'v3'),
                                         ('citation_arxiv_id', '2403.09999')])
def test_arxiv_receipt_rejects_conflicting_version_or_identifier(field, value):
    meta = {'citation_title': TITLE, 'og:url': LANDING+'v2', field: value}
    html = ''.join(f'<meta name="{k}" content="{v}">' for k, v in meta.items())
    with httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(
            200, text=html, headers={'content-type': 'text/html'}))) as client, pytest.raises(ValueError):
        oa.verify_landing(client, {'title': TITLE, 'doi': DOI},
                          {'repository': 'arxiv', 'landing_url': LANDING, 'pdf_url': PREPRINT})


@pytest.mark.parametrize('fault', ['invalid_title', 'oversize', 'range', 'html'])
def test_incomplete_index_response_does_not_qualify_as_metadata(fault, monkeypatch):
    if fault == 'oversize':
        monkeypatch.setattr(oa, 'MAX_METADATA_BYTES', 4)
    headers = {'content-range': 'bytes 0-99/120'} if fault == 'range' else {}
    if fault == 'html':
        headers['content-type'] = 'text/html'
    body = {'doi': DOI, 'title': 'Unrelated' if fault == 'invalid_title' else TITLE}
    with httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(
            200, headers=headers, json=body))) as client, pytest.raises(ValueError):
        list(oa.open_locations(client, {'doi': DOI, 'title': TITLE}))
