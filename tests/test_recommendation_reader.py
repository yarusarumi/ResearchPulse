"""Reproduce interruptions at the PDF and receipt boundary without contacting publishers."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from hashlib import md5
from io import BytesIO
from threading import Barrier, Event
from zipfile import ZipFile

import httpx
import pytest
from pypdf import PdfReader, PdfWriter
from recommendation_samples import reader_input, request
from test_readers_replay import supplement_zip

from neuroei import recommendation_reader as reader
from neuroei.pmc_open_pdf import BUCKET
from neuroei.store import Store

PDF = b'%PDF-1.7\npublished version\n%%EOF\n'


@pytest.fixture
def store(tmp_path):
    with closing(Store(tmp_path)) as db:
        yield db


def doi_paper(doi, venue='Sensors'):
    return {'paper_id': 'doi:'+doi, 'doi': doi, 'arxiv_id': None, 'paper_version': None, 'versions': [],
            'title': 'Maze test protocol', 'authors': [], 'venue': venue, 'published_at': None,
            'date_basis': None, 'abstract': None, 'original_links': ['https://doi.org/'+doi],
            'fulltext_links': [], 'sources': []}


def arxiv():
    paper = reader_input()['paper']
    return {**paper, 'fulltext_links': ['https://arxiv.org/pdf/2610.40637v1']}


def fetch(store, reply, *, repositories=False):
    return reader.ConfiguredReader(store, {'user_id': request()['user_id']}, {}, fetch_fulltexts=True,
        fulltext_transport=httpx.MockTransport(reply), open_access_fallback=repositories)


def front_page(doi):
    writer = PdfWriter()
    with ZipFile(BytesIO(supplement_zip())) as archive:
        page = writer.add_page(PdfReader(BytesIO(archive.read('protocol.pdf'))).pages[1])
    contents = page.get_contents()
    contents.set_data(contents.get_data().replace(b'protocol.', b'protocol. DOI ' + doi.encode()))
    page.replace_contents(contents)
    data = BytesIO()
    writer.write(data)
    return data.getvalue()


@pytest.mark.parametrize('missing', ['receipt', 'file'])
def test_reacquire_after_interrupted_publication_then_use_cache_without_network(store, missing):
    paper, req = arxiv(), request()
    transport = httpx.MockTransport(lambda req: httpx.Response(200, content=PDF))
    path = reader.official_fulltext(store, paper, req, transport=transport)
    if missing == 'receipt':
        store.delete('fulltext_document', path.stem)
    else:
        path.unlink()
    assert reader.official_fulltext(store, paper, req, cached_only=True) is None
    assert reader.official_fulltext(store, paper, req, transport=transport) == path
    assert reader.official_fulltext(store, paper, req, cached_only=True).read_bytes() == PDF
    assert len(store.list('fulltext_document')) == 1
    with pytest.raises(ValueError, match='differs'):
        reader.save_official_pdf(store, paper, req, paper['fulltext_links'][0], PDF+b'changed')


def test_concurrent_identical_downloads_share_one_receipt(store, monkeypatch):
    paper, req = arxiv(), request()
    sync = Barrier(2, timeout=5)
    first_commit = Event()
    put = store.put

    def simultaneous(*args, **kwargs):
        if sync.wait():
            assert first_commit.wait(5)
            put(*args, **kwargs)
        else:
            put(*args, **kwargs)
            first_commit.set()

    def save(_):
        with closing(store):
            return reader.save_official_pdf(store, paper, req, paper['fulltext_links'][0], PDF)

    monkeypatch.setattr(reader, 'now', iter(['2026-12-01T00:00:00Z', '2026-12-01T00:00:01Z']).__next__)
    monkeypatch.setattr(store, 'put', simultaneous)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = pool.map(save, range(2))
    assert first == second == reader.official_fulltext(store, paper, req, cached_only=True)
    assert first.read_bytes() == PDF and len(store.list('fulltext_document')) == 1


@pytest.mark.parametrize('fault', ['header', 'tail', 'size', 'receipt'])
def test_cache_inconsistency_is_not_reused_as_evidence(store, fault):
    paper, req = arxiv(), request()
    path = reader.save_official_pdf(store, paper, req, paper['fulltext_links'][0], PDF)
    if fault == 'receipt':
        saved, = store.list('fulltext_document')
        store.put('fulltext_document', path.stem, {**saved, 'user_id': 'other'})
    else:
        path.write_bytes({'header': b'!' + PDF[1:], 'tail': PDF[:-6] + b'xxxxxx', 'size': PDF[:-1]}[fault])
    with pytest.raises(ValueError):
        reader.official_fulltext(store, paper, req, cached_only=True)


@pytest.mark.parametrize('headers,limit', [({'Content-Length': '0'}, 100), ({}, 12), ({'Content-Length': '200'}, 80)])
def test_declared_length_and_stream_budget_apply_independently(headers, limit):
    transport = httpx.MockTransport(lambda _: httpx.Response(200, stream=httpx.ByteStream(PDF), headers=headers))
    with pytest.raises(ValueError):
        reader.download_official_pdf('https://arxiv.org/pdf/2610.40637v1', transport=transport, max_bytes=limit)


def test_unavailable_publisher_preserves_reason_without_attempting_paid_reading(store):
    service = fetch(store, lambda _: httpx.Response(404))
    result = service(arxiv(), request())
    assert result['reading_scope']['fulltext_acquisition'] == 'failed'
    assert result['status'] == 'unavailable' and not store.list('fulltext_document')
    with closing(store.connect()) as db:
        assert db.execute('SELECT run_id FROM audit').fetchone() == (request()['request_id'],)


def test_pinned_manifest_is_checked_before_any_fetch(store, monkeypatch):
    paper, req = arxiv(), request()
    expected = store.root/'manual.pdf'
    expected.write_bytes(PDF)
    item = {'paper_version': 'v1', 'project_id': req['project_id'], 'path': str(expected)}
    service = fetch(store, lambda _: pytest.fail('local paper must not be fetched'))
    service.manifest = {req['user_id']: {paper['paper_id']: item}}
    assert service.resolve_version(paper, req) is paper
    for method in (service.resolve_version, service):
        with pytest.raises(PermissionError):
            method(paper, {**req, 'user_id': 'other'})
    with pytest.raises(PermissionError):
        service(paper, {**req, 'project_id': 'other'})
    with pytest.raises(PermissionError):
        service({**paper, 'paper_version': 'v2'}, req)
    monkeypatch.setattr(reader, 'analyze', lambda *args, **kw: kw)
    assert service(paper, req)['path'] == expected


def test_original_vor_doi_redirect_then_pinned_document(store):
    paper, req = doi_paper('10.3390/s23010007'), request()
    article = 'https://www.mdpi.com/1424-8220/23/1/7'
    responses = {
        paper['original_links'][0]: httpx.Response(302, headers={'location': article}),
        article: httpx.Response(200, headers={'content-type': 'text/html'},
            text=f'<meta name="citation_doi" content="{paper["doi"]}"><meta name="citation_title" content="{paper["title"]}">'),
        article+'/notes': httpx.Response(200, headers={'content-type': 'text/html'},
            text=f'<tr><td>Version of Record</td><td>2023-01-02 11:00 UTC</td><td><a href="{article}/pdf-vor">VOR</a></td></tr>'),
        article+'/pdf-vor': httpx.Response(200, content=PDF)}
    service = fetch(store, lambda req: responses.pop(str(req.url)), repositories=True)
    final = service.resolve_version(paper, req)
    assert final['paper_version'] == 'mdpi:original-vor:2023-01-02T11:00:00+00:00'
    assert reader.official_fulltext(store, final, req, transport=service.fulltext_transport).read_bytes() == PDF
    assert not responses


@pytest.mark.parametrize('bad_metadata', [False, True])
def test_aircc_requires_crossref_identity_and_real_pdf_front_page(store, bad_metadata):
    paper, req = doi_paper('10.5121/csit.2025.150123', 'CSIT'), request()
    url = 'https://aircconline.com/csit/papers/vol15/csit150123.pdf'
    data = front_page(paper['doi'])

    def respond(r):
        if r.url.host == 'api.crossref.org':
            message = None if bad_metadata else {'DOI': paper['doi'], 'resource': {'primary': {'URL': url}}}
            return httpx.Response(200, json={'message': message})
        assert r.url == url and not bad_metadata
        return httpx.Response(200, content=data)

    service = fetch(store, respond)
    if bad_metadata:
        with pytest.raises(ValueError, match='Crossref'):
            service.resolve_version(paper, req)
        return
    resolved = service.resolve_version(paper, req)
    assert reader.official_fulltext(store, resolved, req, cached_only=True).read_bytes() == data
    with pytest.raises(ValueError, match='identity mismatch'):
        reader.verify_pdf_front_page(data, {**paper, 'doi': paper['doi'][:-1]})


@pytest.mark.parametrize('wrong_checksum', [False, True])
def test_pmc_after_publisher_failure_checks_repository_and_cached_bytes(store, wrong_checksum):
    paper, req = doi_paper('10.3390/s23010007'), request()
    checksum = md5(PDF, usedforsecurity=False).hexdigest()
    metadata = {'pmcid': 'PMC123', 'version': 2, 'title': paper['title'], 'doi': paper['doi'],
                'is_pmc_openaccess': True, 'is_manuscript': False, 'is_historical_ocr': False,
                'is_retracted': False, 'license_code': 'CC BY',
                'pdf_url': 's3://pmc-oa-opendata/PMC123.2/PMC123.2.pdf?md5='+checksum}

    def respond(r):
        if r.url.host == 'doi.org':
            return httpx.Response(503)
        if r.url.host == 'pmc.ncbi.nlm.nih.gov':
            record = {'doi': paper['doi'], 'pmcid': 'PMC123',
                      'versions': [{'doi': paper['doi'], 'pmcid': 'PMC123.2', 'current': True}]}
            return httpx.Response(200, json={'status': 'ok', 'records': [record]})
        if r.url == BUCKET+'/PMC123.2/PMC123.2.json':
            return httpx.Response(200, json=metadata)
        if r.url == BUCKET+'/PMC123.2/PMC123.2.pdf':
            return httpx.Response(200, content=PDF.replace(b'version', b'changed') if wrong_checksum else PDF)
        return httpx.Response(503)

    service = fetch(store, respond, repositories=True)
    if wrong_checksum:
        with pytest.raises(httpx.HTTPStatusError):
            service.resolve_version(paper, req)
        assert not store.list('fulltext_document')
        return
    resolved = service.resolve_version(paper, req)
    assert resolved['paper_version'].startswith('pmc-pdf-sha256:')
    path = reader.official_fulltext(store, resolved, req, cached_only=True)
    path.write_bytes(PDF.replace(b'version', b'changed'))
    with pytest.raises(ValueError, match='content version mismatch'):
        reader.official_fulltext(store, resolved, req, cached_only=True)
    with pytest.raises(ValueError, match='content version mismatch'):
        reader.official_fulltext(store, resolved, {**req, 'project_id': 'other'},
            transport=httpx.MockTransport(lambda _: httpx.Response(200, content=path.read_bytes())))


def test_publisher_forbidden_falls_back_to_verified_sensors_asset(store, monkeypatch):
    paper, req = doi_paper('10.3390/s23010007'), request()
    landing, pdf = reader.mdpi_sensors_urls(paper)
    data = front_page(paper['doi'])
    responses = {paper['original_links'][0]: httpx.Response(403), pdf: httpx.Response(200, content=data)}
    for provider in ('pmc', 'openalex', 'dnb', 'openaire'):
        monkeypatch.setattr(reader, f'resolve_{provider}_version', lambda *a, **kw: paper)
    service = fetch(store, lambda req: responses.pop(str(req.url)), repositories=True)
    final = service.resolve_version(paper, req)
    assert not responses and reader.acquired_proceedings_pdf_url(final) == pdf
    assert reader.official_fulltext(store, final, req, cached_only=True).read_bytes() == data
    assert reader.acquired_proceedings_pdf_url({**final, 'venue': 'Other'}) is None

    # The newest interrupted run can contain only a stub. It must not hide a verified earlier run.
    current = {**paper, 'fulltext_links': [pdf]}
    scope = {key: req[key] for key in ('user_id', 'project_id', 'direction_id')}

    def checkpoint(key, stamp, candidates):
        store.put('recommendation_event', key, {**scope, 'created_at': stamp, 'discovery': {'candidates': candidates}})

    checkpoint('older', '2026-11-01T00:00:00Z', [final])
    checkpoint('newer', '2026-11-02T00:00:00Z', [
        {**final, 'paper_id': 'different'}, {**final, 'title': 'wrong'}, paper,
        {**final, 'sources': []}, {**final, 'sources': [{**final['sources'][0], 'fulltext_links': ['other']}]},
        {'paper_id': paper['paper_id']},
    ])
    assert reader.reuse_publisher_version(store, current, {**req, 'user_id': 'other'}, landing) is None
    assert reader.reuse_publisher_version(store, current, req, landing) == final
    assert reader.reuse_publisher_version(store, paper, req, landing) is None


@pytest.mark.parametrize('kind', ['html', 'wrong_doi', 'wrong_title'])
def test_sensors_refuses_unverified_fulltext(store, kind):
    paper = doi_paper('10.3390/s23010007')
    body = b'<html>retry</html>' if kind == 'html' else front_page(
        '10.3390/s23010008' if kind == 'wrong_doi' else paper['doi'])
    if kind == 'wrong_title':
        paper['title'] = 'Other study'
    transport = httpx.MockTransport(lambda _: httpx.Response(200, content=body))
    with pytest.raises(ValueError):
        reader.resolve_mdpi_sensors_pdf(store, paper, request(), transport=transport)


@pytest.mark.parametrize('status,location', [(200, ''), (302, 'https://other.invalid/article')])
def test_doi_resolution_does_not_read_redirect_bodies_or_follow_untrusted_urls(store, status, location):
    paper = doi_paper('10.3390/s23010007')

    def unexpected_body():
        pytest.fail('redirect body was consumed')
        yield b''

    def respond(req):
        assert str(req.url) == paper['original_links'][0]
        return httpx.Response(status, headers={'location': location}, content=unexpected_body())

    service = fetch(store, respond)
    assert service.resolve_version(paper, request()) == paper
    with pytest.raises(ValueError, match='DOI identity'):
        service.resolve_version({**paper, 'doi': 'different'}, request())


def test_mdpi_article_metadata_stops_at_stream_budget(store):
    def oversized():
        yield b'x' * 2_000_001
        pytest.fail('download continued after crossing metadata budget')

    paper = doi_paper('10.3390/s23010007')
    paper['original_links'].append('https://www.mdpi.com/1424-8220/23/1/7')
    service = fetch(store, lambda _: httpx.Response(200, content=oversized()))
    with pytest.raises(ValueError, match='metadata exceeds'):
        service.resolve_version(paper, request())


def test_publish_race_with_different_contents_cannot_replace_the_winner(store, monkeypatch):
    paper, req = arxiv(), request()
    url = paper['fulltext_links'][0]

    def publish_first(_, path):
        path.write_bytes(PDF)
        raise FileExistsError

    monkeypatch.setattr(reader.os, 'link', publish_first)
    with pytest.raises(ValueError, match='differs from acquired'):
        reader.save_official_pdf(store, paper, req, url, PDF+b'changed')
    assert not store.list('fulltext_document')
    path = reader.save_official_pdf(store, paper, req, url, PDF)
    assert path.read_bytes() == PDF
    receipt, = store.list('fulltext_document')
    store.put('fulltext_document', path.stem, {**receipt, 'project_id': 'other'})
    with pytest.raises(ValueError, match='identity mismatch'):
        reader.save_official_pdf(store, paper, req, url, PDF)
