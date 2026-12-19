"""Public metadata replay. No model, network, personal library or credentials required."""
from contextlib import closing

import httpx
import pytest

from neuroei.discovery import candidate, in_window
from neuroei.discovery_sources import DiscoverySources
from neuroei.literature_preferences import JMLR, load, update
from neuroei.literature_source_verification import verify_source
from neuroei.store import Store

SCIENCE = {'id': 'https://openalex.org/S3880285', 'display_name': 'Science',
           'type': 'journal', 'issn': ['0036-8075', '1095-9203']}
WORK = {'id': 'https://openalex.org/W123', 'doi': 'https://doi.org/10.1234/Example',
        'title': 'Robot learning', 'authorships': [{'author': {'display_name': 'Example Author'}}],
        'abstract_inverted_index': {'control': [1], 'Robot': [0]}, 'publication_date': '2025-11-12',
        'primary_location': {'source': SCIENCE}}
WINDOW = ('2025-01-01', '2025-12-31')


def index(*rows):
    return httpx.Response(200, json={'meta': {'count': len(rows)}, 'results': rows})


def install(monkeypatch, handler):
    def adapter(**options):
        return DiscoverySources(transport=httpx.MockTransport(handler), **options)

    monkeypatch.setattr('neuroei.literature_source_verification.DiscoverySources', adapter)
    return adapter


@pytest.mark.parametrize(('kind', 'name', 'origin', 'selector'), [
    ('journal', 'SCIENCE', SCIENCE, 'issn:0036-8075'),
    ('journal', 'Unlisted', dict(SCIENCE, display_name='Unlisted', issn=['1234-5679']), 'issn:1234-5679'),
    ('journal', 'BIORXIV', {'type': 'repository', 'id': 'https://openalex.org/S4306402567'}, 'id:S4306402567'),
    ('conference', 'ICRA', {'type': 'conference', 'id': 'https://openalex.org/S4210217939',
                            'display_name': 'IEEE International Conference on Robotics and Automation'}, 'id:S4210217939'),
])
def test_outage_add_recheck_and_query_use_the_verified_index(tmp_path, monkeypatch, kind, name, origin, selector):
    calls = []

    def reply(req):
        calls.append(req.url.host)
        if req.url.host == 'api.crossref.org':
            raise httpx.ConnectError('Offline')
        assert req.url.host == 'api.openalex.org'
        if req.url.path == '/sources':
            return index(origin, dict(origin, display_name='Unlisted Letters'))
        if 'search' in req.url.params:
            assert req.url.params['search'] == 'robot' and selector in req.url.params['filter']
        record = dict(WORK, primary_location={'source': origin})
        wrong = dict(origin, id='https://openalex.org/S3005729997', display_name='Science Advances')
        return index(dict(record, primary_location={'source': wrong}, doi='10.1234/other'),
                     dict(record, is_retracted=True, doi='10.1234/retracted'), record, record)

    factory = install(monkeypatch, reply)
    with closing(Store(tmp_path)) as store, closing(factory()) as adapter:
        row, = update(store, 'u', {'kind': kind, 'name': name}, verify=verify_source)['sources']
        assert row['verification']['provider'] == 'OpenAlex'
        calls.clear()
        update(store, 'u', {'verify_source_id': row['id']}, verify=verify_source)
        adapter.configure_custom_venues(load(store, 'u')['sources'])
        lane, = adapter.custom_venues
        result = adapter.collect(lane, 'robot', *WINDOW)
        assert calls == ['api.openalex.org'] * 2
        paper, = result.papers
        assert paper.paper_id == 'doi:10.1234/example' and paper.abstract == 'Robot control'
        assert paper.is_preprint == (name == 'BIORXIV') and lane in paper.sources
        assert candidate([paper]).date_basis == 'openalex_publication_date_day_precision'


@pytest.mark.parametrize('preprint', [True, False])
def test_europe_pmc_rechecks_identity_and_date_after_two_outages(tmp_path, monkeypatch, preprint):
    name = 'medRxiv' if preprint else 'Science'

    def reply(req):
        if req.url.host != 'www.ebi.ac.uk':
            return httpx.Response(429)
        assert ('PUBLISHER:"medRxiv"' if preprint else 'ISSN:0036-8075') in req.url.params['query']
        record = {'title': 'Control', 'doi': '10.1234/valid', 'firstPublicationDate': '2025-08-02',
                  'authorList': {'author': [{'fullName': 'Example'}]}, 'source': 'PPR' if preprint else 'MED',
                  'bookOrReportDetails': {'publisher': 'medRxiv'}, 'journalInfo': {'journal': {'issn': '0036-8075'}}}
        wrong = dict(record, doi='10.1234/other', bookOrReportDetails={'publisher': 'bioRxiv'}, journalInfo={})
        rows = [wrong, dict(record, doi='10.1234/future', firstPublicationDate='2099-07-05'), record]
        return httpx.Response(200, json={'hitCount': len(rows), 'resultList': {'result': rows}})

    factory = install(monkeypatch, reply)
    with closing(Store(tmp_path)) as store, closing(factory()) as adapter:
        row, = update(store, 'u', {'kind': 'journal', 'name': name}, verify=verify_source)['sources']
        assert row['verification']['provider'] == 'Europe PMC'
        adapter.configure_custom_venues([row])
        paper, = adapter.collect(next(iter(adapter.custom_venues)), 'robot', *WINDOW).papers
        assert paper.doi == '10.1234/valid' and paper.is_preprint == preprint
        assert len(adapter.request_log) == 1


def test_jmlr_uses_one_official_feed_and_never_invents_a_publication_day(tmp_path, monkeypatch):
    calls = []

    def reply(req):
        calls.append(str(req.url))
        assert str(req.url) == 'https://www.jmlr.org/jmlr.xml'
        data = """<rss><channel><title>JMLR</title>
          <item><title>Wrong link</title><link>https://other.example/papers/v26/abc.html</link>
          <author>Other</author><pubDate>2025</pubDate></item>
          <item><title>Robot learning</title><link>http://jmlr.org/papers/v26/25-1234.html</link>
          <author>A, B</author><pubDate>2025</pubDate><description>Control</description></item></channel></rss>"""
        return httpx.Response(200, text=data, headers={'Content-Type': 'application/xml'})

    factory = install(monkeypatch, reply)
    with closing(Store(tmp_path)) as store, closing(factory()) as adapter:
        row, = update(store, 'u', {'kind': 'journal', 'name': 'jmlr'}, verify=verify_source)['sources']
        assert row['name'] == JMLR and row['verification']['provider'] == 'JMLR'
        adapter.configure_custom_venues([row])
        lane, = adapter.custom_venues
        paper, = adapter.collect(lane, 'robot', *WINDOW).papers
        assert not adapter.collect(lane, 'biology', *WINDOW).papers
        assert len(calls) == 2 and paper.authors == ['A', 'B']
        assert paper.url == 'https://jmlr.org/papers/v26/25-1234.html'
        assert in_window(candidate([paper]), WINDOW, None) == (False, 'publication_date_unverified')


def test_crossref_bad_records_and_incomplete_dates_do_not_hide_alternatives():
    article = {'title': ['Robot learning'], 'type': 'journal-article', 'container-title': ['Science'],
               'ISSN': ['0036-8075'], 'DOI': '10.1234/crossref'}

    def reply(req):
        if req.url.host == 'api.crossref.org':
            return httpx.Response(200, json={'message': {'items': [None, article], 'total-results': 2}})
        return index(WORK)

    with closing(DiscoverySources(transport=httpx.MockTransport(reply))) as adapter:
        adapter.configure_custom_venues([{'id': 's', 'name': 'Science', 'identifier': '0036-8075', 'kind': 'journal'}])
        result = adapter.collect('custom-journal:s', 'robot', *WINDOW)
        assert result.papers[0].doi == '10.1234/example' and adapter.lane_runs[0]['count'] == 1
        assert not adapter.source_errors
        article['published'] = {'date-parts': [[2025, 11, 12]]}
        result = adapter.collect('custom-journal:s', 'robot', *WINDOW)
        assert result.papers[0].doi == '10.1234/crossref' and len(adapter.lane_runs) == 1


def test_general_discovery_and_doi_recovery_never_accept_a_different_doi():
    def reply(req):
        if req.url.host == 'api.crossref.org':
            return httpx.Response(503)
        if req.url.path == '/works':
            return index(None, WORK)
        return httpx.Response(200, json=WORK)

    with closing(DiscoverySources(transport=httpx.MockTransport(reply))) as adapter:
        result = adapter.collect('crossref', 'robot', *WINDOW)
        assert result.status == 'partial' and result.papers[0].sources == ['openalex:Science']
        assert [r['provider'] for r in adapter.lane_runs] == ['Crossref', 'OpenAlex']
        assert adapter.resolve('doi', '10.1234/example')[0].doi == '10.1234/example'
        with pytest.raises(ValueError, match='DOI mismatch'):
            adapter.resolve('doi', '10.1234/wrong')


def test_all_providers_down_does_not_save_an_unverified_source(tmp_path, monkeypatch):
    install(monkeypatch, lambda req: httpx.Response(503))
    with closing(Store(tmp_path)) as store:
        with pytest.raises(ValueError, match='Crossref、OpenAlex、Europe PMC'):
            update(store, 'u', {'kind': 'journal', 'name': 'Science'}, verify=verify_source)
        assert load(store, 'u')['sources'] == []


def test_fallback_does_not_send_unsupported_terms_to_another_index():
    def unexpected(req):
        pytest.fail(f'Unexpected public request to {req.url.host}')

    with closing(DiscoverySources(transport=httpx.MockTransport(unexpected))) as adapter:
        adapter.configure_custom_venues([{'id': 's', 'name': 'Science', 'identifier': '0036-8075', 'kind': 'journal'}])
        for lane in ('custom-journal:s', 'crossref'):
            assert adapter.collect(lane, '私人项目', *WINDOW).error == 'UnsupportedSearchQuery'


def test_offline_host_is_not_retried_for_every_keyword_and_recovers_after_cooldown(monkeypatch):
    clock, attempts = 100, []

    def reply(req):
        if req.url.host == 'api.crossref.org':
            attempts.append(req.url.path)
            raise httpx.ConnectTimeout('offline')
        return index(WORK)

    with closing(DiscoverySources(transport=httpx.MockTransport(reply))) as adapter:
        monkeypatch.setattr('neuroei.discovery_sources.time.monotonic', lambda: clock)
        for term in ('robot', 'learning'):
            assert adapter.collect('crossref', term, *WINDOW).papers
        assert attempts == ['/works']
        clock += 31
        assert adapter.collect('crossref', 'control', *WINDOW).papers
        assert attempts == ['/works', '/works']


@pytest.mark.parametrize(('code', 'retry_after', 'seconds'), [
    (429, '3', 3), (429, '600', 600), (503, 'Thu, 01 Jan 1970 00:17:20 GMT', 40),
    (429, 'not a date', 300), (503, '-1', 30),
])
def test_metadata_respects_retry_after_without_sleep(monkeypatch, code, retry_after, seconds):
    clock, attempts = 100, []

    def reply(req):
        if req.url.host == 'api.crossref.org':
            raise httpx.ConnectTimeout('offline')
        attempts.append(req.url.params['search'])
        return index(WORK) if len(attempts) > 1 else httpx.Response(code, headers={'Retry-After': retry_after})

    with closing(DiscoverySources(transport=httpx.MockTransport(reply))) as adapter:
        monkeypatch.setattr('neuroei.discovery_sources.time.monotonic', lambda: clock)
        monkeypatch.setattr('neuroei.discovery_sources.time.time', lambda: 1000)
        failure = adapter.collect('crossref', 'robot', *WINDOW)
        assert f'OpenAlex:HTTP {code}' in failure.error
        clock += seconds-1
        blocked = adapter.collect('crossref', 'policy', *WINDOW)
        assert blocked.status == 'failed' and 'OpenAlex:IndexCooldown' in blocked.error
        assert attempts == ['robot']
        clock += 1
        assert adapter.collect('crossref', 'control', *WINDOW).papers[0].doi == '10.1234/example'
        assert attempts == ['robot', 'control']
