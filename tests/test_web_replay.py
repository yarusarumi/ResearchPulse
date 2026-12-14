"""Replay the paid search and original-document boundary without an external request."""
import json
from contextlib import closing
from datetime import UTC, datetime
from types import SimpleNamespace

import httpx
import pytest

from neuroei.discovery import candidate
from neuroei.discovery_publisher_version import MdpiOriginalVorResolver, verified_mdpi_pdf_url
from neuroei.discovery_web import (
    UNIT_USD,
    DeepSeekWeb,
    WebBudgetExceeded,
    canonical_page,
    fallback_after_failure,
    original_page_record,
    paper_page_url,
)
from neuroei.models import PaperRecord, SourceResult

ARXIV = 'https://arxiv.org/abs/2610.12345v2'
NATURE = 'https://www.nature.com/articles/s41586-026-12345-1'


def run(source, status='failed'):
    return SourceResult(source=source, status=status, query='robot control',
                        since='2026-10-01', until='2026-11-01')


def test_scoped_recovery_filters_mirrors_and_wrong_sites_before_spending_fetch_budget():
    events = []

    def reply(req):
        body = json.loads(req.content)
        if req.url.path.endswith('/search'):
            assert body == {'query': 'robot control site:arxiv.org', 'count': 10, 'need_content': False}
            urls = [NATURE, 'https://arxiv.org/pdf/2610.12345v2.pdf', ARXIV]
            return httpx.Response(200, json={'results': [{'url': url, 'summary': 'not evidence'} for url in urls]})
        assert body == {'url': ARXIV}
        text = ('arXiv:2610.12345v2\nSubmitted on 8 Oct 2026, last revised 12 Oct 2026\n'
                'Abstract: Robot control study.\nSubjects: Robotics\n### References\nDOI: 10.1234/cited')
        return httpx.Response(200, json={'title': '[2610.12345v2] Robot control', 'content': text})

    with closing(DeepSeekWeb('fixture', enabled=True, source_scoped=True, transport=httpx.MockTransport(reply),
                             audit_callback=events.append, search_limit=1, fetch_limit=1)) as web:
        first = fallback_after_failure(run('arxiv'), web, max_fetches=1)
        assert first['candidate_pages'] == 1 and first['status'] == 'completed'
        record = original_page_record(first['documents'][0])
        assert (record.paper_id, record.version, record.doi) == ('arxiv:2610.12345', 'v2', None)
        assert record.abstract == 'Robot control study.' and record.updated == '2026-10-12'
        first['documents'].clear()
        replay = fallback_after_failure(run('arxiv', 'partial'), web, partial_failure=True, max_fetches=1)
        assert replay['documents'][0]['url'] == ARXIV
        assert [event['phase'] for event in events] == ['before', 'after'] * 2
        assert replay['audit']['reserved_upper_cost_usd'] == 2 * UNIT_USD
        with pytest.raises(WebBudgetExceeded):
            web.search('more requests')


def test_no_paid_recovery_for_healthy_empty_or_unmapped_custom_source():
    with closing(DeepSeekWeb('fixture', enabled=True, source_scoped=True,
                             transport=httpx.MockTransport(lambda req: pytest.fail('unexpected paid call')))) as web:
        for primary in (run('arxiv', 'empty'), run('custom-journal:unmapped')):
            assert fallback_after_failure(primary, web)['status'] == 'skipped'
        web.should_stop = lambda: True
        canceled = web.collect('robot control')
        assert 'canceled_by_user' in canceled['warnings'] and not web.audit


@pytest.mark.parametrize('limits', [{'search_limit': True}, {'fetch_limit': 1.5}, {'max_usd': True}])
def test_invalid_web_reservations_are_rejected(limits):
    with pytest.raises(ValueError), closing(DeepSeekWeb('fixture', enabled=True, **limits)):
        pass


@pytest.mark.parametrize('payload', [b'{"results":[],"results":[]}', b'{"results":[{"url":null}]}',
                                     b'{"results":[],"other":NaN}', b'{"results":[],"other":1e400}',
                                     b'{"results":null}', pytest.param(b'x'*2_000_001, id='over-limit'),
                                     json.dumps({'results': [{'url': ARXIV}]*11}).encode()])
def test_unusable_response_is_a_failed_attempt_not_a_negative_search(payload):
    def reply(req):
        return httpx.Response(200, content=payload)

    with closing(DeepSeekWeb('fixture', enabled=True, max_usd=UNIT_USD, transport=httpx.MockTransport(reply))) as web:
        result = web.collect('robot control')
        assert result['status'] == 'failed' and result['warnings'] == ['search_failed:ValueError']
        assert web.collect('second')['warnings'] == ['budget_insufficient']
        entry, = web.audit
        assert entry['billable_success'] is None and entry['status'] == 'failed'


def test_original_page_must_confirm_the_same_paper_and_version_not_a_cited_doi():
    doc = {'status': 'completed', 'title': 'Control', 'content': '# Control\nDOI: 10.1038/s41586-026-12345-1\n'
           '## Abstract\nA new control method.', 'url': NATURE}
    assert original_page_record(doc).abstract == 'A new control method.'
    cited = dict(doc, content='# Control\n## Abstract\nA new control method.\n### References\nDOI: 10.1038/s41586-026-12345-1')
    assert original_page_record(cited) is None
    for title in ('[2610.12346v2] Control', '[2610.12345v3] Control'):
        assert original_page_record(dict(doc, title=title, url=ARXIV)) is None


def test_original_vor_requires_consistent_identity_time_and_version_link():
    url, doi = 'https://www.mdpi.com/1234-5678/1/2/3', '10.3390/fixture'
    paper = candidate([PaperRecord(paper_id='doi:'+doi, title='Motor control', version='metadata',
                                  sources=['crossref:Journal'], url=url, doi=doi, published='2026-01-15')])
    req = SimpleNamespace(request_id='request', user_id='owner', as_of=datetime(2026, 1, 16, tzinfo=UTC))
    article = f'<meta name="citation_doi" content="{doi}"><meta name="citation_title" content="Motor control">'
    notes = (article+'<tr><td>Version of Record</td><td>15 January 2026 15:00 CET</td>'
             f'<td><a href="{url}/pdf-vor">PDF</a></td></tr>')
    pages = {url: article, url+'/notes': notes}

    def fetch(target):
        return httpx.Response(200, request=httpx.Request('GET', target),
                              text=pages[target], headers={'content-type': 'text/html'})

    resolver = MdpiOriginalVorResolver(fetch, article_urls={doi: url})
    verified = resolver(paper, req)
    assert verified.paper_version == 'mdpi:original-vor:2026-01-15T14:00:00+00:00'
    assert verified_mdpi_pdf_url(verified) == url+'/pdf-vor'
    assert resolver(verified, req) is verified and resolver.audit[-1]['http_runs'] == []
    for field, value in [('title', 'Other'), ('row_cells', None), ('row_cells', ['Updated'])]:
        altered = verified.model_copy(deep=True)
        altered.sources[-1]['evidence'][field] = value
        assert verified_mdpi_pdf_url(altered) is None
    altered = verified.model_copy(deep=True)
    altered.sources[-1]['updated_at'] = '2025-01-15T14:00:00+00:00'
    assert verified_mdpi_pdf_url(altered) is None
    for invalid in (notes.replace(doi, '10.3390/other'), notes.replace('pdf-vor', 'pdf'), notes+notes,
                    notes.replace('15 January', '17 January'), notes.replace('15 January', '32 January'),
                    notes.replace('January', 'Unknown'), notes.replace('CET', '')):
        pages[url+'/notes'] = invalid
        assert resolver(paper, req) is paper and resolver.audit[-1]['status'] == 'unresolved'


@pytest.mark.parametrize(('url', 'allowed'), [
    ('https://openreview.net/forum?id=A_123', True),
    ('https://openreview.net/forum?id=A_123&id=B', False),
    ('https://proceedings.mlr.press/v267/example.html', True),
    ('https://www.mdpi.com/1424-8220/26/1/40', True),
    ('https://www.nature.com/articles/s41586-026-12345-1?query=title', False),
    ('https://arxiv.org:bad/abs/2610.12345', False),
    ('https://mp.weixin.qq.com/s/shortlink', False),
    ('https://user@arxiv.org/abs/2610.12345', False),
])
def test_web_fetch_requires_a_single_known_public_page(url, allowed):
    assert paper_page_url(canonical_page(url)) is allowed


def test_unverified_or_noncanonical_requests_never_consume_web_budget():
    with pytest.raises(ValueError, match='enabled'):
        DeepSeekWeb('fixture')
    with pytest.raises(ValueError, match='site'):
        DeepSeekWeb('fixture', enabled=True, site='unlisted.example')
    share = 'https://mp.weixin.qq.com/s/fixture1'
    def reply(req):
        assert json.loads(req.content) == {'url': share}
        return httpx.Response(200, json={'title': 'Example', 'content': 'Text', 'cost': 0.1})
    with closing(DeepSeekWeb('fixture', enabled=True, transport=httpx.MockTransport(reply))) as web:
        for action, arg in [(web.search, ' '), (web.fetch, 'not a URL'), (web.fetch_pubmed_citation, '1a'),
                            (web.fetch_wechat_article, None), (web.fetch_wechat_article, share + '?tracking=1')]:
            with pytest.raises(ValueError):
                action(arg)
        with pytest.raises(ValueError):
            web.collect('control', max_fetches=6)
        with pytest.raises(ValueError):
            web.collect('control', site='example.invalid')
        assert not web.audit
        assert web.fetch_wechat_article(share)['title'] == 'Example'
        assert web.used == {'search': 0, 'fetch': 1}


@pytest.mark.parametrize(('problem', 'reason'), [
    ('limit', 'budget_insufficient'), ('cancel', 'canceled_by_user'),
    ('invalid', 'fetch_failed:ValueError'), ('empty', 'original_page_not_retrieved'),
])
def test_partial_web_fetch_retains_available_evidence_and_reports_the_gap(problem, reason):
    def reply(req):
        if req.url.path.endswith('/search'):
            return httpx.Response(200, json={'results': [{'url': url} for url in [ARXIV, ARXIV, NATURE]]})
        if json.loads(req.content)['url'] == NATURE:
            assert problem in ('empty', 'invalid')
            return httpx.Response(200, json={'title': 'empty', 'content': '' if problem == 'empty' else None})
        return httpx.Response(200, json={'title': 'Title', 'content': 'Evidence'})
    with closing(DeepSeekWeb('fixture', enabled=True, transport=httpx.MockTransport(reply),
                             fetch_limit=1 if problem == 'limit' else 2)) as web:
        web.should_stop = lambda: problem == 'cancel' and web.used['fetch'] > 0
        result = fallback_after_failure(run('crossref'), web)
        assert result['candidate_pages'] == 2 and result['documents'][0]['url'] == ARXIV
        assert result['status'] == 'partial' and reason in result['warnings']


@pytest.mark.parametrize(('suffix', 'title', 'header', 'expected'), [
    ('', '[2610.12345v1] Control', '', 'v1'),
    ('', 'Control', 'arXiv:2610.12345v2', 'v2'),
    ('v2', 'Control', 'arXiv:2610.12345v1', None),
    ('v2', 'Control', 'arXiv:2610.99999v2', None),
    ('', '[2610.12345v3] Control', 'arXiv:2610.12345v2', None),
    ('v2', '[2610.12345v2]', '', None),
    ('', 'Control', '', 'unversioned'),
])
def test_arxiv_recovery_agrees_across_url_title_and_primary_header(suffix, title, header, expected):
    content = (header + '\nSubmitted on 8 October 2026\nAbstract: See arXiv:2610.12345v7 for earlier work.')
    row = original_page_record({'url': ARXIV[:-2] + suffix, 'title': title,
                                'status': 'completed', 'content': content})
    assert (row.version if row else None) == expected
    if row:
        assert row.published == '2026-10-08'
        assert row.updated == (row.published if expected == 'v1' else None)


@pytest.mark.parametrize(('url', 'title'), [
    (NATURE, 'Correction: Study'), (NATURE, 'Study'),
    ('https://www.cell.com/cell/fulltext/S0092-8674(26)12345-6', 'Study'),
    ('https://www.science.org/doi/10.1126/scirobotics.test', 'Study'),
    ('https://www.mdpi.com/1424-8220/26/1/40', 'Study'),
    ('https://www.mdpi.com/1424-8220/26/1/40/notes', 'Study'),
])
def test_wrong_publisher_doi_or_nonarticle_must_not_become_a_candidate(url, title):
    doc = {'url': url, 'status': 'completed', 'title': title, 'content': f'# {title}\nDOI: 10.1234/other'}
    assert original_page_record(doc) is None


@pytest.mark.parametrize('fault,reason', [
    ('unconfigured', 'official_article_not_configured'),
    ('denied', 'official_access_denied'),
    ('exception', 'official_access_denied'),
    ('timeout', 'official_source_failed'),
    ('redirect', 'official_response_url_or_type_unverified'),
    ('mime', 'official_response_url_or_type_unverified'),
    ('identity', 'official_doi_or_title_mismatch'),
])
def test_publisher_failures_keep_original_metadata_and_explain_unresolved_version(fault, reason):
    url, doi = 'https://www.mdpi.com/1234-5678/1/2/3', '10.3390/fixture'
    paper = candidate([PaperRecord(paper_id='doi:'+doi, title='Motor control', version='metadata',
                                  sources=['crossref:Journal'], url=url, doi=doi, published='2026-01-15')])
    req = SimpleNamespace(request_id='request', user_id='owner', as_of=datetime(2026, 1, 16, tzinfo=UTC))
    calls = []

    def fetch(target):
        calls.append(target)
        if fault == 'timeout':
            raise httpx.ReadTimeout('fixture')
        if fault == 'exception':
            httpx.Response(429, request=httpx.Request('GET', target)).raise_for_status()
        effective = target+'/other' if fault == 'redirect' else target
        return httpx.Response(403 if fault == 'denied' else 200, request=httpx.Request('GET', effective),
                              text='challenge', headers={'content-type': 'text/html-fake' if fault == 'mime' else 'text/html'})

    resolver = MdpiOriginalVorResolver(fetch, article_urls={} if fault == 'unconfigured' else {doi: url})
    assert resolver(paper, req) is paper and verified_mdpi_pdf_url(paper) is None
    assert resolver.audit[-1]['reason'] == reason
    assert len(calls) == {'identity': 2, 'unconfigured': 0}.get(fault, 1)
