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
    fallback_after_failure,
    original_page_record,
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
                                     b'{"results":[],"other":NaN}'])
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
    altered = verified.model_copy(deep=True)
    altered.sources[-1]['updated_at'] = '2025-01-15T14:00:00+00:00'
    assert verified_mdpi_pdf_url(altered) is None
    for invalid in (notes.replace(doi, '10.3390/other'), notes.replace('pdf-vor', 'pdf'), notes+notes,
                    notes.replace('15 January', '17 January')):
        pages[url+'/notes'] = invalid
        assert resolver(paper, req) is paper and resolver.audit[-1]['status'] == 'unresolved'
