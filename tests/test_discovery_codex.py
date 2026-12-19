import json
from contextlib import closing

import pytest
from recommendation_samples import request

from neuroei.discovery import discover
from neuroei.discovery_codex import CodexSourceRecovery, Lead, Leads
from neuroei.discovery_sources import DiscoverySources
from neuroei.llm import ModelFailure
from neuroei.models import PaperRecord, SourceResult
from neuroei.store import Store


def test_codex_rechecks_identifiers_and_only_runs_for_source_failure(tmp_path, monkeypatch):
    doi = '10.1038/s41586-025-08744-2'
    paper = PaperRecord(paper_id='doi:'+doi, version='metadata', title='Control with world models',
                        abstract='World models support control.', published='2025-04-02',
                        doi=doi, sources=['crossref:Nature'], url='https://doi.org/'+doi)
    calls = []

    class Sources(DiscoverySources):
        failed = False

        def collect(self, source, query, since, until):
            return SourceResult(source=source, query=query, since=since, until=until,
                                status='failed' if self.failed else 'empty')

        def resolve(self, kind, value):
            assert kind == 'doi'
            return [paper]

    def search(*_):
        calls.append(True)
        return Leads(leads=[
            Lead(gap=0, url='https://example.org/paper', title='Unchecked title', doi='10.1/invalid', arxiv_id=None),
            Lead(gap=0, url=paper.url, title='Wrong model title', doi=doi, arxiv_id=None),
        ])

    req = {**request(), 'queries': ['control world models']}
    with closing(Store(tmp_path)) as store, closing(Sources()) as sources:
        fallback = CodexSourceRecovery(store, 'fixture', backend='sol-high', runner=None)
        monkeypatch.setattr(fallback.client, 'structured', search)
        discover(req, sources, source_names=('journal:Nature',), source_recovery=fallback)
        assert not calls
        sources.failed = True
        result = discover(req, sources, source_names=('journal:Nature',), source_recovery=fallback)
        wire = result.model_dump(mode='json')
        assert calls == [True]
        assert [candidate.title for candidate in result.candidates] == [paper.title]
        assert [x['verification'] for x in wire['source_runs'][-1]['search_lanes']] == [
            'lead_only', 'verified_metadata']


def test_blocked_wechat_headline_is_matched_only_to_verified_publisher_and_body(tmp_path, monkeypatch):
    title = '机械臂操作研讨会'
    original = 'https://mp.weixin.qq.com/s/abcdefghijklmnop'
    official = 'https://hub.baai.ac.cn/view/1234'

    class Sources(DiscoverySources):
        def official_html(self, url, byte_limit):
            assert url == official
            return (f'<title>{title} - 智源社区</title><span class="author-label-text">智源研究院 2026-12-06</span>'
                    f'<div class="article-source"><a href="{original}">微信</a></div>'
                    '<div class="post-content"><p>' + '报道正文。' * 60 + '</p></div>')

    def search(payload, *_):
        assert json.loads(payload)[0]['blocked_articles'] == [{'url': original, 'title': title}]
        return Leads(leads=[Lead(gap=0, url=official, title='模型返回的标题', doi=None, arxiv_id=None),
                            Lead(gap=0, url='https://unrelated.example/view/1234', title=title, doi=None, arxiv_id=None)])

    with closing(Store(tmp_path)) as store, closing(Sources()) as sources:
        fallback = CodexSourceRecovery(store, 'wechat-fixture', backend='sol-high', runner=None)
        monkeypatch.setattr(fallback.client, 'structured', search)
        req = {**request(), 'queries': ['机械臂']}
        gaps = [{'source': 'wechat:智源研究院', 'query': {'terms': ['机械臂']},
                 'count': 0, 'error': 'wechat_access_challenge', 'blocked_articles': [{'url': original, 'title': title}]}]
        _, originals, run = fallback.recover(req, gaps, sources, should_stop=lambda: False)
        assert not originals and run['count'] == 1
        verified, lead = run['search_lanes']
        assert (verified['verification'], verified['title'], verified['wechat_url']) == ('wechat_republished', title, original)
        assert lead['verification'] == 'lead_only'



@pytest.fixture
def recovery(tmp_path, monkeypatch):
    with (closing(Store(tmp_path)) as store, closing(DiscoverySources()) as sources,
          closing(CodexSourceRecovery(store, 'gap', backend='sol-high', runner=None)) as fallback):
        def run(scopes, leads, stop=False):
            wire = {**request(), 'queries': ['robot control']}
            gaps = [{'source': source, 'query': 'robot control', 'count': 0} for source in scopes]

            def reply(payload, schema, system):
                assert not stop and schema is Leads
                assert 'one live web search pass' in system
                assert ('official_article_host' in system) == any(s.startswith('wechat:') for s in scopes[:4])
                assert [x['source'] for x in json.loads(payload)] == list(dict.fromkeys(scopes))[:4]
                if isinstance(leads, Exception):
                    raise leads
                return Leads(leads=leads)
            monkeypatch.setattr(fallback.client, 'structured', reply)
            return fallback.recover(wire, gaps, sources, should_stop=lambda: stop)

        yield run, sources, fallback


def lead(gap, url, *, arxiv=None, doi=None):
    return Lead(gap=gap, url=url, title='Unverified', doi=doi, arxiv_id=arxiv)


@pytest.mark.parametrize('version', ['v1', 'v2'])
def test_arxiv_recovery_never_substitutes_resolved_version(recovery, monkeypatch, version):
    run, sources, _ = recovery
    pid = '2610.12345'
    url = 'https://arxiv.org/abs/' + pid + 'v2'
    paper = PaperRecord(paper_id='arxiv:'+pid, version=version, title='Correct title',
                        published='2026-10-01', sources=['arxiv'], url=url)
    calls = []
    def resolve(kind, value):
        calls.append((kind, value))
        return [paper]
    monkeypatch.setattr(sources, 'resolve', resolve)
    papers, _, audit = run(['arxiv'], [
        lead(0, url, arxiv=pid+'v2'), lead(0, url+'#duplicate', arxiv=pid+'v2'),
        lead(0, 'https://arxiv.org:bad/abs/xyz', arxiv=pid),
        lead(-1, url, arxiv=pid), lead(0, 'http://arxiv.org/abs/'+pid, arxiv=pid)])
    assert calls == [('arxiv', pid+'v2')]
    assert [p.title for p in papers] == (['Correct title'] if version == 'v2' else [])
    assert len(audit['search_lanes']) == 1 and audit['count'] == int(version == 'v2')


@pytest.mark.parametrize(('scope', 'venue', 'valid'), [
    ('custom-journal:a', 'Example Reports', True), ('custom-journal:a', 'Other', False),
    ('crossref', 'Other', True), ('journal:Unknown', 'Example Reports', False),
    ('unknown', 'Example Reports', False),
])
def test_recovery_uses_verified_venue_and_never_trusts_the_query_label(recovery, monkeypatch, scope, venue, valid):
    run, sources, _ = recovery
    doi = '10.1234/fixture'
    url = 'https://doi.org/' + doi
    sources.configure_custom_venues([{'kind': 'journal', 'id': 'a', 'name': 'Example Reports'}])
    paper = PaperRecord(paper_id='doi:'+doi, version='metadata', title='Original', published='2026-10-02',
                        doi=doi, sources=['openalex:'+venue], url=url)

    def resolve(kind, value):
        if value != doi:
            raise OSError('unavailable')
        return [paper]
    monkeypatch.setattr(sources, 'resolve', resolve)
    papers, _, audit = run([scope], [lead(0, url+'x', doi=doi+'x'), lead(0, url, doi=doi)])
    assert bool(papers) is valid and audit['count'] == int(valid)


def test_recovery_respects_official_edition_and_uses_verifiable_detail_only(recovery, monkeypatch):
    run, sources, _ = recovery
    root = 'https://proceedings.mlr.press/v267/'
    good = root+'example.html'
    neurips = 'https://proceedings.neurips.cc/paper_files/paper/2025/hash/fail-Abstract.html'
    calls = []
    def html(url, limit):
        calls.append(url)
        assert limit == 1_000_000
        if url == neurips:
            raise OSError('offline')
        return '<meta name="citation_title" content="Verified"><meta name="citation_pdf_url" content="example.pdf">'
    monkeypatch.setattr(sources, 'official_html', html)
    papers, _, audit = run(['pmlr:267', 'neurips:2025', 'official-rss:99'],
                           [lead(0, root+'../v235/other.html'), lead(0, good),
                            lead(1, neurips), lead(1, good), lead(2, good)])
    assert calls == [good, neurips] and audit['count'] == 1
    assert papers[0].title == 'Verified'
    assert sources.official_evidence[good]['pdf_urls'] == sources.fulltext_candidates[good] == [root+'example.pdf']


def test_wechat_recovery_separates_publisher_headline_from_verified_article(recovery, monkeypatch):
    run, sources, _ = recovery
    prefix = 'https://cfcs.pku.edu.cn/news/'
    share = 'https://mp.weixin.qq.com/s/example1'
    original_calls = []
    def fetch(url):
        original_calls.append(url)
        return {'title': 'Robot control', 'content': '作者：Fixture\n# Robot control\narXiv:2610.12345'}
    def html(url, _):
        if url.endswith('empty.htm'):
            return '<html></html>'
        if url.endswith('failed.htm'):
            raise OSError('unavailable')
        return '<title>Robot control -- example</title>'
    monkeypatch.setattr('neuroei.discovery_codex.direct_wechat_page', fetch)
    monkeypatch.setattr(sources, 'official_html', html)
    _, articles, audit = run(['wechat:Fixture', 'wechat:北京大学前沿计算研究中心'], [
        lead(0, share+'?tracking=a'), lead(0, share), lead(1, prefix+'empty.htm'),
        lead(1, prefix+'failed.htm'), lead(1, prefix+'123.htm'), lead(1, 'https://other.example/article')])
    assert original_calls == [share] and [a['url'] for a in articles] == [share]
    assert audit['count'] == 2
    assert [r['title'] for r in audit['search_lanes'] if r['verification'] == 'institution_page'] == ['Robot control']


def test_search_failure_cancellation_and_budget_are_not_successful_empty_queries(recovery, monkeypatch):
    run, _, fallback = recovery
    failed = run(['arxiv'], ModelFailure('private', reason='model_timeout'))[2]
    assert failed['status'] == 'failed' and failed['error'] == 'model_timeout'
    assert run(['arxiv'], [], stop=True)[2]['error'] == 'canceled_by_user'
    monkeypatch.setattr(fallback.client, 'remaining', lambda: 0)
    assert run(['arxiv'], [])[2]['error'] == 'web_recovery_budget'
