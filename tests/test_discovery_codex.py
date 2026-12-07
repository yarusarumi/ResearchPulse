from contextlib import closing
import json

from neuroei.discovery import discover
from neuroei.discovery_codex import CodexSourceRecovery, Lead, Leads
from neuroei.discovery_sources import DiscoverySources
from neuroei.models import PaperRecord, SourceResult
from neuroei.store import Store
from test_recommendation_events import request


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
