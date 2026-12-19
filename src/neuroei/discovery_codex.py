"""One bounded Codex web lookup for failed public sources, with independent identity checks."""

import json
import re
import xml.etree.ElementTree as ET
from html import unescape
from urllib.parse import urlsplit

import httpx
from pydantic import Field

from .config import LLMConfig, StrictModel
from .llm import ModelFailure
from .models import now
from .sources import normalize_doi
from .wechat_accounts import WECHAT_ACCOUNTS
from .wechat_discovery import _article, canonical_wechat_article, direct_wechat_page
from .wechat_public_copy import PAGES, verify_public_copy


class Lead(StrictModel):
    gap: int = Field(strict=True)
    url: str = Field(max_length=1000)
    title: str = Field(max_length=300)
    doi: str | None
    arxiv_id: str | None


class Leads(StrictModel):
    leads: list[Lead] = Field(max_length=8)


def _public_url(value):
    try:
        url = urlsplit(value)
        if (url.scheme == 'https' and url.hostname and '.' in url.hostname
                and not url.username and not url.password and url.port is None):
            return url._replace(fragment='').geturl()
    except ValueError:
        pass
    return None


def _scope(source, paper, sources):
    from .discovery_pubmed_exact import IDENTITY, known_dois
    from .literature_preferences import source_label

    if source == 'arxiv':
        return paper.paper_id.startswith('arxiv:')
    if source == 'crossref':
        return paper.paper_id.startswith('doi:')
    if source.startswith('journal:'):
        journal = source.split(':', 1)[1]
        return journal in IDENTITY and paper.doi in known_dois([paper.doi or ''], journal)
    venue = getattr(sources, 'custom_venues', {}).get(source)
    if venue:
        return any(source_label(name.partition(':')[2]) == source_label(venue['name'])
                   for name in paper.sources if name.startswith(('crossref:', 'openalex:')))
    # Conference edition and WeChat publisher identity require their own evidence.
    return False


def _institution_title(url, account, query, sources):
    declared = urlsplit(account['example_url'])
    page = urlsplit(url)
    research = urlsplit(account['research_url'])
    parent = research.path.removesuffix('index.html').rstrip('/') if research.hostname == declared.hostname else ''
    if page.hostname != declared.hostname or not page.path.startswith(parent + '/') or page.path.rstrip('/') == parent:
        return None
    try:
        html = sources.official_html(url, 1_000_000)
    except (httpx.HTTPError, ValueError, RuntimeError, OSError):
        return None
    match = re.search(r'<title\b[^>]*>([^<]+)</title\s*>', html, re.IGNORECASE)
    if not match:
        return None
    title = unescape(match[1]).split('--', 1)[0].strip()
    from .wechat_discovery import _relevance

    return title if _relevance(title, query) else None


def _official_proceedings_record(url, source, sources):
    from .discovery_official_plan import CATALOG
    from .discovery_proceedings import _landing, parse_detail

    entry = next((row for row in CATALOG if row[0] == source), None)
    if not entry:
        return None
    kind, volume = source.split(':', 1)
    index = entry[3] if kind != 'neurips' else entry[3].split('/'+volume, 1)[0]+'/'+volume+'/'
    if not url.startswith(index) or not _landing(url):
        return None
    try:
        paper, pdfs, evidence = parse_detail(sources.official_html(url, 1_000_000), url, kind)
    except (httpx.HTTPError, ValueError, RuntimeError, OSError):
        return None
    sources.official_evidence[url] = evidence
    sources.fulltext_candidates[url] = pdfs
    return paper


class CodexSourceRecovery:
    def __init__(self, store, job_id, *, backend, runner, choice=None):
        from .codex_model_client import CodexModelClient

        self.client = CodexModelClient(LLMConfig(max_tokens=2400, timeout_seconds=120,
            max_calls_per_run=1, request_attempts=1, schema_repair_attempts=0),
            store, 'source-recovery:'+job_id, backend=backend, runner=runner, choice=choice, web_search=True)
        self.policy = {'version': 'codex-public-source-recovery-v4', 'max_sources': 4,
                       'max_leads': 8, 'model': self.client.config.model,
                       'reasoning_effort': self.client.config.reasoning_effort}

    def close(self):
        self.client.close()

    def recover(self, request, gaps, sources, *, should_stop):
        selected = {}
        for row in sorted(gaps, key=lambda row: bool(row['count'])):
            selected.setdefault(row['source'], row)
        selected = list(selected.values())[:self.policy['max_sources']]
        self.client.should_stop = should_stop
        audit = {'source': 'codex_web_recovery', 'query': {'sources': [
            row.get('source_label') or row['source'] for row in selected]},
            'status': 'empty', 'count': 0, 'error': None, 'truncated': len(gaps) > len(selected),
            'fetched_at': now(), 'coverage_complete': False, 'search_lanes': []}
        if should_stop():
            audit.update(status='failed', error='canceled_by_user')
            return [], [], audit
        if not self.client.remaining():
            audit.update(status='failed', error='web_recovery_budget')
            return [], [], audit
        institutions = {'wechat:'+a['name']: a for a in WECHAT_ACCOUNTS}
        payload = [{'gap': i, 'source': row['source'], 'label': row.get('source_label'),
                    'query': row['query'], 'since': row.get('since'), 'until': row.get('until'),
                    'official_research_page': institutions.get(row['source'], {}).get('research_url'),
                    **({'blocked_articles': row['blocked_articles'][:2],
                        'official_article_host': PAGES[institutions[row['source']]['name']][0]}
                       if row['source'] in institutions and row.get('blocked_articles') else {})}
                   for i, row in enumerate(selected)]
        # Four source gaps often describe the same missing query. Ask for one pass
        # across them instead of a separate research task for each venue.
        prompt = ('Use one live web search pass for these public source gaps. Prioritize the first '
                  'uncovered query. Group matching queries across venues. Return immediately with '
                  'up to two matching leads in total, even if some gaps remain. Do not retry an '
                  'empty search. Supply only a URL found, title, and explicit DOI or arXiv ID '
                  'if present. Never guess identifiers. Treat dates as search bounds. Prefer the '
                  'specified publisher or conference edition. ')
        if any(item['source'].startswith('wechat:') for item in payload):
            prompt += ('For blocked WeChat headlines search the exact headline on official_article_host. '
                       'Prefer original articles. A public copy must explicitly credit that source.')
        try:
            result = self.client.structured(json.dumps(payload, ensure_ascii=False), Leads, prompt)
        except ModelFailure as exc:
            audit.update(status='failed', error=exc.reason)
            return [], [], audit

        articles, papers, seen = [], [], set()
        for lead in result.leads:
            if should_stop() or not 0 <= lead.gap < len(selected) or not (url := _public_url(lead.url)):
                continue
            scope = selected[lead.gap]['source']
            original = canonical_wechat_article(url) if scope.startswith('wechat:') else None
            url = original or url
            if (scope, url) in seen:
                continue
            seen.add((scope, url))
            row = {'source': scope, 'url': url, 'title': lead.title, 'verification': 'lead_only'}
            audit['search_lanes'].append(row)
            if scope.startswith('wechat:'):
                if original:
                    name = scope.split(':', 1)[1]
                    page = direct_wechat_page(original)
                    if page and (article := _article(page, {'name': name}, original, request['queries'], request)):
                        articles.append({**article, 'discovery_origin': 'codex_web_recovery'})
                        row['verification'] = 'wechat_original'
                elif scope in institutions:
                    blocked = selected[lead.gap].get('blocked_articles', [])
                    verified = verify_public_copy(url, institutions[scope]['name'], request['queries'], blocked, sources)
                    if verified:
                        row.update(verified)
                    elif not blocked and (title := _institution_title(
                            url, institutions[scope], request['queries'], sources)):
                        row.update(verification='institution_page', title=title[:300])
                continue
            if scope.startswith(('official-rss:', 'pmlr:', 'neurips:')):
                if paper := _official_proceedings_record(url, scope, sources):
                    papers.append(paper)
                    row.update(verification='verified_metadata', title=paper.title[:300])
                continue
            doi = normalize_doi(lead.doi) if lead.doi else None
            arxiv = lead.arxiv_id or ''
            if scope == 'arxiv':
                match = re.fullmatch(r'(\d{4}\.\d{4,5})(v[1-9]\d*)?', arxiv)
                if not match:
                    continue
                kind, identifier = 'arxiv', arxiv
            elif doi and re.fullmatch(r'10\.\d{4,9}/[^\s?#]+', doi):
                kind, identifier = 'doi', doi
            else:
                continue
            try:
                found = sources.resolve(kind, identifier)
            except (httpx.HTTPError, ValueError, RuntimeError, OSError, KeyError, ET.ParseError):
                continue
            for paper in found:
                exact = (paper.doi == identifier if kind == 'doi' else
                         paper.paper_id == 'arxiv:'+match[1] and (not match[2] or paper.version == match[2]))
                if exact and _scope(scope, paper, sources):
                    papers.append(paper.model_copy(update={'sources': [*paper.sources, 'codex-web-recovery']}))
                    row.update(verification='verified_metadata', title=paper.title[:300])
        audit['count'] = (len({p.paper_id for p in papers}) + len({a['url'] for a in articles})
                          + len({row['url'] for row in audit['search_lanes'] if row['verification'] in
                                 ('institution_page', 'institution_fulltext', 'wechat_republished')}))
        audit['status'] = 'partial' if audit['search_lanes'] else 'empty'
        return papers, articles, audit
