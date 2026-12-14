"""Require a readable sample from the actual discovery provider before adding a source."""
from contextlib import closing
from datetime import date

import httpx

from .discovery_sources import DiscoverySources
from .discovery_web import DeepSeekWeb, WebBudgetExceeded
from .literature_preferences import JOURNAL_NAMES, JOURNALS, source_label
from .models import now
from .wechat_discovery import canonical_wechat_article, direct_wechat_page, matches_account


def _journal_issn(discovery, name):
    label = source_label(name)
    if label in JOURNAL_NAMES:
        return JOURNALS[JOURNAL_NAMES[label]][0]
    # An unfamiliar journal may have a better title match in the registry than in the top works.
    try:
        response = discovery.get('https://api.crossref.org/journals', params={'query': name, 'rows': 20})
        items = response.json()['message']['items']
        matches = [set(item['ISSN']) for item in items if isinstance(item, dict) and item.get('ISSN')
                   and source_label(item.get('title') or '') == label]
    except (httpx.HTTPError, RuntimeError, ValueError, KeyError, TypeError, AttributeError):
        return ''
    if not matches:
        return ''
    common = set.intersection(*matches)
    if not common:
        raise ValueError('有多本同名期刊，请填写 ISSN 确认具体来源。')
    return min(common)


def verify_source(source, *, wechat_key=None):
    if source['kind'] == 'wechat':
        if (link := source['identifier']) and (page := direct_wechat_page(link)) and matches_account(page, source['name']):
            return {'checked_at': now(), 'title': page['title'][:300], 'url': link}
        if not wechat_key:
            raise ValueError('未能直接验证公众号原文。请填写可公开读取的文章链接，或接通 DeepSeek 公开检索。')
        with closing(DeepSeekWeb(wechat_key, enabled=True, search_limit=1, fetch_limit=3)) as web:
            web.http.timeout = httpx.Timeout(25, connect=5)
            if link := source['identifier']:
                urls = [link]
            else:
                name = source['name']
                if len(name) > 90:
                    raise ValueError('请填写公众号名称，或直接提供一篇公开文章链接。')
                try:
                    leads = web.search(f'"{name}" site:mp.weixin.qq.com/s/', count=8)['results']
                except (httpx.HTTPError, ValueError, WebBudgetExceeded):
                    raise ValueError('公众号搜索暂时失败，请检查 DeepSeek 连接，或填写一篇公开文章链接再试。') from None
                urls = list(dict.fromkeys(url for lead in leads if (url := canonical_wechat_article(lead['url']))))[:3]
            for url in urls:
                try:
                    page = web.fetch_wechat_article(url)
                except (httpx.HTTPError, ValueError, WebBudgetExceeded):
                    continue
                if matches_account(page, source['name']):
                    return {'checked_at': now(), 'title': page['title'][:300], 'url': url}
        raise ValueError('未读到作者匹配的公众号文章。请核对公众号名称，或提供另一篇公开文章链接。')

    with closing(DiscoverySources(max_results=20)) as discovery:
        discovery.http.timeout = httpx.Timeout(7, connect=5)
        if source['kind'] == 'journal' and not source['identifier']:
            source = {**source, 'identifier': _journal_issn(discovery, source['name']),
                      'registered_title': source['name']}
        discovery.configure_custom_venues([source])
        lane = next(iter(discovery.custom_venues))
        result = discovery.collect(lane, '', '1900-01-01', date.today().isoformat())
    if paper := next((item for item in result.papers if item.title.strip() and any(item.authors)), None):
        metadata = discovery.resolved_venue
        return {'checked_at': now(), 'title': paper.title[:300], 'url': paper.url,
                'provider': discovery.lane_runs[-1]['provider'],
                **({'issn': source['identifier'] or metadata.get('issn', '')} if source['kind'] == 'journal' else {}),
                **({'openalex_id': metadata['openalex_id']} if metadata.get('openalex_id') else {}),
                'venue': paper.sources[0].partition(':')[2]}
    providers = '、'.join(run['provider'] for run in discovery.lane_runs)
    if result.error:
        raise ValueError(f'{providers} 暂时无法完成验证，请稍后再试。')
    if source['kind'] == 'journal' and source['identifier'] and not result.papers and not result.truncated:
        raise ValueError(f"{providers} 没有返回匹配论文（ISSN {source['identifier']}）。请核对刊号，可能尚未收录论文。")
    hint = {'journal': '期刊正式名称或 ISSN', 'preprint': '预印本平台名称',
            'conference': '会议正式名称或简称'}[source['kind']]
    raise ValueError(f'{providers} 没有返回匹配论文，请核对{hint}。')
