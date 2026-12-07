"""Require a readable sample from the actual discovery provider before adding a source."""
from contextlib import closing
from datetime import date

import httpx

from .discovery_sources import DiscoverySources
from .discovery_web import DeepSeekWeb, WebBudgetExceeded
from .models import now
from .wechat_discovery import canonical_wechat_article, direct_wechat_page, matches_account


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
        discovery.configure_custom_venues([source])
        lane = next(iter(discovery.custom_venues))
        result = discovery.collect(lane, '', '1900-01-01', date.today().isoformat())
    if paper := next((item for item in result.papers if item.title.strip() and any(item.authors)), None):
        return {'checked_at': now(), 'title': paper.title[:300], 'url': paper.url,
                'venue': paper.sources[0].removeprefix('crossref:')}
    if result.error:
        raise ValueError('Crossref 暂时无法完成验证，请稍后再试。')
    hint = '期刊正式名称或 ISSN' if source['kind'] == 'journal' else '会议正式名称或简称'
    raise ValueError(f'Crossref 没有返回匹配论文，请核对{hint}。')
