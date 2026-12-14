"""Read full articles from the public Wechat2RSS feeds in our source catalogue."""

import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime
from html.parser import HTMLParser
from urllib.parse import parse_qs, urlsplit

import httpx

from .wechat_accounts import WECHAT_FEEDS
from .wechat_discovery import canonical_wechat_article

_FULL_BODY = '{http://purl.org/rss/1.0/modules/content/}encoded'
_MAX_FEED_BYTES = 8_000_000
_MAX_BODY_CHARS = 120_000


class _ArticleText(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []
        self.ignored = None

    def handle_starttag(self, tag, attrs):
        if tag in ('script', 'style'):
            self.ignored = tag
        if tag == 'a' and not self.ignored:
            href = dict(attrs).get('href') or ''
            if href.startswith(('https://doi.org/', 'https://dx.doi.org/', 'https://arxiv.org/')):
                self.parts.append(href)

    def handle_endtag(self, tag):
        if self.ignored == tag:
            self.ignored = None

    def handle_data(self, data):
        if not self.ignored and data.strip():
            self.parts.append(data.strip())


def read_wechat_feed(account, *, transport=None):
    feed_id, publisher_id = WECHAT_FEEDS[account]
    url = 'https://wechat2rss.xlab.app/feed/'+feed_id+'.xml'
    with (httpx.Client(timeout=httpx.Timeout(12, connect=5), transport=transport) as client,
          client.stream('GET', url) as response):
        response.raise_for_status()
        data = bytearray()
        for chunk in response.iter_bytes():
            if len(data)+len(chunk) > _MAX_FEED_BYTES:
                raise ValueError('Wechat2RSS response exceeds size limit')
            data.extend(chunk)
    xml = data.decode('utf-8-sig')
    if '<!doctype' in xml.lower() or '<!entity' in xml.lower():
        raise ValueError('Unsupported RSS document')
    try:
        channel = ET.fromstring(xml).find('channel')
    except ET.ParseError as exc:
        raise ValueError('Invalid Wechat2RSS document') from exc
    if channel is None or (channel.findtext('title') or '').strip().casefold() != account.casefold():
        raise ValueError('Wechat2RSS publisher does not match')

    pages = {}
    for item in channel.findall('item')[:30]:
        title = ' '.join((item.findtext('title') or '').split())[:300]
        original = canonical_wechat_article((item.findtext('link') or '').strip())
        if not title or not original or original in pages:
            continue
        query = parse_qs(urlsplit(original).query)
        if query.get('__biz') != [publisher_id]:
            continue
        encoded = item.findtext(_FULL_BODY) or ''
        if not encoded or len(encoded) > 1_000_000:
            continue
        article = _ArticleText()
        article.feed(encoded)
        body = '\n'.join(article.parts)
        if not 160 <= len(body) <= _MAX_BODY_CHARS or '当前环境异常，完成验证后即可继续访问' in body:
            continue
        date = item.findtext('pubDate')
        try:
            stamp = parsedate_to_datetime(date).isoformat() if date else ''
        except (ValueError, OverflowError):
            stamp = ''
        pages[original] = {'title': title, 'content': f'作者：{account}\n发布时间：{stamp}\n# {title}\n\n{body}'}
    return pages
