"""Read public articles from the institution that publishes the WeChat account."""

import re
from html import unescape
from html.parser import HTMLParser
from urllib.parse import urlsplit

import httpx

from .wechat_discovery import _plain, _relevance, canonical_wechat_article

PAGES = {
    '脑科学与智能技术卓越创新中心': (
        'cebsit.cas.cn', r'/xwen/(?:kyjz|zhxw)/[\w/]+/t\d+_\d+\.html', 'trs_editor_view', None),
    '北京大学前沿计算研究中心': (
        'cfcs.pku.edu.cn', r'/news/[\w-]+\.htm', 'article02', None),
    '智源研究院': ('hub.baai.ac.cn', r'/view/\d+', 'post-content', 'author-label-text'),
}
VOID = frozenset('area base br col embed hr img input link meta param source track wbr'.split())


class ArticlePage(HTMLParser):
    def __init__(self, body, publisher):
        super().__init__()
        self.selectors = {body: 'body', 'article-source': 'attribution'}
        if publisher:
            self.selectors[publisher] = 'publisher'
        self.stack = []
        self.text = {'body': [], 'attribution': [], 'publisher': []}
        self.wechat_links = set()

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        region = self.stack[-1][1] if self.stack else None
        classes = attrs.get('class', '').lower().split()
        region = next((self.selectors[c] for c in classes if c in self.selectors), region)
        if tag == 'a' and region in ('body', 'attribution'):
            if link := canonical_wechat_article(attrs.get('href', '')):
                self.wechat_links.add(link)
        if tag not in VOID:
            self.stack.append((tag, region if tag not in ('script', 'style') else None))

    def handle_endtag(self, tag):
        for i in range(len(self.stack) - 1, -1, -1):
            if self.stack[i][0] == tag:
                del self.stack[i:]
                break

    def handle_data(self, data):
        if self.stack and (region := self.stack[-1][1]) and data.strip():
            self.text[region].append(data.strip())


def _headline(title):
    title = re.sub(r'^\s*(?:新闻|动态|活动|科研)\s*[|丨｜：:]\s*', '', title)
    return ''.join(c for c in _plain(title) if c.isalnum() and c != '丨')


def verify_public_copy(url, account, queries, blocked, sources):
    """Confirm publisher, article body, and same-title or explicit original-link evidence."""
    if account not in PAGES:
        return None
    host, path, body, publisher = PAGES[account]
    parsed = urlsplit(url)
    if parsed.hostname not in (host, 'www.'+host) or not re.fullmatch(path, parsed.path):
        return None
    canonical = parsed._replace(netloc=host, query='', fragment='').geturl()
    try:
        html = sources.official_html(canonical, 2_000_000)
    except (httpx.HTTPError, ValueError, RuntimeError, OSError):
        return None
    title = re.search(r'<title\b[^>]*>([^<]+)</title\s*>', html, re.I)
    if not title:
        return None
    title = re.split(r'--|\s+-\s+智源社区|-新闻动态-', unescape(title[1]), maxsplit=1)[0].strip()
    page = ArticlePage(body, publisher)
    page.feed(html)
    if publisher and not re.match(r'^'+re.escape(account)+r'(?:\s|$)', ' '.join(page.text['publisher'])):
        return None
    chars = sum(c.isalnum() for part in page.text['body'] for c in part)
    if not title or chars < 160:
        return None
    linked = next((row for row in blocked if row['url'] in page.wechat_links and
                   _headline(row['title']) == _headline(title)), None)
    matched = linked or next((row for row in blocked if _headline(row['title']) == _headline(title)), None)
    if not matched and not _relevance(title, queries):
        return None
    result = {'url': canonical, 'title': title[:300], 'body_chars': chars,
              'verification': 'wechat_republished' if linked else 'institution_fulltext'}
    if matched:
        result['wechat_url'] = matched['url']
    return result
