"""Replay only explicit local files, supplied media and synthetic public responses."""
from contextlib import closing

import httpx
import pytest

from neuroei import media
from neuroei.directions import save_direction
from neuroei.markdown_import import snapshot_markdown
from neuroei.media_links import associate
from neuroei.store import Store


def test_markdown_tracks_exact_lines_and_unread_images(tmp_path):
    note = tmp_path / '实验日报.md'
    note.write_text('# 方案\n~~~python\n# 保持初值\n~~~\n## 结果\n![曲线](plot.png)\n', encoding='utf-8-sig')
    snapshot = snapshot_markdown([note])
    first, second = snapshot['blocks']
    assert first['section'] == '# 方案' and '# 保持初值' in first['text']
    assert second['file'] == str(note.resolve())
    assert (second['section'], second['line_start'], second['line_end']) == ('## 结果', 5, 6)
    image, = snapshot['unread_items']
    assert (image['target'], image['line'], image['status']) == (
        'plot.png', 6, 'image_not_read_text_import_only')
    note.write_text('# 方案修订', encoding='utf-8')
    assert snapshot_markdown([note])['blocks'][0]['revision'] != first['revision']


@pytest.fixture
def archive(tmp_path, monkeypatch):
    monkeypatch.setattr(media, 'now', lambda: '2026-12-12T17:00:00+00:00')
    with closing(Store(tmp_path)) as store:
        owner = save_direction(store, {'user_id': 'reader', 'title': '演示', 'enabled': False})
        yield store, {'user_id': owner['user_id'], 'direction_id': owner['direction_id']}


def test_manual_leads_keep_the_original_text_and_only_link_by_identifier(archive):
    store, scope = archive
    post = {**scope, 'platform': 'wechat', 'kind': 'article', 'title': '相同标题',
            'url': 'https://mp.weixin.qq.com/s/demo', 'content_scope': 'article_text',
            'text': '实验说明\n\n参考 https://doi.org/10.1234/DEMO。'}
    original = media.save_media(store, post)
    assert media.save_media(store, post)['reused']
    other = media.save_media(store, {**post, 'url': post['url'] + '2', 'text': '独立记录'})
    paper = {'paper_id': 'doi:10.1234/demo', 'version': 'v1', 'title': post['title']}
    links, unlinked = associate([original, other], [paper])
    assert [item['item_id'] for item in links[0]['media']] == [original['item_id']]
    assert unlinked[0]['item_id'] == other['item_id']

    scope_id = scope['direction_id']
    # Discovery at 17:00 UTC belongs to the next reporting day in Shanghai.
    assert not media.media_snapshot(store, 'reader', scope_id, report_date='2026-12-12')['items']
    frozen = media.media_snapshot(store, 'reader', scope_id, report_date='2026-12-13')
    edited = media.save_media(store, {**post, 'text': '修订后'})
    assert edited['item_id'] == original['item_id'] and edited['version_id'] != original['version_id']
    assert '[paragraph:2] 参考' in media.render_media_digest(frozen)
    with pytest.raises(ValueError, match='another user'):
        media.load_media(store, 'other', scope_id, original['version_id'])


def test_media_snapshot_applies_report_date_before_preview_limit(archive, monkeypatch):
    store, scope = archive
    post = {**scope, 'platform': 'wechat', 'kind': 'article', 'title': '历史文章',
            'url': 'https://mp.weixin.qq.com/s/day', 'content_scope': 'article_text', 'text': '原始正文'}
    original = media.save_media(store, post)
    monkeypatch.setattr(media, 'now', lambda: '2026-12-14T00:00:00+08:00')
    for i in range(100):
        media.save_media(store, {**post, 'url': post['url'] + str(i)})
    args = store, 'reader', scope['direction_id']
    assert len(media.media_state(*args)['items']) == 100
    assert media.media_snapshot(*args)['total'] == 101
    past = media.media_snapshot(*args, report_date='2026-12-13')
    assert [item['version_id'] for item in past['items']] == [original['version_id']]


def test_repeated_doi_and_malformed_arxiv_do_not_invent_links():
    text = 'doi:10.1234/DEMO https://doi.org/10.1234/demo。arXiv:2601.123456'
    assert media.related_identifiers(text) == [{'kind': 'doi', 'value': '10.1234/demo'}]


def test_wechat_challenge_and_browser_capture_have_distinct_origins(archive):
    store, scope = archive
    link = 'https://mp.weixin.qq.com/s/public-demo'
    blocked = httpx.MockTransport(lambda req: httpx.Response(302, headers={'Location': '/verify'}))
    attempt = media.collect_media_article(store, {**scope, 'url': link}, transport=blocked)
    assert attempt['status'] == 'blocked' and not store.list('media_version')
    capture = {'format': 'neuroei-wechat-v1', 'status': 'ok', 'error': '', 'url': link, 'title': '离线样本',
               'author': '示例作者', 'published_text': '2026年12月9日 08:20', 'text': '手动提供的段落'}
    saved = media.import_browser_article(store, {**scope, 'capture': capture})
    assert saved['published_at'] == '2026-12-09T08:20:00+08:00'
    assert saved['content_origin'] == 'browser_supplied' and not saved['scientific_acceptance']
    html = ('<meta property="og:title" content="样本"><p>导航栏</p>'
            '<div id="js_content"><p>公开正文</p><script>页面脚本</script></div>')
    readable = httpx.MockTransport(lambda req: httpx.Response(200, text=html))
    version, = media.collect_media_article(store, {**scope, 'url': link}, transport=readable)['item_versions']
    public = store.get('media_version', version)
    assert public['content_origin'] == 'public_wechat_article' and public['text'] == '公开正文'


def test_channel_refresh_keeps_the_supplied_transcript(archive):
    store, scope = archive
    channel = 'UC' + 'x' * 22
    feed = (f'<feed xmlns="http://www.w3.org/2005/Atom"><id>yt:channel:{channel}</id>'
            '<entry><id>yt:video:abcdefghijk</id><title>概览</title></entry></feed>')

    def refresh():
        transport = httpx.MockTransport(lambda req: httpx.Response(200, text=feed))
        return media.collect_media_channel(store, {**scope, 'channel_id': channel}, transport=transport)

    version, = refresh()['item_versions']
    assert store.get('media_version', version)['content_scope'] == 'metadata_only'
    supplied = media.save_media(store, {
        **scope, 'platform': 'youtube', 'kind': 'video', 'title': '补充字幕',
        'url': 'https://youtu.be/abcdefghijk', 'content_scope': 'transcript',
        'transcript_text': 'WEBVTT\n\n00:02.000 --> 00:05.000\n示例片段\n'})
    assert refresh()['item_versions'] == [supplied['version_id']]
    snapshot = media.media_snapshot(store, 'reader', scope['direction_id'])
    assert snapshot['total'] == 1 and 'segment:1 · 2s–5s' in media.render_media_digest(snapshot)
