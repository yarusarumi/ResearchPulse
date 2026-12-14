"""Raw Atom, public article and timed caption boundaries. No media account is contacted."""
import httpx
import pytest

from neuroei.media_sources import (
    MediaInput,
    MediaSegment,
    fetch_wechat_article,
    fetch_youtube_feed,
    parse_timed_transcript,
    parse_youtube_feed,
)

CHANNEL = 'UC' + 'a' * 22
VIDEO = 'ab-CD012345'
ARTICLE = 'https://mp.weixin.qq.com/s/fixture'
SCOPE = {'user_id': 'fixture', 'direction_id': '00000000-0000-0000-0000-000000000001'}
META = {'platform': 'youtube', 'kind': 'video', 'url': 'https://youtu.be/' + VIDEO,
        'title': '标题', 'content_scope': 'metadata_only'}


def feed(*entries, identity=f'<id>yt:channel:{CHANNEL}</id>'):
    return ('<feed xmlns="http://www.w3.org/2005/Atom" xmlns:yt="http://www.youtube.com/xml/schemas/2015" '
            'xmlns:media="http://search.yahoo.com/mrss/">' + identity +
            ''.join(f'<entry>{e}</entry>' for e in entries) + '</feed>').encode()


def fetch(data, channel=CHANNEL):
    def send(request):
        assert str(request.url) == f'https://www.youtube.com/feeds/videos.xml?channel_id={CHANNEL}'
        return httpx.Response(200, content=data)

    return fetch_youtube_feed(channel, transport=httpx.MockTransport(send))


def test_short_link_and_partial_channel_ids_bind_to_the_requested_source():
    identity = (f'<yt:channelId>{CHANNEL[2:]}</yt:channelId>'
                f'<author><name> 甲  乙 </name><uri>https://youtube.com/channel/{CHANNEL}/</uri></author>')
    data = feed(f'<yt:channelId>{CHANNEL}</yt:channelId><id>yt:video:{VIDEO}</id>'
                f'<yt:videoId>{VIDEO}</yt:videoId><link rel="self"/><link href=""/>'
                f'<link href="https://youtu.be/{VIDEO}?t=60"/>'
                '<published>2026-11-01T04:05:06Z</published><summary>备用</summary>'
                '<media:group><media:title> 标题 </media:title>'
                '<media:description>描述 &amp; 来源</media:description></media:group>', identity=identity)
    row, = parse_youtube_feed(bytearray(data), CHANNEL)
    item = MediaInput(**SCOPE, **row)
    assert (item.author, item.title, item.description) == ('甲 乙', '标题', '描述 & 来源')
    assert item.url == 'https://www.youtube.com/watch?v=' + VIDEO
    assert item.published_at == '2026-11-01T04:05:06Z'
    assert item.content_scope == 'metadata_only' and not item.text and not item.segments


@pytest.mark.parametrize('bad', [
    '<yt:channelId>unrelated</yt:channelId>',
    '<author><uri>https://youtube.com/channel/other</uri></author>',
    '<published>2026-12-01</published>',
    '<published>not a date</published>',
    '<link href="https://youtube.com/watch?v=ABC12345678"/>',
    '<link href="https://youtube.com/watch?v=ab-CD012345&amp;v=ABC12345678"/>',
    '<link href="https://youtube.com/shorts/ABC12345678"/>',
    '<link href="file:///local"/>',
    '<link href="https://unrelated.example/watch?v=ab-CD012345"/>',
])
def test_mixed_feed_isolates_invalid_items_and_never_reports_all_bad_as_empty(bad):
    invalid = f'<yt:videoId>{VIDEO}</yt:videoId><title>discard</title>{bad}'
    valid = '<title>keep</title><link href="https://youtube.com/watch?v=ABC12345678"/>'
    result = fetch(feed(invalid, valid))
    assert result['status'] == 'ok' and result['truncated']
    assert [r['title'] for r in result['items']] == ['keep']
    failed = fetch(feed(invalid))
    assert failed['status'] == 'failed' and not failed['items']


def test_feed_limit_is_applied_before_bad_rows_are_skipped():
    entries = [f'<title>{i}</title><id>yt:video:video{i:06}</id>' for i in range(31)]
    result = fetch(feed(*entries))
    assert result['truncated'] and [r['title'] for r in result['items']] == [str(i) for i in range(30)]
    assert fetch(feed())['status'] == 'empty'
    assert fetch(feed(), 'invalid')['status'] == 'failed'


def test_shorts_link_can_supply_identity_without_yt_video_id():
    data = feed(f'<title>短视频</title><link href="https://youtube.com/shorts/{VIDEO}"/>'
                '<author><uri>https://www.youtube.com/@name</uri></author>')
    assert fetch(data)['items'][0]['url'] == 'https://www.youtube.com/watch?v=' + VIDEO


@pytest.mark.parametrize('raw', [
    b'<html/>', b'<feed>', b'<!DOCTYPE feed><feed/>', b'<?xml version="1.0" encoding="unknown-test"?><feed/>',
    ('<!DOCTYPE feed>' + feed().decode()).encode('utf-16'),
    feed(identity=''), feed(identity='<id>yt:channel:wrong</id>'),
    feed(identity=f'<author><uri>https://other.example/channel/{CHANNEL}</uri></author>'),
    feed('<title>missing ID</title>'), feed('<id>yt:video:bad/id</id>'), feed('<id>yt:video:missingtitle</id>'),
])
def test_bad_feed_returns_a_bounded_error(raw):
    assert fetch(raw) == {'status': 'failed', 'items': [], 'error': 'ValueError', 'truncated': False}


@pytest.mark.parametrize('raw,channel', [(b'', 'bad'), ('<feed/>', CHANNEL),
                                        pytest.param(b' ' * 1_048_577, CHANNEL, id='oversize')])
def test_raw_feed_budgets(raw, channel):
    with pytest.raises(ValueError):
        parse_youtube_feed(raw, channel)


@pytest.mark.parametrize('fetcher,key', [(fetch_wechat_article, ARTICLE), (fetch_youtube_feed, CHANNEL)])
def test_media_transport_limits_and_failure_privacy(fetcher, key):
    def timeout(request):
        raise httpx.ReadTimeout('private diagnostics')

    for response, error, truncated in [
        (timeout, 'ReadTimeout', False),
        (lambda req: httpx.Response(503, text='body'), 'HTTP 503', False),
        (lambda req: httpx.Response(200, content=iter([b'a' * 1_048_576, b'b'])), None, True),
    ]:
        result = fetcher(key, transport=httpx.MockTransport(response))
        assert result['status'] == 'failed' and not result['items']
        assert result['truncated'] is truncated
        assert result['error'] and (error is None or result['error'] == error)


def article(html, url=ARTICLE):
    return fetch_wechat_article(url, transport=httpx.MockTransport(lambda req: httpx.Response(200, text=html)))


def test_article_ignores_footer_and_nonvisible_text_and_is_importable():
    html = (f'<meta property="og:title" content="{"题" * 301}"><meta name="author" content="{"名" * 301}">'
            '<div id="js_content"><p>甲<br/>乙</p><template><meta name="author" content="模板"/>预览</template>'
            '<style>样式</style>'
            '<table><col><tr><td>丙</td></tr></table></div><footer>尾部</footer>')
    row, = article(html)['items']
    assert row['text'] == '甲\n乙\n\n丙'
    item = MediaInput(**SCOPE, **row)
    assert len(item.title) == len(item.author) == 300


@pytest.mark.parametrize('html', [
    '<meta property="og:title" content><div id="js_content">内容</div>',
    '<meta property="og:title" content="标题"><div id="js_content">残片',
    '<meta property="og:title" content="验证"><p>请登录</p>',
])
def test_missing_or_incomplete_article_does_not_publish_a_preview(html):
    result = article(html)
    assert result['status'] == 'blocked' and not result['items']


def test_article_body_limit_and_url_path():
    assert article('<meta property="og:title" content="标题"><div id="js_content">' +
                   '字' * 120001 + '</div>')['truncated']
    assert article('', 'https://mp.weixin.qq.com/menu')['status'] == 'failed'


def test_transcript_keeps_multiline_cues_and_skips_only_vtt_metadata():
    data = ('\ufeffWEBVTT example\r\nKind: captions\r\n\r\nNOTE note\r\n\r\nSTYLE\r\n::cue {}\r\n\r\n'
            'id\r\n00:01.2 --> 00:02.42 align:start\r\n<v name>甲 &amp; 乙</v>\r\n<00:01.345>丙\r\n\r\n'
            '00:02.420 --> 00:02.900\r\n<i></i>\r\n\r\n00:03.0 --> 00:04.0\r\n丁')
    first, last = parse_timed_transcript(data)
    assert (first.start_seconds, first.end_seconds, first.text) == (1.2, 2.42, '甲 & 乙 丙')
    assert (last.start_seconds, last.end_seconds, last.text) == (3, 4, '丁')
    cue, = parse_timed_transcript('1\n01:02:03,045 --> 01:02:04,050\n字幕')
    assert cue.start_seconds == 3723.045 and cue.end_seconds == 3724.05


@pytest.mark.parametrize('data', [
    None, 'ordinary text', '\x00', 'x' * 120001, 'WEBVTT\n00:00.0 --> 00:01.0\nbad',
    'WEBVTT\n00:00.0 --> 00:01.0\nlost\n\n00:02.0 --> 00:03.0\nkept',
    'plain\n\n00:01.0 --> 00:02.0\na', 'a\nb\n00:01.0 --> 00:02.0\nbad',
    '00:00.0 --> 00:02.0\na\n00:02.0 --> 00:03.0\nb', 'x --> y', '00:60.0 --> 01:01.0\na',
    '00:01.0 -->\nbad', '00:03.0 --> 00:02.0\nbad', '00:01.0 --> 00:02.0\n<i></i>',
    '00:01.0 --> 00:02.0\n' + 'x' * 12001,
    '00:01.0 --> 00:03.0\na\n\n00:01.0 --> 00:04.0\nb',
    '00:01.0 --> 00:03.0\na\n\n00:02.0 --> 00:04.0\nb',
    '\n\n'.join(f'{i // 60:02}:{i % 60:02}.0 --> {i // 60:02}:{i % 60:02}.5\na' for i in range(501)),
], ids=lambda v: f'length-{len(v)}' if isinstance(v, str) and len(v) > 100 else None)
def test_invalid_transcript_cannot_silently_drop_a_cue(data):
    with pytest.raises(ValueError):
        parse_timed_transcript(data)


@pytest.mark.parametrize('url', [
    ' https://example.org', 'https://example.org/ab cd', 'https://example.org:bad/', 'http://example.org',
    'https://user@example.org/', 'https://example.org/#part', 'https://example.org:81/', 'https:///none',
    'https://example.org./', 'https://localhost/', 'https://box.lan', 'https://127.0.0.1', 'https://12345',
    'https://single', 'https://example.42',
])
def test_manual_input_requires_a_public_media_url(url):
    with pytest.raises(ValueError):
        MediaInput(**{**SCOPE, **META, 'platform': 'other', 'url': url})


@pytest.mark.parametrize('changes', [
    {'title': ' '}, {'url': 'https://example.org/other'}, {'published_at': 0}, {'text': 'body'},
    {'content_scope': 'article_text', 'text': 'text'}, {'content_scope': 'article_text', 'kind': 'article'},
    {'content_scope': 'article_text', 'kind': 'article', 'text': 'text', 'segments': [{'text': 'x'}]},
    {'content_scope': 'transcript', 'kind': 'article'}, {'content_scope': 'transcript', 'text': 'x'},
    {'content_scope': 'transcript'},
])
def test_media_scope_cannot_conflict_with_content(changes):
    with pytest.raises(ValueError):
        MediaInput(**{**SCOPE, **META, **changes})


@pytest.mark.parametrize('windows', [
    [(None, 1)], [(2, 1)], [(None, None)], [(0, 1), (0, 2)], [(0, 2), (1, 3)],
    [('invalid', 2)], [(False, 1)], [(float('inf'), None)], [(10**400, None)],
])
def test_manual_transcript_also_enforces_time_windows(windows):
    segments = [{'text': '字幕', 'start_seconds': a, 'end_seconds': b} for a, b in windows]
    with pytest.raises(ValueError):
        MediaInput(**{**SCOPE, **META, 'content_scope': 'transcript', 'segments': segments})


def test_blank_metadata_and_segments():
    assert MediaInput(**SCOPE, **META, published_at=' ').published_at is None
    with pytest.raises(ValueError):
        MediaSegment(text=' ')
