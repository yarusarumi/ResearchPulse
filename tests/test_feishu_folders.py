"""Replay Feishu listings, native documents and file downloads up to daily selection."""
from contextlib import closing
from datetime import date
from types import SimpleNamespace

import httpx
import pytest

from neuroei import feishu
from neuroei import feishu_folders as folders
from neuroei.project_understanding import JournalBatch, JournalRecord, read_stored_journals
from neuroei.store import Store


def offline_folder(monkeypatch, respond):
    class OfflineFolder(folders.SharedFolder):
        def __init__(self, store, account, link, **kwargs):
            super().__init__(store, account, link, transport=httpx.MockTransport(respond), grant_id='fixture')

        def _authenticate(self):
            return {}

    monkeypatch.setattr(folders, 'SharedFolder', OfflineFolder)
    monkeypatch.setattr(folders, 'current_grant_id', lambda *_: 'fixture')
    monkeypatch.setattr(folders, '_MANUAL_PREVIEWS', folders.OrderedDict())
    return None, {'user_id': 'owner'}, {'url': 'https://example.feishu.cn/drive/folder/root', 'selection': []}


@pytest.fixture
def folder(monkeypatch):
    files = {}

    def respond(request):
        path = request.url.path
        if path.endswith('/drive/v1/files'):
            data = {'files': [{'token': token, 'name': name, 'type': kind, 'parent_token': 'root'}
                              for token, (name, kind, _) in files.items()], 'has_more': False}
        elif path.endswith('/download'):
            content = files[path.split('/')[-2]][2]
            return content if isinstance(content, httpx.Response) else httpx.Response(200, content=content)
        elif path.endswith('/blocks'):
            token = path.split('/')[-2]
            data = {'items': [{'block_id': token, 'block_type': 1, 'children': []}]}
        else:
            assert '/docx/v1/documents/' in path
            data = {'document': {'revision_id': 1}}
        return httpx.Response(200, json={'code': 0, 'data': data})

    return files, offline_folder(monkeypatch, respond)


@pytest.fixture
def nested_folder(monkeypatch):
    """Each directory has its own page cursor and may retry an interrupted listing."""
    requests = []
    pages = {
        ('root', ''): [('old', '2025年', 'folder'), ('link', '外部快捷方式', 'shortcut')],
        ('root', 'next'): [('new', '2026年', 'folder')],
        ('old', ''): [('archive', '12月13日.md', 'file')],
        ('new', ''): [('notes', '12月13日.md', 'file'), ('ignore', '表格.xlsx', 'file')],
    }

    def respond(request):
        if request.url.path.endswith('/download'):
            return httpx.Response(200, text='第一行\n第二行\n第三行')
        key = (request.url.params['folder_token'], request.url.params.get('page_token', ''))
        requests.append(key)
        if key == ('root', 'next') and requests.count(key) == 1:
            raise httpx.ReadTimeout('interrupted')
        entries = pages[key]
        if isinstance(entries, httpx.Response):
            return entries
        data = {'files': [{'token': token, 'name': title, 'type': kind, 'parent_token': key[0]}
                          for token, title, kind in entries], 'has_more': key == ('root', ''),
                'next_page_token': 'next'}
        return httpx.Response(200, json={'code': 0, 'data': data})

    monkeypatch.setattr(folders, 'time', SimpleNamespace(sleep=lambda _: None, monotonic=lambda: 100))
    return pages, requests, offline_folder(monkeypatch, respond)


def test_interrupted_nested_listing_keeps_year_and_selection_scope(nested_folder):
    _, requests, args = nested_folder
    stamp = '2026-12-14T05:00:00+08:00'
    selected = folders.freeze_folder(*args, stamp, 'daily')
    assert requests.count(('root', 'next')) == 2
    assert [row['token'] for row in selected] == ['notes']
    rows = folders.freeze_folder(*args, stamp, 'imported')
    assert [row['token'] for row in rows] == ['archive', 'notes']
    result = folders.folder_batch(*args[:2], 'p', args[2], rows, stamp)
    assert [r['record_date'] for r in result['records']] == ['2025-12-13', '2026-12-13']


def test_manual_preview_under_selected_folder_uses_cache_until_invalidated(nested_folder):
    _, requests, args = nested_folder
    args[2]['selection'] = ['new', 'notes']
    assert [r['source_id'] for r in folders.manual_preview(*args)['files']] == ['feishu:notes']
    assert folders.manual_row(*args, 'feishu:notes')['parents'] == ['root', 'new']
    with pytest.raises(folders.ManualSelectionError, match='范围'):
        folders.manual_row(*args, 'feishu:archive')
    first = folders.manual_preview(*args, 'feishu:notes', limit=2)
    assert first['has_more'] and first['lines'][0]['date'] == '2026-12-13'
    before = len(requests)
    last = folders.manual_preview(*args, 'feishu:notes', offset=2, limit=2)
    assert len(requests) == before and not last['has_more']
    assert last['lines'][0]['text'] == '第三行'
    folders.invalidate_previews('owner')
    folders.manual_preview(*args, 'feishu:notes')
    assert len(requests) > before


@pytest.mark.parametrize('broken', [
    [('link', '重复文件', 'file')],
    httpx.Response(200, json={'code': 0, 'data': {'files': [], 'has_more': True, 'next_page_token': 'next'}}),
    httpx.Response(200, json=[]),
    httpx.Response(200, json={'code': 0, 'data': {'files': [], 'has_more': None}}),
])
def test_inconsistent_page_cannot_publish_a_partial_tree(nested_folder, broken):
    pages, _, args = nested_folder
    pages['root', 'next'] = broken
    with pytest.raises(folders.FolderUnavailable):
        folders.browse(*args[:2], args[2]['url'])


def test_cancel_before_snapshot_verification_does_not_mark_batch_read(folder):
    files, (store, account, binding) = folder
    files['a'] = files['b'] = ('日报.txt', 'file', '待确认')
    stamp = '2026-12-14T05:00:00+08:00'
    rows = folders.freeze_folder(store, account, binding, stamp, 'imported')
    args = (store, account, 'p', binding, rows, stamp)
    checks = iter([False, True])
    stopped = folders.folder_batch(*args, should_stop=lambda: next(checks, True))
    assert JournalBatch.model_validate(stopped).blocked
    assert stopped['source_runs'][0]['error'] == 'canceled_by_user'
    complete = JournalBatch.model_validate(folders.folder_batch(*args))
    assert not complete.blocked and len(complete.records) == 2


def test_section_date_inherits_the_recorded_year():
    day = date(2026, 12, 13)
    assert folders.section_date('12月13日', day=day, title='2025年实验记录') == date(2025, 12, 13)
    assert folders.section_date('2025年 / 12月13日', day=day, title='实验记录') == date(2025, 12, 13)
    assert folders.section_date('12.13', day=day, title='2025年实验记录') == date(2025, 12, 13)
    assert folders.section_date('12.13', day=day, title='实验记录') is None


def test_imported_snapshot_and_live_folder_agree_on_dated_and_unread_blocks(tmp_path):
    scope = {'user_id': 'owner', 'project_id': 'p'}
    blocks = [{'document_id': 'doc', 'block_id': str(i), 'text': '实验数据', 'revision': '1', 'section': heading}
              for i, heading in enumerate(['2025年 / 12.31', '2026年1月1日 / 结论', '2026-02-30', '无日期'])]
    snapshot = {'blocks': blocks, 'document_id': 'doc', 'fetched_at': '2026-12-14T05:00:00+08:00',
                'unread_items': [{'block_id': 'img'}]}
    with closing(Store(tmp_path)) as store:
        assert read_stored_journals(store, 'missing', **scope).blocked
        store.put('feishu_snapshot', 'version', snapshot)
        assert read_stored_journals(store, 'version', **scope).blocked
        batch = read_stored_journals(store, 'version', **scope, text_only=True)
    assert not batch.blocked and 'snapshot_unread_items:1' in batch.warnings
    assert [(r.record_date, len(r.blocks)) for r in batch.records] == [
        (None, 2), (date(2025, 12, 31), 1), (date(2026, 1, 1), 1)]


def test_daily_ambiguous_blocks_receive_only_local_headings():
    day = date(2026, 12, 13)
    stamp = '2026-12-14T05:00:00+08:00'
    manifest = [{'token': 'doc', 'path': ['2026年', '内部笔记']}]
    entry = JournalRecord.model_validate({
        'user_id': 'owner', 'project_id': 'p', 'source_id': 'feishu:doc', 'record_date': None,
        'available_at': stamp, 'synced_at': stamp,
        'blocks': [{'document_id': 'doc', 'block_id': key, 'text': key, 'revision': '2',
                    'section': '2026年 / 内部笔记 / 进度'} for key in ['a', 'b']]})

    def review(record, ambiguous, previous, target):
        assert target == day and not previous and record.blocks == ambiguous
        assert [b.section for b in ambiguous] == ['进度', '进度']
        return ambiguous[:1], ['b']

    selected, unknown, pending, _ = folders.daily_model_records([entry], {}, day, manifest, review=review)
    assert unknown == [entry.source_id] and pending == {entry.source_id: ['b']}
    assert selected[0].blocks == entry.blocks[:1]


def test_changed_heading_reschedules_unchanged_text_and_defers_tomorrow():
    day = date(2026, 12, 13)
    stamp = '2026-12-14T05:00:00+08:00'
    manifest = [{'token': 'doc', 'path': ['2026年', '笔记']}]
    entry = JournalRecord.model_validate({
        'user_id': 'owner', 'project_id': 'p', 'source_id': 'feishu:doc', 'record_date': None,
        'available_at': stamp, 'synced_at': stamp,
        'blocks': [{'document_id': 'doc', 'block_id': key, 'text': '复查数据', 'revision': '2',
                    'section': '2026年 / 笔记 / '+heading} for key, heading in [('moved', '12.13'), ('later', '12.14')]]})
    previous = entry.model_dump(mode='json')
    previous['blocks'][0]['section'] = '2026年 / 笔记 / 12.12'
    prior = {entry.source_id: {'record': previous}}
    selected, unknown, pending, _ = folders.daily_model_records([entry], prior, day, manifest)
    assert not unknown and pending == {entry.source_id: ['later']}
    assert [b.block_id for r in selected for b in r.blocks] == ['moved']
    prior[entry.source_id] = {'record': entry.model_dump(mode='json'), 'version': entry.content_version,
                              'deferred_dated_blocks': pending[entry.source_id]}
    selected, _, pending, _ = folders.daily_model_records([entry], prior, date(2026, 12, 14), manifest)
    assert not pending and [b.block_id for r in selected for b in r.blocks] == ['later']


def test_attachment_retry_skips_verified_items_and_detects_revision_changes(folder, monkeypatch):
    files, (store, account, binding) = folder
    stamp = '2026-12-14T05:00:00+08:00'
    files['doc'] = ('2026年实验记录', 'docx', None)
    rows = folders.freeze_folder(store, account, binding, stamp, 'imported')
    args = (store, account, 'p', binding, rows, stamp)
    get = folders.SharedFolder._get
    pending = {'one': '甲', 'two': None}
    requests = []
    change_revision = False

    def read(client, path, *args, **kwargs):
        if path.endswith('/blocks'):
            return {'items': [
                {'block_id': 'doc', 'block_type': 1, 'children': ['heading', 'one', 'two']},
                {'block_id': 'heading', 'heading1': {'elements': [{'text_run': {'content': '12.13'}}]}},
                *[{'block_id': token, 'block_type': 23, 'file': {'token': token, 'name': token+'.csv'}}
                  for token in pending]]}
        if path.endswith('/documents/doc') and change_revision and requests:
            return {'document': {'revision_id': '2'}}
        return get(client, path, *args, **kwargs)

    def download(_client, path):
        token = path.split('/')[-2]
        requests.append(token)
        if pending[token] is None:
            raise httpx.ReadTimeout('interrupted')
        return pending[token], token

    monkeypatch.setattr(folders.SharedFolder, '_get', read)
    monkeypatch.setattr(folders.SharedFolder, 'download_text', download)
    first = folders.folder_batch(*args)
    assert first['attachment_failures'][0]['name'] == 'two.csv'
    _, saved = first['records']
    assert saved['record_date'] == '2026-12-13'
    block, = saved['blocks']
    checkpoint = {saved['source_id']: (block['revision'], block['section'])}
    pending['two'] = '乙'
    second = folders.folder_batch(*args, completed_attachments=checkpoint, attachments_only=True)
    assert requests == ['one', 'two', 'two']
    recovered, = second['records']
    assert recovered['source_id'] == 'feishu:doc:attachment:two'
    assert recovered['blocks'][0]['text'].endswith('乙')
    requests.clear()
    change_revision = True
    changed = folders.folder_batch(*args, completed_attachments=checkpoint, attachments_only=True)
    assert not changed['records'] and JournalBatch.model_validate(changed).blocked


@pytest.mark.parametrize('stamp,day', [('2026-12-14T05:00:00+08:00', date(2026, 12, 13)),
                                       ('2026-12-31T21:00:00+00:00', date(2026, 12, 31))])
def test_yearless_daily_title_survives_listing_and_selection(folder, stamp, day):
    files, (store, account, binding) = folder
    files['notes'] = (f'日报 {day.month}月{day.day}日.md', 'file', '目标正文')
    files['old'] = (f'日报 2025年{day.month}月{day.day}日.md', 'file', '旧记录')
    rows = folders.freeze_folder(store, account, binding, stamp, 'daily')
    assert [row['token'] for row in rows] == ['notes']
    result = folders.folder_batch(store, account, 'project', binding, rows, stamp, image_day=day)
    batch = JournalBatch.model_validate(result)
    assert batch.records[0].record_date == day
    selected, unknown, deferred, skipped = folders.daily_model_records(batch.records, {}, day, rows)
    assert selected == batch.records and not (unknown or deferred or skipped)
    record, = batch.records
    prior = {record.source_id: {'record': record.model_dump(mode='json'), 'version': record.content_version,
                                'pending_block_ids': [record.blocks[0].block_id]}}
    assert folders.daily_model_records(batch.records, prior, day, rows)[0] == batch.records


def test_oversized_line_cannot_return_endless_empty_preview(folder):
    files, args = folder
    files['long'] = ('超长.md', 'file', 'x' * 200001)
    with pytest.raises(folders.ManualSelectionError, match='单行'):
        folders.manual_preview(*args, 'feishu:long', limit=1)


def test_one_empty_document_does_not_block_other_verified_files(folder):
    files, (store, account, binding) = folder
    stamp = '2026-12-14T05:00:00+08:00'
    files['blank'] = ('空白文档', 'docx', None)
    files['broken'] = ('损坏.txt', 'file', b'\xff')
    files['empty'] = ('空白.md', 'file', ' \n')
    files['html'] = ('登录.md', 'file', httpx.Response(200, html='<html>Login</html>'))
    files['partial'] = ('部分.txt', 'file', httpx.Response(206, text='部分内容'))
    files['valid'] = ('日报.md', 'file', '可阅读的正文')
    rows = folders.freeze_folder(store, account, binding, stamp, 'imported')
    args = (store, account, 'project', binding)
    result = folders.folder_batch(*args, rows, stamp)
    assert [r['source_id'] for r in result['records']] == ['feishu:valid']
    assert [f['token'] for f in result.pop('document_failures')] == ['blank', 'broken', 'empty', 'html', 'partial']
    batch = JournalBatch.model_validate(result)
    assert batch.verified_document_gap and not batch.blocked
    failed = folders.folder_batch(*args, rows[:-1], stamp)
    assert failed['source_runs'][0]['status'] == 'failed'


@pytest.fixture
def docx(monkeypatch):
    monkeypatch.setenv('FEISHU_APP_ID', 'fixture-id')
    monkeypatch.setenv('FEISHU_APP_SECRET', 'fixture-secret')
    state = {'pages': {}, 'revisions': iter([1, 1]), 'downloads': [], 'media': {}}

    def respond(request):
        path = request.url.path
        if path.endswith('/tenant_access_token/internal'):
            return httpx.Response(200, json={'code': 0, 'tenant_access_token': 'fixture-token'})
        assert request.headers['authorization'] == 'Bearer fixture-token'
        if path.endswith('/get_node'):
            if request.url.params['token'] == 'missing':
                return httpx.Response(404, json={'code': 404, 'msg': 'unknown node'})
            assert request.url.params['token'] == 'node'
            data = {'node': {'node_token': 'node', 'obj_type': 'docx', 'obj_token': 'doc', 'title': '记录'}}
        elif path.endswith('/doc/blocks'):
            assert request.url.params['document_revision_id'] == '-1'
            data = state['pages'][request.url.params.get('page_token', '')]
        elif path.endswith('/download'):
            token = path.split('/')[-2]
            state['downloads'].append(token)
            return state['media'][token]
        else:
            assert path.endswith('/documents/doc')
            data = {'document': {'revision_id': next(state['revisions'])}}
        return httpx.Response(200, json={'code': 0, 'data': data})

    with closing(feishu.Feishu(['doc'], httpx.MockTransport(respond), allowed_wiki_tokens=['node', 'missing'])) as client:
        yield client, state


def test_wiki_sync_isolates_missing_node_and_waits_for_import_review(docx, tmp_path, monkeypatch):
    client, state = docx
    state['pages'][''] = {'items': [{'block_id': 'doc', 'text': {'elements': [{'text_run': {'content': '目标'}}]}}]}
    monkeypatch.setattr(feishu, 'Feishu', lambda *args, **kwargs: client)
    config = SimpleNamespace(allowed_document_ids=['doc'], allowed_wiki_tokens=['node', 'missing'])
    with closing(Store(tmp_path)) as store:
        saved, failed = feishu.inspect_inputs(config, store)
        assert saved['profile_update'] == 'pending_explicit_import_review'
        assert store.get('feishu_snapshot', saved['snapshot_key'])['blocks'][0]['text'] == '目标'
        assert failed['status'] == 'unavailable' and failed['title'] is None


def test_paged_wiki_table_keeps_unread_elements_without_repeating_cell_text(docx, tmp_path):
    client, state = docx
    state['pages'][''] = {'has_more': True, 'page_token': 'second', 'items': [
        {'block_id': 'doc', 'block_type': 1, 'children': ['title', 'table', 'file']},
        {'block_id': 'title', 'heading1': {'elements': [{'text_run': {'content': '实验结果'}}]}},
        {'block_id': 'table', 'block_type': 31, 'children': ['cell'],
         'table': {'property': {'row_size': 1, 'column_size': 1}}},
    ]}
    state['pages']['second'] = {'has_more': False, 'items': [
        {'block_id': 'file', 'block_type': 23, 'file': {'token': 'data', 'name': '汇总.csv'}},
        {'block_id': 'cell', 'block_type': 32, 'children': ['value']},
        {'block_id': 'value', 'text': {'elements': [{'text_run': {'content': 'A|B '}},
            {'equation': {'content': 'x=2'}}, {'mention_user': {'user_id': 'sample'}}]}},
    ]}
    with pytest.raises(ValueError, match='allowlist'):
        client.read_wiki('other')
    snapshot = client.read_wiki('node')
    assert [b['block_id'] for b in snapshot['blocks']] == ['title', 'table']
    assert r'A\|B $x=2$' in snapshot['blocks'][1]['text']
    assert {'block_id': 'value', 'element': ['mention_user']} in snapshot['unread_items']
    assert snapshot['attachments'][0]['section'] == '实验结果'
    with closing(Store(tmp_path)) as store:
        key, _, reused, path = feishu.save_snapshot(store, snapshot, directory=tmp_path)
        assert not reused and path.is_file()
        later = {**snapshot, 'fetched_at': '2027-01-01T00:00:00+00:00'}
        assert feishu.save_snapshot(store, later, directory=tmp_path) == (key, snapshot, True, path)
        with pytest.raises(ValueError, match='conflicts'):
            feishu.save_snapshot(store, {**snapshot, 'blocks': []})


@pytest.mark.parametrize('failure,reason', [('repeat', 'page token'), ('missing', 'page token'),
                                           ('changed', 'changed during fetch'), ('duplicate', 'Duplicate'),
                                           ('no_revision', 'revision'),
                                           ('detached', 'unreachable'), ('cycle', 'repeated or missing')])
def test_invalid_pages_never_create_a_mixed_snapshot(docx, failure, reason):
    client, state = docx
    page = {'items': [{'block_id': 'doc'}]}
    state['pages'][''] = page
    if failure == 'repeat':
        page.update(has_more=True, page_token='again')
        state['pages']['again'] = page
    elif failure == 'missing':
        page['has_more'] = True
    elif failure == 'changed':
        state['revisions'] = iter([1, 2])
    elif failure == 'no_revision':
        state['revisions'] = iter([None, None])
        page['items'][0]['text'] = {'elements': [{'text_run': {'content': '无版本正文'}}]}
    elif failure == 'cycle':
        page['items'][0]['children'] = ['doc']
    else:
        page['items'].append({'block_id': 'doc' if failure == 'duplicate' else 'stray'})
    with pytest.raises(ValueError, match=reason):
        client.read('doc')


@pytest.mark.parametrize('final_revision', [1, 2])
def test_image_sampling_reuses_downloads_and_rechecks_revision(docx, final_revision):
    client, state = docx
    state['revisions'] = iter([1, 1, final_revision])
    images = [{'block_id': f'img{i}', 'block_type': 27, 'image': {'token': token}}
              for i, token in enumerate(['plot', 'plot', 'denied', 'busy', 'invalid!', 'outside'])]
    state['pages'][''] = {'items': [
        {'block_id': 'doc', 'block_type': 1, 'children': [block['block_id'] for block in images]}, *images]}
    state['media'] = {'plot': httpx.Response(200, content=b'\x89PNG\r\n\x1a\nfixture'),
                      'denied': httpx.Response(403, json={'code': 99991672}),
                      'busy': httpx.Response(429)}
    headers = client._authenticate()
    if final_revision != 1:
        with pytest.raises(ValueError, match='changed during image fetch'):
            client._read_document_images('doc', headers)
    else:
        result = client._read_document_images('doc', headers)
        assert [row['status'] for row in result['images']] == [
            'downloaded', 'downloaded', 'scope_missing', 'rate_limited', 'invalid_token', 'sample_limit']
        assert result['images'][0]['media_type'] == 'image/png'
        assert all('token' not in row for row in result['images'])
    assert state['downloads'] == ['plot', 'denied', 'busy']


STAMP = '2026-12-14T05:00:00+08:00'


@pytest.mark.parametrize('reply', [
    httpx.Response(200, content=b'truncated', headers={'Content-Length': '42'}),
    httpx.Response(200, content=b'undetermined', headers={'Content-Length': 'bad'}),
    httpx.Response(200, content=b'x' * 400001),
    httpx.Response(200, json={'code': 1061004}), httpx.Response(200, json={'code': 7}),
    httpx.Response(200, content=b'[]', headers={'Content-Type': 'application/json'}),
    httpx.Response(429), httpx.Response(503),
])
def test_single_interrupted_text_file_is_retried_without_poisoning_the_batch(folder, reply):
    files, (store, account, binding) = folder
    files['a'] = ('实验.md', 'file', reply)
    files['b'] = ('记录.txt', 'file', '完整记录')
    manifest = folders.freeze_folder(store, account, binding, STAMP, 'imported')
    args = (store, account, 'p', binding, manifest, STAMP)
    result = folders.folder_batch(*args)
    assert [r['source_id'] for r in result['records']] == ['feishu:b']
    assert result.pop('document_failures')[0]['token'] == 'a'
    assert JournalBatch.model_validate(result).verified_document_gap
    files['a'] = ('实验.md', 'file', '重试恢复')
    restored = JournalBatch.model_validate(folders.folder_batch(*args))
    assert not restored.blocked and restored.records[0].blocks[0].text == '重试恢复'


@pytest.mark.parametrize('status,expected', [
    (403, 'feishu_documents_unavailable'), (429, 'feishu_folder_rate_limited'), (503, 'feishu_folder_service')
])
def test_only_transient_failures_retry_an_entirely_unreadable_batch(folder, status, expected):
    files, (store, account, binding) = folder
    files['a'] = ('2026-12-13.md', 'file', httpx.Response(status))
    manifest = folders.freeze_folder(store, account, binding, STAMP, 'daily')
    result = folders.folder_batch(store, account, 'p', binding, manifest, STAMP)
    assert result.pop('document_failures')
    batch = JournalBatch.model_validate(result)
    assert batch.blocked and batch.source_runs[0].error == expected


@pytest.mark.parametrize('bad_page', [
    {'items': [{'block_id': 'a', 'children': ['missing']}]},
    {'items': [{'block_id': 'a'}], 'has_more': True},
    {'items': None}, {'items': [{'block_id': 'a', 'children': ['a']}]},
])
def test_broken_native_document_does_not_block_remaining_sources(folder, monkeypatch, bad_page):
    files, (store, account, binding) = folder
    files.update(a=('实验', 'docx', None), b=('记录.txt', 'file', '正常'))
    original = folders.SharedFolder._get

    def read(client, path, *args, **kwargs):
        if path.endswith('/blocks'):
            return bad_page
        return original(client, path, *args, **kwargs)

    monkeypatch.setattr(folders.SharedFolder, '_get', read)
    manifest = folders.freeze_folder(store, account, binding, STAMP, 'imported')
    result = folders.folder_batch(store, account, 'p', binding, manifest, STAMP)
    assert [r['source_id'] for r in result['records']] == ['feishu:b']
    assert result.pop('document_failures')[0]['token'] == 'a'
    assert JournalBatch.model_validate(result).verified_document_gap


def test_mismatched_saved_manifest_does_not_read_an_unselected_folder(nested_folder, monkeypatch):
    _, _, (store, account, binding) = nested_folder
    manifest = folders.freeze_folder(store, account, binding, STAMP, 'imported')
    limited = {**binding, 'selection': ['new']}
    monkeypatch.setattr(folders.SharedFolder, 'read_blocks', lambda *_a, **_k: pytest.fail('read outside selection'))
    result = folders.folder_batch(store, account, 'p', limited, manifest, STAMP)
    assert not result['records'] and JournalBatch.model_validate(result).blocked


@pytest.mark.parametrize('reply,reason', [
    (httpx.Response(200, content=b'GIF89a', headers={'Content-Length': '44'}), 'download_failed'),
    (httpx.Response(200, content=b'GIF89a', headers={'Content-Range': 'bytes 0-5/12'}), 'download_failed'),
    (httpx.Response(206, content=b'GIF89a'), 'download_failed'),
    (httpx.Response(200, content=b'GIF89a', headers={'Content-Length': '9000000'}), 'size_limit'),
    (httpx.Response(200, html='login required'), 'unsupported_format'),
    (httpx.Response(403, content=b'bad response', headers={'Content-Type': 'application/json'}), 'permission_denied'),
])
def test_corrupt_images_never_reach_ocr(docx, reply, reason):
    client, state = docx
    state['media']['plot'] = reply
    assert client._download_image('plot', client._authenticate())['status'] == reason


@pytest.fixture
def illustrated_folder(monkeypatch, tmp_path):
    state = {'revision': 1, 'downloads': [], 'media': httpx.Response(200, content=b'GIF89aplot'),
             'modified': '1797166800', 'name': '2026年记录'}

    def respond(request):
        path = request.url.path
        if path.endswith('/drive/v1/files'):
            data = {'has_more': False, 'files': [
                {'name': state['name'], 'token': 'doc', 'type': 'docx', 'parent_token': 'root',
                 'modified_time': state['modified'], 'url': 'https://team.feishu.cn/docx/doc?source=note'},
                {'name': '笔记', 'token': 'other', 'type': 'docx', 'parent_token': 'root'}]}
        elif path.endswith('/blocks'):
            data = {'has_more': False, 'items': [
                {'block_id': 'doc', 'block_type': 1,
                 'children': ['date', 'result', 'figure', 'bad', 'earlier', 'older']},
                {'block_id': 'date', 'heading1': {'elements': [{'text_run': {'content': '12.13'}}]}},
                {'block_id': 'result', 'text': {'elements': [{'text_run': {'content': '值\n变化'}}, {'equation': {}}]}},
                {'block_id': 'figure', 'block_type': 27, 'image': {'token': 'img', 'caption': {'content': '曲线'}}},
                {'block_id': 'bad', 'block_type': 27, 'image': {}},
                {'block_id': 'earlier', 'heading1': {'elements': [{'text_run': {'content': '12.12'}}]}},
                {'block_id': 'older', 'block_type': 27, 'image': {'token': 'prior'}}]}
        elif path.endswith('/download'):
            state['downloads'].append(path.split('/')[-2])
            if state.get('move'):
                state['name'] = '移动后'
            if state.get('edit'):
                state['revision'] += 1
            return state['media']
        else:
            assert path.endswith('/documents/doc')
            data = {'document': {'revision_id': state['revision']}}
        return httpx.Response(200, json={'code': 0, 'data': data})

    _, account, binding = offline_folder(monkeypatch, respond)
    binding['selection'] = ['doc']
    with closing(Store(tmp_path)) as store:
        manifest = folders.freeze_folder(store, account, binding, STAMP, 'imported')
        yield (store, account, 'project', binding, manifest, STAMP), state


def test_manual_line_preview_anchors_images_without_download_and_expires(illustrated_folder, monkeypatch):
    (store, account, _, binding, *_), state = illustrated_folder
    args = (store, account, binding, 'feishu:doc')
    monkeypatch.setattr(folders, 'time', SimpleNamespace(monotonic=lambda: 1))
    first = folders.manual_preview(*args, limit=2)
    assert first['line_count'] == 4 and first['has_more']
    assert [image['after_line'] for image in first['images']] == [3, 3, 4]
    assert first['images'][0]['caption'] == '曲线' and first['lines'][1]['date'] == '2026-12-13'
    state['revision'] = 2
    assert folders.manual_preview(*args, offset=2)['revision'] == '1'
    monkeypatch.setattr(folders, 'time', SimpleNamespace(monotonic=lambda: 2 + folders.MANUAL_PREVIEW_TTL))
    assert folders.manual_preview(*args)['revision'] == '2'
    assert not state['downloads']
    with pytest.raises(folders.ManualSelectionError, match='范围'):
        folders.manual_preview(store, account, binding, 'feishu:other')


def test_owner_image_sample_respects_selection_and_rechecks_after_download(illustrated_folder, monkeypatch):
    from neuroei import research_workspace

    (store, account, project_id, binding, *_), state = illustrated_folder
    project = {'owner_id': 'other'}
    monkeypatch.setattr(research_workspace, 'project_for', lambda *_: project)
    args = (store, account, project_id)
    with pytest.raises(PermissionError, match='创建'):
        folders.read_folder_images(*args, 'doc')
    project['owner_id'] = account['user_id']
    with pytest.raises(folders.FolderUnavailable, match='绑定'):
        folders.read_folder_images(*args, 'doc')
    project['feishu'] = binding
    with pytest.raises(PermissionError, match='已选'):
        folders.read_folder_images(*args, 'other')
    with pytest.raises(ValueError, match='sample size'):
        folders.read_folder_images(*args, 'doc', limit=0)
    sample = folders.read_folder_images(*args, 'doc', limit=2)
    assert [i['status'] for i in sample['images']] == ['downloaded', 'invalid_token', 'sample_limit']
    assert sample['file'] == 'https://team.feishu.cn/docx/doc' and state['downloads'] == ['img']
    state['move'] = True
    with pytest.raises(folders.FolderUnavailable, match='变化'):
        folders.read_folder_images(*args, 'doc', limit=1)


def test_daily_image_ocr_retry_stays_on_exact_revision_and_day(illustrated_folder):
    args, state = illustrated_folder
    day = date(2026, 12, 13)
    seen = []

    def ocr(data):
        seen.append(data)
        return '试验曲线'

    def model_down(_data):
        raise OSError('offline')

    def run(**options):
        return folders.folder_batch(*args, image_reader=ocr, image_day=day, **options)

    initial = run()
    assert seen == [b'GIF89aplot'] and state['downloads'] == ['img']
    assert 'feishu_image_ocr:1:1:1' in initial['warnings']
    assert 'feishu_equations_not_read:doc:1' in initial['warnings']
    assert initial['records'][1]['record_date'] == '2026-12-13'
    assert run()['records'][1]['blocks'][0]['text'] == '试验曲线'
    assert state['downloads'] == ['img']
    retried = run(sol_image_reader=model_down)
    assert 'feishu_image_transcripts:1:1:1:0:1' in retried['warnings']
    assert len(seen) == 1
    state['media'] = httpx.Response(429)
    interrupted = run(sol_image_reader=model_down)
    assert interrupted['records'][1]['blocks'][0]['text'] == '试验曲线'
    state['revision'] = 2
    assert len(run()['records']) == 1


@pytest.mark.parametrize('change', ['move', 'edit'])
def test_stale_image_scan_cannot_publish_mixed_data(illustrated_folder, change):
    args, state = illustrated_folder
    state[change] = True
    result = folders.folder_batch(*args, image_reader=lambda _: '曲线', image_day=date(2026, 12, 13))
    if change == 'move':
        assert JournalBatch.model_validate(result).blocked
    else:
        assert not any(':image:' in r['source_id'] for r in result['records'])
        assert 'feishu_image_ocr:0:2:1' in result['warnings']


def test_image_access_revoked_during_read_requires_fresh_grant(illustrated_folder, monkeypatch):
    args, state = illustrated_folder
    invalidated = []
    def revoke(_store, owner, grant, _header):
        invalidated.append((owner, grant))
        return True

    monkeypatch.setattr(folders, 'invalidate_grant', revoke)
    state['media'] = httpx.Response(401)
    batch = folders.folder_batch(*args, image_reader=lambda _: pytest.fail('No authorized bytes'))
    assert invalidated == [('owner', 'fixture')] and state['downloads'] == ['img']
    assert batch['source_runs'][0]['error'] == 'feishu_authorization_required'


def test_image_transcripts_share_the_batch_text_budget(illustrated_folder, monkeypatch):
    args, state = illustrated_folder
    monkeypatch.setattr(folders, 'MAX_FOLDER_TEXT_CHARS', 24)
    batch = folders.folder_batch(*args, image_reader=lambda _: 'x' * 18, image_day=date(2026, 12, 13))
    assert JournalBatch.model_validate(batch).blocked and not batch['records']
    state['name'] = '已移动'
    assert JournalBatch.model_validate(folders.folder_batch(*args)).blocked


def test_directory_and_document_limits_do_not_silently_truncate(nested_folder, monkeypatch):
    pages, _, args = nested_folder
    listing = folders.browse(*args[:2], args[2]['url'])
    assert [r['path'] for r in listing['entries'] if r['readable']] == [
        ['2026年', '12月13日.md'], ['2025年', '12月13日.md']]
    monkeypatch.setattr(folders, 'MAX_FOLDER_DOCUMENTS', 1)
    with pytest.raises(folders.FolderUnavailable, match='子目录'):
        folders.freeze_folder(*args, STAMP, 'imported')
    args[2]['selection'] = ['new']
    manifest = folders.freeze_folder(*args, STAMP, 'imported')
    assert len(manifest) == 1
    pages['root', 'next'] = []
    with pytest.raises(folders.FolderUnavailable, match='已移出'):
        folders.freeze_folder(*args, STAMP, 'imported')
    monkeypatch.setattr(folders, 'MAX_FOLDER_LIST_REQUESTS', 1)
    with pytest.raises(folders.FolderUnavailable, match='浏览上限'):
        folders.browse(*args[:2], args[2]['url'])


@pytest.mark.parametrize('url', ['https://[broken', 'http://example.feishu.cn/drive/folder/test',
                                 'https://example.feishu.cn/docx/doc', 'https://example.test/drive/folder/root'])
def test_invalid_folder_link_is_rejected_before_authentication(url):
    with pytest.raises(folders.FolderUnavailable, match='/drive/folder/'):
        folders.browse(None, {}, url)


def test_manual_preview_page_keeps_long_next_line_reachable_and_respects_cache_limit(folder, monkeypatch):
    files, args = folder
    monkeypatch.setattr(folders, 'MANUAL_PREVIEW_CACHE_SIZE', 1)
    files['long'] = ('实验.txt', 'file', 'a' * 150000 + '\n' + 'b' * 150000)
    files['other'] = ('对比.txt', 'file', '对比')
    first = folders.manual_preview(*args, 'feishu:long')
    assert first['truncated'] and first['has_more'] and len(first['lines']) == 1
    second = folders.manual_preview(*args, 'feishu:long', offset=1)
    assert not second['has_more'] and second['lines'][0]['n'] == 2
    folders.manual_preview(*args, 'feishu:other')
    files['long'] = ('实验.txt', 'file', '新版本')
    assert folders.manual_preview(*args, 'feishu:long')['lines'][0]['text'] == '新版本'
    for page in [{'offset': 'bad'}, {'offset': -1}, {'limit': 501}]:
        with pytest.raises(folders.ManualSelectionError, match='分页'):
            folders.manual_preview(*args, 'feishu:long', **page)
    with pytest.raises(folders.ManualSelectionError, match='选择'):
        folders.manual_row(*args, 'other')
    for call in (folders.manual_preview, folders.manual_row):
        with pytest.raises(folders.ManualSelectionError, match='连接'):
            call(*args[:2], None, 'feishu:long')


def test_empty_manifest_is_distinct_from_failed_listing_and_future_edits(illustrated_folder):
    args, state = illustrated_folder
    state['modified'] = '1900000000'
    assert folders.freeze_folder(*args[:2], args[3], STAMP, 'daily') == []
    assert not JournalBatch.model_validate(folders.folder_batch(*args[:4], [], STAMP)).blocked
    assert JournalBatch.model_validate(folders.folder_batch(*args[:4], None, STAMP)).blocked


def test_missed_daily_uses_only_the_target_sections_of_a_later_revision(illustrated_folder, monkeypatch):
    (store, account, project, binding, *_), state = illustrated_folder
    state['modified'] = '1797519600'  # December 17, after the missed December 13 check.
    stamp = '2026-12-13T05:00:00+08:00'
    observed = '2026-12-19T12:00:00+08:00'
    monkeypatch.setattr(folders, 'now', lambda: observed)
    args = store, account, binding, stamp, 'daily'
    assert folders.freeze_folder(*args) == []
    rows = folders.freeze_folder(*args, catch_up=True)
    assert len(rows) == 1 and rows[0]['modified_at'].startswith('2026-12-17')
    day = date(2026, 12, 12)
    batch = folders.folder_batch(store, account, project, binding, rows, observed,
                                 image_reader=lambda _: '曲线', image_day=day)
    records = JournalBatch.model_validate(batch).records
    assert state['downloads'] == ['prior']
    selected, unknown, pending, _ = folders.daily_model_records(records, {}, day, rows, catch_up=True)
    assert not unknown and pending == {'feishu:doc': ['date', 'result']}
    assert [b.block_id for r in selected for b in r.blocks] == ['earlier', 'older']
    prior = {r.source_id: {'version': r.content_version, 'record': r.model_dump(mode='json'),
                           'deferred_dated_blocks': ['earlier', 'date']} for r in records}
    selected, _, pending, _ = folders.daily_model_records(records, prior, day, rows, catch_up=True)
    assert pending == {'feishu:doc': ['date']}
    assert [b.block_id for r in selected for b in r.blocks] == ['earlier', 'older']
    state['modified'] = '1900000000'
    assert folders.freeze_folder(*args, catch_up=True) == []


@pytest.mark.parametrize('failure,reason,code', [
    (httpx.Response(200, json={'code': 99991672}), '缺少云空间', 'permission'),
    (httpx.Response(403, html='private'), '拒绝读取文件夹', 'permission'),
    (httpx.Response(502), 'HTTP 502', 'service'),
    (httpx.Response(200, html='login'), '飞书读取失败', 'service'),
    (httpx.Response(200, json={'code': 12}), '飞书拒绝', 'unknown'),
    (httpx.Response(200, json={'code': 0, 'data': {'files': [{}], 'has_more': False}}), '文件夹读取失败', 'service'),
])
def test_interrupted_child_listing_refuses_to_publish_parent_files(nested_folder, failure, reason, code):
    pages, _, args = nested_folder
    manifest = folders.freeze_folder(*args, STAMP, 'daily')
    pages['old', ''] = failure
    with pytest.raises(folders.FolderUnavailable, match=reason) as error:
        folders.browse(*args[:2], args[2]['url'])
    assert error.value.code == code
    batch = folders.folder_batch(*args[:2], 'p', args[2], manifest, STAMP)
    suffix = 'unavailable' if code == 'unknown' else code
    assert batch['source_runs'][0]['error'] == 'feishu_folder_' + suffix
    assert not batch['records']


def test_text_delta_selects_only_unique_edits_and_preserves_ambiguous_lines_for_retry(folder):
    files, (store, account, binding) = folder
    day = date(2026, 12, 13)
    files['t'] = ('2026-12-13.md', 'file', '背景\n新增一\n对照\n新增二\n')
    manifest = folders.freeze_folder(store, account, binding, STAMP, 'daily')
    args = (store, account, 'p', binding, manifest, STAMP)
    record, = JournalBatch.model_validate(folders.folder_batch(*args)).records
    source = record.source_id
    saved = record.model_dump(mode='json')
    saved['blocks'][0]['text'] = '背景\n对照\n'
    prior = {source: {'record': saved}}
    selected = folders.daily_model_records([record], prior, day, manifest)[0]
    assert [r.blocks[0].text for r in selected] == ['新增一\n', '新增二\n']
    files['t'] = ('2026-12-13.md', 'file', '背景\n重复\n对照\n重复\n')
    repeated, = JournalBatch.model_validate(folders.folder_batch(*args)).records
    selected, unresolved, _, _ = folders.daily_model_records([repeated], prior, day, manifest)
    assert not selected and unresolved == [source]
    prior[source]['version'] = record.content_version
    assert not folders.daily_model_records([record], prior, day, manifest)[0]
    assert folders.daily_model_records([record], prior, day, [])[0] == [record]


def test_ambiguous_heading_skip_and_future_deferral_do_not_mark_the_wrong_day():
    day = date(2026, 12, 13)
    manifest = [{'token': 'doc', 'path': ['2026年', '笔记']}]
    record = JournalRecord.model_validate({
        'user_id': 'owner', 'project_id': 'p', 'source_id': 'feishu:doc', 'record_date': None,
        'available_at': STAMP, 'synced_at': STAMP, 'source_modified_at': STAMP,
        'blocks': [{'document_id': 'doc', 'block_id': 'p', 'text': '待查', 'revision': '1',
                    'section': '2026年 / 笔记 / 2.30'}]})
    for review in (None, lambda *_: ([], [])):
        assert folders.daily_model_records([record], {}, day, manifest, review=review) == (
            [], [], {}, [record.source_id])
    assert folders.entry_date('2月30日', day.year) is None
    record.blocks[0].section = '2026年 / 笔记 / 12.12'
    assert folders.daily_model_records([record], {}, day, manifest) == ([], [record.source_id], {}, [])
    record.source_id += ':attachment:data'
    assert folders.daily_model_records([record], {}, day, manifest) == ([], [], {}, [record.source_id])


def test_attachment_budget_reports_omissions_and_keeps_independent_docs(folder, monkeypatch):
    files, (store, account, binding) = folder
    files.update(a=('附件', 'docx', None), b=('记录.md', 'file', '完整正文'))
    manifest = folders.freeze_folder(store, account, binding, STAMP, 'imported')
    args = (store, account, 'p', binding, manifest, STAMP)
    get = folders.SharedFolder._get
    pending = ['large', 'fit', 'other']

    def read(client, path, *args, **kwargs):
        if path.endswith('/blocks'):
            return {'items': [
                {'block_id': 'a', 'block_type': 1, 'children': pending},
                *[{'block_id': key, 'block_type': 23, 'file': {'token': key, 'name': key + '.csv'}}
                  for key in pending]]}
        return get(client, path, *args, **kwargs)

    monkeypatch.setattr(folders.SharedFolder, '_get', read)
    monkeypatch.setattr(folders, 'MAX_FOLDER_ATTACHMENT_CHARS', len('附件：fit.csv\n乙'))
    files['large'] = ('large.csv', 'file', '甲' * 20)
    files['fit'] = ('fit.csv', 'file', '乙')
    first = folders.folder_batch(*args)
    assert 'feishu_attachments_over_limit:a:2' in first['warnings']
    assert [r['source_id'] for r in first['records']] == ['feishu:b', 'feishu:a:attachment:fit']
    pending[:] = ['large']
    files['large'] = ('large.csv', 'file', httpx.Response(404))
    interrupted = folders.folder_batch(*args)
    assert interrupted.pop('attachment_failures')[0]['name'] == 'large.csv'
    assert JournalBatch.model_validate(interrupted).verified_document_gap


def test_invalid_table_grid_cannot_duplicate_a_single_measurement(docx):
    client, state = docx
    state['pages'][''] = {'items': [
        {'block_id': 'doc', 'block_type': 1, 'children': ['table']},
        {'block_id': 'table', 'block_type': 31, 'children': ['cell'],
         'table': {'property': {'row_size': 1, 'column_size': 2}, 'cells': ['cell', 'cell']}},
        {'block_id': 'cell', 'block_type': 32, 'children': ['value']},
        {'block_id': 'value', 'text': {'elements': [{'text_run': {'content': '3.14'}}]}}]}
    result = client.read('doc')
    assert [b['text'] for b in result['blocks']] == ['3.14']
    assert result['unread_items'][0]['reason'] == 'table_structure_unavailable'


@pytest.mark.parametrize('target', ['https://other.feishu.cn/wiki/node',
                                     'https://m13ru2b365j.feishu.cn/docx/node'])
def test_wiki_url_must_be_an_explicit_node_in_the_selected_tenant(docx, target):
    client, _ = docx
    with pytest.raises(ValueError, match='Wiki host|Explicit wiki'):
        client.read_wiki(target)
    with pytest.raises(ValueError, match='allowlist'):
        client.read('other')


def test_wiki_read_rejects_mismatched_metadata_and_malformed_pagination(docx, monkeypatch):
    client, state = docx
    state['pages'][''] = {'items': [{'block_id': 'doc', 'text': {'elements': [{'text_run': {'content': '值'}}]}}]}
    get = client._get
    metadata = {'document': {'document_id': 'other', 'revision_id': 1}}
    monkeypatch.setattr(client, '_get', lambda path, *a, **k: metadata if path.endswith('/doc') else get(path, *a, **k))
    with pytest.raises(ValueError, match='identity'):
        client.read_wiki('https://m13ru2b365j.feishu.cn/wiki/node')
    metadata['document']['document_id'] = 'doc'
    state['pages']['']['has_more'] = None
    with pytest.raises(ValueError, match='page'):
        client.read('doc')
