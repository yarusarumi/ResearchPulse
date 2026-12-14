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
