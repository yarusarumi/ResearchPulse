"""Replay Feishu listings, native documents and file downloads up to daily selection."""
from contextlib import closing
from datetime import date
from types import SimpleNamespace

import httpx
import pytest

from neuroei import feishu
from neuroei import feishu_folders as folders
from neuroei.project_understanding import JournalBatch
from neuroei.store import Store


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

    class OfflineFolder(folders.SharedFolder):
        def __init__(self, store, account, link, **kwargs):
            super().__init__(store, account, link, transport=httpx.MockTransport(respond), grant_id='fixture')

        def _authenticate(self):
            return {}

    monkeypatch.setattr(folders, 'SharedFolder', OfflineFolder)
    binding = {'url': 'https://example.feishu.cn/drive/folder/root', 'selection': []}
    return files, (None, {'user_id': 'owner'}, binding)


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


def test_oversized_line_cannot_return_endless_empty_preview(folder, monkeypatch):
    files, args = folder
    files['long'] = ('超长.md', 'file', 'x' * 200001)
    monkeypatch.setattr(folders, 'current_grant_id', lambda *_: 'fixture')
    monkeypatch.setattr(folders, '_MANUAL_PREVIEWS', folders.OrderedDict())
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
