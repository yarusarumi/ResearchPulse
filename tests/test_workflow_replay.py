"""Exercise direction planning and journal analysis up to the provider boundary."""
import json
from contextlib import closing
from datetime import date

import pytest
from model_samples import replay_client

from neuroei import ai_backend, codex_model_client, visual_review
from neuroei.config import LLMConfig
from neuroei.daily_scope_review import review_delta
from neuroei.direction_queries import QueryPlanningFailed, resolve_direction_queries
from neuroei.direction_suggestions import suggest_direction
from neuroei.feishu_image_ocr import CODEX_SECTION, transcribe_sol
from neuroei.llm import ModelFailure
from neuroei.project_understanding import JournalBatch, JournalRecord, understand
from neuroei.project_understanding_spans import SpanSelectingUnderstandingExtractor
from neuroei.store import Store


@pytest.fixture
def store(tmp_path):
    with closing(Store(tmp_path)) as workspace:
        yield workspace


def test_public_query_plan_reuses_only_valid_translations(store):
    direction = {'direction_id': 'private-id', 'title': '内部方向', 'description': '内部进度',
                 'questions': ['待核对结论'], 'public_queries': ['机械臂控制']}
    topics = []
    phrases = iter(('robot AND control', 'robot control', 'robot imitation', 'robot imitation learning'))

    def translate(system, payload):
        assert set(payload) == {'public_topic_text', 'instruction'}
        assert not any(secret in str(payload) for secret in ('内部', '待核对', 'private-id'))
        topics.append(payload['public_topic_text'])
        phrase = next(phrases)
        return {'queries': [phrase, phrase]}

    with closing(replay_client(store, translate, calls=4)) as client:
        with pytest.raises(QueryPlanningFailed):
            resolve_direction_queries(client, store, direction)
        plan = resolve_direction_queries(client, store, direction)
        assert not plan['reused'] and plan['queries'] == ['robot control']
        cached = resolve_direction_queries(client, store, {**direction, 'description': '修改内部进度'})
        assert cached == {**plan, 'reused': True}
        updated = {**direction, 'public_queries': ['机械臂模仿']}
        changed = resolve_direction_queries(client, store, updated)
        assert changed['queries'] == ['robot imitation']
        old = store.get('direction_query_plan', changed['plan_id'])
        store.put('direction_query_plan', changed['plan_id'], {**old, 'queries': ['robot OR imitation']})
        repaired = resolve_direction_queries(client, store, updated)
        assert repaired['queries'] == ['robot imitation learning']
        assert resolve_direction_queries(client, store, updated) == {**repaired, 'reused': True}
        explicit = resolve_direction_queries(client, store, {**updated, 'public_queries': ['robot learning']})
        assert explicit['origin'] == 'explicit_public_queries'
    assert topics == [['机械臂控制'], ['机械臂控制'], ['机械臂模仿'], ['机械臂模仿']]


@pytest.mark.parametrize('duplicate', [False, True])
def test_direction_draft_requires_distinct_searches(store, monkeypatch, duplicate):
    def draft(system, payload):
        assert payload == {'title': '机器人学习'}
        return {'overview': '研究如何让机器人从示范中学习控制策略。通常比较不同训练数据及评估环境下的表现。主要难点在于泛化。',
                'subareas': ['模仿学习', '泛化', '策略评估'],
                'suggestions': [{'question': '怎样选择示范？', 'query': 'robot imitation learning'},
                                {'question': '怎样评估迁移？', 'query': 'Robot  Imitation Learning' if duplicate
                                 else 'robot policy transfer'}]}

    monkeypatch.setattr(ai_backend, 'selected', lambda: 'deepseek')
    monkeypatch.setattr(ai_backend, 'text_client', lambda *a, **kw: replay_client(store, draft, calls=1))
    args = (store, {'user_id': 'local-id'}, {'title': '机器人学习'})
    if duplicate:
        with pytest.raises(ModelFailure, match='Invalid direction suggestions'):
            suggest_direction(*args)
    else:
        assert suggest_direction(*args)['suggestions'][1]['query'] == 'robot policy transfer'


STAMP = '2026-12-12T06:00:00+08:00'


def journal(rows, source='daily'):
    return JournalRecord(user_id='owner', project_id='project', source_id=source, record_date='2026-12-11',
                         available_at=STAMP, synced_at=STAMP, source_modified_at=STAMP,
                         blocks=[{'document_id': source, 'block_id': key, 'section': section,
                                  'revision': '2', 'text': text} for key, section, text in rows])


def batch(record):
    return JournalBatch(records=[record], source_runs=[{'source_id': record.source_id, 'status': 'read'}])


def test_daily_scope_requires_exact_date_anchor_even_for_model_approved_text(store):
    record = journal([('old', '2026-12-10', '旧进展'), ('new', '2026-12-11', '新进展'),
                      ('near', '2026-12-11', '同日补充'), ('unknown', '待整理', '无日期记录')])

    def date_review(system, payload):
        assert (payload['target_date'], payload['modified_date']) == ('2026-12-11', '2026-12-12')
        by_id = {row['block_id']: row for row in payload['candidates']}
        assert set(by_id) == {'old', 'new', 'near'}
        assert by_id['new']['previous_text'] == '修订前'
        assert by_id['new']['same_section_context'] == [{'block_id': 'near', 'text': '同日补充'}]
        return {'decisions': [{'block_id': key, 'disposition': 'target', 'quote': quote} for key, quote in
                              [('old', '2026-12-10'), ('new', '2026-12-11'), ('near', '12月11日')]]}

    with closing(replay_client(store, date_review, calls=1)) as client:
        accepted, pending = review_delta(client, record, record.blocks, [{'block_id': 'new', 'text': '修订前'}],
                                         date(2026, 12, 11), max_calls=2)
    assert [block.block_id for block in accepted] == ['new']
    assert pending == ['old', 'near', 'unknown']


def selection_reply(source, span, kind, text):
    return {'items': [{'id': 'item', 'kind': kind, 'text': text, 'epistemic': 'recorded',
                       'conditions': [], 'occurred_on': None, 'citations': [{'span_id': span}]}],
            'needs': [], 'warnings': [], 'reviews': [{'source_id': source, 'decision': 'research_change',
                                                       'reason': '新增记录'}]}


def test_manual_selection_repairs_unknown_span_without_leaking_other_lines(store):
    text = '不属于选段\n补做对照实验。\nplot.png\n尚未选中的结果'
    record = journal([('notes', '实验', text)])
    selection = {'source_id': 'daily', 'line_start': 2, 'line_end': 3, 'revision': '2'}
    material = []

    def extract(system, payload):
        material.append(payload['journals'])
        source, = payload['journals']
        assert 'user_id' not in source and 'project_id' not in source
        assert source['blocks'] == [[0, [['s001', '补做对照实验。'], [None, '\n'], [None, 'plot.png']]]]
        span = 's999' if len(material) == 1 else 's001'
        return selection_reply('daily', span, 'method', '补做对照实验。')

    with closing(replay_client(store, extract, calls=2)) as client:
        args = (store, SpanSelectingUnderstandingExtractor(client), batch(record))
        opts = {'user_id': 'owner', 'project_id': 'project', 'as_of': STAMP, 'imported_at': STAMP}
        stale = understand(*args, manual_selection={**selection, 'revision': '1'}, **opts)
        assert stale['reason'] == 'manual_selection_stale' and not material
        result = understand(*args, manual_selection=selection, **opts)
    assert result['status'] == 'completed' and len(material) == 2 and material[0] == material[1]
    item, = store.get('understanding_state', result['state_version'])['items']
    ref, = item['source_refs']
    assert text[ref['quote_char_start']:ref['quote_char_end']] == ref['quote'] == '补做对照实验。'


def test_journal_image_transcription_cannot_establish_a_result(store, monkeypatch):
    def run(prompt, schema, images):
        messages = json.loads(prompt.split('\n\n', 1)[1])
        assert '飞书日报图片转写' in messages[0]['content']
        assert '不要估算' in messages[1]['content']
        assert schema['required'] == ['transcription'] and images == (b'prepared',)
        return '{"transcription":"  时间 (ms)  "}', {}

    monkeypatch.setattr(visual_review, 'prepared_image', lambda data: b'prepared' if data else None)
    monkeypatch.setattr(codex_model_client, 'codex_login_ready', lambda _: True)
    with closing(codex_model_client.CodexModelClient(LLMConfig(request_attempts=1), store, 'image',
                                                   runner=store.root / 'fixture.exe')) as client:
        monkeypatch.setattr(client, '_run', run)
        assert transcribe_sol(b'', client=client) == '' and client.calls == 0
        transcript = transcribe_sol(b'image', client=client)
        assert transcript == '时间 (ms)' and client.calls == 1

    record = journal([('plot', CODEX_SECTION + ' / 图例', transcript)], source='daily:image:plot')

    def extract(system, payload):
        image, = payload['journals']
        assert image['blocks'] == [[0, [['s001', transcript]]]]
        return selection_reply(record.source_id, 's001', 'result', '图例标示时间单位为 ms。')

    with closing(replay_client(store, extract, calls=1)) as client:
        result = understand(store, SpanSelectingUnderstandingExtractor(client), batch(record), user_id='owner',
                            project_id='project', as_of=STAMP, imported_at=STAMP)
    item, = store.get('understanding_state', result['state_version'])['items']
    assert (item['kind'], item['epistemic']) == ('observation', 'unconfirmed')
