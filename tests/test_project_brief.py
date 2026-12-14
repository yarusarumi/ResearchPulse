import json

import httpx
import pytest

from neuroei import ai_backend, project_brief
from neuroei.llm import FlashClient, ModelFailure
from neuroei.project_understanding import identity
from neuroei.store import Store


@pytest.mark.parametrize('backend,limit', [('deepseek', 200_000), ('sol-high', 128_000)])
def test_truncated_project_brief_is_saved_after_separate_sections(tmp_path, monkeypatch, backend, limit):
    user, project, version = 'reader', 'project', 'state'
    evidence = {
        'id': 'item', 'kind': 'goal', 'text': '检验机械臂的选格准确率', 'epistemic': 'recorded',
        'relation': 'observes', 'conditions': [], 'target_ids': [],
        'source_refs': [{'quote': '检验机械臂的选格准确率', 'record_date': '2026-12-04'}],
    }
    monkeypatch.setattr(ai_backend, 'selected', lambda: backend)

    def client(config, store, run_id, *, backend):
        # Object used for the desktop DeepSeek path and to drive the same
        # reported truncation through the Codex selection.
        assert config.max_tokens == limit
        if backend == 'sol-high':
            class CodexTruncated:
                def structured(self, material, schema, role):
                    if schema is project_brief.Brief:
                        _, first, later = json.loads(material)
                        assert first['status'] == later['status'] == 'contested'
                        assert later['contradicts'] == [first['id']]
                        raise ModelFailure('Reported output limit', reason='output_truncated')
                    section = next(title for title in project_brief.TITLES.values() if f'「{title}」' in role)
                    return schema(text=f'{section}的摘要', evidence_ids=['E1'])

                def close(self):
                    pass
            return CodexTruncated()

        def respond(request):
            metadata = json.loads(request.content)
            assert metadata['max_tokens'] == limit
            system = metadata['messages'][0]['content']
            section = next((title for title in project_brief.TITLES.values() if f'「{title}」' in system), None)
            return httpx.Response(200, json={
                'choices': [{'finish_reason': 'stop' if section else 'length',
                             'message': {'content': json.dumps({'text': f'{section}的摘要', 'evidence_ids': ['E1']})}}],
            })

        real = FlashClient(config, store, run_id, key_provider=lambda: 'fixture')
        real.http.close()
        real.http = httpx.Client(transport=httpx.MockTransport(respond))
        return real

    monkeypatch.setattr(ai_backend, 'text_client', client)
    store = Store(tmp_path)
    try:
        rows = [evidence]
        if backend == 'sol-high':
            rows += [{**evidence, 'id': 'first', 'kind': 'result', 'text': '提升'},
                     {**evidence, 'id': 'later', 'kind': 'result', 'text': '下降',
                      'relation': 'contradicts', 'target_ids': ['first']}]
        store.put('understanding_state', version, {'user_id': user, 'project_id': project, 'items': rows})
        store.put('understanding_head', identity([user, project]), {'key': version})
        assert project_brief.update_brief(store, {'user_id': user}, project, version, 'test') == 'updated'
        saved = project_brief.saved_brief(store, user, project)['sections']
        assert [(s['title'], s['text']) for s in saved] == [(title, f'{title}的摘要') for title in project_brief.TITLES.values()]
        assert all(section['sources'][0]['quote'] == evidence['text'] for section in saved)
    finally:
        store.close()


def results(count):
    return [{'id': str(i), 'kind': 'result', 'epistemic': 'recorded', 'source_refs': [{'quote': str(i)}],
             'relation': 'add', 'target_ids': []} for i in range(count)]


def test_evidence_keeps_both_sides_of_a_dispute_after_weeks_of_updates():
    items = results(45)
    items[15].update(relation='contradicts', target_ids=['7'])
    selected = project_brief.brief_evidence({'items': items, 'superseded_ids': ['43']})
    assert len(selected) == 8
    assert {'0', '1', '7', '15', '44'} <= {row['id'] for row in selected.values()}
    assert all(row['id'] != '43' for row in selected.values())


def test_many_disputed_results_reach_the_brief_as_pairs_within_the_budget():
    items = results(14)
    for target in range(7):
        items[7 + target].update(relation='contradicts', target_ids=[str(target)])
    selected = project_brief.brief_evidence({'items': items})
    assert {row['id'] for row in selected.values()} == {str(i) for i in (3, 4, 5, 6, 10, 11, 12, 13)}
