"""Exercise the CLI project lifecycle with synthetic Markdown and a saved Feishu snapshot."""
from contextlib import closing
from datetime import datetime, timedelta

import pytest
from model_samples import replay_client

from neuroei.config import FeishuConfig
from neuroei.feedback import feedback_channels
from neuroei.feishu import PARSER_POLICY
from neuroei.markdown_import import snapshot_markdown
from neuroei.models import FeedbackEvent, SourceBlock
from neuroei.profile_changes import compare_profiles
from neuroei.project_updates import update_inputs
from neuroei.projects import approve, import_project, load_profile
from neuroei.store import Store


@pytest.fixture
def approved(tmp_path):
    def extract(system, payload):
        assert system.startswith('项目理解')
        block, = payload['blocks']
        goal, question = block['text'].splitlines()
        return {'facts': [{'id': kind, 'kind': kind, 'text': text, 'source_blocks': [block['block_id']]}
                          for kind, text in [('goal', goal), ('question', question)]], 'unresolved': []}

    file = tmp_path / 'plan.md'
    file.write_text('比较控制误差\n如何选择采样周期？', encoding='utf-8')
    with closing(Store(tmp_path)) as store, closing(replay_client(store, extract, calls=2)) as client:
        draft = import_project(store, client, 'demo', snapshot_markdown([file]))
        approve(store, 'demo', draft.version, 'owner')
        yield store, client, file, load_profile(store, 'demo')


def test_reimport_only_replaces_the_approved_profile_after_review(approved):
    store, client, file, current = approved
    cached = import_project(store, client, 'demo', snapshot_markdown([file]))
    assert client.calls == 1 and not compare_profiles(current, cached)['has_changes']
    file.write_text('比较跟踪时延\n如何选择采样周期？', encoding='utf-8')
    revision = import_project(store, client, 'demo', snapshot_markdown([file]))
    changes = compare_profiles(current, revision)
    assert changes['requires_approval'] and changes['documents']['changed'] == [current.blocks[0].document_id]
    assert changes['critical_fact_ids'] == changes['facts']['changed'] == [current.facts[0].id]
    with pytest.raises(ValueError, match='named reviewer'):
        approve(store, 'demo', revision.version, ' ')
    assert load_profile(store, 'demo') == current
    approve(store, 'demo', revision.version, 'reviewer')
    active = load_profile(store, 'demo')
    assert active.approved_by == 'reviewer' and active.version == revision.version
    assert store.get('profile', 'demo:' + current.version)['facts'][0]['text'] == '比较控制误差'


def test_incremental_review_rejects_invented_results_and_reuses_validated_additions(approved):
    store, _, _, current = approved
    incoming = SourceBlock(document_id='daily', block_id='b1', revision='1', section='2026-12-07',
                           text='计划周末对比两组不同采样周期下的跟踪时延，实验尚未开始。')
    key = f'node:1:sample:{PARSER_POLICY}'
    store.put('feishu_snapshot', key, {'wiki_node_token': 'node', 'revision': '1', 'document_id': 'daily',
              'content_digest': 'sample', 'parser_policy': PARSER_POLICY, 'blocks': [incoming.model_dump()],
              'scope': 'explicit_node_only_no_sibling_crawl'}, immutable=True)
    config = FeishuConfig(allowed_wiki_tokens=['node'])
    kinds = iter(['observation', 'goal'])

    def classify(system, payload):
        assert system.startswith('项目增量理解') and payload['candidate_blocks'] == [incoming.model_dump()]
        assert payload['existing_facts'] == [fact.model_dump() for fact in current.facts]
        return {'additions': [{'id': 'timing', 'kind': next(kinds), 'text': incoming.text,
                               'source_blocks': ['b1'], 'source_date': '2026-12-07',
                               'temporal_status': 'historical'}],
                'source_review': [{'block_id': 'b1', 'decision': 'new_fact', 'reason': '将比较两个周期'}]}

    with closing(replay_client(store, classify, calls=2)) as client:
        with pytest.raises(ValueError, match='allowlist'):
            update_inputs(store, client, 'demo', FeishuConfig(allowed_wiki_tokens=['other']), [key])
        assert client.calls == 0
        with pytest.raises(ValueError, match='Planned work'):
            update_inputs(store, client, 'demo', config, [key])
        assert load_profile(store, 'demo', approved=False).version == current.version
        result = update_inputs(store, client, 'demo', config, [key])
        assert result['status'] == 'pending_profile_review' and not result['scientific_acceptance']
        assert update_inputs(store, client, 'demo', config, [key, key])['reused'] and client.calls == 2
    staged = load_profile(store, 'demo', approved=False)
    assert staged.version == result['candidate_version'] and staged.facts[-1].kind == 'goal'
    assert staged.facts[:-1] == current.facts and staged.blocks[-1] == incoming
    assert load_profile(store, 'demo') == current


def test_interest_feedback_excludes_other_accounts_projects_and_later_edits():
    cutoff = datetime.fromisoformat('2026-12-10T05:00:00+08:00')
    event = FeedbackEvent(project_id='demo', user_id='reader', paper_id='item', action='relevant',
                          occurred_at=cutoff - timedelta(minutes=1))
    events = [event, event.model_copy(update={'action': 'fact_correction'})]
    for change in ({'user_id': 'other'}, {'project_id': 'other'}, {'occurred_at': cutoff}):
        events.append(event.model_copy(update={'action': 'irrelevant', **change}))
    channels = feedback_channels(events, project_id='demo', user_id='reader', cutoff=cutoff)
    assert channels['eligible_event_count'] == 2
    assert channels['positive_paper_ids'] == ['item'] and not channels['negative_paper_ids']
    assert channels['other_channels']['fact_correction'][0]['paper_id'] == 'item'
