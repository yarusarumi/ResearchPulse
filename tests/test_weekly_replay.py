"""Replay saved direction readings without collecting new papers or calling a model."""
from contextlib import closing
from pathlib import Path
from uuid import uuid4

import pytest

from neuroei.config import Config
from neuroei.direction_feedback import direction_feedback_state, save_direction_feedback
from neuroei.direction_weekly import run_direction_weekly, weekly_freshness
from neuroei.directions import direction_context, direction_state, save_direction
from neuroei.store import Store


@pytest.fixture
def daily(tmp_path, monkeypatch):
    monkeypatch.setenv('NEUROEI_DATA_DIR', str(tmp_path))
    monkeypatch.setattr('neuroei.direction_weekly.code_revision', lambda: 'offline')
    with closing(Store(tmp_path)) as store:
        setting = save_direction(store, {'user_id': 'reader', 'title': '轨迹跟踪',
                                         'questions': ['怎样验证泛化？'], 'public_queries': ['robot tracking']})
        scope = {'user_id': 'reader', 'direction_id': setting['direction_id'],
                 'direction_version': setting['version'],
                 'context_version': direction_context(setting).version}
        paper = {'paper_id': 'arxiv:2610.12345', 'version': 'v1', 'title': 'Tracking',
                 'published': '2026-10-21', 'sources': ['arxiv'], 'url': 'https://example.invalid/paper'}
        store.put('pool', 'papers', {'papers': [paper]})
        claim = {'kind': 'paper_fact', 'text': '采用了留出测试。',
                 'evidence_ids': ['e'], 'question_ids': ['direction-q0']}
        store.put('direction_analysis', 'read', {'run_id': 'read', 'direction_id': scope['direction_id'],
            'profile_version': scope['context_version'], 'paper_id': paper['paper_id'], 'paper_version': 'v1',
            'accepted_claims': [{'claim': claim, 'verification': {'claim_index': 0}}],
            'evidence': [{'evidence_id': 'e', 'block_id': 'p1', 'text': claim['text']}]})
        synthesis = {
            'claim_lookup': {'read#claim-0': {**paper, 'paper_title': paper['title'], 'claim': claim}},
            'insights': [{'category': 'open_question', 'text': '能否跨场景复现？', 'claim_refs': ['read#claim-0'],
                          'question_ids': ['direction-q0'], 'conditions_and_limits': '尚未独立复现。'}],
            'evidence_gaps': []}
        for day in ('2026-11-01', '2026-11-02', '2026-11-05', '2026-11-08'):
            run = {**scope, 'date': day, 'started_at': day + 'T08:00:00+08:00', 'run_id': day}
            if day == '2026-11-05':
                store.put('direction_run', day, {**run, 'status': 'failed'})
                continue
            report = {**run, 'report_id': 'report-' + day}
            store.put('direction_report', report['report_id'], {**report, 'content': '日报'})
            store.put('direction_run', day, {**report, 'pool_id': 'papers', 'status': 'completed',
                'synthesis': synthesis, 'recommendations': [{'paper_id': paper['paper_id']}],
                'papers': [{**paper, 'analysis_id': 'read', 'status': 'completed'}]})
        yield store, setting['direction_id']


def test_weekly_reuses_saved_judgments_and_displays_actual_coverage(daily):
    store, did = daily
    args = (Config(), 'reader', did, '2026-11-08')
    with pytest.raises(ValueError, match='1-7'):
        run_direction_weekly(*args, since='2026-11-01', allow_model=False)
    report = run_direction_weekly(*args, allow_model=False)
    assert report['covered_dates'] == ['2026-11-02', '2026-11-08']
    missing = {row['date']: row['reason'] for row in report['missing_dates']}
    assert len(missing) == 5 and missing['2026-11-05'] == 'run_failed' and missing['2026-11-07'] == 'no_run'
    assert report['analysis_ids'] == ['read'] and report['llm_requests'] == 0
    assert '能否跨场景复现？' in report['content']
    assert Path(report['path']).read_text(encoding='utf-8') == report['content']
    assert run_direction_weekly(*args, allow_model=False) == {**report, 'reused': True}
    summary, = direction_state(store, 'reader')['weekly_reports']
    assert summary['report_id'] == report['report_id'] and summary['status'] == 'partial'
    assert len(store.list('direction_weekly_run')) == 1
    assert not weekly_freshness(store, report)['is_stale']
    late = store.get('direction_run', '2026-11-05')
    store.put('direction_run', 'retry', {**late, 'run_id': 'retry', 'status': 'completed'})
    changed = weekly_freshness(store, report)
    assert changed['is_stale'] and [r['run_id'] for r in changed['pending_runs']] == ['retry']


def test_daily_feedback_is_bound_to_displayed_report_and_paper_version(daily):
    store, did = daily
    view = direction_feedback_state(store, 'reader', did, run_id='2026-11-08')
    paper, = view['papers']
    fields = ('user_id', 'direction_id', 'direction_version', 'run_id', 'report_id')
    payload = {key: view[key] for key in fields}
    payload.update(event_id=str(uuid4()), paper_id=paper['paper_id'],
                   paper_version=paper['version'], action='later')
    with pytest.raises(ValueError, match='version'):
        save_direction_feedback(store, {**payload, 'paper_version': 'v2'})
    with pytest.raises(ValueError, match='run'):
        save_direction_feedback(store, {**payload, 'report_id': 'report-2026-11-02'})
    assert save_direction_feedback(store, payload)['saved']
    assert save_direction_feedback(store, payload)['reused']
    feedback, = direction_feedback_state(store, 'reader', did)['feedback']
    assert feedback['report_id'] == view['report_id'] and feedback['action'] == 'later'
