"""Desktop status should reflect each scheduled day, including waits before enqueue."""
from contextlib import closing

import pytest

from neuroei import desktop_daily
from neuroei.store import Store


@pytest.fixture
def desktop_state(tmp_path, monkeypatch):
    monkeypatch.setattr(desktop_daily, '_windows_task', lambda *_: {'status': 'ready'})
    project = {'project_id': 'arm', 'initialized': True, 'feishu': True,
               'automation': {'daily_enabled': True, 'email_enabled': True}}
    with closing(Store(tmp_path)) as store:
        def status():
            desktop_daily.workspace_daily_state(store, {'user_id': 'owner'}, tmp_path, [project])
            return project['desktop_daily']

        yield store, project, status


def test_wait_before_enqueue_is_scoped_and_contains_no_private_data(desktop_state):
    store, project, status = desktop_state
    wait = {'day': '2026-12-19', 'reason': 'network', 'attempts': 1, 'retry_at': '2026-12-19T04:56:00Z'}
    state = dict(wait, project_id='arm', user_id='owner', debug='sensitive')
    store.put('project_daily_wait', 'arm', state)
    daily = status()
    assert daily['wait'] == wait and daily['last_check'] is None
    project['automation']['daily_enabled'] = False
    assert not status()['wait']
    project['automation']['daily_enabled'] = True
    project['automation']['daily_start_date'] = '2026-12-20'
    assert not status()['wait']
    project['automation']['daily_start_date'] = '2026-12-19'
    assert status()['wait'] == wait
    for change in ({'user_id': 'another'}, {'project_id': 'another'}):
        store.put('project_daily_wait', 'arm', {**state, **change})
        assert not status()['wait']


def test_failures_count_distinct_consecutive_days_and_recovery(desktop_state):
    store, project, status = desktop_state

    def check(day, hour, result='failed', *, action='project_understanding'):
        key = f'{day}-{hour}-{action}'
        store.put('recommendation_job', key, {
            'user_id': 'owner', 'action': action, 'status': result, 'event_id': key,
            'created_at': f'2026-12-{day}T05:00:00+08:00', 'queued_at': f'2026-12-{day}T{hour}:00:00Z',
            'snapshot': {'project_id': 'arm', 'scheduled_project_daily': True, 'auto_email': True},
        })
        return key

    check(13, 10)
    check(15, 10)
    check(16, 10)
    check(16, 11)
    check(17, 10)
    assert status()['failed_days'] == 3
    check(16, 12, 'skipped')
    assert status()['failed_days'] == 1
    check(17, 11, 'completed')
    assert not status()['failed_days']
    for day, result in ((17, 'sent'), (18, 'failed')):
        job = check(day, 14, 'completed', action='progress')
        store.put('auto_email_delivery', job, {'status': result, 'sent_at': f'2026-12-{day}T14:20:00Z'})
    daily = status()
    assert daily['email']['status'] == 'failed' and daily['last_sent_at'] == '2026-12-17T14:20:00Z'
    project['automation']['daily_start_date'] = '2026-12-19'
    check(18, 10)
    assert not status()['failed_days']
