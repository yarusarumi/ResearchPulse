"""Exercise the 05:00 daily chain with an isolated store and no external services."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import date
from smtplib import SMTPAuthenticationError, SMTPServerDisconnected
from threading import Event
from types import SimpleNamespace

import pytest
from recommendation_samples import empty, request, sample_analysis, sample_candidate

from neuroei import (
    accounts,
    desktop_daily,
    desktop_mail,
    desktop_models,
    project_daily_email,
    project_daily_schedule,
)
from neuroei import recommendation_jobs as jobs
from neuroei.project_understanding import JournalBatch, identity
from neuroei.recommendation_handoff import dispatch_reviewed
from neuroei.recommendation_pipeline import progress
from neuroei.recommendation_worker import execute_understanding, execution, run_loop
from neuroei.research_workspace import create_project, update_project_automation
from neuroei.store import Store

STAMP = '2026-11-19T05:00:00+08:00'


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.setattr('neuroei.feishu_user_auth.current_grant_id', lambda *args: 'test-grant')
    monkeypatch.setattr('neuroei.feishu_folders.freeze_folder', lambda *args, **kwargs: [{'token': 'journal'}])
    with closing(Store(tmp_path)) as store:
        account = accounts.create(store, 'researcher', 'Researcher', 'test-password-123', email='qa@example.invalid')
        project = create_project(store, account, {'title': 'QA project', 'background': 'Example context'})
        pid = project['project_id']
        row = store.get('research_project', pid)
        store.put('research_project', pid, {**row, 'feishu': {
            'url': 'https://example.feishu.cn/drive/folder/journal', 'selection': [],
        }})
        store.put('understanding_head', identity([account['user_id'], pid]), {'key': 'initialized'})
        with monkeypatch.context() as clock:
            clock.setattr('neuroei.research_workspace.now', lambda: '2026-11-18T12:00:00+08:00')
            update_project_automation(store, account, {'project_id': pid, 'enabled': True})
        yield store, account, pid


@pytest.fixture
def mailbox(monkeypatch):
    messages = []

    class Mailer:
        origin = 'https://example.invalid'

        def send_daily_report(self, *message):
            messages.append(message)

    monkeypatch.setattr(project_daily_email.account_email.SMTPMailer, 'configured', Mailer)
    return messages


def schedule(store, stamp=STAMP, **options):
    return project_daily_schedule.run(store, as_of=stamp, **options)['projects'][0]


def test_enable_schedule_starts_the_following_beijing_day(workspace, monkeypatch):
    store, account, pid = workspace
    payload = {'project_id': pid}
    # Still November 18 in UTC, already November 19 in Beijing.
    monkeypatch.setattr('neuroei.research_workspace.now', lambda: '2026-11-18T18:30:00+00:00')
    already_queued = schedule(store, email=False)
    update_project_automation(store, account, {**payload, 'enabled': False})
    enabled = update_project_automation(store, account, {**payload, 'enabled': True})['automation']
    assert enabled['daily_start_date'] == '2026-11-20'
    assert project_daily_schedule.run(store, as_of=STAMP, email=False)['projects'] == []
    assert not jobs.automatic_project_enabled(store, store.get('recommendation_job', already_queued['job_id']))
    manual = jobs.enqueue(store, account,
                          {'action': 'project_understanding', 'project_id': pid, 'analysis_mode': 'daily'},
                          as_of=STAMP)
    assert manual['job_id'] != already_queued['job_id']
    assert not store.get('recommendation_job', manual['job_id'])['snapshot'].get('scheduled_project_daily')
    monkeypatch.setattr('neuroei.research_workspace.now', lambda: '2026-11-20T06:00:00+08:00')
    assert update_project_automation(store, account, {**payload, 'email_enabled': True})['automation']['daily_start_date'] == '2026-11-20'
    assert update_project_automation(store, account, {**payload, 'enabled': True})['automation']['daily_start_date'] == '2026-11-20'
    due = schedule(store, stamp='2026-11-20T05:00:00+08:00', email=False)
    assert jobs.automatic_project_enabled(store, store.get('recommendation_job', due['job_id']))


def delivery(store, account, project):
    payload = {**request(), 'request_id': 'daily-analysis', 'as_of': STAMP,
               'user_id': account['user_id'], 'project_id': project}
    other = {**payload['research_questions'][0], 'id': 'q2'}
    payload['research_questions'] = [*payload['research_questions'], other]
    payload['queries'] = ['robot control']
    payload['constraints'] = {**payload['constraints'], 'query_question_ids': {
        query: ['q1', 'q2'] for query in payload['queries']
    }}
    store.put('recommendation_delivery', payload['request_id'], {
        'request': payload, 'request_id': payload['request_id'], 'user_id': account['user_id'],
        'project_id': project, 'receipt_id': 'recommendation_delivery:' + payload['request_id'],
        'source_refs': {}, 'trigger_details': {},
    })
    return payload


def saved_event(store, job, account):
    event = {'event_id': job['job_id'] + ':event', 'user_id': account['user_id'],
             'project_id': job['snapshot']['project_id'], 'status': 'skipped', 'reason': 'no_update'}
    store.put('recommendation_event', event['event_id'], event)
    return event


@pytest.mark.parametrize('reason, recovered_delivery', [
    ('no_update', False), ('no_new_or_updated_journals_in_window', False),
    ('no_new_or_updated_journals_in_window', True),
])
def test_manual_analysis_does_not_suppress_scheduled_email(workspace, mailbox, reason, recovered_delivery):
    store, account, pid = workspace
    manual = jobs.enqueue(store, account, {'action': 'project_understanding', 'project_id': pid,
                                           'analysis_mode': 'daily'}, as_of='2026-11-19T04:00:00+08:00')
    payload = delivery(store, account, pid)
    store.put('understanding_run', 'same-day-manual', {'request': payload})
    jobs.process_one(store, execute=lambda job, owner: {
        'event_id': None, 'user_id': owner['user_id'], 'status': 'completed',
        'reason': 'awaiting_review', 'understanding_run_id': 'same-day-manual',
    })
    automatic = schedule(store)
    assert automatic['job_id'] != manual['job_id']
    assert schedule(store)['job_id'] == automatic['job_id']
    def skipped(job, owner):
        if recovered_delivery:
            return {'user_id': owner['user_id'], 'event_id': None, 'status': 'skipped', 'reason': reason,
                    '_auto_review_requests': [payload['request_id']]}
        return {**saved_event(store, job, owner), 'reason': reason}

    jobs.process_one(store, execute=skipped)
    downstream, = [job for job in store.list('recommendation_job') if job['action'] == 'progress']
    assert downstream['snapshot']['review_question_ids'] == ['q1', 'q2']
    assert downstream['snapshot']['auto_email'] and downstream['snapshot']['scheduled_project_daily']
    assert not mailbox
    jobs.process_one(store, execute=lambda job, owner: saved_event(store, job, owner))
    assert len(mailbox) == 1 and mailbox[0][0] == 'qa@example.invalid'


def test_schedule_recovers_only_the_current_daily_window(workspace, monkeypatch):
    store, account, pid = workspace
    pending = [
        {'request_id': 'older', 'trigger_details': {'window': {'until': '2026-11-18T00:00:00+08:00'}}},
        {'request_id': 'manual-range', 'trigger_details': {'window': None, 'selection': 'explicit_manual'}},
        {'request_id': 'current', 'trigger_details': {'window': {'until': '2026-11-19T00:00:00+08:00'}}},
    ]
    deliveries = iter([pending, []])
    monkeypatch.setattr('neuroei.recommendation_handoff.receive_pending', lambda *args, **kwargs: next(deliveries))
    monkeypatch.setattr('neuroei.recommendation_pipeline.understand', lambda *args, **kwargs: {
        'status': 'skipped', 'reason': 'no_new_or_updated_journals_in_window',
    })
    batch = JournalBatch.model_validate({'records': [], 'source_runs': [{'source_id': 'journal', 'status': 'read'}]})
    result = progress(store, batch, extractor=None, sources=None, user_id=account['user_id'], project_id=pid,
                      projects=[pid], as_of=STAMP, delivery_window_end=date(2026, 11, 19))
    assert result['review_required'] and result['deliveries'] == pending[-1:]


@pytest.mark.parametrize(('started', 'baseline', 'cutoff'), [
    ('2026-11-19T11:00:00+08:00', '2026-11-19T09:58:00+08:00', '2026-11-19T11:00:00+08:00'),
    ('2026-11-20T03:00:00+08:00', '2026-11-19T09:58:00+08:00', '2026-11-19T23:59:59.999999+08:00'),
    ('2026-11-20T03:00:00+08:00', '2026-11-20T02:00:00+08:00', None),
])
def test_scheduled_catchup_after_newer_background_keeps_original_date(workspace, monkeypatch, started, baseline, cutoff):
    store, _account, _pid = workspace
    store.put('understanding_state', 'initialized', {
        'version': 'initialized', 'as_of': baseline, 'items': [], 'sources': {}, 'superseded_ids': [],
    })
    times, days = [], []

    def read_folder(store, account, project, binding, manifest, as_of, **kwargs):
        times.append(as_of)
        assert kwargs['image_day'] == date(2026, 11, 18)
        return {'records': [{'user_id': account['user_id'], 'project_id': project, 'source_id': 'feishu:journal',
            'available_at': as_of, 'synced_at': as_of, 'record_date': '2026-11-18',
            'blocks': [{'document_id': 'journal', 'block_id': 'block', 'text': 'Synthetic journal', 'revision': '1'}]}],
            'source_runs': [{'source_id': 'feishu-folder:journal', 'status': 'read'}], 'warnings': []}

    def select_day(records, previous, day, manifest, *, review, catch_up):
        assert not catch_up
        assert records
        days.append(day)
        return [], [], {}, []

    monkeypatch.delenv('NEUROEI_FEISHU_IMAGE_OCR', raising=False)
    monkeypatch.setattr('neuroei.feishu_folders.folder_batch', read_folder)
    monkeypatch.setattr('neuroei.feishu_folders.daily_model_records', select_day)
    scheduled = schedule(store, email=False)
    monkeypatch.setattr(jobs, 'now', lambda: started)
    finished = jobs.process_one(store, execute=lambda job, owner: execute_understanding(store, job, owner, max_calls=0))
    assert finished['job_id'] == scheduled['job_id'] and finished['status'] == 'skipped'
    if cutoff:
        assert times == [cutoff] and days == [date(2026, 11, 18)]
        assert finished['snapshot']['analysis_as_of'] == cutoff
        assert store.get('recommendation_event', finished['event_id'])['date'] == '2026-11-19'
    else:
        assert finished['reason'] == 'scheduled_window_superseded'
        assert not times and not days


def test_local_schedule_selects_all_questions_without_sending_email(workspace, mailbox):
    store, account, pid = workspace
    scheduled = schedule(store, email=False)
    assert schedule(store, email=False)['job_id'] == scheduled['job_id']
    payload = delivery(store, account, pid)
    jobs.process_one(store, execute=lambda job, owner: {
        'event_id': None, 'user_id': owner['user_id'], 'status': 'completed',
        'reason': 'awaiting_review', '_auto_review_requests': [payload['request_id']]})
    downstream, = [job for job in store.list('recommendation_job') if job['action'] == 'progress']
    assert downstream['snapshot']['review_question_ids'] == ['q1', 'q2']
    assert downstream['snapshot']['scheduled_project_daily']
    assert not downstream['snapshot'].get('auto_email')
    jobs.process_one(store, execute=lambda job, owner: saved_event(store, job, owner))
    assert not mailbox


@pytest.mark.parametrize('reason', ['interrupted', 'model_balance_insufficient'])
def test_interrupted_background_job_can_be_requeued(workspace, reason):
    store, account, pid = workspace
    payload = {'action': 'project_understanding', 'project_id': pid, 'analysis_mode': 'imported'}
    first = jobs.enqueue(store, account, payload, as_of=STAMP)
    if reason == 'interrupted':
        store.put('recommendation_job', first['job_id'], {**first, 'status':'processing'})
        jobs.reconcile_interrupted(store)
    else:
        first.update(status='failed', reason=reason)
        jobs.save_job_progress(store, first, 'reading_journal_images', None, done=42, total=227, document='旧日报')
        jobs.save_job_progress(store, first, 'analyzing_journals', None, done=1, total=3)
    saved = store.get('recommendation_job', first['job_id'])
    assert saved['reason'] == reason
    public = jobs.member_job(saved)
    assert public['can_continue_import']
    if reason != 'interrupted':
        assert public['work_observed']['reading_journal_images']['done'] == 42
        assert public['work_observed']['analyzing_journals']['done'] == 1
    resumed = jobs.enqueue(store, account, payload, as_of=STAMP)
    assert resumed['status'] == 'queued' and resumed['job_id'] != first['job_id']
    assert jobs.enqueue(store, account, payload, as_of=STAMP)['job_id'] == resumed['job_id']


def test_desktop_status_uses_scheduled_run_and_project_start_date(workspace, tmp_path, monkeypatch):
    store, account, pid = workspace
    scheduled = schedule(store, email=False)
    started_at = '2026-11-20T08:36:00+08:00'
    saved_job = store.get('recommendation_job', scheduled['job_id'])
    store.put('recommendation_job', scheduled['job_id'], {**saved_job, 'started_at': started_at})
    jobs.enqueue(store, account, {'action': 'project_understanding', 'project_id': pid, 'analysis_mode': 'daily'},
                 as_of='2026-11-20T08:00:00+08:00')
    monkeypatch.setattr(desktop_daily, '_windows_task', lambda *args: {
        'status': 'ready', 'next_run_at': '2026-11-20T05:00:00+08:00'})
    project = {'project_id': pid, 'initialized': True, 'feishu': True,
               'automation': {'daily_enabled': True, 'daily_start_date': '2026-11-21'}}
    desktop_daily.workspace_daily_state(store, account, tmp_path, [project])
    status = project['desktop_daily']
    assert status['next_check_at'] == '2026-11-21T05:00:00+08:00'
    assert status['last_check']['job_id'] == scheduled['job_id']
    assert status['last_check']['started_at'] == started_at
    assert status['email'] is None


def finish_report(store, payload):
    def completed(job, owner):
        event = {**saved_event(store, job, owner), 'status': 'completed', 'reason': 'completed',
                 'input': {'research_questions': payload['research_questions']}}
        store.put('recommendation_event', event['event_id'], event)
        return event

    return jobs.process_one(store, execute=completed)


def test_desktop_retries_failed_delivery_using_the_saved_event(workspace, tmp_path, monkeypatch):
    store, account, pid = workspace
    monkeypatch.setenv(desktop_models.PROFILE_ENV, str(tmp_path))
    desktop_mail.save(tmp_path, {'address': 'desktop@example.invalid', 'host': 'smtp.example.invalid',
                                 'authorization_code': 'smtp-test-fixture', 'port': 465, 'security': 'ssl'})
    update_project_automation(store, account, {'project_id': pid, 'email_enabled': True})
    parent = schedule(store, email=None)
    payload = delivery(store, account, pid)
    jobs.process_one(store, execute=lambda job, owner: {
        'event_id': None, 'user_id': owner['user_id'], 'status': 'completed', 'reason': 'awaiting_review',
        '_auto_review_requests': [payload['request_id']],
    })
    def smtp_fail(*args):
        raise SMTPAuthenticationError(535, b'invalid test code')

    monkeypatch.setattr(desktop_mail.SMTPMailer, 'send_daily_report', smtp_fail)

    job = finish_report(store, payload)
    job_id = job['job_id']
    failure = store.get('auto_email_delivery', job_id)
    assert failure['status'] == 'failed'
    project = {'project_id': pid, 'initialized': True, 'feishu': True,
               'automation': {'daily_enabled': True, 'email_enabled': True}}
    monkeypatch.setattr(desktop_daily, '_windows_task', lambda *args: {'status': 'not_configured'})
    desktop_daily.workspace_daily_state(store, account, tmp_path, [project])
    status = project['desktop_daily']
    assert status['last_check']['job_id'] == parent['job_id']
    assert status['recommendation']['job_id'] == job_id
    assert status['recommendation']['event_id'] == job['event_id']
    assert status['email']['can_retry'] and 'email' not in status['email']

    retry = project_daily_email.retry_desktop_report
    with pytest.raises(ValueError):
        retry(store, {'user_id': 'another'}, job_id, tmp_path)

    def smtp_unconfirmed(*args):
        raise project_daily_email.account_email.DeliveryUnconfirmed

    monkeypatch.setattr(desktop_mail.SMTPMailer, 'send_daily_report', smtp_unconfirmed)
    assert retry(store, account, job_id, tmp_path)['status'] == 'unknown'
    with pytest.raises(ValueError):
        retry(store, account, job_id, tmp_path)

    messages = []
    monkeypatch.setattr(desktop_mail.SMTPMailer, 'send_daily_report',
                        lambda self, to, subject, body, html: messages.append((to, body)))
    store.put('auto_email_delivery', job_id, failure)
    assert retry(store, account, job_id, tmp_path) == {'status': 'sent'}
    assert retry(store, account, job_id, tmp_path) == {'status': 'sent'}
    assert len(messages) == 1 and messages[0][0] == 'desktop@example.invalid'
    assert payload['research_questions'][0]['description'] in messages[0][1]
    assert store.list('recommendation_job') == sorted([job, store.get('recommendation_job', parent['job_id'])],
                                                       key=lambda row: row['job_id'])


def test_daily_digest_highlights_relevant_results_and_links_to_evidence(monkeypatch):
    item = {'paper_id': 'p1', 'question_ids': ['q'], 'basis': 'abstract', 'reason': '适用性',
            'applicability_review': {'applicability': 'reference', 'coverage': 'complementary',
                                     'applicability_reason': '可做对照', 'condition_differences': '仅仿真'}}
    paper = {'paper_id': 'p1', 'paper_version': 'v2', 'title': 'A & B <img>',
             'original_links': ['javascript:bad'], 'fulltext_links': ['https://example.invalid/p.pdf#page=2']}
    quote = '冗长的逐字引文' * 500
    analysis = {'paper_id': 'p1', 'paper_version': 'v2', 'status': 'partial',
                'claims': [{'claim_id': 'c1', 'text': '无关结果'},
                           {'claim_id': 'c2', 'text': '选对率提高', 'kind': 'system_inference',
                            'supports': [{'evidence_id': 'e', 'quote': quote}]}],
                'findings': ['c1', 'c2'], 'relevance_to_questions': {'q': ['c2']},
                'evidence': [{'evidence_id': 'e', 'provenance': [{'page_no': 7}]}],
                'reading_scope': {'visual_review': [{'details': {'legend': [quote]}}]},
                'research_suggestions': [{'text': '重复的建议'}]}
    event = {'event_id': 'event', 'status': 'partial', 'analyses': [analysis],
             'input': {'research_questions': [{'id': 'q', 'description': '如何评估？；所需方法：搜索提示'}]},
             'discovery': {'candidates': [paper], 'recommendations': [item]},
             'synthesis': {'insights': [{'question_id': 'q', 'category': 'experiment_proposal',
                                         'text': '交换位置', 'conditions_and_limits': '固定指令',
                                         'references': [{'paper_id': 'p1', 'claim_id': 'c2'}]}]}}
    args = ({'title': '测试项目'}, event, {}, 'http://localhost:8768')
    plain, html = project_daily_email._body(*args)
    for body in (plain, html):
        assert body.index('交换位置') < body.index('选对率提高')
        assert '补充对照 · 条件有差异' in body
        assert '推断' in body and '仅仿真' in body and '固定指令' in body
        assert 'p.pdf#page=7' in body and '#reading?event=event' in body
        for unwanted in ('冗长', '无关结果', '搜索提示', '重复的建议', 'javascript:'):
            assert unwanted not in body
    assert 'A &amp; B &lt;img&gt;' in html and '<img>' not in html and '&amp;paper=p1' in html
    assert 'A & B <img>' in plain and '&paper=p1' in plain

    smtp = project_daily_email.account_email
    sent = []
    class Transport:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def send_message(self, message):
            sent.append(message)

    monkeypatch.setattr(smtp.smtplib, 'SMTP_SSL', lambda *args, **kwargs: Transport())
    mailer = smtp.SMTPMailer('example.invalid', 465, 'source@example.invalid', args[-1], '', '', 'ssl')
    mailer.send_daily_report('target@example.invalid', '日报', plain, html)
    message, = sent
    assert message.get_content_type() == 'multipart/alternative'
    assert [part.get_content().strip() for part in message.iter_parts()] == [plain, html]

    analysis['paper_version'] = 'v1'
    for body in project_daily_email._body(*args):
        assert '选对率提高' not in body and '#page=7' not in body
        assert '论文摘要' in body and '暂无深读结论' in body


def test_smtp_disconnect_before_acknowledgement_is_distinct_from_disconnect_on_quit(monkeypatch):
    class Transport:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            if not fail_during_submit:
                raise SMTPServerDisconnected('test disconnect after acceptance')

        def send_message(self, message):
            if fail_during_submit:
                raise SMTPServerDisconnected('test disconnect during submission')

    smtp = project_daily_email.account_email
    monkeypatch.setattr(smtp.smtplib, 'SMTP_SSL', lambda *args, **kwargs: Transport())
    mailer = smtp.SMTPMailer('example.invalid', 465, 'source@example.invalid', 'http://localhost', '', '', 'ssl')
    fail_during_submit = True
    with pytest.raises(smtp.DeliveryUnconfirmed):
        mailer.send_daily_report('target@example.invalid', 'report', 'report body')
    fail_during_submit = False
    mailer.send_daily_report('target@example.invalid', 'report', 'report body')


@pytest.mark.parametrize('mail_pref, outcome', [
    ('on', 'report'), ('off', 'report'), ('disabled_after_queue', 'report'), ('on', 'no_update'),
])
def test_desktop_daily_delivers_only_opted_in_reports(workspace, tmp_path, monkeypatch, mail_pref, outcome):
    store, account, pid = workspace
    account.pop('verified_email', None)
    store.put('account', account['user_id'], account)
    monkeypatch.setenv(desktop_models.PROFILE_ENV, str(tmp_path))
    queued = store.get('research_project', pid)
    assert 'email_enabled' not in queued['automation']
    address = 'desktop@example.invalid'
    desktop_mail.save(tmp_path, {'address': address, 'host': 'smtp.example.invalid',
                                 'authorization_code': 'smtp-test-fixture', 'port': 465, 'security': 'ssl'})
    messages = []
    monkeypatch.setattr(desktop_mail.SMTPMailer, 'send_daily_report',
                        lambda self, to, subject, body, html: messages.append((self.sender, to, subject, body)))

    if mail_pref != 'off':
        update_project_automation(store, account, {'project_id': pid, 'email_enabled': True})
        updated = update_project_automation(store, account, {'project_id': pid, 'enabled': True})
        assert updated['automation']['email_enabled']
    parent = schedule(store, email=None)
    assert schedule(store, email=None)['job_id'] == parent['job_id']
    if mail_pref == 'disabled_after_queue':
        update_project_automation(store, account, {'project_id': pid, 'email_enabled': False})
    if outcome == 'no_update':
        jobs.process_one(store, execute=lambda job, owner: saved_event(store, job, owner))
        assert not messages
        return

    payload = delivery(store, account, pid)
    jobs.process_one(store, execute=lambda job, owner: {
        'event_id': None, 'user_id': owner['user_id'], 'status': 'completed', 'reason': 'awaiting_review',
        '_auto_review_requests': [payload['request_id']],
    })
    child, = [job for job in store.list('recommendation_job') if job['action'] == 'progress']
    assert child['snapshot']['review_question_ids'] == ['q1', 'q2']

    finished = finish_report(store, payload)
    project_daily_email.send_daily_report(store, account, finished)
    if mail_pref == 'on':
        message, = messages
        assert message[:2] == (address, address)
        assert '研究问题' in message[3] and payload['research_questions'][0]['description'] in message[3]
    else:
        assert not messages


@pytest.mark.parametrize('handoff', ['search', 'email'])
def test_restart_finishes_durable_daily_followup(workspace, mailbox, monkeypatch, handoff):
    store, account, pid = workspace
    parent = schedule(store)
    payload = delivery(store, account, pid)
    persist = jobs.persist_job

    def stop_after_commit(store, job):
        persist(store, job)
        raise SystemExit('worker interrupted after commit')

    def execute(job, owner):
        if handoff == 'email':
            return saved_event(store, job, owner)
        return {'event_id': None, 'user_id': owner['user_id'], 'status': 'completed', 'reason': 'awaiting_review',
                '_auto_review_requests': [payload['request_id']]}

    with monkeypatch.context() as interrupt:
        interrupt.setattr(jobs, 'persist_job', stop_after_commit)
        with pytest.raises(SystemExit):
            jobs.process_one(store, execute=execute)
    assert 'automatic_followup' in store.get('recommendation_job', parent['job_id'])
    assert not mailbox
    jobs.reconcile_interrupted(store)
    jobs.reconcile_interrupted(store)
    assert 'automatic_followup' not in store.get('recommendation_job', parent['job_id'])
    if handoff == 'search':
        child, = [job for job in store.list('recommendation_job') if job['action'] == 'progress']
        assert child['snapshot']['review_question_ids'] == ['q1', 'q2']
        jobs.process_one(store, execute=lambda job, owner: saved_event(store, job, owner))
    assert len(mailbox) == 1


@pytest.mark.parametrize('interrupt_at', ['sorting', 'reading', 'cancel_after_restart', 'opt_out'])
def test_restart_resumes_saved_daily_recommendation(workspace, mailbox, monkeypatch, interrupt_at):
    store, owner, pid = workspace
    schedule(store)
    payload = delivery(store, owner, pid)
    jobs.process_one(store, execute=lambda job, account: {
        'event_id': None, 'user_id': account['user_id'], 'status': 'completed',
        'reason': 'awaiting_review', '_auto_review_requests': [payload['request_id']]})
    queued, = [job for job in store.list('recommendation_job') if job['action'] == 'progress']

    paper = sample_candidate()
    candidates = [paper, {**paper, 'paper_id': 'doi:another'}]
    paper_ids = [row['paper_id'] for row in candidates]
    fixture = sample_analysis()
    searches, readings = [], []
    interrupted = False

    def discover(request, _sources, *, on_progress, **settings):
        nonlocal interrupted
        searches.append([row['id'] for row in request['research_questions']])
        on_progress('ranking', candidates=len(candidates))
        if interrupt_at == 'sorting' and not interrupted:
            interrupted = True
            raise SystemExit('interrupted during sorting')
        result = empty(request)
        result.update(candidates=candidates,
            recommendations=[{'paper_id': pid, 'question_ids': ['q1'], 'basis': 'abstract',
                               'reason': 'Uses a comparable method', 'ranking_basis': {},
                               'source_refs': {'q1': request['research_questions'][0]['source_refs']}}
                             for pid in paper_ids])
        return SimpleNamespace(model_dump=lambda **_: result)

    def read(paper, request):
        nonlocal interrupted
        readings.append(paper['paper_id'])
        if interrupt_at != 'sorting' and paper['paper_id'] == paper_ids[1] and not interrupted:
            interrupted = True
            raise SystemExit('interrupted after the first paper was saved')
        quote = 'A comparable method uses paired observations.'
        version = {key: paper[key] for key in ('paper_id', 'paper_version')}
        return {**fixture, **version, 'request_id': request['request_id'], 'user_id': request['user_id'],
                'status': 'completed', 'reading_scope': {'documents': ['paper']},
                'claims': [{'claim_id': 'c1', 'text': quote, 'supports': [{'evidence_id': 'e1', 'quote': quote}]}],
                'evidence': [{**version, 'evidence_id': 'e1', 'document_id': 'paper',
                              'block_id': 'paragraph:1', 'text': quote}]}

    monkeypatch.setattr('neuroei.recommendation_worker.discover', discover)

    def run_worker():
        with closing(Store(store.root)) as reopened:
            sources = SimpleNamespace(close=lambda: None)
            execute = execution(reopened, sources=sources, ranker_factory=lambda *_: None, analyze=read)
            run_loop(reopened, sources, execute, once=True)

    with pytest.raises(SystemExit, match='interrupted'):
        run_worker()
    stopped = store.get('recommendation_job', queued['job_id'])
    saved = store.get('recommendation_event', stopped['event_id'])
    assert stopped['status'] == saved['status'] == 'processing'
    assert not mailbox
    if interrupt_at == 'cancel_after_restart':
        jobs.reconcile_interrupted(store)
        jobs.cancel(store, owner, queued['job_id'])
        run_worker()
        assert store.get('recommendation_job', queued['job_id'])['status'] == 'canceled'
        assert not mailbox and readings == paper_ids
        return
    if interrupt_at == 'opt_out':
        jobs.reconcile_interrupted(store)
        update_project_automation(store, owner, {'project_id': pid, 'enabled': False})
        run_worker()
        assert store.get('recommendation_job', queued['job_id'])['status'] == 'skipped'
        assert store.get('recommendation_event', saved['event_id'])['reason'] == 'automation_disabled'
        assert not mailbox and readings == paper_ids
        return

    run_worker()
    done = store.get('recommendation_job', queued['job_id'])
    event, = store.list('recommendation_event')
    assert done['status'] == 'completed' and done['event_id'] == saved['event_id'] == event['event_id']
    assert [row['paper_id'] for row in event['analyses']] == paper_ids
    if interrupt_at == 'reading':
        assert searches == [['q1', 'q2']]
        assert readings == [paper_ids[0], paper_ids[1], paper_ids[1]]
        assert event['analyses'][0] == saved['analyses'][0]
    else:
        assert searches == [['q1', 'q2'], ['q1', 'q2']]
        assert readings == paper_ids
    assert len(mailbox) == 1 and '推荐 2 篇 · 2 篇有深读结果' in mailbox[0][2]
    run_worker()
    assert len(mailbox) == 1


def test_opt_out_skips_scheduled_work_already_queued(workspace, mailbox):
    store, account, pid = workspace
    schedule(store)
    update_project_automation(store, account, {'project_id': pid, 'enabled': False})
    job = jobs.process_one(store, execute=lambda *_: pytest.fail('Disabled schedule ran'))
    assert (job['status'], job['reason']) == ('skipped', 'automation_disabled')
    assert not mailbox
    assert project_daily_schedule.run(store, as_of=STAMP)['projects'] == []
    schedule(store, '2026-11-20T05:00:00+08:00', project_id=pid)
    jobs.process_one(store, execute=lambda job, owner: saved_event(store, job, owner))
    assert len(mailbox) == 1  # explicit one-project run still works with recurring automation off


def test_restart_does_not_resend_after_unconfirmed_smtp_submission(workspace, mailbox, monkeypatch):
    store, _, _ = workspace
    key = schedule(store)['job_id']

    def submit_then_stop(*message):
        mailbox.append(message)
        raise SystemExit('worker stopped before recording SMTP outcome')

    with monkeypatch.context() as interrupt:
        mailer = project_daily_email.account_email.SMTPMailer.configured()
        interrupt.setattr(mailer, 'send_daily_report', submit_then_stop)
        interrupt.setattr(project_daily_email.account_email.SMTPMailer, 'configured', lambda: mailer)
        with pytest.raises(SystemExit):
            jobs.process_one(store, execute=lambda job, owner: saved_event(store, job, owner))
    assert store.get('auto_email_delivery', key)['status'] == 'sending'
    project_daily_email.retry_pending(store)
    jobs.reconcile_interrupted(store)
    assert len(mailbox) == 1
    result = store.get('auto_email_delivery', key)
    assert result['status'] == 'unknown' and result['reason'] == 'interrupted_delivery'
    assert result['event_id'] == store.get('recommendation_job', key)['event_id']
    assert project_daily_email.retry_pending(store) == []


def test_schedule_rejects_ambiguous_time_before_mail_retries(workspace, monkeypatch):
    store, _, _ = workspace
    monkeypatch.setattr(project_daily_email, 'retry_pending', lambda _: pytest.fail('Unexpected mail retry'))
    with pytest.raises(ValueError, match='Timezone-aware'):
        project_daily_schedule.run(store, as_of='2026-11-19T05:00:00')
    assert not store.list('recommendation_job')


def test_deleted_project_drops_out_of_schedule_and_mail_retries(workspace, mailbox, monkeypatch):
    from neuroei import scope_deletion

    store, account, pid = workspace
    key = schedule(store)['job_id']
    with monkeypatch.context() as offline:
        offline.setattr(project_daily_email.account_email.SMTPMailer, 'configured', lambda: None)
        jobs.process_one(store, execute=lambda job, owner: saved_event(store, job, owner))
    assert store.get('auto_email_delivery', key)['status'] == 'failed'
    monkeypatch.setattr(scope_deletion, '_answer', lambda: '12345')
    target = {'kind': 'project', 'target_id': pid}
    challenge = scope_deletion.create_challenge(store, account, 'session', **target)
    scope_deletion.delete_scope(store, account, 'session', **target, **challenge, answer='12345')
    result = project_daily_schedule.run(store, as_of='2026-11-20T05:00:00+08:00')
    assert result['projects'] == []
    assert store.get('auto_email_delivery', key)['status'] == 'skipped'
    assert project_daily_email.retry_pending(store) == []
    assert not mailbox


def test_auto_email_serializes_overlapping_delivery(workspace, monkeypatch):
    store, account, _ = workspace
    job = store.get('recommendation_job', schedule(store)['job_id'])
    job['event_id'] = saved_event(store, job, account)['event_id']
    sending, release = Event(), Event()
    recipients = []

    class Mailer:
        origin = 'https://example.invalid'

        def send_daily_report(self, email, subject, body, html):
            recipients.append(email)
            sending.set()
            assert release.wait(5)

    monkeypatch.setattr(project_daily_email.account_email.SMTPMailer, 'configured', Mailer)

    def dispatch():
        with closing(Store(store.root)) as connection:
            return project_daily_email.send_daily_report(connection, account, job)

    with ThreadPoolExecutor(1) as pool:
        completed = pool.submit(dispatch)
        try:
            assert sending.wait(5)
            assert dispatch()['status'] == 'sending'
        finally:
            release.set()
        assert completed.result()['status'] == 'sent'
    assert dispatch()['status'] == 'sent'
    assert recipients == ['qa@example.invalid']


@pytest.mark.parametrize('email', [False, True])
def test_automatic_search_preserves_manual_subset_and_reuses_full_results(workspace, mailbox, monkeypatch, email):
    store, account, pid = workspace
    payload = delivery(store, account, pid)
    jobs.enqueue(store, account, {'action': 'progress', 'request_id': payload['request_id'], 'question_ids': ['q1']},
                 as_of='2026-11-19T04:00:00+08:00')
    parent = schedule(store, email=email)
    first = jobs.process_one(store, execute=lambda job, owner: dispatch_reviewed(
        store, payload['request_id'], user_id=owner['user_id'], projects=[pid],
        discover=empty, question_ids=job['snapshot']['review_question_ids']))
    manual = store.get('recommendation_event', first['event_id'])
    jobs.process_one(store, execute=lambda job, owner: {
        'event_id': None, 'user_id': owner['user_id'], 'status': 'completed', 'reason': 'awaiting_review',
        '_auto_review_requests': [payload['request_id']],
    })
    searches = []

    def discover(wire, *_args, **_kwargs):
        from neuroei.contracts import DiscoveryResult

        searches.append([q['id'] for q in wire['research_questions']])
        return DiscoveryResult.model_validate(empty(wire))

    monkeypatch.setattr('neuroei.recommendation_worker.discover', discover)
    child = jobs.process_one(store, execute=execution(store, sources=object(), ranker_factory=lambda *_: None))
    assert child and child['snapshot']['scheduled_project_daily']
    full = store.get('recommendation_event', child['event_id'])
    assert full['event_id'] != manual['event_id']
    assert searches == [['q1', 'q2']]
    assert store.get('recommendation_event', manual['event_id']) == manual
    assert dispatch_reviewed(store, payload['request_id'], user_id=account['user_id'], projects=[pid],
                             discover=lambda _: pytest.fail('Repeated search'), question_ids=['q1', 'q2'],
                             automatic=True) == full
    assert len(mailbox) == int(email)
    assert store.get('recommendation_job', parent['job_id'])['status'] == 'completed'


def test_automatic_report_does_not_finish_a_queued_manual_subset(workspace, mailbox):
    store, account, pid = workspace
    payload = delivery(store, account, pid)
    task = {'action': 'progress', 'request_id': payload['request_id']}
    jobs.enqueue(store, account, {**task, 'question_ids': ['q1', 'q2'], 'auto_email': True},
                 as_of=STAMP, scheduled_project_daily=True)
    manual = jobs.enqueue(store, account, {**task, 'question_ids': ['q1']}, as_of='2026-11-19T06:00:00+08:00')

    def search(job, owner):
        return dispatch_reviewed(store, payload['request_id'], user_id=owner['user_id'], projects=[pid],
                                 discover=empty, question_ids=job['snapshot']['review_question_ids'],
                                 automatic=job['snapshot'].get('scheduled_project_daily', False))

    full = jobs.process_one(store, execute=search)
    assert store.get('recommendation_job', manual['job_id'])['status'] == 'queued'
    subset = jobs.process_one(store, execute=search)
    assert subset['event_id'] != full['event_id']
    saved = store.get('recommendation_event', subset['event_id'])
    assert [question['id'] for question in saved['input']['research_questions']] == ['q1']
    assert len(mailbox) == 1


def test_failed_listing_hint_and_last_delivery_are_separate(workspace, tmp_path, monkeypatch):
    from neuroei.feishu_folders import FolderUnavailable

    store, account, pid = workspace
    yesterday = schedule(store)
    job = store.get('recommendation_job', yesterday['job_id'])
    job.update(status='completed', reason='awaiting_review')
    store.put('recommendation_job', job['job_id'], job)
    previous = {**job, 'job_id': 'progress', 'action': 'progress', 'event_id': 'published'}
    store.put('recommendation_job', 'progress', previous)
    store.put('auto_email_delivery', 'progress', {'status': 'sent', 'sent_at': '2026-11-19T01:00:00Z'})

    def offline(*args):
        raise FolderUnavailable('飞书连接暂时不可用，请检查网络后重试。')

    monkeypatch.setattr('neuroei.feishu_folders.freeze_folder', offline)
    current = schedule(store, '2026-11-20T05:00:00+08:00')
    row = store.get('recommendation_job', current['job_id'])
    row.update(status='failed', reason='source_failed')
    store.put('recommendation_job', row['job_id'], row)
    monkeypatch.setattr(desktop_daily, '_windows_task', lambda *args: {'status': 'ready'})
    project = {'project_id': pid, 'initialized': True, 'feishu': True,
               'automation': {'daily_enabled': True, 'email_enabled': True}}
    desktop_daily.workspace_daily_state(store, account, tmp_path, [project])
    daily = project['desktop_daily']
    assert '检查网络' in daily['last_check']['folder_error']
    assert daily['email']['at'] != daily['last_check']['at']
    assert daily['email']['event_id'] == 'published' and daily['email']['sent_at'] == '2026-11-19T01:00:00Z'
    assert daily['recommendation'] is None
    assert 'records' not in jobs.member_job(row)['snapshot']['batch']
    assert 'records' in row['snapshot']['batch']



def test_local_proxy_wait_survives_restart_and_delivers_one_check(workspace, monkeypatch):
    from datetime import datetime, timedelta

    store, _account, pid = workspace
    current = datetime.fromisoformat(STAMP) + timedelta(hours=7)
    online = False
    monkeypatch.setattr(project_daily_schedule, '_proxy_ready', lambda: online)
    assert schedule(store, desktop_now=current)['reason'] == 'pending'
    assert not store.list('recommendation_job')
    marker = store.get('project_daily_wait', pid)
    assert marker['reason'] == 'network' and marker['attempts'] == 1
    online = True
    assert schedule(store, desktop_now=current + timedelta(seconds=30))['reason'] == 'pending'
    with closing(Store(store.root)) as reopened:
        queued = schedule(reopened, desktop_now=current + timedelta(minutes=1))
        assert queued['status'] == 'queued'
        assert schedule(reopened, desktop_now=current + timedelta(minutes=2))['reason'] == 'pending'
        record = reopened.get('recommendation_job', queued['job_id'])
        reopened.put('recommendation_job', queued['job_id'], dict(record, status='skipped'))
        assert schedule(reopened, desktop_now=current + timedelta(minutes=3))['reason'] == 'already_recorded'
    assert not store.list('project_daily_wait') and len(store.list('recommendation_job')) == 1


@pytest.mark.parametrize('reason,automatic', [
    ('network', True), ('service', True), ('rate_limited', True),
    ('refresh_uncertain', False), ('permission', False), ('authorization', False)])
def test_failed_daily_is_not_a_success_and_retries_only_transient_errors(workspace, monkeypatch, reason, automatic):
    from datetime import datetime, timedelta

    store, _account, pid = workspace
    current = datetime.fromisoformat(STAMP) + timedelta(hours=4)
    monkeypatch.setattr(project_daily_schedule, '_proxy_ready', lambda: True)
    monkeypatch.setattr('neuroei.feishu_folders.freeze_folder', lambda *args, **kwargs: [])
    key = schedule(store, desktop_now=current)['job_id']
    job = store.get('recommendation_job', key)
    job['snapshot']['feishu_folder_error_code'] = reason
    store.put('recommendation_job', key, dict(job, status='failed', reason='source_failed'))
    assert schedule(store, desktop_now=current)['reason'] == ('pending' if automatic else 'blocked')
    wait = store.get('project_daily_wait', pid)
    assert wait['reason'] == reason and bool(wait['retry_at']) == automatic
    result = schedule(store, desktop_now=current + timedelta(minutes=2))
    if automatic:
        assert result['status'] == 'queued' and result['job_id'] != key
    else:
        assert result['reason'] == 'blocked' and len(store.list('recommendation_job')) == 1


def test_backfill_uses_date_even_after_newer_state_and_never_duplicates_success(workspace, monkeypatch):
    from datetime import datetime, timedelta

    store, _account, _pid = workspace
    current = datetime.fromisoformat('2026-11-23T12:53:00+08:00')
    stamp = current.replace(hour=5, minute=0).isoformat()
    monkeypatch.setattr(project_daily_schedule, '_proxy_ready', lambda: True)
    monkeypatch.setattr('neuroei.feishu_folders.freeze_folder', lambda *args, **kwargs: [
        {'token': 'journal', 'path': ['2026年'], 'modified_at': '2026-11-22T23:40:00+08:00'}])
    monkeypatch.setattr(jobs, 'now', lambda: current.isoformat())
    store.put('understanding_state', 'initialized', {
        'version': 'initialized', 'as_of': '2026-11-22T08:26:23+08:00', 'items': [], 'sources': {}, 'superseded_ids': [],
    })
    for day in [19, 20, 21, 22, 23]:
        key = schedule(store, STAMP.replace('-19T', f'-{day}T'))['job_id']
        job = store.get('recommendation_job', key)
        if day == 22:
            job.update(status='completed', reason='awaiting_review')
        else:
            job.update(status='failed', reason='source_failed')
            job['snapshot']['feishu_folder_error'] = '飞书文件夹读取失败，请检查你的授权或稍后重试。'
        store.put('recommendation_job', key, job)
    seen = []

    def read_folder(store, account, project, binding, manifest, as_of, **kw):
        seen.append(kw['image_day'].day)
        assert as_of == current.isoformat()
        return {'records': [], 'source_runs': [{'source_id': 'feishu-folder:journal', 'status': 'read'}],
                'warnings': []}

    monkeypatch.delenv('NEUROEI_FEISHU_IMAGE_OCR', raising=False)
    monkeypatch.setattr('neuroei.feishu_folders.folder_batch', read_folder)
    for index, day in enumerate([19, 20, 21, 23]):
        clock = current + timedelta(minutes=2 * index)
        result = schedule(store, stamp, desktop_now=clock, email=None)
        if day == 23:
            assert result['reason'] == 'pending'
            result = schedule(store, stamp, desktop_now=clock + timedelta(minutes=1), email=None)
        job = jobs.process_one(store, execute=lambda job, owner: execute_understanding(store, job, owner, max_calls=0))
        assert job['job_id'] == result['job_id'] and job['status'] == 'skipped'
        assert job['snapshot']['daily_catch_up']
        assert store.get('recommendation_event', job['event_id'])['date'] == f'2026-11-{day}'
    assert seen == [18, 19, 20, 22]
    assert schedule(store, stamp, desktop_now=current + timedelta(minutes=10))['reason'] == 'already_recorded'
    assert not store.list('auto_email_delivery')



def test_proxy_check_only_connects_to_configured_local_endpoint(monkeypatch):
    import socket
    import urllib.request
    from contextlib import nullcontext

    connections = []
    proxy = {'https': 'http://127.0.0.1:23456'}
    monkeypatch.setattr(urllib.request, 'getproxies', lambda: proxy)
    monkeypatch.setattr(urllib.request, 'proxy_bypass', lambda _: False)

    def connect(address, timeout):
        connections.append((address, timeout))
        if len(connections) == 1:
            raise ConnectionRefusedError
        return nullcontext()

    monkeypatch.setattr(socket, 'create_connection', connect)
    assert not project_daily_schedule._proxy_ready()
    assert project_daily_schedule._proxy_ready()
    proxy['https'] = 'http://remote.invalid:1234'
    assert project_daily_schedule._proxy_ready()
    monkeypatch.setattr(urllib.request, 'proxy_bypass', lambda _: True)
    proxy['https'] = 'http://127.0.0.1:23456'
    assert project_daily_schedule._proxy_ready()
    assert connections == [(('127.0.0.1', 23456), 1)] * 2


def test_morning_observation_includes_edits_after_five_without_shifting_the_slot(workspace, monkeypatch):
    from datetime import datetime

    store, _, _ = workspace
    actual = '2026-11-19T11:30:00+08:00'
    seen = []
    monkeypatch.setattr(project_daily_schedule, '_proxy_ready', lambda: True)
    monkeypatch.setattr(jobs, 'now', lambda: actual)
    monkeypatch.setattr('neuroei.feishu_folders.freeze_folder',
                        lambda _s, _a, _f, as_of, mode: seen.append(as_of) or [])
    result = schedule(store, desktop_now=datetime.fromisoformat(actual))
    assert seen == [actual] and store.get('recommendation_job', result['job_id'])['created_at'] == STAMP


@pytest.mark.parametrize('reason,code,expected', [
    ('source_failed', 'feishu_folder_service', 'pending'),
    ('source_failed', 'feishu_folder_network', 'pending'),
    ('source_failed', 'feishu_authorization_required', 'blocked'),
    ('extraction_partial', 'feishu_folder_network', 'already_recorded'),
])
def test_partial_directory_failure_without_extraction_remains_recoverable(workspace, monkeypatch, reason, code, expected):
    from datetime import datetime

    store, _, _ = workspace
    monkeypatch.setattr(project_daily_schedule, '_proxy_ready', lambda: True)
    key = schedule(store)['job_id']
    job = store.get('recommendation_job', key)
    job['snapshot']['batch']['source_runs'].append({'status': 'partial', 'error': code})
    store.put('recommendation_job', key, dict(job, status='partial', reason=reason))
    assert schedule(store, desktop_now=datetime.fromisoformat(STAMP))['reason'] == expected


def test_denied_folder_does_not_block_subsequent_dates(workspace, monkeypatch):
    from datetime import datetime

    store, _, _ = workspace
    monkeypatch.setattr(project_daily_schedule, '_proxy_ready', lambda: True)
    key = schedule(store)['job_id']
    job = store.get('recommendation_job', key)
    job['snapshot']['feishu_folder_error_code'] = 'permission'
    store.put('recommendation_job', key, dict(job, status='failed', reason='source_failed'))
    assert schedule(store, desktop_now=datetime.fromisoformat(STAMP))['reason'] == 'blocked'
    tomorrow = STAMP.replace('-19T', '-20T')
    result = schedule(store, tomorrow, desktop_now=datetime.fromisoformat(tomorrow))
    assert store.get('recommendation_job', result['job_id'])['created_at'] == tomorrow



def test_replayed_daily_keeps_original_journal_date_and_sends_once(workspace, mailbox, monkeypatch):
    from datetime import datetime

    store, account, pid = workspace
    observed = '2026-11-20T02:15:00+08:00'
    monkeypatch.setattr(project_daily_schedule, '_proxy_ready', lambda: True)
    clock = datetime.fromisoformat(observed)
    queued = schedule(store, desktop_now=clock)
    assert store.get('recommendation_job', queued['job_id'])['snapshot']['daily_catch_up']
    payload = delivery(store, account, pid)
    key = payload['request_id']
    item = store.get('recommendation_delivery', key)
    item['request']['as_of'] = observed
    item['trigger_details'] = {'selection': 'dated_catch_up', 'window': {
        'since': '2026-11-18T00:00:00+08:00', 'until': '2026-11-19T00:00:00+08:00'}}
    store.put('recommendation_delivery', key, item)
    jobs.process_one(store, execute=lambda job, owner: {
        'event_id': None, 'user_id': owner['user_id'], 'status': 'completed', 'reason': 'awaiting_review',
        '_auto_review_requests': [key]})

    def run_report(job, owner):
        return dispatch_reviewed(store, key, user_id=owner['user_id'], projects=[pid], discover=empty)

    done = jobs.process_one(store, execute=run_report)
    assert done['created_at'] == STAMP
    event = store.get('recommendation_event', done['event_id'])
    assert event['date'] == '2026-11-19' and event['created_at'] == observed
    assert len(mailbox) == 1 and '补发日报' in mailbox[0][1] and '2026-11-19' in mailbox[0][1]
    assert '日报日期 2026-11-18' in mailbox[0][2]
    assert schedule(store, desktop_now=clock)['reason'] == 'already_recorded'
    assert project_daily_email.send_daily_report(store, account, done)['status'] == 'sent'
    assert len(mailbox) == 1
