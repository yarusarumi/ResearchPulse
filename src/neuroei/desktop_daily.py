"""Desktop schedule status for the current installation and its saved reports."""
import json
import os
import subprocess
import time
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path

from .project_daily_schedule import TZ


@lru_cache(maxsize=8)
def _windows_task(install, refresh_bucket):
    if os.name != 'nt':
        return {'status': 'unavailable'}
    script = """
        $ErrorActionPreference = 'Stop'
        [Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
        $sid = [Security.Principal.WindowsIdentity]::GetCurrent().User.Value
        $name = "ResearchPulse Desktop Daily ($sid)"
        $service = New-Object -ComObject Schedule.Service
        $service.Connect()
        $task = $service.GetFolder('\\').GetTasks(1) | Where-Object Name -eq $name
        if (!$task) { '{}' ; exit 0 }
        $action = $task.Definition.Actions.Item(1)
        $next = if ($task.NextRunTime.Year -ge 2000) { $task.NextRunTime.ToString('o') }
        @{
            command = $action.Path; arguments = $action.Arguments
            enabled = $task.Enabled; next_run_at = $next
        } | ConvertTo-Json -Compress
    """
    try:
        result = subprocess.run(['powershell.exe', '-NoProfile', '-NonInteractive', '-Command', script],
                                capture_output=True, encoding='utf-8', errors='replace', check=True, timeout=5,
                                creationflags=subprocess.CREATE_NO_WINDOW)
        task = json.loads(result.stdout)
        if not task:
            return {'status': 'not_configured'}
        entry = install / 'tools' / 'start_background.pyw'
        if (Path(task['command']).resolve() != install / 'runtime' / 'pythonw.exe'
                or (task.get('arguments') or '').casefold() != f'-IB -X utf8 "{entry}"'.casefold()):
            return {'status': 'different_installation'}
        if not task['enabled']:
            return {'status': 'disabled'}
        upcoming = task['next_run_at']
        if upcoming:
            upcoming = datetime.fromisoformat(upcoming).astimezone(TZ).isoformat()
        return {'status': 'ready', 'next_run_at': upcoming}
    except (OSError, subprocess.SubprocessError, ValueError, TypeError, KeyError):
        return {'status': 'unavailable'}


def _failed_days(checks, start):
    """Latest attempt per scheduled Beijing day, newest day first."""
    previous = None
    count = 0
    for day, check in checks.items():
        if check['status'] != 'failed' or (start and day.isoformat() < start):
            break
        if previous and previous - day != timedelta(days=1):
            break
        previous = day
        count += 1
    return count


def workspace_daily_state(store, owner, profile, projects):
    pending = {project['project_id']: project for project in projects
               if project['initialized'] or project['automation'].get('daily_enabled')}
    if not pending:
        return
    system = _windows_task(profile.parent, int(time.monotonic() // 10))
    with store.transaction() as db:
        rows = db.execute("""
            SELECT job.id, json_extract(job.body,'$.snapshot.project_id'), json_extract(job.body,'$.action'),
                   json_extract(job.body,'$.created_at'), json_extract(job.body,'$.status'),
                   json_extract(job.body,'$.reason'), json_extract(job.body,'$.snapshot.auto_email'),
                   json_extract(job.body,'$.event_id'), json_extract(mail.body,'$.status'),
                   json_extract(mail.body,'$.reason'), json_extract(job.body,'$.started_at'),
                   json_extract(job.body,'$.snapshot.feishu_folder_error'), json_extract(mail.body,'$.sent_at')
            FROM objects AS job
            LEFT JOIN objects AS mail ON mail.kind='auto_email_delivery' AND mail.id=job.id
            WHERE job.kind='recommendation_job' AND json_extract(job.body,'$.user_id')=?
              AND json_extract(job.body,'$.snapshot.scheduled_project_daily')=1
            ORDER BY julianday(json_extract(job.body,'$.created_at')) DESC,
                     julianday(json_extract(job.body,'$.queued_at')) DESC, job.rowid DESC
        """, (owner['user_id'],)).fetchall()
    waits = {key: {field: item.get(field) for field in ('day', 'reason', 'attempts', 'retry_at')}
             for key, item in store.items('project_daily_wait')
             if item.get('user_id') == owner['user_id'] and item.get('project_id') == key}
    checks, outcomes, deliveries, last_sent = {}, {}, {}, {}
    for job_id, project_id, action, stamp, status, reason, auto_email, event, mail, mail_reason, started, folder_error, sent_at in rows:
        if project_id not in pending:
            continue
        job = {'job_id': job_id, 'at': stamp, 'started_at': started, 'status': status, 'reason': reason, 'event_id': event}
        if action == 'project_understanding':
            if folder_error:
                job['folder_error'] = folder_error
            day = datetime.fromisoformat(stamp).astimezone(TZ).date()
            checks.setdefault(project_id, {}).setdefault(day, job)
        if action != 'progress':
            continue
        outcomes.setdefault(project_id, job)
        if auto_email and (mail or status in ('queued', 'processing') or (event and status in ('completed', 'partial', 'skipped'))):
            if mail == 'sent' and sent_at and (project_id not in last_sent or
                    datetime.fromisoformat(sent_at) > datetime.fromisoformat(last_sent[project_id])):
                last_sent[project_id] = sent_at
            deliveries.setdefault(project_id, {'job_id': job_id, 'at': stamp, 'sent_at': sent_at,
                                                'event_id': event, 'status': mail or 'pending',
                                                'reason': mail_reason, 'can_retry': mail == 'failed' and bool(event)})
    for project_id, project in pending.items():
        automation = project['automation']
        enabled = automation.get('daily_enabled')
        first = automation.get('daily_start_date')
        task = dict(system)
        upcoming = task.pop('next_run_at', None)
        if upcoming and enabled and project.get('feishu'):
            task['next_check_at'] = max(upcoming, first + 'T05:00:00+08:00') if first else upcoming
        history = checks.get(project_id, {})
        wait = waits.get(project_id) if enabled else None
        check = next(iter(history.values()), None)
        outcome = outcomes.get(project_id)
        delivery = deliveries.get(project_id)
        if delivery:
            delivery['can_retry'] &= bool(enabled and automation.get('email_enabled'))
        project['desktop_daily'] = {**task, 'last_check': check,
                                    'wait': wait if wait and (not first or wait['day'] >= first) else None,
                                    'failed_days': _failed_days(history, first) if enabled else 0,
                                    'last_sent_at': last_sent.get(project_id),
                                    'recommendation': outcome if check and outcome and check['at'] == outcome['at'] else None,
                                    'email': delivery}
