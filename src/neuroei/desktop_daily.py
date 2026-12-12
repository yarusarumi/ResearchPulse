"""Desktop schedule status for the current installation and its saved reports."""
import json
import os
import subprocess
import time
from datetime import datetime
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
            ORDER BY json_extract(job.body,'$.created_at') DESC, json_extract(job.body,'$.queued_at') DESC
        """, (owner['user_id'],)).fetchall()
    checks, outcomes, deliveries = {}, {}, {}
    for job_id, project_id, action, stamp, status, reason, auto_email, event, mail, mail_reason, started, folder_error, sent_at in rows:
        if project_id not in pending:
            continue
        job = {'job_id': job_id, 'at': stamp, 'started_at': started, 'status': status, 'reason': reason, 'event_id': event}
        if action == 'project_understanding':
            if folder_error:
                job['folder_error'] = folder_error
            checks.setdefault(project_id, job)
        if action != 'progress':
            continue
        outcomes.setdefault(project_id, job)
        if auto_email and (mail or status in ('queued', 'processing') or (event and status in ('completed', 'partial', 'skipped'))):
            deliveries.setdefault(project_id, {'job_id': job_id, 'at': stamp, 'sent_at': sent_at,
                                                'event_id': event, 'status': mail or 'pending',
                                                'reason': mail_reason, 'can_retry': mail == 'failed' and bool(event)})
    for project_id, project in pending.items():
        automation = project['automation']
        task = dict(system)
        if upcoming := task.pop('next_run_at', None):
            if automation.get('daily_enabled') and project.get('feishu'):
                first = automation.get('daily_start_date')
                task['next_check_at'] = max(upcoming, first + 'T05:00:00+08:00') if first else upcoming
        check = checks.get(project_id)
        outcome = outcomes.get(project_id)
        delivery = deliveries.get(project_id)
        if delivery:
            delivery['can_retry'] &= bool(automation.get('daily_enabled') and automation.get('email_enabled'))
        project['desktop_daily'] = {**task, 'last_check': check,
                                    'recommendation': outcome if check and outcome and check['at'] == outcome['at'] else None,
                                    'email': delivery}
