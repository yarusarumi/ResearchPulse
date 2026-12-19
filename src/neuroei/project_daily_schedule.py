"""Queue enabled project daily checks at the configured Asia/Shanghai morning time."""
import argparse
import json
import os
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from . import accounts
from .models import now
from .recommendation_jobs import enqueue
from .research_workspace import daily_enabled_on
from .scope_deletion import deleted_scopes, scope_deleted
from .store import Store

TZ = ZoneInfo("Asia/Shanghai")


def _proxy_ready():
    """Only probe the configured local HTTPS proxy. Never bypass it or send credentials."""
    import socket
    from urllib.parse import urlsplit
    from urllib.request import getproxies, proxy_bypass

    proxies = getproxies()
    proxy = proxies.get('https') or proxies.get('all')
    if not proxy or proxy_bypass('open.feishu.cn'):
        return True
    try:
        url = urlsplit(proxy)
        if url.hostname not in ('localhost', '127.0.0.1', '::1'):
            return True
        with socket.create_connection((url.hostname, url.port or (443 if url.scheme == 'https' else 80)), timeout=1):
            return True
    except (OSError, ValueError):
        return False


def _daily_history(store, user, project, first_day):
    # Read only scheduling metadata, never deserialize the accumulated journal snapshots.
    with store.transaction() as db:
        rows = db.execute("""
            SELECT id, date(json_extract(body,'$.created_at'), '+8 hours'),
                   json_extract(body,'$.status'), json_extract(body,'$.reason'),
                   json_extract(body,'$.snapshot.feishu_folder_error_code'),
                   json_extract(body,'$.snapshot.feishu_folder_error'),
                   json_extract(body,'$.snapshot.batch.source_runs'),
                   json_extract(body,'$.snapshot.feishu_grant_id'), json_extract(body,'$.ended_at')
            FROM objects WHERE kind='recommendation_job'
            AND json_extract(body,'$.user_id')=? AND json_extract(body,'$.snapshot.project_id')=?
            AND json_extract(body,'$.snapshot.scheduled_project_daily')=1
            AND json_extract(body,'$.action')='project_understanding'
            AND date(json_extract(body,'$.created_at'), '+8 hours')>=?
            ORDER BY rowid
        """, (user, project, first_day.isoformat())).fetchall()
    history = {}
    for key, day, status, reason, code, message, sources, grant, ended in rows:
        if day in history and history[day]['status'] in ('completed', 'skipped', 'partial'):
            continue
        # A failed final directory check can leave unrelated records in the batch.
        # No extraction was made for that blocked batch. Other partial runs are final.
        if status == 'partial' and reason == 'source_failed':
            status = 'failed'
        if status == 'failed' and reason == 'source_failed' and not code:
            errors = [s.get('error') or '' for s in json.loads(sources or '[]')]
            code = next((e.removeprefix('feishu_folder_') for e in errors if e.startswith('feishu_folder_')), None)
            if 'feishu_authorization_required' in errors:
                code = 'authorization'
            elif message == '飞书文件夹读取失败，请检查你的授权或稍后重试。':
                code = 'network'  # Legacy builds collapsed proxy and token endpoint errors.
        history[day] = {"status": status, "job_id": key, "code": code, "grant": grant, "ended": ended}
    return history


def _desktop_due(store, project, slot, observed, waits):
    """Return a due slot, a wait marker or None. Serialize catch-up per project."""
    from .feishu_folders import RETRYABLE_FOLDER_CODES

    pid, user = project['project_id'], project['owner_id']
    wait = waits.get(pid)
    if wait and wait['user_id'] != user:
        wait = None
    start = project['automation'].get('daily_start_date')
    # Limit unattended historical model calls to the most recent week.
    first = slot.date() - timedelta(days=6)
    if start:
        first = max(first, datetime.fromisoformat(start).date())
    history = _daily_history(store, user, pid, first)
    days = list(history)
    if wait:
        days.append(wait['day'])
    if start:
        days.append(start)
    first = max(first, datetime.fromisoformat(min(days)).date()) if days else slot.date()

    def defer(reason, retry=True, job_id=None):
        attempts = (prior['attempts'] if prior else 0) + 1
        minutes = min(30, 2 ** min(attempts - 1, 5))
        retry_at = (observed + timedelta(minutes=minutes)).isoformat() if retry else None
        store.put('project_daily_wait', pid, {
            'project_id': pid, 'user_id': user, 'day': day, 'reason': reason, 'job_id': job_id,
            'attempts': attempts, 'updated_at': observed.isoformat(), 'retry_at': retry_at})

    for i in range((slot.date() - first).days + 1):
        date = first + timedelta(days=i)
        day = date.isoformat()
        prior = wait if wait and wait['day'] == day else None
        latest = history.get(day)
        if (prior and prior['reason'] == 'authorization' and not prior['retry_at']
                and not store.select('feishu_user_grant', ('grant_id',), key=user)):
            return 'blocked'
        if latest:
            if latest['status'] in ('queued', 'processing'):
                return 'pending'
            if latest['status'] != 'failed' or not latest['code']:
                continue
            code = latest['code']
            if code not in RETRYABLE_FOLDER_CODES:
                grant = store.select('feishu_user_grant', ('grant_id',), key=user)
                if not grant or grant[0]['grant_id'] == latest['grant']:
                    # A directory-specific denial must not suppress tomorrow's check.
                    if date < slot.date() and code not in ('authorization', 'refresh_uncertain'):
                        continue
                    if not prior or prior.get('job_id') != latest['job_id']:
                        defer(code, False, latest['job_id'])
                    return 'blocked'
            elif not prior or prior.get('job_id') != latest['job_id']:
                ended = latest['ended']
                if prior or (not ended and date == slot.date()) or (
                        ended and datetime.fromisoformat(ended) + timedelta(minutes=1) > observed):
                    defer(code, job_id=latest['job_id'])
                    return 'pending'
        if prior and prior['retry_at'] and datetime.fromisoformat(prior['retry_at']) > observed:
            return 'pending'
        if not _proxy_ready():
            defer('network', job_id=latest and latest['job_id'])
            return 'pending'
        return slot - timedelta(days=(slot.date() - date).days), bool(latest or prior or date < observed.date())
    if wait:
        store.delete('project_daily_wait', pid)
    return None


def run(store, *, submit=True, as_of=None, project_id=None, email=True, desktop_now=None, retry_mail=True):
    """Use project mail preferences in the desktop scheduler (email=None)."""
    if desktop_now is not None and (not submit or project_id is not None):
        raise ValueError('Desktop polling requires automatic submission')
    stamp = as_of or now()
    clock = datetime.fromisoformat(stamp)
    if clock.tzinfo is None:
        raise ValueError("Timezone-aware scheduling time required")
    target_day = clock.astimezone(TZ).date().isoformat()
    rows = []
    from .feishu_user_auth import FeishuAuthorizationRequired
    from .project_daily_email import retry_pending
    waits = dict(store.items('project_daily_wait')) if desktop_now else {}

    email_retries = retry_pending(store) if retry_mail and email is not False and submit and project_id is None else []
    deleted = deleted_scopes(store)
    for project in store.list("research_project"):
        if scope_deleted(project, deleted):
            continue
        automation = project.get("automation") or {}
        if project_id is not None and project["project_id"] != project_id:
            continue
        if project_id is None and not daily_enabled_on(automation, target_day):
            continue
        owner = accounts.find(store, project.get("owner_id"))
        row = {"project_id": project.get("project_id"), "title": project.get("title", "")}
        if not owner or owner.get("disabled"):
            row["reason"] = "account_unavailable"
            rows.append(row)
            continue
        if not project.get("feishu"):
            row["reason"] = "feishu_not_configured"
            rows.append(row)
            continue
        catch_up = False
        if desktop_now:
            due = _desktop_due(store, project, clock, desktop_now, waits)
            if not isinstance(due, tuple):
                row.update(reason=due or 'already_recorded')
                rows.append(row)
                continue
            slot, catch_up = due
            scheduled_stamp = slot.isoformat()
        else:
            scheduled_stamp = stamp
        prior = None if desktop_now else next((job for job in store.list("recommendation_job")
                      if job.get("user_id") == owner["user_id"]
                      and job.get("action") == "project_understanding"
                      and job.get("snapshot", {}).get("project_id") == project["project_id"]
                      and job.get("snapshot", {}).get("analysis_mode") == "daily"
                      and job["snapshot"].get("auto_dispatch")
                      and datetime.fromisoformat(job.get("created_at", stamp)).astimezone(TZ).date().isoformat() == target_day
                      and job.get("status") in ("queued", "processing", "completed", "partial", "skipped")), None)
        if prior:
            row.update(reason="already_recorded", job_id=prior["job_id"], status=prior["status"])
            rows.append(row)
            continue
        if not submit:
            row["action"] = "project_understanding"
            rows.append(row)
            continue
        try:
            job = enqueue(store, owner, {
                "action": "project_understanding",
                "project_id": project["project_id"],
                "analysis_mode": "daily",
                "auto_dispatch": True,
                "auto_email": bool(automation.get("email_enabled")) and project_id is None if email is None else email,
            }, as_of=scheduled_stamp, scheduled_project_daily=project_id is None, catch_up=catch_up)
            row.update(action="project_understanding", job_id=job["job_id"], status=job["status"])
        except FeishuAuthorizationRequired:
            row['reason'] = 'blocked'
            if desktop_now:
                store.put('project_daily_wait', project['project_id'], {
                    'user_id': owner['user_id'], 'project_id': project['project_id'], 'day': scheduled_stamp[:10],
                    'reason': 'authorization', 'attempts': 1, 'retry_at': None, 'updated_at': desktop_now.isoformat()})
        except (ValueError, PermissionError) as exc:
            row.update(reason=type(exc).__name__, detail=str(exc))
        rows.append(row)
    return {"as_of": stamp, "timezone": "Asia/Shanghai", "submitted": submit,
            "projects": rows, "email_retries": email_retries}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path,
                        default=Path(os.environ.get("NEUROEI_DATA_DIR", "data")))
    parser.add_argument("--as-of", default=now())
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--project-id", help="Run one project immediately without changing its recurring schedule")
    args = parser.parse_args()
    store = Store(args.store, read_only=args.dry_run)
    try:
        print(json.dumps(run(store, submit=not args.dry_run, as_of=args.as_of,
                             project_id=args.project_id), ensure_ascii=False))
    finally:
        store.close()


if __name__ == "__main__":
    main()

