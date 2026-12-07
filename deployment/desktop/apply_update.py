"""Apply a bundled application update using the portable installation's Python."""
import json
import os
import sqlite3
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from shutil import copy2


def restart_paths(root):
    launcher = root / 'ResearchPulse.exe'
    if launcher.is_file():
        return [str(launcher)]
    # Early packages launch via a console script. The windowless entry works with both layouts.
    return [str(root / 'runtime/pythonw.exe'), '-IB', '-X', 'utf8', str(root / 'tools/start_desktop.pyw')]


def stop_idle_instance(root):
    command = ("$ErrorActionPreference='Stop'; "
               "Get-NetTCPConnection -State Listen | Where-Object LocalPort -eq 8768 | "
               "ForEach-Object { Get-Process -Id $_.OwningProcess -ErrorAction SilentlyContinue } | "
               "Select-Object -Unique Id,Path | ConvertTo-Json -Compress")
    result = subprocess.run(['powershell.exe', '-NoProfile', '-NonInteractive', '-Command',
                             '[Console]::OutputEncoding=[Text.Encoding]::UTF8; '+command],
                            capture_output=True, encoding='utf-8-sig', check=True, timeout=20)
    if not result.stdout.strip():
        return
    process = json.loads(result.stdout)
    if isinstance(process, list) or not process['Path'] or Path(process['Path']).resolve() not in {
            (root / 'runtime/python.exe').resolve(), (root / 'runtime/pythonw.exe').resolve()}:
        raise ValueError('本机 8768 端口被其他程序或另一份研究台占用。')
    database = root / 'data/workspace/neuroei.sqlite3'
    with sqlite3.connect(database.as_uri() + '?mode=ro', uri=True, timeout=3) as store:
        busy = store.execute("""SELECT 1 FROM objects WHERE kind='recommendation_job' AND
            (json_extract(body,'$.status') IN ('queued','processing') OR
             (json_extract(body,'$.status')='canceled' AND json_extract(body,'$.started_at') IS NOT NULL
              AND json_extract(body,'$.ended_at') IS NULL)) LIMIT 1""").fetchone()
    if busy:
        raise ValueError('研究台还有运行中或排队的任务。请等任务完成后再更新。')
    subprocess.run(['powershell.exe', '-NoProfile', '-NonInteractive', '-Command',
                    "$ErrorActionPreference='Stop'; "
                    f"$target=Get-Process -Id {int(process['Id'])}; "
                    "if (!(Get-NetTCPConnection -LocalPort 8768 -State Listen | "
                    "Where-Object OwningProcess -eq $target.Id)) { throw 'ResearchPulse changed process' }; "
                    "Stop-Process -InputObject $target; "
                    "Wait-Process -InputObject $target -Timeout 10 -ErrorAction SilentlyContinue"],
                   check=True, capture_output=True, timeout=20)


def apply_update(root, payload):
    if not (root / 'app/neuroei/desktop.py').is_file() or not (root / 'runtime/pythonw.exe').is_file():
        raise ValueError('请选择含有 app 和 runtime 子目录的研究台解压目录。')
    files = sorted(path.relative_to(payload) for path in payload.rglob('*') if path.is_file())
    if not files or not all(name.parts[:2] == ('app', 'neuroei') or name.as_posix() in {'tools/start_desktop.pyw', 'tools/schedule.ps1'}
                            for name in files):
        raise ValueError('更新补丁文件不完整。')
    backup = root / 'update-backups' / datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    staged = backup / 'staged'
    previous = backup / 'previous'
    for name in files:
        destination = root / name
        if not destination.resolve().is_relative_to(root):
            raise ValueError('发现指向解压目录外的程序文件。')
        candidate = staged / name
        candidate.parent.mkdir(parents=True, exist_ok=True)
        copy2(payload / name, candidate)
        if name.suffix in ('.py', '.pyw'):
            compile(candidate.read_bytes(), name.as_posix(), 'exec')
        if destination.is_file():
            original = previous / name
            original.parent.mkdir(parents=True, exist_ok=True)
            copy2(destination, original)
            if name.suffix in ('.py', '.pyw'):
                previous_mtime = int(destination.stat().st_mtime)
                if int(candidate.stat().st_mtime) == previous_mtime:
                    # Python timestamp caches use whole seconds and source byte length.
                    os.utime(candidate, (previous_mtime + 1, previous_mtime + 1))
    stop_idle_instance(root)
    replaced = []
    try:
        for name in files:
            destination = root / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            os.replace(staged / name, destination)
            replaced.append(name)
    except OSError:
        for name in reversed(replaced):
            original = previous / name
            if original.is_file():
                os.replace(original, root / name)
            else:
                os.replace(root / name, staged / name)
        raise
    return backup


if __name__ == '__main__':
    install = Path(sys.argv[1]).resolve()
    try:
        backup_path = apply_update(install, Path(__file__).resolve().parent / 'payload')
        print(f'更新完成。原程序文件备份在 {backup_path}', flush=True)
        if '--no-launch' not in sys.argv[2:]:
            subprocess.Popen(restart_paths(install), cwd=install, creationflags=subprocess.CREATE_NO_WINDOW)
    except (ValueError, OSError, sqlite3.Error, subprocess.SubprocessError) as exc:
        print(f'无法完成更新。{exc}', file=sys.stderr)
        sys.exit(1)
