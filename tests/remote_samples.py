"""Minimal SSH/SFTP context managers with a byte store and replaceable transport boundaries."""
from contextlib import contextmanager, nullcontext
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import Mock

import paramiko

from neuroei.models import PaperRecord, ProjectProfile


def relay_fixture(monkeypatch):
    profile = ProjectProfile(project_id='study', version='p1',
        blocks=[{'document_id': 'doc', 'block_id': name, 'text': name, 'revision': '1'} for name in ('task', 'extra')],
        facts=[{'id': 'q', 'kind': 'question', 'text': '方向', 'source_blocks': ['task']}])
    paper = PaperRecord(paper_id='arxiv:2610.00001', version='v1', title='Fixture',
                        published='2026-10-01', sources=['arxiv'], url='https://arxiv.org/abs/2610.00001v1')
    files = {}
    session, sftp = Mock(), Mock()

    @contextmanager
    def opened(path, mode):
        if mode == 'rb':
            if path not in files:
                raise FileNotFoundError(path)
            with BytesIO(files[path]) as handle:
                yield handle
        else:
            assert mode in ('x+', 'wb')
            if mode == 'x+' and path in files:
                raise FileExistsError(path)
            with BytesIO() as handle:
                handle.set_pipelined = Mock()
                yield handle
                files[path] = handle.getvalue()

    def rename(old, new):
        if new in files:
            raise FileExistsError(new)
        files[new] = files.pop(old)

    def stat(path):
        if path not in files:
            raise FileNotFoundError(path)
        return SimpleNamespace(st_size=len(files[path]))

    sftp.open = opened
    sftp.rename = rename
    sftp.stat.side_effect = stat
    session.open_sftp.return_value = nullcontext(sftp)
    stdin, stdout = Mock(), Mock()
    session.exec_command.return_value = stdin, stdout, Mock()
    stdout.channel.recv_exit_status.return_value = 0
    stdout.read.side_effect = TimeoutError
    monkeypatch.setattr(paramiko, 'SSHClient', lambda: session)
    monkeypatch.setenv('NEUROEI_SSH_PASSWORD', 'offline')
    return SimpleNamespace(profile=profile, paper=paper, files=files, session=session, sftp=sftp, stdout=stdout)
