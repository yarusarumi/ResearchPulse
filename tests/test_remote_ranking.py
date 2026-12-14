"""Replay the SSH/SFTP CPU ranker without contacting a server or launching a process."""
import json
from contextlib import contextmanager
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from neuroei import remote_ranking as relay
from neuroei.models import PaperRecord, ProjectProfile

JOB = 'rankjob-'+'c'*32
PATH = relay.ROOT + '/data/workflow-rank-jobs/' + JOB
INPUT, OUTPUT = PATH+'.json', PATH+'.result.json'


@pytest.fixture
def remote(monkeypatch):
    profile = ProjectProfile(project_id='study', version='p1',
        blocks=[{'document_id': 'doc', 'block_id': name, 'text': name, 'revision': '1'} for name in ('task', 'extra')],
        facts=[{'id': 'q', 'kind': 'question', 'text': '方向', 'source_blocks': ['task']}])
    paper = PaperRecord(paper_id='arxiv:2610.00001', version='v1', title='Fixture',
                        published='2026-10-01', sources=['arxiv'], url='https://arxiv.org/abs/2610.00001v1')
    mapping = {'project_id': 'study', 'profile_version': 'p1', 'mapping_version': 'm1', 'provenance': 'fixture',
               'topics': [{'topic_id': 'neuroei-task', 'label': 'Task', 'fact_ids': ['q'],
                           'aliases': ['task'], 'weight': 1}]}
    files = {}
    terminal = {'status': 'completed', 'job_id': JOB, 'code_revision': 'r1', 'profile_version': 'p1',
                'mapping_version': 'm1', 'paper_versions': [[paper.paper_id, 'v1']],
                'candidate_ids': [paper.paper_id], 'llm_requests': 0}
    session, sftp = Mock(), Mock()

    @contextmanager
    def opened(path, mode):
        if mode == 'x+':
            assert path == INPUT and path not in files
            with BytesIO() as handle:
                yield handle
                files[path] = handle.getvalue()
        elif path in files:
            assert mode == 'rb'
            yield BytesIO(files[path])
        else:
            raise FileNotFoundError(path)

    @contextmanager
    def connect():
        yield sftp

    sftp.open = opened
    session.open_sftp = connect
    stdin, stdout = Mock(), Mock()
    session.exec_command.return_value = stdin, stdout, Mock()
    stdout.channel.recv_exit_status.return_value = 0
    stdout.read.side_effect = TimeoutError
    monkeypatch.setattr(relay.paramiko, 'SSHClient', lambda: session)
    monkeypatch.setenv('NEUROEI_SSH_PASSWORD', 'offline')

    def rank(resume=True, papers=None):
        return relay.rank_remote(profile, papers or [paper], mapping, release='r1', job_id=JOB, resume_only=resume)

    return SimpleNamespace(rank=rank, paper=paper, files=files, session=session, sftp=sftp,
                           terminal=terminal, stdout=stdout)


def test_duplicate_versions_are_ambiguous_before_dispatch(remote):
    with pytest.raises(ValueError, match='paper'):
        remote.rank(False, [remote.paper, remote.paper.model_copy(update={'version': 'v2'})])
    remote.session.connect.assert_not_called()


def test_resume_keeps_original_job_during_transport_outage_and_pid_reuse(remote):
    assert remote.rank()['error_type'] == 'MissingOriginalRankingInput'
    remote.sftp.stat.side_effect = FileNotFoundError
    assert remote.rank(False)['status'] == 'awaiting_result'
    assert remote.sftp.mkdir.called and remote.sftp.chmod.called
    payload = json.loads(remote.files[INPUT])
    assert [b['block_id'] for b in payload['profile']['blocks']] == ['task']
    assert payload['papers'][0]['version'] == 'v1'
    assert not remote.rank()['live_verified']
    remote.session.connect.side_effect = TimeoutError
    assert remote.rank()['status'] == 'awaiting_result'
    remote.session.connect.side_effect = None
    remote.files[PATH+'.pid'] = b'123'
    proc = '/proc/123/cmdline'
    remote.files[proc] = b'python\0scripts/workflow_ranker.py\0--job\0'+INPUT.encode()
    assert remote.rank()['live_verified']
    remote.files[proc] += b'.unrelated'
    assert remote.rank()['status'] == 'failed'
    remote.files[OUTPUT] = json.dumps(remote.terminal).encode()
    assert remote.rank() == remote.terminal
    remote.paper.title = 'Changed after dispatch'
    assert remote.rank()['status'] == 'failed'
    remote.session.exec_command.assert_called_once()


def test_worker_exit_before_result_download_can_be_reobserved(remote):
    def finish():
        remote.files[OUTPUT] = json.dumps(remote.terminal).encode()
        remote.session.open_sftp = Mock(side_effect=EOFError)

    connection = remote.session.open_sftp
    remote.stdout.read.side_effect = finish
    assert remote.rank(False)['status'] == 'awaiting_result'
    remote.session.open_sftp = connection
    assert remote.rank() == remote.terminal
    remote.session.exec_command.assert_called_once()


@pytest.mark.parametrize('exit_status', [0, 1])
def test_completed_result_requires_a_successful_process_exit(remote, exit_status):
    remote.stdout.read.side_effect = lambda: remote.files.update({OUTPUT: json.dumps(remote.terminal).encode()})
    remote.stdout.channel.recv_exit_status.return_value = exit_status
    result = remote.rank(False)
    assert result['status'] == ('completed' if exit_status == 0 else 'failed')
    remote.session.close.assert_called_once()


@pytest.mark.parametrize('change', [
    {'llm_requests': False}, {'candidate_ids': ['unexpected']},
    {'candidate_ids': ['arxiv:2610.00001']*2}, {'code_revision': 'r2'}, {'paper_versions': []},
    {'candidate_ids': 'arxiv:2610.00001'}, {'status': 'processing'},
])
def test_invalid_terminal_never_reaches_the_next_stage(remote, change):
    remote.rank(False)
    remote.files[OUTPUT] = json.dumps({**remote.terminal, **change}).encode()
    assert remote.rank()['status'] == 'failed'
    remote.session.exec_command.assert_called_once()


def test_legacy_result_requires_unchanged_saved_job(remote):
    remote.rank(False)
    remote.terminal.pop('code_revision')
    remote.files[OUTPUT] = json.dumps(remote.terminal).encode()
    assert remote.rank()['result_schema'] == 'legacy-missing-code-revision'
    remote.files[INPUT] = b'{}'
    assert remote.rank()['status'] == 'failed'
