"""Exercise reader dispatch, transfer and restart against in-memory remote files."""
import json
from http.client import IncompleteRead
from io import BytesIO
from unittest.mock import Mock

import pytest
from remote_samples import relay_fixture

from neuroei import remote_reader as relay

JOB = 'job-'+'b'*32
PATH = relay.ROOT + '/data/workflow-jobs/' + JOB
INPUT, OUTPUT = PATH+'.json', PATH+'.result.json'
PDF = relay.ROOT + '/data/public-pdf/2610.00001v1.pdf'
BODY = b'%PDF-1.7\nsynthetic\n%%EOF\n'


@pytest.fixture
def reader(monkeypatch):
    remote = relay_fixture(monkeypatch)
    reply = BytesIO(BODY)
    reply.status = 200
    reply.headers = {}
    remote.download = Mock(return_value=reply)
    monkeypatch.setattr(relay, 'urlopen', remote.download)
    remote.terminal = {'status': 'completed', 'job_id': JOB, 'llm_requests': 1, 'project_id': 'study',
                       'profile_version': 'p1', 'paper_id': remote.paper.paper_id, 'paper_version': 'v1',
                       'code_revision': 'r1', 'analysis': {'paper_id': remote.paper.paper_id,
                       'paper_version': 'v1', 'run_id': JOB, 'profile_version': 'p1'}}

    def read(resume=True, **overrides):
        args = {'release': 'r1', 'budget': 2, 'job_id': JOB, 'resume_only': resume}
        return relay.read_remote(None, remote.profile, remote.paper, **{**args, **overrides})

    remote.read = read
    return remote


@pytest.mark.parametrize('change', [
    {'job_id': None}, {'job_id': False}, {'release': None}, {'budget': True}, {'resume_only': 1},
])
def test_validation_before_remote_inspection(reader, change):
    with pytest.raises(ValueError):
        reader.read(**change)
    reader.session.connect.assert_not_called()


def test_arxiv_requires_positive_version(reader):
    reader.paper.version = 'v0'
    assert reader.read(False)['status'] == 'unavailable'
    reader.download.assert_not_called()
    reader.session.connect.assert_not_called()


@pytest.mark.parametrize(('status', 'body', 'headers'), [
    (206, BODY, {}), (200, BODY, {'content-range': 'bytes 0-25/99'}),
    (200, b'html snippet %PDF-1.4\n%%EOF', {}), (200, BODY[:-6], {}),
    (200, BODY, {'content-length': '55'}), (200, b'', {}),
])
def test_incomplete_pdf_is_never_published_or_billed(reader, status, body, headers):
    response = reader.download.return_value = BytesIO(body)
    response.headers, response.status = headers, status
    result = reader.read(False)
    assert result['status'] == 'failed' and result['stage'] == 'official_pdf_acquisition'
    assert not result['billing_unknown'] and result['llm_requests'] == 0
    assert PDF not in reader.files and INPUT not in reader.files
    reader.session.exec_command.assert_not_called()


@pytest.mark.parametrize('cached', [BODY[:-6], b'<html>error</html>'])
def test_invalid_cached_pdf_preserved_without_dispatch(reader, cached):
    reader.files[PDF] = cached
    assert reader.read(False)['stage'] == 'official_pdf_acquisition'
    reader.download.assert_not_called()
    reader.session.exec_command.assert_not_called()
    assert reader.files[PDF] == cached


def test_pdf_transport_cutoff_is_an_unbilled_failure(reader):
    reader.download.return_value.read = Mock(side_effect=IncompleteRead(BODY[:8]))
    failure = reader.read(False)
    assert failure['stage'] == 'official_pdf_acquisition' and failure['llm_requests'] == 0
    reader.session.exec_command.assert_not_called()


@pytest.mark.parametrize('known', [True, False])
def test_oversized_document_rejected_before_dispatch(reader, monkeypatch, known):
    monkeypatch.setattr(relay, 'PDF_LIMIT', len(BODY)-1)
    if known:
        reader.download.return_value.headers['content-length'] = str(len(BODY))
    assert reader.read(False)['llm_requests'] == 0
    assert PDF not in reader.files and INPUT not in reader.files
    reader.session.exec_command.assert_not_called()


def test_reader_input_cannot_overwrite_a_concurrent_submission(reader):
    reader.files[PDF] = BODY
    opened = reader.sftp.open

    def racing(path, mode):
        if path == INPUT and mode != 'rb':
            reader.files[INPUT] = b'concurrent request'
        return opened(path, mode)

    reader.sftp.open = racing
    result = reader.read(False)
    assert reader.files[INPUT] == b'concurrent request'
    assert result['status'] == 'awaiting_result' and result['billing_unknown']
    reader.session.exec_command.assert_not_called()


def test_reader_resumes_without_duplicate_dispatch_and_validates_billing(reader):
    pending = reader.read()
    assert pending['error_type'] == 'MissingOriginalReaderInput' and pending['llm_requests'] == 2
    reader.download.assert_not_called()
    pending = reader.read(False)
    assert pending['status'] == 'awaiting_result' and pending['billing_unknown']
    job = json.loads(reader.files[INPUT])
    assert [b['block_id'] for b in job['profile']['blocks']] == ['task']
    assert reader.download.call_args.args[0].full_url == 'https://arxiv.org/pdf/2610.00001v1'
    assert reader.files[PDF] == BODY
    assert not reader.read()['live_verified']
    reader.files[PATH+'.pid'] = b'234'
    reader.files['/proc/234/cmdline'] = b'python\0scripts/workflow_reader.py\0--job\0'+INPUT.encode()
    assert reader.read()['live_verified']
    reader.files['/proc/234/cmdline'] += b'.another'
    assert reader.read()['status'] == 'failed'
    reader.files[OUTPUT] = json.dumps({**reader.terminal, 'llm_requests': 3}).encode()
    invalid = reader.read()
    assert invalid['billing_unknown'] and invalid['llm_requests'] == 2 and 'analysis' not in invalid
    reader.files[OUTPUT] = json.dumps(reader.terminal).encode()
    assert reader.read() == reader.terminal
    reader.session.exec_command.assert_called_once()
    reader.download.assert_called_once()


def test_automatic_job_id_validates_terminal_identity_and_real_spend(reader):
    def finish():
        path, = [p for p in reader.files if p.endswith('.json')]
        job = json.loads(reader.files[path])
        reader.files[path[:-5]+'.result.json'] = json.dumps({
            'status': 'failed', 'job_id': job['job_id'], 'llm_requests': 1}).encode()

    reader.stdout.read.side_effect = finish
    result = reader.read(False, job_id=None)
    assert result['status'] == 'failed' and result['llm_requests'] == 1 and result['paper_version'] == 'v1'
    assert result['result_schema'] == 'legacy-exact-input-validated'
    reader.session.exec_command.assert_called_once()


def test_recovery_does_not_trust_orphan_result_or_changed_input(reader):
    reader.files[OUTPUT] = json.dumps(reader.terminal).encode()
    assert reader.read()['error_type'] == 'ValueError'
    reader.files.pop(OUTPUT)
    reader.files[INPUT] = b'{}'
    assert reader.read()['error_type'] == 'ValueError'
    reader.session.exec_command.assert_not_called()


def test_reader_verifies_persisted_payload_before_starting(reader):
    reader.sftp.chmod.side_effect = lambda *_: reader.files.update({INPUT: b'truncated'})
    assert reader.read(False)['error_type'] == 'ValueError'
    reader.session.exec_command.assert_not_called()


def test_connection_loss_after_worker_exit_preserves_terminal_result(reader):
    reader.files[PDF] = BODY

    def complete():
        reader.files[OUTPUT] = json.dumps(reader.terminal).encode()
        reader.session.open_sftp.side_effect = EOFError

    reader.stdout.read.side_effect = complete
    result = reader.read(False)
    assert result['status'] == 'awaiting_result' and result['terminal_observed']
    assert result['billing_unknown'] and result['llm_requests'] == 2
    reader.session.open_sftp.side_effect = None
    assert reader.read() == reader.terminal
    reader.session.exec_command.assert_called_once()


def test_result_appearing_during_process_check_wins(reader):
    reader.read(False)
    reader.files[PATH+'.pid'] = b'invalid'
    assert reader.read()['error_type'] == 'ValueError'
    reader.files[PATH+'.pid'] = b'987'
    opened = reader.sftp.open

    def finished(path, mode):
        if path == '/proc/987/cmdline':
            reader.files[OUTPUT] = json.dumps(reader.terminal).encode()
        return opened(path, mode)

    reader.sftp.open = finished
    assert reader.read() == reader.terminal
    reader.session.exec_command.assert_called_once()
