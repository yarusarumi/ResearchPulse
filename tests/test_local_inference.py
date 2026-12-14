"""Exercise the server-local dispatch boundary with PDF bytes and a simulated process."""
import json
from io import BytesIO
from pathlib import Path
from subprocess import TimeoutExpired
from types import SimpleNamespace

import pytest

from neuroei import local_ranking, local_reader
from neuroei.models import PaperRecord, ProjectProfile

READ = 'job-' + 'd' * 32
RANK = 'rankjob-' + 'e' * 32
PDF = b'%PDF-1.7\nfixture\n%%EOF'


def response(body=PDF, status=200):
    stream = BytesIO(body)
    stream.headers = {'content-length': str(len(body))}
    stream.status = status
    return stream


@pytest.fixture
def server(tmp_path, monkeypatch):
    for module in (local_reader, local_ranking):
        monkeypatch.setattr(module, 'ROOT', tmp_path)
        monkeypatch.setattr(module, 'PLATFORM', 'linux')
    for name in ('.venv/bin/python', 'releases/r1/scripts/workflow_reader.py', 'releases/r1/scripts/workflow_ranker.py'):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    paper = PaperRecord(paper_id='arxiv:2610.90009', version='v2', title='Synthetic reach',
                        published='2026-10-21', sources=['arxiv'], url='https://arxiv.org/abs/2610.90009v2')
    profile = ProjectProfile(project_id='lab', version='p2',
        blocks=[{'document_id': 'd', 'block_id': key, 'text': key, 'revision': '1'} for key in ('goal', 'unused')],
        facts=[{'id': 'q', 'kind': 'question', 'text': '如何比较？', 'source_blocks': ['goal']}])
    mapping = {'project_id': 'lab', 'profile_version': 'p2', 'mapping_version': 'm1', 'provenance': 'offline',
               'topics': [{'topic_id': 'neuroei-reach', 'label': 'Reach', 'fact_ids': ['q'],
                           'aliases': ['reach'], 'weight': 1}]}
    return SimpleNamespace(data_dir=tmp_path / 'data'), profile, paper, mapping


@pytest.mark.parametrize(('status', 'body', 'headers'), [
    (206, PDF[:10], {}), (200, b'<html>example %PDF-document</html>', {}),
    (200, PDF[:-5], {}),
    (200, PDF[:10], {'content-length': str(len(PDF))}), (200, PDF, {'content-range': 'bytes 0-21/90'}),
    (200, PDF, {'content-length': '0'}), (200, PDF, {'content-length': f'+{len(PDF)}'}),
])
def test_non_full_pdf_does_not_reach_worker_or_poison_public_cache(server, monkeypatch, status, body, headers):
    config, profile, paper, _ = server
    reply = response(body, status)
    reply.headers.update(headers)
    monkeypatch.setattr(local_reader, 'urlopen', lambda *a, **kw: reply)
    monkeypatch.setattr(local_reader, 'Popen', lambda *a, **kw: pytest.fail('invalid PDF passed to worker'))
    failed = local_reader.read_local(config, profile, paper, release='r1', job_id=READ)
    assert failed['stage'] == 'official_pdf_acquisition'
    assert not failed['billing_unknown'] and failed['llm_requests'] == 0
    assert not (config.data_dir / 'public-pdf/2610.90009v2.pdf').exists()


@pytest.mark.parametrize(('body', 'error'), [(PDF, 'size budget'), (PDF[:-5], 'incomplete')])
def test_invalid_cached_pdf_is_retained_without_dispatch_or_redownload(server, monkeypatch, body, error):
    config, profile, paper, _ = server
    path = config.data_dir / 'public-pdf/2610.90009v2.pdf'
    path.parent.mkdir(parents=True)
    path.write_bytes(body)
    monkeypatch.setattr(local_reader, 'PDF_LIMIT', len(PDF) - 1)
    monkeypatch.setattr(local_reader, 'urlopen', lambda *a, **kw: pytest.fail('cache overwritten'))
    result = local_reader.read_local(config, profile, paper, release='r1')
    assert result['stage'] == 'official_pdf_acquisition' and error in result['detail']
    assert result['job_id'].startswith('job-') and result['llm_requests'] == 0 and path.read_bytes() == body


def test_invalid_reader_identity_cannot_silently_start_a_fresh_job(server, monkeypatch):
    config, profile, paper, _ = server
    monkeypatch.setattr(local_reader, 'urlopen', lambda *a, **kw: pytest.fail('unexpected fetch'))
    for invalid in ({'job_id': ''}, {'resume_only': True}, {'budget': True}):
        with pytest.raises(ValueError, match='job'):
            local_reader.read_local(config, profile, paper, release='r1', **invalid)
    paper.version = 'v0'
    assert local_reader.read_local(config, profile, paper, release='r1')['status'] == 'unavailable'


def test_ranking_candidate_ids_cannot_refer_to_two_versions(server):
    config, profile, paper, mapping = server
    versions = [paper, paper.model_copy(update={'version': 'v1'})]
    with pytest.raises(ValueError, match='paper'):
        local_ranking.rank_local(config, profile, versions, mapping, release='r1', job_id=RANK)


@pytest.mark.parametrize('module', [local_reader, local_ranking], ids=['reader', 'ranking'])
def test_timeout_keeps_single_worker_and_resumes_only_original_job(server, monkeypatch, module):
    config, profile, paper, mapping = server
    reading = module is local_reader
    launches = []

    def download(request, timeout):
        assert reading and request.full_url == 'https://arxiv.org/pdf/2610.90009v2'
        return response()

    def start(command, *, env, **kwargs):
        assert not launches and command[-2] == '--job' and kwargs['start_new_session']
        assert env['CUDA_VISIBLE_DEVICES'] == '' and env['HF_HUB_OFFLINE'] == '1'
        job = Path(command[-1])
        saved = json.loads(job.read_text(encoding='utf8'))
        assert [b['block_id'] for b in saved['profile']['blocks']] == ['goal']
        if reading:
            assert saved['budget'] == 2 and saved['paper']['version'] == 'v2'
            assert (config.data_dir / 'public-pdf/2610.90009v2.pdf').read_bytes() == PDF
        else:
            assert saved['mapping']['mapping_version'] == 'm1' and 'DEEPSEEK_API_KEY' not in env
        launches.append(command)
        job.with_suffix('.pid').write_text('42', encoding='ascii')

        def wait(timeout):
            assert timeout == 0
            raise TimeoutExpired(command, timeout)

        return SimpleNamespace(wait=wait, poll=lambda: None)

    monkeypatch.setenv('DEEPSEEK_API_KEY', 'offline-placeholder')
    monkeypatch.setattr(local_reader, 'urlopen', download)
    monkeypatch.setattr(module, 'Popen', start)
    monkeypatch.setattr(module, '_proc_cmdline', lambda pid: '\0'.join(launches[0]).encode())

    def dispatch(resume):
        opts = {'release': 'r1', 'resume_only': resume, 'observation_timeout': 0}
        if reading:
            return local_reader.read_local(config, profile, paper, budget=2, job_id=READ, **opts)
        return local_ranking.rank_local(config, profile, [paper], mapping, job_id=RANK, **opts)

    assert dispatch(True)['error_type'].startswith('MissingOriginal')
    assert not launches
    pending = dispatch(False)
    assert pending['status'] == 'awaiting_result' and pending['live_verified']
    assert pending['llm_requests'] == (2 if reading else 0) and pending['billing_unknown'] == reading
    assert dispatch(True)['live_verified']
    paper.title = 'Changed while worker was running'
    assert dispatch(True)['error_type'].endswith('InputDiffers') and len(launches) == 1
    paper.title = 'Synthetic reach'
    monkeypatch.setattr(module, '_proc_cmdline', lambda pid: '\0'.join(launches[0]).encode() + b'.other')
    exited = dispatch(True)
    assert exited['error_type'] == 'OriginalWorkerExitedWithoutResult' and exited['billing_unknown'] == reading


@pytest.fixture(params=[local_reader, local_ranking], ids=['reading', 'ranking'])
def job(server, monkeypatch, request):
    config, profile, paper, mapping = server
    module = request.param
    reading = module is local_reader
    job_id = READ if reading else RANK
    directory = config.data_dir / ('workflow-jobs' if reading else 'workflow-rank-jobs')
    path = directory / (job_id + '.json')
    result = {'job_id': job_id, 'status': 'completed', 'llm_requests': 1 if reading else 0}
    if reading:
        result['analysis'] = {'run_id': job_id, 'paper_id': paper.paper_id,
                              'paper_version': paper.version, 'profile_version': profile.version}
    else:
        result.update(profile_version=profile.version, mapping_version='m1',
                      paper_versions=[[paper.paper_id, paper.version]], candidate_ids=[paper.paper_id])

    def dispatch(**options):
        opts = {'release': 'r1', 'job_id': job_id, 'observation_timeout': 0, **options}
        if reading:
            return module.read_local(config, profile, paper, budget=2, **opts)
        return module.rank_local(config, profile, [paper], mapping, **opts)

    def resume():
        return dispatch(resume_only=True)

    monkeypatch.setattr(local_reader, 'urlopen', lambda *a, **kw: response())
    monkeypatch.setattr(module, 'Popen', lambda *a, **kw: pytest.fail('unexpected dispatch'))
    return SimpleNamespace(module=module, reading=reading, dispatch=dispatch, resume=resume, config=config,
                           path=path, pid=path.with_suffix('.pid'), terminal=path.with_suffix('.result.json'),
                           result=json.dumps(result))


def test_invalid_dispatch_options_never_create_a_job(job):
    for bad in [{'release': '../r1'}, {'job_id': 'wrong'}, {'observation_timeout': float('nan')},
                {'observation_timeout': 10 ** 400},
                {'observation_timeout': -1}, {'resume_only': 1}]:
        with pytest.raises(ValueError):
            job.dispatch(**bad)
    assert not job.path.exists()


@pytest.mark.parametrize('fault', ['platform', 'data_root', 'missing_config'])
def test_host_migration_cannot_release_a_pending_reader_reservation(job, monkeypatch, fault):
    if fault == 'platform':
        monkeypatch.setattr(job.module, 'PLATFORM', 'win32')
    elif fault == 'missing_config':
        job.config.data_dir = None
    else:
        job.config.data_dir /= 'different'
    fresh = job.dispatch()
    assert fresh['status'] == 'unavailable' and not fresh['billing_unknown']
    resumed = job.resume()
    assert resumed['status'] == 'awaiting_result' and not resumed['live_verified']
    assert resumed['llm_requests'] == (2 if job.reading else 0) and resumed['billing_unknown'] == job.reading


@pytest.mark.parametrize('fault', ['release', 'directory', 'stdout', 'stderr', 'write', 'readback'])
def test_prelaunch_io_failure_does_not_consume_budget_or_launch(job, monkeypatch, fault):
    path = job.path
    if fault == 'directory':
        path.parent.parent.mkdir(parents=True)
        path.parent.touch()
    if fault in ('stdout', 'stderr'):
        (path.parent / f'{path.stem}.{fault}.log').mkdir(parents=True)
    if fault == 'write':
        def fail_write(*args):
            raise PermissionError
        monkeypatch.setattr(job.module, '_write_input', fail_write)
    if fault == 'readback':
        monkeypatch.setattr(job.module, '_write_input', lambda p, _: p.write_bytes(b'truncated'))
    result = job.dispatch(release='missing' if fault == 'release' else 'r1')
    assert result['stage'] == 'local_job_validation' and result['status'] == 'failed'
    assert not result['billing_unknown'] and not result['llm_requests']
    assert path.exists() == (fault == 'readback')


def test_losing_the_input_creation_race_only_observes_the_winning_job(job, monkeypatch):
    write = job.module._write_input

    def competing_writer(path, raw):
        # The winner used another JSON serializer, but submitted the same input.
        path.write_text(json.dumps(json.loads(raw), indent=2), encoding='utf8')
        write(path, raw)

    monkeypatch.setattr(job.module, '_write_input', competing_writer)
    assert job.dispatch()['error_type'] == 'ObservationPending'
    saved = job.path.read_bytes()
    for data in (b'partial', b'\xff', b'{}'):
        job.path.write_bytes(data)
        assert job.resume()['status'] == 'awaiting_result'
        assert job.path.read_bytes() == data
    job.path.write_bytes(saved)
    job.terminal.write_text(job.result, encoding='utf8')
    assert job.resume()['status'] == 'completed'


@pytest.mark.parametrize('fault', ['reject', 'broken_wait', 'exit', 'bad_result', 'completed'])
def test_worker_exit_never_restarts_or_accepts_a_partial_result(job, monkeypatch, fault):
    streams = []

    def start(_command, **kwargs):
        streams.extend((kwargs['stdout'], kwargs['stderr']))
        if fault == 'reject':
            raise OSError('launch unavailable')

        def wait(timeout):
            if fault == 'broken_wait':
                raise OSError('wait interrupted')
            if fault in ('bad_result', 'completed'):
                job.terminal.write_text(job.result if fault == 'completed' else '{', encoding='utf8')
            return 0

        return SimpleNamespace(wait=wait)

    monkeypatch.setattr(job.module, 'Popen', start)
    result = job.dispatch()
    assert len(streams) == 2 and all(s.closed for s in streams)
    assert job.path.is_file()
    if fault == 'completed':
        assert result['status'] == 'completed' and result['llm_requests'] == int(job.reading)
    else:
        assert result['status'] == ('awaiting_result' if fault == 'broken_wait' else 'failed')
        assert result['billing_unknown'] == job.reading
        assert result['terminal_observed'] == (fault in ('exit', 'bad_result'))
    assert job.resume()['status'] == ('completed' if fault == 'completed' else (
        'failed' if fault == 'bad_result' and not job.reading else 'awaiting_result'))
    assert len(streams) == 2


def test_damaged_process_handle_never_concludes_worker_exited(job, monkeypatch):
    monkeypatch.setattr(job.module, 'Popen', lambda *a, **kw: SimpleNamespace(wait=lambda **kw: 0))
    job.dispatch()
    monkeypatch.setattr(job.module, '_proc_cmdline', lambda _: pytest.fail('invalid PID observed'))
    for invalid in [b'?', b'\xff', b'0', b'1' * 5000]:
        job.pid.write_bytes(invalid)
        pending = job.resume()
        assert pending['status'] == 'awaiting_result' and 'Invalid' in pending['error_type']


@pytest.mark.parametrize('when', ['pid_missing', 'process_exited'])
def test_result_published_during_liveness_check_wins_without_redispatch(job, monkeypatch, when):
    monkeypatch.setattr(job.module, 'Popen', lambda *a, **kw: SimpleNamespace(wait=lambda **kw: 0))
    job.dispatch()
    monkeypatch.setattr(job.module, 'Popen', lambda *a, **kw: pytest.fail('already started'))
    original = Path.read_text

    def observe(path, *a, **kw):
        if path == job.pid:
            job.terminal.write_text(job.result, encoding='utf8')
            if when == 'process_exited':
                return '42'
        return original(path, *a, **kw)

    monkeypatch.setattr(Path, 'read_text', observe)
    monkeypatch.setattr(job.module, '_proc_cmdline', lambda _: b'')
    assert job.resume()['status'] == 'completed'


def test_rejected_log_permissions_do_not_leak_an_open_descriptor(tmp_path, monkeypatch):
    fake_os = SimpleNamespace(**vars(local_reader.os))
    closed = []

    def deny(_path, _mode):
        raise PermissionError('mode denied')

    fake_os.open = lambda *_: 42
    fake_os.close = closed.append
    fake_os.chmod = deny
    monkeypatch.setattr(local_reader, 'os', fake_os)
    with pytest.raises(PermissionError):
        local_reader._open_log(tmp_path / 'job.log')
    assert closed == [42]


def test_result_with_missing_malformed_or_replaced_input_cannot_be_reused(job):
    job.path.parent.mkdir(parents=True)
    job.terminal.write_text(job.result, encoding='utf8')
    for body in (None, '{', '{}'):
        if body is not None:
            job.path.write_text(body, encoding='utf8')
        result = job.dispatch()
        assert result['status'] != 'completed' and result['error_type'] in ('ValueError', 'JSONDecodeError')
        assert not {'candidate_ids', 'analysis'}.intersection(result)
        assert result['billing_unknown'] == job.reading


def test_permission_denied_observing_process_is_not_proof_of_exit(job, monkeypatch):
    def unavailable(_pid):
        raise PermissionError('process unavailable')

    monkeypatch.setattr(job.module, 'Popen', lambda *a, **kw: SimpleNamespace(wait=lambda **kw: 0))
    job.dispatch()
    monkeypatch.setattr(job.module, 'Popen', lambda *a, **kw: pytest.fail('already dispatched'))
    job.pid.write_text('42', encoding='ascii')
    monkeypatch.setattr(job.module, '_proc_cmdline', unavailable)
    observed = job.resume()
    assert observed['status'] == 'awaiting_result' and observed['error_type'] == 'PermissionError'
    assert observed['billing_unknown'] == job.reading

    def exited(_pid):
        raise ProcessLookupError

    monkeypatch.setattr(job.module, '_proc_cmdline', exited)
    assert job.resume()['error_type'] == 'OriginalWorkerExitedWithoutResult'


@pytest.mark.parametrize('race', ['missing', 'corrupt', 'completed'])
def test_input_or_terminal_changes_between_initial_check_and_resume(job, monkeypatch, race):
    monkeypatch.setattr(job.module, 'Popen', lambda *a, **kw: SimpleNamespace(wait=lambda **kw: 0))
    job.dispatch()
    monkeypatch.setattr(job.module, 'Popen', lambda *a, **kw: pytest.fail('replaced original'))
    method = 'read_bytes' if job.reading else 'read_text'
    original = getattr(Path, method)

    def read(path, *args, **kwargs):
        if path == job.path:
            if race == 'missing':
                raise FileNotFoundError
            job.terminal.write_text('{' if race == 'corrupt' else job.result, encoding='utf8')
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, method, read)
    result = job.resume()
    if race == 'completed':
        assert result['status'] == 'completed'
    elif race == 'missing':
        assert result['status'] == 'awaiting_result' and result['error_type'] == 'ObservationPending'
    else:
        assert result['status'] != 'completed'
        assert result['llm_requests'] == (2 if job.reading else 0)


def test_partial_download_and_verified_cached_pdf_never_trigger_replacement(server, monkeypatch):
    config, profile, paper, _ = server
    path = config.data_dir / 'public-pdf/2610.90009v2.pdf'
    path.parent.mkdir(parents=True)
    partial = path.with_name(f'{path.name}.{READ}.part')
    partial.write_bytes(b'incomplete')
    monkeypatch.setattr(local_reader, 'urlopen', lambda *a, **kw: pytest.fail('unplanned redownload'))
    monkeypatch.setattr(local_reader, 'Popen', lambda *a, **kw: SimpleNamespace(wait=lambda **kw: 0))
    args = (config, profile, paper)
    assert 'partial' in local_reader.read_local(*args, release='r1', job_id=READ)['detail']
    path.write_bytes(PDF)
    assert local_reader.read_local(*args, release='r1', job_id=READ)['stage'] == 'local_worker'
    assert path.read_bytes() == PDF and partial.read_bytes() == b'incomplete'
