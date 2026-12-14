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
