"""Replay candidate scores and persisted server jobs without launching a worker."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from neuroei import local_ranking, local_reader
from neuroei.models import PaperRecord, ProjectProfile
from neuroei.paperflow_adapter import InterestMapping
from neuroei.ranking import hybrid_recall
from neuroei.recommendation_reader import ConfiguredReader


def candidate(number):
    return PaperRecord(paper_id=f'arxiv:2610.{number}', version='v1', title='Maze',
                       published='2026-10-01', sources=['arxiv'], url=f'https://arxiv.org/abs/2610.{number}v1')


def test_no_shared_query_terms_let_semantic_match_decide_the_final_slot():
    papers = [candidate('90001'), candidate('90002')]
    top, rows = hybrid_recall(papers, ['机器人'], [[0, 1], [1, 0]], [[1, 0]], limit=1)
    assert top[0]['paper_id'] == papers[1].paper_id
    assert rows[0]['bm25_rank'] == rows[1]['bm25_rank']
    assert rows[0]['rrf_score'] > rows[1]['rrf_score']
    assert hybrid_recall(papers, ['机器人'], np.eye(2)[::-1], np.array([[1, 0]]), limit=1)[0] == top


@pytest.mark.parametrize('limit', [True, 1.0])
def test_reader_does_not_treat_non_integer_as_permission_to_bill(monkeypatch, limit):
    monkeypatch.setattr('neuroei.ai_backend.selected', lambda: pytest.fail('model backend selected'))
    with pytest.raises(ValueError, match='call cap'):
        ConfiguredReader(None, {'job_id': 'offline'}, {}, max_model_calls=limit)


def test_cached_rank_to_reader_checks_versions_inside_the_selected_evidence(tmp_path, monkeypatch):
    for module in (local_ranking, local_reader):
        monkeypatch.setattr(module, 'ROOT', tmp_path)
        monkeypatch.setattr(module, 'PLATFORM', 'linux')
    config = SimpleNamespace(data_dir=tmp_path / 'data')
    paper = candidate('90002')
    profile = ProjectProfile(project_id='maze', version='p1',
        blocks=[{'document_id': 'doc', 'block_id': 'b', 'text': '迷宫任务', 'revision': '1'}],
        facts=[{'id': 'q1', 'kind': 'question', 'text': '迷宫任务', 'source_blocks': ['b']}])
    mapping = InterestMapping(project_id='maze', profile_version='p1', mapping_version='m1', provenance='fixture',
        topics=[{'topic_id': 'neuroei-maze', 'label': 'Maze', 'fact_ids': ['q1'], 'aliases': ['maze'], 'weight': 1}])
    rank_id, read_id = 'rankjob-' + 'a' * 32, 'job-' + 'b' * 32

    def save(directory, job_id, payload, result):
        directory = config.data_dir / directory
        directory.mkdir(parents=True)
        job = {'job_id': job_id, 'code_revision': 'r1', 'profile': profile.model_dump(), **payload}
        (directory / (job_id + '.json')).write_text(json.dumps(job), encoding='utf8')
        terminal = directory / (job_id + '.result.json')
        terminal.write_text(json.dumps({'job_id': job_id, 'status': 'completed', **result}), encoding='utf8')
        return terminal

    save('workflow-rank-jobs', rank_id, {'papers': [paper.model_dump()], 'mapping': mapping.model_dump()},
         {'profile_version': 'p1', 'mapping_version': 'm1', 'llm_requests': 0,
          'paper_versions': [[paper.paper_id, 'v1']], 'candidate_ids': [paper.paper_id]})
    ranked = local_ranking.rank_local(config, profile, [paper], mapping, release='r1', job_id=rank_id,
                                      resume_only=True)
    assert ranked['candidate_ids'] == [paper.paper_id]
    analysis = {'run_id': read_id, 'profile_version': 'p1', 'paper_id': paper.paper_id, 'paper_version': 'v1',
                'evidence': [{'paper_id': paper.paper_id, 'paper_version': 'v1', 'text': 'Maze protocol'}]}
    terminal = save('workflow-jobs', read_id, {'paper': paper.model_dump(), 'budget': 2},
                    {'analysis': analysis, 'llm_requests': 2})

    def resume():
        return local_reader.read_local(config, profile, paper, release='r1', budget=2, job_id=read_id, resume_only=True)

    assert resume()['analysis'] == analysis
    stale = json.loads(terminal.read_text(encoding='utf8'))
    stale['analysis']['evidence'][0]['paper_version'] = 'v2'
    terminal.write_text(json.dumps(stale), encoding='utf8')
    rejected = resume()
    assert rejected['status'] == 'awaiting_result' and 'analysis' not in rejected
    assert rejected['billing_unknown'] and rejected['llm_requests'] == 2
