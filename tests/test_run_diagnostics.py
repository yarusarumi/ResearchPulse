"""Offline checks for how historical results are presented to readers."""
from copy import deepcopy

import pytest

from neuroei.run_diagnostics import analysis_assurance, describe_run


def test_finished_run_preserves_source_gaps_and_records_only_explicit_skip_causes():
    run = {'status': 'completed', 'recommendations': list(range(8)),
           'reading_plan': {'items': list(range(6)), 'read_limit': 6},
           'papers': [{'status': 'completed'},
                      {'status': 'unavailable', 'paper_id': 'a', 'reading_skip_reason': '  '},
                      {'status': 'partial', 'skip_reason': ' LLM-Budget '},
                      {'status': 'skipped', 'paper_id': 'c'},
                      {'status': 'unavailable', 'paper_id': 'd'},
                      {'status': 'pending'}],
           'reading_skip_reasons': {'a': 'No Fulltext', 'c': 'abstract'},
           'sources': [], 'source_summary': [{'status': 'failed', 'truncated': True},
                                              {'status': 'partial'}, {'status': 'completed', 'truncated': True}],
           'synthesis': {'evidence_gaps': ['科研综合未完成：检查来源']}}
    before = deepcopy(run)
    result = describe_run(run)
    assert run == before and result['execution_state'] == 'ended'
    assert result['reading_completed_count'] == 1 and result['coverage_incomplete']
    assert result['reading_skips'] == {'fulltext_unavailable': 1, 'model_budget': 1, 'abstract_only': 1,
                                       'not_recorded': 1, 'read_limit': 2}
    issues = {row['code']: row for row in result['issues']}
    assert issues['source_failed']['severity'] == 'error' and issues['source_failed']['label'].startswith('1 ')
    assert issues['source_truncated']['label'].startswith('2 ')
    assert issues['synthesis_unavailable']['severity'] == 'error'
    assert issues['model_budget_insufficient']['severity'] == 'warning'
    assert issues['reading_unavailable']['severity'] == 'warning'
    assert issues['reading_skip_reason_not_recorded']['severity'] == 'info'
    assert 'None' not in issues['read_limit_planned']['label']


@pytest.mark.parametrize('synthesis', [None, {'status': 'failed'}, {'error': 'offline'}])
def test_legacy_aggregate_does_not_lose_known_counts_or_infer_an_unrecorded_limit(synthesis):
    result = describe_run({'status': 'canceled', 'synthesis': synthesis, 'recommended_count': 5,
                           'reading_completed_count': 2, 'reading_plan': {'items': ['a', 'b']}})
    assert result['execution_state'] == 'cancelled'
    assert result['reading_completed_count'] == 2 and result['coverage_incomplete'] is None
    assert result['reading_skips'] == {'read_limit': 3}
    issues = {row['code']: row['label'] for row in result['issues']}
    assert 'synthesis_unavailable' in issues
    assert 'None' not in issues['read_limit_planned']
    assert '完成数与跳过原因未知' not in issues['reading_status_not_recorded']


def test_partial_record_distinguishes_failure_from_configured_limits_and_missing_evidence():
    result = describe_run({'papers': [{'status': 'failed'}, {'status': 'skipped', 'skip_reason': 'planned-limit'},
                                     {'status': 'abstract_only'}, {'status': 'pending'}]})
    assert result['reading_skips'] == {'read_limit': 1, 'not_recorded': 2}
    assert {issue['code'] for issue in result['issues']} == {
        'read_limit_planned', 'reading_unavailable', 'reading_skip_reason_not_recorded'}
    assert analysis_assurance({'status': 'completed', 'accepted_claims': None})['level'] == 'unknown'
    old = analysis_assurance({'selected_blocks': 2, 'available_blocks': 10, 'accepted_claims': ['one'],
                              'rejected_claims': ['two', 'three'], 'degraded_output': True})
    assert old['accepted_count'] == 1 and old['rejected_count'] == 2 and old['degraded']
    assert old['numeric_audit'] == 'literal_presence_only' and old['independent_numeric_review'] == 'not_recorded'
