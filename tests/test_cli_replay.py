"""Check the local CLI against a fixed history without dispatching a worker."""
import json
from contextlib import closing

import pytest

from neuroei import cli, operations
from neuroei.config import Config
from neuroei.store import Store


def test_trial_calendar_and_interrupted_workflow(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv('NEUROEI_DATA_DIR', str(tmp_path))
    monkeypatch.setattr(operations, 'now', lambda: '2025-11-02T00:05:00+08:00')
    monkeypatch.setattr(operations, 'run_daily', lambda *a, **kw: pytest.fail('Unexpected dispatch'))
    with closing(Store(tmp_path)) as store:
        for run_id, day, state in [('late', '01', 'completed'), ('current', '02', 'partial'),
                                   ('stalled', '02', 'interrupted')]:
            record = {'project_id': 'local', 'profile_version': '1', 'report_id': 'r-' + run_id}
            store.put('workflow', run_id, {**record, 'slot': run_id, 'run_id': run_id, 'status': state,
                                           'started_at': '2025-11-01T15:58:00Z', 'ended_at': '2025-11-01T16:01:00Z',
                                           'date': '2025-11-' + day})
            if state != 'interrupted':
                store.put('report', record['report_id'], {**record, 'workflow_id': run_id, 'kind': 'workflow-daily'})

    def command(action, *args):
        cli.run(cli.parser().parse_args([action, '--project', 'local', *args]), Config())

    command('trial-status', '--since', '2025-11-01', '--until', '2025-11-03')
    calendar = json.loads(capsys.readouterr().out)
    assert calendar['observed_until'] == '2025-11-02' and calendar['missing_dates'] == ['2025-11-01']
    assert calendar['days']['2025-11-02']['workflows'] == ['current']
    assert calendar['excluded_runs'] == [{'workflow_id': 'late', 'reason': 'backfill_or_future_date'}]
    with pytest.raises(ValueError, match='needs inspection'):
        command('controlled-run', '--date', '2025-11-02', '--reader-release', 'offline')
    result = json.loads(capsys.readouterr().out)
    assert result['workflow_id'] == 'stalled' and result['status'] == 'requires_attention'
