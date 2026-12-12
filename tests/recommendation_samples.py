"""Fresh dictionaries for each offline recommendation scenario."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def reader_input():
    return json.loads((ROOT / 'tests/fixtures/paper_analysis_input.json').read_text(encoding='utf-8'))


def sample_candidate():
    return json.loads((ROOT / 'examples/discovery/output.json').read_text(encoding='utf-8'))['candidates'][0]


def sample_analysis():
    return json.loads((ROOT / 'tests/fixtures/contracts_v1/AnalysisResult.json').read_text(encoding='utf-8'))


def request():
    return reader_input()['request']


def empty(req):
    return {'schema_version': '1', 'request_id': req['request_id'], 'status': 'completed',
            'candidates': [], 'recommendations': [], 'source_runs': [], 'warnings': [],
            'user_id': req['user_id'], 'decisions': [], 'audit': {}}
