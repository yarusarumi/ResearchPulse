"""Offline checks for proposed experiments and visual evidence from PDF pages."""
import json
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from neuroei import visual_review as visual
from neuroei.experiment_design import proposal_issues, render_design

DESIGN = {'primary_metric': '成功率', 'improvement_direction': 'higher_is_better',
          'minimum_effect': '0.1', 'pairing_unit': '训练种子', 'uncertainty_method': '按训练种子重采样',
          'comparison_regime': 'equal_training_updates', 'primary_control': '已有示范'}


def proposal(text='', **design):
    return {'category': 'experiment_proposal', 'text': text, 'experiment_design': {**DESIGN, **design}}


@pytest.mark.parametrize(('text', 'design', 'reason'), [
    ('与随机示范比较', {}, '不一致'),
    ('', {'primary_control': '冻结编码器', 'secondary_controls': ['冻结编码器']}, '重复'),
    ('', {'primary_control': '已有示范与随机示范'}, '多种对照'),
    ('', {'primary_control': None}, '缺少 primary_control'),
    ('', {'primary_metric': '1-LRC'}, '1-LRC'),
    ('', {'primary_metric': 'LRC', 'improvement_direction': 'lower_is_better'}, 'LRC'),
    ('相同训练步数', {'comparison_regime': 'equal_compute_budget'}, '计算预算'),
    ('两组置信区间重叠则判定失败。', {}, '重叠'),
    ('', {'uncertainty_method': '对每个 episode 重采样'}, '抽样层级'),
    ('', {'minimum_effect': '-0.2'}, '最小实际差异'),
])
def test_rejects_misleading_proposals_before_reporting_or_weekly_reuse(text, design, reason):
    assert any(reason in issue for issue in proposal_issues(proposal(text, **design)))


def test_main_control_not_confused_with_secondary_or_negated_comparison():
    item = proposal('主比较使用已有示范，次要对照为随机示范。不能用区间重叠判定失败。',
                    secondary_controls=['随机示范'], uncertainty_method='按训练种子分层，然后对 episode 抽样')
    assert not proposal_issues(item)
    assert not proposal_issues(proposal('主对照为已有示范，不使用随机示范。'))
    assert not proposal_issues(proposal('固定硬件下墙钟时间一致', comparison_regime='equal_compute_budget'))
    assert '未执行' in render_design(item['experiment_design'])


@pytest.mark.parametrize(('interval', 'verdict'), [
    ({'low': '-0.4', 'high': '-0.2'}, '支持改善'),
    ('[-0.3, 0.1]', '证据不足'),
    ([-0.07, -0.01], '不支持达到该实际收益'),
    ([0.15, 0.17], '证据提示可能退化'),
    ([-0.4, float('nan')], '证据不足'),
    ([float('-inf'), -0.3], '证据不足'),
    (None, '证据不足'),
])
def test_loss_verdict_reverses_direction_and_ignores_incomplete_intervals(interval, verdict):
    design = {**DESIGN, 'primary_metric': '1-LRC', 'improvement_direction': 'lower_is_better',
              'difference_interval': interval}
    assert not proposal_issues(proposal(**design))
    assert f'- 判定：{verdict}' in render_design(design)


def region(i, caption, label='table'):
    return {'evidence_id': f'e{i}', 'paper_id': 'p', 'paper_version': 'v1', 'document_id': 'doc',
            'block_id': f'b{i}', 'page_no': i, 'bbox': {'l': 10, 'r': 21, 't': 40, 'b': 11},
            'label': label, 'caption': caption}


@pytest.mark.parametrize(('question', 'caption', 'label'), [
    ('请核对Table 9中的测试条件', 'Table 9. Ablations', 'table'),
    ('表1中怎么定义指标？', 'Table 1: Results', 'table'),
    ('请解释 Eq. (9) 的假设', 'loss expression (9)', 'formula'),
    ('请检查第9页', '', 'scan_page'),
])
def test_explicit_pdf_reference_wins_even_at_the_end_of_a_long_paper(question, caption, label):
    earlier = [region(i, 'Table 1.2: Other') for i in range(1, 6)]
    target = region(9, caption, label)
    chosen = visual.choose_pdf_regions([*earlier, target, target], [{'description': question}], selected=earlier)
    assert len(chosen) == 3 and chosen[0] == target and chosen.count(target) == 1


def test_scan_without_ocr_samples_across_the_document():
    pages = [region(i, '', 'scan_page') for i in range(1, 20)]
    selected = visual.choose_pdf_regions(pages, [{'description': '方法和结论'}])
    assert [r['page_no'] for r in selected] == [1, 10, 19]


def test_missing_crop_never_shifts_subsequent_image_evidence_or_accepts_unknown_question():
    rows = [region(i, f'Table {i}') for i in (1, 2, 3)]
    questions = [{'id': 'q1', 'description': '检查表格'}]

    def render(path, page, bbox):
        if page == 1:
            raise ValueError('Unavailable')
        return bytes([page])

    def respond(prompt, schema, system, *, images):
        assert images == (b'\x02', b'\x03')
        assert [r['region'] for r in json.loads(prompt)['regions_in_image_order']] == [2, 3]
        return schema(regions=[
            {'region': 2, 'cells': [], 'legend': [], 'gaps': [], 'observations': [
                {'question_id': 'unknown', 'text': 'other'}, {'question_id': 'q1', 'text': '基线标记'}]},
            {'region': 3, 'cells': [{'row': 'A', 'column': 'Score', 'value': ' '}],
             'legend': [], 'gaps': ['数字不可辨认']}])

    client = SimpleNamespace(backend='sol-high', remaining=lambda: 1, structured=respond)
    reports = visual.review_pdf_regions('paper.pdf', rows, questions, client, render=render)
    assert reports[0]['status'] == 'unavailable'
    assert reports[1]['status'] == 'needs_human_verification'
    assert reports[1]['details']['observations'] == [{'question_id': 'q1', 'text': '基线标记'}]
    assert reports[2]['status'] == 'unavailable'
    assert reports[2]['details']['gaps'] == ['数字不可辨认']
    client.remaining = lambda: 0
    assert visual.review_pdf_regions('paper.pdf', rows, questions, client, render=render) == []


def test_no_page_zero_or_invalid_crop_and_never_replace_table_text():
    row = region(1, 'Baseline')
    row.update(text='Table 1. Incomplete', quality={'status': 'needs_visual_review'})
    assert visual.suspicious_ocr(row['text'])

    def render(path, page, box):
        assert page == 1 and box == row['bbox']
        return b'crop'

    def review(image, text):
        assert image == b'crop' and text == row['text']
        return {'cells': [{'row': 'condition', 'column': 'score', 'value': '4'}], 'gaps': [], 'legend': []}

    candidates = [{**row, 'provenance': [{'page_no': n, 'bbox': row['bbox']}]} for n in (-1, 0, 1)]
    report, = visual.review_pdf_tables('a.pdf', candidates, review, render=render)
    assert report['status'] == 'needs_human_verification' and report['page_no'] == 1
    assert row['text'] == 'Table 1. Incomplete' and visual.inspect_region(lambda *_: {}, b'', '') == {'status': 'unavailable'}


def test_bad_pdf_box_does_not_block_valid_crops_and_top_origin_is_converted(monkeypatch):
    def render(*, crop, scale):
        assert crop == (7, 57, 76, 8) and scale == 2.5
        bitmap = SimpleNamespace(save=lambda stream, format: stream.write(b'crop'))
        return SimpleNamespace(to_pil=lambda: bitmap, close=lambda: None)

    page = SimpleNamespace(get_size=lambda: (100, 100), get_rotation=lambda: 0, render=render, close=lambda: None)
    monkeypatch.setitem(sys.modules, 'pypdfium2',
                        SimpleNamespace(PdfDocument=lambda _: nullcontext([page, page, page])))
    rows = [region(i, 'Example') for i in range(1, 4)]
    rows[0]['bbox'].pop('t')
    rows[1]['bbox']['coord_origin'] = 'TOPLEFT'
    rows[2]['bbox']['coord_origin'] = 'unknown'

    def assess(prompt, schema, instruction, *, images):
        assert images == (b'crop',) and json.loads(prompt)['regions_in_image_order'][0]['region'] == 2
        return schema(regions=[{'region': 2, 'cells': [], 'legend': ['control'], 'gaps': []}])

    client = SimpleNamespace(backend='sol-high', remaining=lambda: 1, structured=assess)
    results = visual.review_pdf_regions('a.pdf', rows, [], client)
    assert [r['status'] for r in results] == ['unavailable', 'needs_human_verification', 'unavailable']


def test_malformed_saved_proposal_cannot_abort_weekly_reuse():
    assert proposal_issues({**proposal(), 'experiment_scope': 'unstructured'})
    assert proposal_issues({**proposal(), 'text': None})
    assert proposal_issues({**proposal(), 'experiment_design': {}})
    assert not proposal_issues({'category': 'conditional_result'})
    with pytest.raises(ValueError, match='实验设计无效'):
        render_design({**DESIGN, 'minimum_effect': '−0.4'})


@pytest.mark.parametrize(('question', 'target'), [
    ('图1的实验', 'Figure 1'), ('补充图1', 'Supplementary Figure 1'),
    ('表1 的总计', 'Table 1'), ('表 S1 的总计', 'Supplementary Table 1'),
])
def test_main_and_supplementary_crops_are_distinct(question, target):
    label = 'figure' if 'Figure' in target else 'table'
    other = target.removeprefix('Supplementary ') if target.startswith('Supplementary') else 'Supplementary ' + target
    earlier = [region(i, other, label) for i in range(1, 5)]
    row = region(9, target, label)
    assert visual.choose_pdf_regions([*earlier, row], [{'description': question}], selected=earlier)[0] == row


@pytest.mark.parametrize('case', ['valid', 'failed', 'missing_item', 'extra_turn', 'empty', 'exit'])
def test_visual_replay_uses_only_one_completed_response(monkeypatch, case):
    reviewer = visual.CodexVisionReviewer('offline', {}, 'fixture', 'high')
    monkeypatch.setattr(visual, 'prepared_image', lambda data: b'crop')
    item = {'type': 'agent_message', 'text': json.dumps({'legend': ['base'], 'cells': [], 'gaps': []})}
    done = {'type': 'turn.completed'}
    events = [{'type': 'item.completed', 'item': item}, done]
    if case == 'missing_item':
        events[0].pop('item')
    elif case == 'empty':
        events.pop(0)
    elif case in ('failed', 'extra_turn'):
        events.append(done if case == 'extra_turn' else {'type': 'turn.failed'})

    def respond(cmd, **kwargs):
        assert cmd[0] == 'offline' and cmd[cmd.index('--model') + 1] == 'fixture'
        assert b'unverified_ocr' in kwargs['input'] and kwargs['input'].count(b'X') == 1800
        assert not kwargs['env'] and reviewer.policy.endswith('fixture:high')
        return SimpleNamespace(returncode=int(case == 'exit'), stdout=b'\n'.join(json.dumps(e).encode() for e in events))

    monkeypatch.setattr(visual.subprocess, 'run', respond)
    report = visual.inspect_region(reviewer, b'png', 'X' * 2000)
    if case == 'valid':
        assert report['status'] == 'needs_human_verification' and report['details']['legend'] == ['base']
    else:
        assert report == {'status': 'unavailable'}


@pytest.mark.parametrize('failure', ['render', 'model', 'duplicate_region', 'unknown_region'])
def test_unusable_visual_replies_do_not_create_citable_details(failure):
    row = region(2, 'Table 1')
    calls = []

    def render(*args):
        if failure == 'render':
            raise OSError('no region')
        return b'crop'

    def respond(prompt, schema, instruction, *, images):
        calls.append(images)
        if failure == 'model':
            raise ValueError('missing')
        ids = [1, 1] if failure == 'duplicate_region' else [2]
        return schema(regions=[{'region': i, 'cells': [], 'legend': ['A'], 'gaps': []} for i in ids])

    client = SimpleNamespace(backend='sol-high', remaining=lambda: 1, structured=respond)
    report, = visual.review_pdf_regions('a.pdf', [row], [], client, render=render)
    assert report['status'] == 'unavailable' and 'details' not in report
    assert calls == ([] if failure == 'render' else [(b'crop',)])


def test_repeated_ocr_table_does_not_exhaust_review_budget_or_replace_other_pages():
    rows = []
    for i in (1, 1, 2, 3):
        row = region(i, 'OCR')
        row.update(text='A | B | C\n 1 | 2', quality={'status': 'needs_visual_review'},
                   provenance=[{'page_no': i, 'bbox': row['bbox']}])
        rows.append(row)
    assert visual.suspicious_ocr(rows[0]['text']) and visual.suspicious_ocr(' ')
    labels = []

    def render(path, page, box):
        labels.append(page)
        if page == 2:
            raise ValueError('damaged page')
        return b'rendered'

    def review(*_):
        return {'cells': [], 'legend': ['A'], 'gaps': []}

    assert not visual.review_pdf_tables('notes.html', rows, review, render=render)
    candidates = [dict(rows[0], label='paragraph'), dict(rows[0], provenance=[]), *rows]
    reports = visual.review_pdf_tables('a.pdf', candidates, review, render=render)
    assert labels == [1, 2]
    assert [(r['evidence_id'], r['status']) for r in reports] == [
        ('e1', 'needs_human_verification'), ('e2', 'unavailable')]


def test_visual_runner_uses_only_the_selected_login_and_excludes_api_keys(monkeypatch):
    from neuroei import ai_backend, codex_model_client, daily_scope_backend

    configure = visual.CodexVisionReviewer.configured
    monkeypatch.setattr(ai_backend, 'selected', lambda: 'astra-high')
    monkeypatch.setattr(ai_backend, 'runner', lambda: 'fixture')
    monkeypatch.setattr(daily_scope_backend, 'runner_environment', lambda: {'PATH': 'local'})
    monkeypatch.setattr(codex_model_client, 'codex_login_ready', lambda _: False)
    assert configure() is None
    monkeypatch.setattr(codex_model_client, 'codex_login_ready', lambda exe: exe == 'fixture')
    selected = configure()
    assert (selected.model, selected.effort) == codex_model_client.CODEX_BACKENDS['astra-high']
    assert selected.environment == {'PATH': 'local'}
    monkeypatch.setattr(ai_backend, 'selected', lambda: 'flash')
    monkeypatch.setattr(visual.shutil, 'which', lambda _: None)
    assert configure() is None
    monkeypatch.setattr(visual.shutil, 'which', lambda _: 'offline')
    monkeypatch.setenv('OPENAI_API_KEY', 'never-forward')
    replies = iter([None, b'Not logged in', b'Logged in using ChatGPT'])

    def status(cmd, **opts):
        assert cmd == ['offline', 'login', 'status'] and 'OPENAI_API_KEY' not in opts['env']
        output = next(replies)
        if output is None:
            raise OSError
        return SimpleNamespace(returncode=0, stdout=b'', stderr=output)

    monkeypatch.setattr(visual.subprocess, 'run', status)
    assert configure() is None
    assert configure() is None
    assert configure().executable == 'offline'
