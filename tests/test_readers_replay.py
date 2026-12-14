"""Synthetic publisher responses through located evidence, claim checks and supplement reuse."""
from contextlib import closing
from io import BytesIO
from zipfile import ZipFile

import httpx
import pytest
from model_samples import replay_client
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from neuroei.evidence_audit import audit_analysis
from neuroei.evidence_selection import select_evidence
from neuroei.grounded import GroundedAnalysis, analyze_grounded
from neuroei.html_reader import fetch_arxiv_html
from neuroei.models import EvidenceRecord, PaperRecord, ProjectProfile
from neuroei.pmc_reader import fetch_pmc_xml
from neuroei.store import Store
from neuroei.supplement_materials import acquire_supplement_text
from neuroei.synthesis import synthesize
from neuroei.table_quality import table_quality


def test_html_table_to_audited_synthesis(tmp_path):
    paper = PaperRecord(paper_id='arxiv:2610.90001', version='v2', title='Offline maze',
                        published='2026-10-01', sources=['arxiv'], url='https://arxiv.org/abs/2610.90001v2')
    quote = 'One training seed; bootstrap standard errors over tasks.'
    html = (f'<h2>Results</h2><figure class="ltx_table" id="T1">Table 1: {quote}'
            '<table><tr><th>Task</th><th>Score</th></tr><tr><td>Maze</td><td>7</td></tr></table></figure>'
            '<h2>References</h2>' + ''.join(f'<div class="ltx_para" id="r{i}">Other maze</div>' for i in range(9)))
    source = fetch_arxiv_html(paper, httpx.MockTransport(
        lambda req: httpx.Response(200, text=html, headers={'content-type': 'text/html'})))
    records = [EvidenceRecord.model_validate(e) for e in source['evidence']]
    selected, _ = select_evidence(records, 'maze', source['section_context'])
    table, = selected
    assert table.page is None and table.section == '#T1' and table.file.endswith('2610.90001v2')
    question = '迷宫实验中的重复次数如何定义？'
    profile = ProjectProfile(project_id='maze', version='v1',
                             facts=[{'id': 'q1', 'kind': 'question', 'text': question, 'source_blocks': ['b']}],
                             blocks=[{'document_id': 'note', 'block_id': 'b', 'text': question, 'revision': 'v1'}])

    class GroundingReplay:
        def structured(self, prompt, schema, role):
            assert quote in prompt
            if schema is GroundedAnalysis:
                claim = {'kind': 'paper_fact', 'text': '迷宫实验仅用一个训练种子。', 'question_ids': ['q1'],
                             'evidence_ids': [table.evidence_id], 'limitation': '只限该任务'}
                support = {'evidence_id': table.evidence_id, 'role': 'condition', 'quote': quote}
                return schema(items=[{'claim': claim, 'supports': [support]}])
            return schema(verdicts=[{'claim_index': 0, 'support': 'supported', 'reason': 'fixture'}])

    analysis = analyze_grounded(GroundingReplay(), profile, paper, selected, question)
    analysis['run_id'] = 'read'
    assert audit_analysis(analysis, profile, paper)['accepted_claim_count'] == 1

    def response(system, payload):
        context, = payload['claims']['read#claim-0']['source_context']
        assert context['scope']['single_training_seed'] and context['scope']['bootstrap_over_tasks']
        return {'insights': [{'category': 'open_question', 'text': text, 'question_ids': ['q1'],
                                  'conditions_and_limits': '限于迷宫任务', 'claim_refs': ['read#claim-0']}
                             for text in ('能否复现迷宫结果？', '论文使用3个训练种子报告结果。')], 'evidence_gaps': []}

    with closing(Store(tmp_path)) as store, closing(replay_client(store, response, calls=1)) as client:
        summary = synthesize(client, profile, [{'paper': paper, 'analysis': analysis}], 'daily')
    assert [i['text'] for i in summary['insights']] == ['能否复现迷宫结果？']
    assert table.evidence_id in summary['excluded_insights'][0]['reason']

    # The saved verifier's positive verdict must not override a newly identified table defect.
    damaged = table.text.replace('| 7', '| 7 | 8')
    flags = table_quality(damaged)['quality_flags']
    assert 'table_column_counts_inconsistent' in flags
    analysis['evidence'][0].update(text=damaged, quality_flags=flags)
    assert audit_analysis(analysis, profile, paper)['accepted_claim_count'] == 0


def supplement_zip():
    writer = PdfWriter()
    writer.add_blank_page(width=300, height=300)
    page = writer.add_blank_page(width=300, height=300)
    stream = DecodedStreamObject()
    stream.set_data(b'BT /F1 10 Tf 10 250 Td (Maze test protocol.) Tj ET')
    page[NameObject('/Contents')] = stream
    font = DictionaryObject({NameObject('/Subtype'): NameObject('/Type1'),
                             NameObject('/BaseFont'): NameObject('/Helvetica')})
    page['/Resources'][NameObject('/Font')] = DictionaryObject({NameObject('/F1'): font})
    pdf, archive = BytesIO(), BytesIO()
    writer.write(pdf)
    with ZipFile(archive, 'w') as files:
        for name in ('protocol.pdf', 'review.pdf', 'extra.pdf'):
            files.writestr(name, pdf.getvalue())
    return archive.getvalue()


def test_pmc_identity_and_only_declared_scientific_supplements_are_reused(tmp_path):
    paper = PaperRecord(paper_id='pubmed:123', version='indexed', title='Maze', doi='10.1234/maze',
                        published='2026-10-01', sources=['pubmed'], url='https://pubmed.ncbi.nlm.nih.gov/123/')
    xml = f"""<article><front><article-meta>
        <article-id pub-id-type="pmc">PMC456</article-id><article-id pub-id-type="pmid">123</article-id>
        <article-id pub-id-type="doi">{paper.doi}</article-id>
        <permissions><license>CC BY</license></permissions></article-meta></front>
        <body><sec><title>Methods</title><p id="m">We tested a <italic>maze</italic>.</p></sec>
        <supplementary-material href="protocol.pdf"><label>Protocol</label></supplementary-material>
        <supplementary-material href="review.pdf"><caption><p>Peer review</p></caption></supplementary-material>
        </body></article>"""
    downloads = []

    def serve(req):
        if req.url.path.endswith('/search'):
            entry = {'pmid': '123', 'pmcid': 'PMC456', 'doi': paper.doi, 'isOpenAccess': 'Y', 'source': 'MED'}
            return httpx.Response(200, json={'resultList': {'result': [entry]}})
        if req.url.path.endswith('/PMC456/fullTextXML'):
            return httpx.Response(200, text=xml, headers={'content-type': 'application/xml'})
        assert req.url.path.endswith('/PMC456/supplementaryFiles')
        downloads.append(req.url)
        return httpx.Response(200, content=supplement_zip())

    network = httpx.MockTransport(serve)
    source = fetch_pmc_xml(paper, network)
    paragraph, = source['evidence']
    assert paragraph['section'] == 'Methods #m' and paragraph['text'] == 'We tested a maze.'
    first = acquire_supplement_text(source, tmp_path, transport=network)
    assert {f['name']: f['status'] for f in first['files']} == {
        'protocol.pdf': 'parsed_text', 'review.pdf': 'excluded_peer_review', 'extra.pdf': 'not_parsed_undeclared'}
    block, = first['evidence']
    assert block['page'] == 2 and block['text'] == 'Maze test protocol.'
    again = acquire_supplement_text(source, tmp_path, transport=network)
    assert again['reused_existing_snapshot'] and again['evidence'] == [block]
    xml = xml.replace(paper.doi, '10.1234/other')
    with pytest.raises(ValueError, match='XML DOI'):
        fetch_pmc_xml(paper, network)
    assert len(downloads) == 1
