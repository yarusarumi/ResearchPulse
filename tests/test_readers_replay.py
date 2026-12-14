"""Synthetic publisher responses through located evidence, claim checks and supplement reuse."""
from contextlib import closing
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile, ZipInfo

import httpx
import pytest
from model_samples import replay_client
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from neuroei import pmc_reader, pmc_supplements, supplement_pdf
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


@pytest.fixture
def journal():
    paper = PaperRecord(paper_id='doi:10.1234/maze', version='v1', title='Maze', published='2026-10-01',
                        sources=['crossref'], url='https://doi.org/10.1234/maze')
    record = {'pmid': '123', 'pmcid': 'PMC456', 'doi': '10.1234/maze', 'isOpenAccess': 'Y'}
    xml = """<article xmlns:xlink="http://www.w3.org/1999/xlink"><front><article-meta>
        <article-id pub-id-type="pmcaid">456</article-id><article-id pub-id-type="pmid">123</article-id>
        <article-id pub-id-type="doi">10.1234/maze</article-id>
        <permissions><license>CC BY <ext-link xlink:href="https://example.org/license"/></license></permissions>
        </article-meta></front><body><sec><title>Method</title>
        <p>Model <inline-formula>x</inline-formula><fig>caption</fig> tested.</p>
        <p><fig>omitted</fig></p></sec>
        <supplementary-material><label>Protocol</label><media xlink:href="protocol.pdf"/>
        <media xlink:href="protocol.pdf"/></supplementary-material></body></article>"""
    return paper, record, xml


def fetch_journal(journal, *, records=None, status=200, mime='application/xml', headers=None):
    paper, record, xml = journal

    def serve(req):
        if req.url.path.endswith('/search'):
            assert req.url.params['query'] == ('EXT_ID:123 AND SRC:MED' if paper.paper_id.startswith('pubmed:')
                                               else 'DOI:"10.1234/maze"')
            return httpx.Response(200, json={'resultList': {'result': [record] if records is None else records}})
        assert req.url.path.endswith('/PMC456/fullTextXML')
        return httpx.Response(status, text=xml, headers={'content-type': mime, **(headers or {})})

    return fetch_pmc_xml(paper, httpx.MockTransport(serve))


def test_changed_declaration_cannot_reuse_prior_supplement_as_scientific_evidence(journal, tmp_path):
    paper, record, xml = journal
    source = fetch_journal(journal)
    item, = source['evidence']
    assert item['section'] == 'Method body paragraph 1'
    assert item['text'] == 'Model [equation not transcribed] tested.'
    assert item['quality_flags'] == ['equation_not_transcribed']
    assert source['provenance']['license']['url'] == 'https://example.org/license'
    assert len(source['supplementary_materials']) == 1
    transport = httpx.MockTransport(lambda req: httpx.Response(200, content=supplement_zip()))
    first = acquire_supplement_text(source, tmp_path, transport=transport)
    assert first['evidence']
    modified = fetch_journal((paper, record, xml.replace('Protocol', 'Peer review')))
    second = acquire_supplement_text(modified, tmp_path, transport=transport)
    assert not second['evidence'] and not second['reused_existing_snapshot']
    assert second['archive_file'] != first['archive_file']


@pytest.mark.parametrize(('identity', 'doi'), [
    ('doi:10.1/short', None), ('doi:10.1234/bad"quote', None),
    ('arxiv:2301.00123', None), ('pubmed:123', 'bad'), ('doi:10.1234/maze', '10.1234/other')
])
def test_pmc_refuses_unusable_input_before_fetch(journal, identity, doi):
    paper = journal[0].model_copy(update={'paper_id': identity, 'doi': doi})
    with pytest.raises(ValueError, match='identity|DOI'):
        fetch_pmc_xml(paper, httpx.MockTransport(lambda _: pytest.fail('unexpected fetch')))


@pytest.mark.parametrize(('changes', 'error'), [
    ({'pmcid': 'wrong'}, 'No open-access'), ({'isOpenAccess': 'N'}, 'not open access'),
    ({'doi': '10.1234/other'}, 'requested identity'), ({'doi': ['10.1234/maze']}, 'requested identity')
])
def test_pmc_search_identity_failures(journal, changes, error):
    with pytest.raises(ValueError, match=error):
        fetch_journal(journal, records=[None, {**journal[1], **changes}])


@pytest.mark.parametrize(('records', 'reason'), [([], 'No exact'), ({}, 'Invalid Europe'), ('duplicate', 'Ambiguous')])
def test_pmc_no_unique_match_stops_before_jats(journal, records, reason):
    if records == 'duplicate':
        records = [journal[1], {**journal[1], 'pmcid': 'PMC789'}]
    with pytest.raises(ValueError, match=reason):
        fetch_journal(journal, records=records)


@pytest.mark.parametrize(('original', 'replacement', 'message'), [
    ('pmcaid', 'unrelated', 'No PMC identity'), ('>456<', '>abc<', 'Invalid PMC identity'),
    ('>456<', '>457<', 'XML PMC identity'),
    ('<permissions>', '<article-id pub-id-type="pmc">678</article-id><permissions>', 'Conflicting PMC'),
    ('<permissions>', '<article-id pub-id-type="pmid">456</article-id><permissions>', 'Conflicting PMID'),
    ('<permissions>', '<article-id pub-id-type="doi">10.1234/xx</article-id><permissions>', 'Conflicting DOI'),
    ('>123<', '>789<', 'XML PMID'), ('article-meta', 'metadata', 'article-meta'),
    ('permissions', 'other', 'permissions'), ('CC BY', ' ', 'Empty licence'),
    ('body', 'abstract', 'abstract-only'), ('<p>', '<p id="same">', 'Duplicate XML paragraph'),
    ('<p>Model', '<p id="body-p2">Model', 'Generated block id'),
    ('<article xmlns', '<!DOCTYPE article [ ]><article xmlns', 'internal DTD'),
    ('<article xmlns', '<!ENTITY word "word"><article xmlns', 'ENTITY'),
    ('</article>', '', 'Invalid JATS'), ('article', 'page', 'Root element')
])
def test_jats_checks_licenses_identifiers_and_unique_block_anchors(journal, original, replacement, message):
    paper, record, xml = journal
    with pytest.raises(ValueError, match=message):
        fetch_journal((paper, record, xml.replace(original, replacement)))


@pytest.mark.parametrize(('key', 'value', 'message'), [
    ('status', 302, 'redirect'), ('status', 206, 'partial'), ('mime', 'text/html', 'not XML'),
    ('headers', {'content-range': 'bytes 0-100/105'}, 'partial'),
    ('headers', {'content-length': '99999'}, 'length'),
])
def test_pmc_does_not_accept_incomplete_or_incorrectly_typed_xml(journal, key, value, message):
    with pytest.raises(ValueError, match=message):
        fetch_journal(journal, **{key: value})


def test_pmc_uses_pmid_to_crosscheck_search_and_xml_when_doi_unknown(journal, monkeypatch):
    paper, record, xml = journal
    paper = paper.model_copy(update={'paper_id': 'pubmed:123'})
    with pytest.raises(ValueError, match='XML DOI'):
        fetch_journal((paper, record, xml.replace('10.1234/maze', '10.1234/other')))
    with pytest.raises(ValueError, match='XML PMID'):
        fetch_journal((paper, record, xml.replace('>123<', '>124<')))
    with pytest.raises(ValueError, match='requested identity'):
        fetch_journal((paper, record, xml), records=[{**record, 'pmid': '124'}])
    monkeypatch.setattr(pmc_reader, 'MAX_BYTES', 200)
    with pytest.raises(ValueError, match='exceeds'):
        fetch_journal((paper, record, xml))


def zip_members(*names):
    buffer = BytesIO()
    with ZipFile(buffer, 'w') as archive:
        for name in names:
            archive.writestr(name, b'content')
    return buffer.getvalue()


@pytest.mark.parametrize('member', ['../doc.pdf', '/doc.pdf', 'C:/test.pdf', 'folder\\doc.pdf',
                                    'case', 'symlink', 'non-regular', 'duplicate_basename'])
def test_bad_supplement_name_cannot_bind_ambiguous_evidence(member):
    if member in ('symlink', 'non-regular'):
        item = ZipInfo('protocol.pdf')
        item.external_attr = (0o120777 if member == 'symlink' else 0o010666) << 16
        archive = zip_members(item)
    elif member == 'case':
        archive = zip_members('Protocol.pdf', 'protocol.pdf')
    elif member == 'duplicate_basename':
        archive = zip_members('a/protocol.pdf', 'b/protocol.pdf')
    elif member == 'folder\\doc.pdf':
        archive = zip_members('folder/doc.pdf').replace(b'folder/doc.pdf', b'folder\\doc.pdf')
    else:
        archive = zip_members(member)
    with pytest.raises(ValueError):
        pmc_supplements.inspect_supplement_archive(archive, ['protocol.pdf'])


@pytest.mark.parametrize(('key', 'limit'), [('MAX_MEMBERS', 2), ('MEMBER_MAX_BYTES', 6), ('EXPANDED_MAX_BYTES', 10)])
def test_supplement_manifest_has_independent_size_budgets(monkeypatch, key, limit):
    archive = zip_members('files/', 'files/test.pdf', 'files/extra.pdf')
    files = pmc_supplements.inspect_supplement_archive(archive, ['test.pdf'])
    assert [f['declared_in_xml'] for f in files] == [True, False]
    monkeypatch.setattr(pmc_supplements, key, limit)
    with pytest.raises(ValueError, match='exceeds|more than'):
        pmc_supplements.inspect_supplement_archive(archive, ['test.pdf'])


@pytest.mark.parametrize(('field', 'value'), [
    ('service', 'other'), ('pmcid', '456'), ('license', {'text': '  '}), ('doi', '10.0000/foreign'),
    ('url', 'https://example.invalid/PMC456/fullTextXML'), ('paper', None), ('pmid', '567'),
])
def test_pmc_snapshot_identity_checked_before_download(journal, field, value):
    source = fetch_journal(journal)
    if field == 'pmid':
        source['paper']['paper_id'] = 'pubmed:123'
    target = source if field in ('url', 'paper') else source['provenance']
    target[field] = value
    with pytest.raises(ValueError):
        pmc_supplements.fetch_supplement_archive(source, transport=httpx.MockTransport(
            lambda _: pytest.fail('wrong identity reached download')))


@pytest.mark.parametrize(('status', 'data', 'max_bytes', 'reason'), [
    (200, b'wrong', True, 'max_bytes'), (302, b'', 100, 'redirect'), (206, b'PK\x03\x04', 100, 'partial'),
    (200, b'html', 10, 'not a ZIP'), (200, b'body', 1, 'exceeds'), (200, b'PK\x03\x04', 100, 'corrupt'),
])
def test_pmc_supplement_transport_checks(journal, status, data, max_bytes, reason):
    with pytest.raises(ValueError, match=reason):
        pmc_supplements.fetch_supplement_archive(fetch_journal(journal), max_bytes=max_bytes,
            transport=httpx.MockTransport(lambda req: httpx.Response(status, content=data)))


def test_unavailable_supplement_is_not_a_parsing_success(journal, tmp_path):
    result = acquire_supplement_text(fetch_journal(journal), tmp_path,
                                     transport=httpx.MockTransport(lambda req: httpx.Response(404)))
    assert result['status'] == 'unavailable' and not result['files'] and not result['evidence']


def test_corrupt_member_does_not_lose_valid_sibling_and_missing_archive_blocks_cache(journal, tmp_path):
    paper, record, xml = journal
    source = fetch_journal((paper, record, xml.replace(
        '</body>', '<supplementary-material href="other.pdf"/></body>')))
    with ZipFile(BytesIO(supplement_zip())) as bundle:
        pdf = bundle.read('protocol.pdf')
    stream = BytesIO()
    with ZipFile(stream, 'w') as archive:
        archive.writestr('other.pdf', b'malformed')
        archive.writestr('protocol.pdf', pdf)
    bad_crc = stream.getvalue().replace(b'malformed', b'different')
    result = acquire_supplement_text(source, tmp_path, transport=httpx.MockTransport(
        lambda req: httpx.Response(200, content=bad_crc)))
    assert result['status'] == 'partial'
    assert [item['status'] for item in result['files']] == ['parse_failed', 'parsed_text']
    assert result['evidence'][0]['text'] == 'Maze test protocol.'
    # Simulate a moved original without modifying the saved document.
    archive = Path(result['archive_file'])
    archive.rename(archive.with_suffix('.moved'))
    with pytest.raises(ValueError, match='missing'):
        acquire_supplement_text(source, tmp_path)


def test_an_unreadable_supplement_page_is_a_partial_read_even_if_a_later_page_has_text(journal, monkeypatch):
    from types import SimpleNamespace

    import pypdf

    def failed():
        raise OSError('broken page')

    texts = [' ', 'Transparent Peer Review File\nA review.', 'x'*70, 'Retained with \ufffd', 'Beyond limit']
    pages = [SimpleNamespace(extract_text=failed), *[SimpleNamespace(extract_text=lambda t=t: t) for t in texts]]
    monkeypatch.setattr(pypdf, 'PdfReader', lambda stream: SimpleNamespace(is_encrypted=False, pages=pages))
    monkeypatch.setattr(supplement_pdf, 'MAX_PAGE_CHARS', 50)

    def parse(limit):
        return supplement_pdf.parse_supplement_pdf(b'%PDF-test', journal[0], source_file='attachment.pdf',
                                                   member_name='s1.pdf', max_pages=limit)

    result = parse(5)
    assert result['document_role'] == 'peer_review' and result['truncated']
    assert result['empty_or_image_pages'] == [1, 2] and len(result['issues']) == 3
    assert [row['page'] for row in result['evidence']] == [3, 5]
    assert result['evidence'][1]['quality_flags'] == ['replacement_characters']
    pages[:] = [pages[0], pages[-1]]
    assert parse(2)['truncated']


@pytest.mark.parametrize(('data', 'limit'), [(b'%PDF-', True), (b'%PDF-', 41), (None, 1),
                                            (b'', 1), (b'html', 1), (b'%PDF-bad', 1)])
def test_reject_unreadable_supplement_before_building_evidence(journal, data, limit):
    with pytest.raises(ValueError):
        supplement_pdf.parse_supplement_pdf(data, journal[0], source_file='file.pdf', member_name='f', max_pages=limit)


def test_conflicting_attachment_roles_and_irregular_files_do_not_displace_valid_pdf(journal, tmp_path):
    paper, record, xml = journal
    attachments = [('a.pdf', 'Peer review'), ('a.pdf', 'Methods'), ('b.txt', 'Text'),
                   ('c.pdf', 'Broken'), ('z.pdf', 'Also useful')]
    extra = ''.join(f'<supplementary-material href="{name}"><label>{label}</label></supplementary-material>'
                    for name, label in attachments)
    source = fetch_journal((paper, record, xml.replace('</body>', extra+'</body>')))
    with ZipFile(BytesIO(supplement_zip())) as bundle:
        pdf = bundle.read('protocol.pdf')
    stream = BytesIO()
    with ZipFile(stream, 'w') as archive:
        for name in ('a.pdf', 'b.txt', 'c.pdf', 'protocol.pdf', 'z.pdf'):
            archive.writestr(name, b'not a PDF' if name in ('b.txt', 'c.pdf') else pdf)
    transport = httpx.MockTransport(lambda req: httpx.Response(200, content=stream.getvalue()))
    result = acquire_supplement_text(source, tmp_path, max_files=2, transport=transport)
    assert [item['status'] for item in result['files']] == [
        'excluded_peer_review', 'not_parsed_format', 'parse_failed', 'parsed_text', 'not_parsed_file_limit']
    assert result['status'] == 'partial'
    only, = result['evidence']
    assert only['section'].endswith('protocol.pdf')


def test_required_table_selects_its_setup_before_similarly_numbered_sections():
    records, context = [], {}
    for key, heading, text in [
            ('T1', 'Study 1', 'Performance 75'), ('ten', 'Study 10', '5 random seeds.'),
            ('one', 'Study 1.2', '2 random seeds.'), ('other', 'Protocol', 'Architecture.'),
            ('ref', 'References', '5 random seeds.')]:
        records.append(EvidenceRecord(evidence_id=key, block_id=key, paper_id='demo', paper_version='v1',
                                      page=1, file='demo.pdf', parser_version='offline', text=text))
        context[key] = {'headings': ['Method comparisons', {'title': heading}]}

    chosen, meta = select_evidence(records, '5', context, limit=3, focus_blocks=['T1', 'ref', 'T1'])
    assert [r.block_id for r in chosen] == ['T1', 'one', 'other']
    assert meta['focus_included'] == ['T1'] and meta['focus_missing'] == ['ref']
    assert meta['setup_blocks'] == 1 and meta['coverage']['settings'] == 1
    assert meta['excluded_reference_blocks'] == 1
    _, limited = select_evidence(records, '5', context, limit=1, focus_blocks=['T1', 'one'])
    assert limited['focus_missing'] == ['one']
    with pytest.raises(ValueError, match='No body evidence'):
        select_evidence(records[-1:], '', context)
