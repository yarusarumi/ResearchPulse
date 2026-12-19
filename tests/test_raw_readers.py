"""Replay bounded downloads, PDF bytes and parser items below the reading adapters."""
import json
import re
import sys
from contextlib import closing
from io import BytesIO
from types import SimpleNamespace
from zipfile import ZipFile

import httpx
import pytest
from pypdf import PdfReader
from recommendation_samples import request
from test_deep_reading_replay import claim, paperqa, replay, review  # noqa: F401 - shared pytest fixture
from test_readers_replay import supplement_zip

from neuroei import feishu_image_ocr, html_reader, paper_analysis, readers
from neuroei.models import PaperRecord
from neuroei.paper_analysis import parse_docling
from neuroei.paperqa_reading import explicit_table_ids
from neuroei.store import Store

PAPER = PaperRecord(paper_id='arxiv:2610.90001', version='v2', title='Offline maze', published='2026-10-01',
                    sources=['arxiv'], url='https://arxiv.org/abs/2610.90001v2')
IDENTITY = {'paper_id': PAPER.paper_id, 'paper_version': PAPER.version}
HTML = '<h2>Protocol</h2>'+''.join(f'<div class="ltx_para" id="s{i}">Block {i}</div>' for i in range(10))


@pytest.fixture
def pdf(monkeypatch):
    monkeypatch.setattr(html_reader, 'shutil', SimpleNamespace(which=lambda _: None))
    # Reuse the two-page synthetic document, whose first page is intentionally blank.
    with ZipFile(BytesIO(supplement_zip())) as archive:
        return archive.read('protocol.pdf')


@pytest.mark.parametrize('reader', [html_reader.fetch_arxiv_html, html_reader.fetch_arxiv_pdf_text])
@pytest.mark.parametrize('fault', ['redirect', 'partial', 'range'])
def test_partial_or_wrong_version_cannot_become_paper_evidence(reader, fault, pdf):
    def serve(req):
        if fault == 'redirect' and req.url.path.endswith('v2'):
            return httpx.Response(302, headers={'Location': req.url.path[:-1]+'1'})
        status = 206 if fault == 'partial' else 200
        headers = {'content-range': 'bytes 0-62/8000'} if fault == 'range' else {}
        if req.url.path.startswith('/html/'):
            return httpx.Response(status, text=HTML, headers={**headers, 'content-type': 'text/html'})
        return httpx.Response(status, content=pdf, headers=headers)

    with pytest.raises((ValueError, httpx.HTTPStatusError)):
        reader(PAPER, httpx.MockTransport(serve))


def test_header_only_arxiv_table_falls_back_to_pdf_with_original_page_number(pdf):
    html = HTML+'<figure id="T1" class="ltx_table"><table><tr><th>Trial</th></tr></table></figure>'
    requests = []

    def serve(req):
        requests.append(req.url.path)
        if len(requests) == 1:
            raise httpx.ConnectError('proxy unavailable')
        if req.url.path.startswith('/html/'):
            return httpx.Response(200, text=html, headers={'content-type': 'text/html'})
        return httpx.Response(200, content=pdf)

    source = html_reader.fetch_arxiv_html(PAPER, httpx.MockTransport(serve))
    assert source['network_route'] == 'direct_tls_after_connection_failure'
    assert requests == ['/html/2610.90001v2']*2 + ['/pdf/2610.90001v2']
    row, = source['evidence']
    assert row['page'] == 2 and row['text'].strip() == 'Maze test protocol.'
    assert source['url'] == row['file'] and row['file'].endswith(requests[-1])
    assert source['source_integrity'] == {'status': 'pdf_text_fallback', 'total_pages': 2,
                                          'extracted_pages': 1, 'format': 'pdf', 'empty_tables': ['T1']}


def test_pdf_empty_poppler_page_uses_native_text_without_losing_other_layouts(monkeypatch, pdf):
    monkeypatch.setattr(html_reader.shutil, 'which', lambda _: 'fixture')

    def convert(args, **options):
        assert options['input'] == pdf and '-layout' in args
        return SimpleNamespace(stdout=b'Figure layout\f\f')

    monkeypatch.setattr(html_reader, 'subprocess', SimpleNamespace(run=convert))
    rows, _ = html_reader.fetch_arxiv_pdf_text(PAPER, httpx.MockTransport(lambda _: httpx.Response(200, content=pdf)))
    assert [(e['text'].strip(), e['parser_version']) for e in rows] == [
        ('Figure layout', 'poppler-page-layout-v1'), ('Maze test protocol.', 'pypdf-page-layout-v2')]


def test_inline_equations_survive_but_script_text_does_not_enter_quotes():
    html = HTML+('<div id="end" class="ltx_para">Error <math alttext="x=1"/>'
                 '<script>fabricated result</script><style>.x{color:red}</style>'
                 '<math alttext="y=2"><mi>y</mi></math>.</div>')
    transport = httpx.MockTransport(lambda _: httpx.Response(200, text=html, headers={'content-type': 'text/html'}))
    source = html_reader.fetch_arxiv_html(PAPER, transport)
    assert source['evidence'][-1]['text'].split() == ['Error', 'x=1', 'y=2', '.']
    assert source['section_context']['end']['headings'] == ['Protocol']


@pytest.fixture
def docling(monkeypatch):
    """Only replace the external converter, not ResearchPulse's parsing and evidence logic."""
    items = []
    doc = SimpleNamespace(pages={1: object(), 2: object()}, iterate_items=lambda: ((item, 1) for item in items))
    output = SimpleNamespace(status="ConversionStatus.SUCCESS", document=doc, items=items)

    def convert(path):
        if path.suffix == ".pdf":
            assert path.read_bytes().startswith(b"%PDF-")
            config = output.options['pdf'].pipeline_options
            assert config.artifacts_path == path.parent.resolve() and not config.do_ocr
            assert (config.accelerator_options.device, config.accelerator_options.num_threads) == ('cpu', 2)
        else:
            assert not output.options and path.suffix == '.html'
        return output

    def converter(*, format_options):
        output.options = format_options
        return SimpleNamespace(convert=convert)

    modules = {
        'docling.document_converter': SimpleNamespace(DocumentConverter=converter, PdfFormatOption=SimpleNamespace),
        'docling.datamodel.base_models': SimpleNamespace(InputFormat=SimpleNamespace(PDF='pdf')),
        'docling.datamodel.pipeline_options': SimpleNamespace(PdfPipelineOptions=lambda **kw:
            SimpleNamespace(accelerator_options=SimpleNamespace(), **kw)),
    }
    for key, module in modules.items():
        monkeypatch.setitem(sys.modules, key, module)
    monkeypatch.setattr(paper_analysis, 'version', lambda name: 'fixture')
    return output


def location(page):
    return SimpleNamespace(model_dump=lambda mode: {'page_no': page, 'bbox': {'l': 0, 'r': 60, 'b': 5, 't': 30}})


def test_docling_provenance_stops_invalid_pages_before_prompt_or_visual_review(tmp_path, pdf, docling):
    path = tmp_path / 'study.pdf'
    path.write_bytes(pdf)
    docling.items.extend([
        SimpleNamespace(label='section_header', self_ref='#/texts/0', text='Results', prov=[location(1)]),
        SimpleNamespace(label='table', self_ref='#/tables/0', prov=[location(0), location(2), location(3)],
                        export_to_markdown=lambda doc: '| Task | Score |\n|---|---|\n| A | 7 |',
                        caption_text=lambda doc: 'Supplementary Table 1: Main results',
                        data=SimpleNamespace(model_dump=lambda mode: {'num_rows': 2})),
        SimpleNamespace(label='picture', self_ref='#/pictures/0', prov=[location(2)],
                        caption_text=lambda doc: 'Figure 1'),
    ])
    with pytest.raises(ValueError, match='artifacts'):
        paper_analysis.parse_docling(path, IDENTITY)
    parsed = paper_analysis.parse_docling(path, IDENTITY, artifacts_path=tmp_path)
    _, table = parsed['evidence']
    assert table['section'] == 'Results' and table['quality']['body_rows'] == 1
    assert table['table'] == {'num_rows': 2} and table['block_id'] == '#/tables/0'
    assert [r['page_no'] for r in table['provenance']] == [2]
    visual, figure = parsed['visual_regions']
    assert visual['evidence_id'] == table['evidence_id']
    assert explicit_table_ids(parsed['evidence'], '表 S1 的实验') == [table['evidence_id']]
    assert not explicit_table_ids(parsed['evidence'], '表 1 的实验')
    assert 'Supplementary' not in table['text']  # Caption is a locator, not a table cell.
    assert figure['caption'] == 'Figure 1' and figure['label'] == 'figure'
    prompt = paper_analysis.reading_prompt(IDENTITY, [], [table])
    assert '"pages": [2]' in prompt and 'bbox' not in prompt


def test_scans_keep_original_page_and_conversion_warning_after_ocr(tmp_path, pdf, docling, monkeypatch):
    path = tmp_path / 'scan.pdf'
    path.write_bytes(pdf)
    docling.status = 'ConversionStatus.PARTIAL_SUCCESS'
    deferred = paper_analysis.parse_docling(path, IDENTITY, artifacts_path=tmp_path, defer_scan_fallback=True)
    assert deferred['scan_pages'] == 2 and not deferred['evidence']
    pages = []
    for index in (1, 2):
        image = SimpleNamespace(save=lambda stream, format, i=index: stream.write(bytes([i])))
        bitmap = SimpleNamespace(close=lambda: None, to_pil=lambda img=image: img)
        pages.append(SimpleNamespace(close=lambda: None, get_size=lambda: (300, 300),
                                     render=lambda *, scale, bm=bitmap: bm))

    class Document(list):
        def close(self):
            self.clear()

    monkeypatch.setitem(sys.modules, 'pypdfium2', SimpleNamespace(PdfDocument=lambda p: Document(pages)))
    def ocr(data, *, max_chars):
        assert max_chars is None
        if data == b'\x01':
            raise ValueError('damaged first page')
        return 'Trial results'

    monkeypatch.setattr(feishu_image_ocr, 'transcribe', ocr)
    parsed = paper_analysis.parse_docling(path, IDENTITY, artifacts_path=tmp_path)
    row, = parsed['evidence']
    assert row['text'] == 'Trial results' and row['label'] == 'ocr_text'
    assert row['provenance'] == [{'page_no': 2}] and row['block_id'] == 'ocr/page/2'
    assert row['document_id'] == deferred['document_id']
    assert any('OCR transcript' in note for note in parsed['warnings'])
    assert any('PARTIAL_SUCCESS' in note for note in parsed['warnings'])
    with pytest.raises(RuntimeError, match='Scan canceled'):
        paper_analysis.scan_pdf_records(path, IDENTITY, parsed['document_id'], lambda: True)


def test_docling_html_uses_native_text_without_pdf_artifacts_or_ocr(tmp_path, docling):
    path = tmp_path / 'study.html'
    path.write_text('<p>Task notes.</p>', encoding='utf-8')
    with pytest.raises(ValueError, match='No parseable text'):
        paper_analysis.parse_docling(path, IDENTITY)
    docling.items.append(SimpleNamespace(label='text', self_ref='#/texts/0', text='Task notes.', prov=[]))
    parsed = paper_analysis.parse_docling(path, IDENTITY)
    assert parsed['scan_pages'] == 0 and parsed['evidence'][0]['text'] == 'Task notes.'


@pytest.mark.usefixtures('paperqa')
def test_native_pdf_block_reaches_model_request_and_cached_citation(tmp_path, pdf, docling, monkeypatch):
    # The shared PaperQA fixture normally bypasses the parser. Exercise it here.
    monkeypatch.setattr(paper_analysis, 'parse_docling', parse_docling)
    path = tmp_path / 'paper.pdf'
    path.write_bytes(pdf)
    text = PdfReader(BytesIO(pdf)).pages[1].extract_text().strip()
    docling.items.append(SimpleNamespace(label='text', self_ref='#/texts/0', text=text, prov=[location(2)]))

    def respond(system, prompt):
        if 'Original source contexts:' in prompt:
            source = re.search(r'SOURCE (e-[0-9a-f]+)\nMaze test protocol\.', prompt)[1]
            return {'claims': [claim(eid=source, text='原文给出了迷宫测试方案。')], 'research_suggestions': []}
        assert 'Check this new reading' in prompt
        return review('c1')

    with closing(Store(tmp_path)) as store, closing(replay(store, respond, 2)) as client:
        options = {'path': path, 'cache_dir': tmp_path/'cache', 'artifacts_path': tmp_path, 'client': client}
        req = request()
        result = paper_analysis.analyze(IDENTITY, req, **options)
        assert result['claims'] and client.calls == 2, result['warnings']
        docling.items.clear()
        cached = paper_analysis.analyze(IDENTITY, req, **options)
        assert cached['cache']['reused'] and client.calls == 2
        evidence, = cached['evidence']
        support, = cached['claims'][0]['supports']
        assert evidence['provenance'][0]['page_no'] == 2
        assert support == {'evidence_id': evidence['evidence_id'], 'quote': text}


def test_docling_page_adapter_keeps_distinct_locators_and_table_quality(tmp_path, pdf, monkeypatch):
    path = tmp_path / 'document.pdf'
    path.write_bytes(pdf)
    table = SimpleNamespace(info={'type': 'table'}, index=1, text='| Task | Score |')
    chart = SimpleNamespace(info={'type': 'figure'}, index=2, text='unverified')
    content = {'1': 'First page', 2: ('Second page', [table, chart])}

    def parse(file, *, parse_media, page_range, custom_pipeline_options):
        assert file == path.resolve() and parse_media and page_range == (1, 2)
        assert not custom_pipeline_options['do_ocr']
        assert custom_pipeline_options['artifacts_path'] == str(tmp_path.resolve())
        return SimpleNamespace(content=content)

    monkeypatch.setitem(sys.modules, 'paperqa_docling', SimpleNamespace(parse_pdf_to_pages=parse))
    monkeypatch.setattr(readers, 'version', lambda name: 'fixture')

    def read():
        return readers.docling_evidence(path, PAPER.paper_id, PAPER.version, model_artifacts_path=tmp_path,
                                         page_range=(1, 2))

    result = read()
    assert [e['page'] for e in result['evidence']] == [1, 2, 2]
    assert result['evidence'][-1]['quality_flags'] == ['table_rows_missing']
    assert result['media_status'][0]['status'] == 'image_not_semantically_verified'
    assert len({e['evidence_id'] for e in result['evidence']}) == 3
    content.clear()
    with pytest.raises(ValueError, match='no located'):
        read()


@pytest.mark.parametrize('content', [
    {True: 'invalid'}, {1.5: 'invalid'}, {3: 'outside'}, {1: 'A', '1': 'B'},
    {1: ('text', [SimpleNamespace(info={'type': 'table'}, index=2, text='data')] * 2)},
])
def test_docling_refuses_ambiguous_or_out_of_range_citations(tmp_path, monkeypatch, content):
    parser = SimpleNamespace(parse_pdf_to_pages=lambda *a, **kw: SimpleNamespace(content=content))
    monkeypatch.setitem(sys.modules, 'paperqa_docling', parser)
    monkeypatch.setattr(readers, 'version', lambda name: 'fixture')
    with pytest.raises(ValueError):
        readers.docling_evidence(tmp_path, PAPER.paper_id, PAPER.version, page_range=(1, 2))


@pytest.mark.parametrize('url', ['', 'http://localhost:4567/v1', 'http://127.0.0.1:4567@other.invalid/v1',
                                 'http://127.0.0.1:0/v1', 'http://127.0.0.1:4567/v1?other=1'])
def test_paperqa_never_routes_private_papers_outside_the_local_bridge(tmp_path, monkeypatch, url):
    monkeypatch.setitem(sys.modules, 'paperqa', SimpleNamespace(Settings=dict))
    monkeypatch.setenv('NEUROEI_PQA_BRIDGE_URL', url)
    monkeypatch.setenv('NEUROEI_PQA_BRIDGE_KEY', 'offline')
    with pytest.raises(ValueError, match='bridge'):
        readers.paperqa_settings(tmp_path)


def test_paperqa_every_language_model_uses_the_same_audited_route_and_embeddings_are_local(tmp_path, monkeypatch):
    bridge = 'http://127.0.0.1:4567/v1'
    monkeypatch.setitem(sys.modules, 'paperqa', SimpleNamespace(Settings=dict))
    monkeypatch.setenv('NEUROEI_PQA_BRIDGE_URL', bridge)
    monkeypatch.setenv('NEUROEI_PQA_BRIDGE_KEY', 'offline')
    cfg = readers.paperqa_settings(tmp_path, model_artifacts_path=tmp_path)
    for route in (cfg['llm_config'], cfg['summary_llm_config'], cfg['agent']['agent_llm_config'],
                  cfg['parsing']['enrichment_llm_config']):
        params = route['model_list'][0]['litellm_params']
        assert params['api_base'] == bridge and params['api_key'] == 'offline'
        assert params['max_retries'] == route['router_kwargs']['num_retries'] == 0
    model = SimpleNamespace(SentenceTransformer=lambda path, **kw: (path, kw))
    monkeypatch.setitem(sys.modules, 'sentence_transformers', model)
    path, options = readers.bge_cpu(tmp_path)
    assert cfg['embedding'] == 'st-'+path and cfg['embedding_config']['device'] == 'cpu'
    assert options == {'device': 'cpu', 'local_files_only': True, 'trust_remote_code': False}


def test_paperflow_stream_and_single_generation_use_the_same_audited_request(monkeypatch):
    monkeypatch.setitem(sys.modules, 'paperflow.providers.llm', SimpleNamespace(LLMResponse=SimpleNamespace))
    calls = []

    def complete(prompt, *, system, max_tokens):
        calls.append((prompt, system, max_tokens))
        return 'body'

    client = readers.PaperFlowFlashProvider(SimpleNamespace(complete=complete))
    assert list(client.stream_generate('question', system='role', max_tokens=7)) == ['body']
    assert calls == [('question', 'role', 7)]
    assert readers.pqa_chunk_key('pp.1-2', 'A') != readers.pqa_chunk_key('pp.1-2', 'B')
    with pytest.raises(ValueError, match='mapping'):
        readers.paperflow_profile(None, topic_weights={})


def test_three_paper_protocol_success_is_separate_from_scientific_validation(tmp_path):
    path = tmp_path / 'reader-compatibility' / 'reader-1' / 'result.json'
    path.parent.mkdir(parents=True)
    path.write_text('{', encoding='utf8')
    assert readers.compatibility_status(tmp_path)['protocol'] == 'invalid_pilot_metadata'
    pilot = {'run_id': 'reader-1', 'status': 'completed', 'papers': [{'status': 'completed'}] * 3,
             'embedding': {'shape': [3, 1024], 'device': 'cpu'}}
    path.write_text(json.dumps(pilot), encoding='utf8')
    result = readers.compatibility_status(tmp_path)
    assert result['protocol'] == 'three-paper-pilot-passed' and result['scientific_quality'] == 'not_accepted'
