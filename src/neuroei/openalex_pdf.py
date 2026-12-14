"""Find an open copy of a DOI paper without changing its bibliographic identity."""

import json
import os
import re
import xml.etree.ElementTree as ET
from urllib.parse import quote

from .discovery_publisher_version import Page
from .sources import normalize_doi, paper_title_key

INDEX = 'https://api.openalex.org/works/https://doi.org/'
ARXIV_PDF = re.compile(r'https://arxiv\.org/pdf/(\d{4}\.\d{4,5})(v[1-9]\d*)?(?:\.pdf)?')
PUBLIC_VERSIONS = ('submittedVersion', 'acceptedVersion', 'publishedVersion')
MAX_METADATA_BYTES = 1_000_000
OPEN_PDF_MAX_BYTES = 64_000_000
OPENAIRE = 'https://api.openaire.eu/graph/v2/researchProducts'
DNB = 'https://services.dnb.de/sru/dnb'
MARC = '{http://www.loc.gov/MARC21/slim}'
DNB_PDF = re.compile(r'https://d-nb\.info/(\d{8,12}[\dX])/34')


def _title(title):
    return ''.join(c for c in paper_title_key(title) if c.isalnum()) if isinstance(title, str) else ''


def _read(client, url, *, media, **kwargs):
    with client.stream('GET', url, **kwargs) as response:
        response.raise_for_status()
        if (response.status_code != 200 or 'content-range' in response.headers
                or media not in response.headers.get('content-type', '').lower()):
            raise ValueError('Public document metadata has an unexpected response type')
        data = bytearray()
        for chunk in response.iter_bytes():
            data.extend(chunk)
            if len(data) > MAX_METADATA_BYTES:
                raise ValueError('Public document metadata exceeds size limit')
    return bytes(data)


def open_locations(client, paper):
    """Read one index record by DOI. Limit later downloads to known public hosts."""
    doi = paper['doi']
    key = os.getenv('NEUROEI_OPENALEX_API_KEY', '').strip()
    headers = {'Authorization': 'Bearer '+key} if key else {}
    endpoint = INDEX+quote(doi, safe='/')
    raw = _read(client, endpoint, media='application/json', headers=headers,
                params={'select': 'doi,title,best_oa_location,locations'})
    record = json.loads(raw)
    title = record.get('title') if isinstance(record, dict) else None
    if (not _title(title) or _title(title) != _title(paper['title'])
            or not isinstance(record.get('doi'), str) or normalize_doi(record['doi']) != doi):
        raise ValueError('Open access index does not identify the requested DOI and title')

    seen = set()
    for loc in (record.get('best_oa_location'), *(record.get('locations') or [])):
        if (not isinstance(loc, dict) or loc.get('is_oa') is not True
                or loc.get('version') not in PUBLIC_VERSIONS or not isinstance(loc.get('pdf_url'), str)):
            continue
        pdf = loc['pdf_url']
        basis = {'indexed_doi': doi, 'indexed_title': title, 'version_kind': loc['version']}
        if match := ARXIV_PDF.fullmatch(pdf):
            base = 'https://arxiv.org/abs/'+match[1]
            suffix = match[2] or ''
            landing = base+suffix
            indexed_landing = (loc.get('landing_page_url') or '').replace('http://arxiv.org/', 'https://arxiv.org/', 1)
            if indexed_landing not in (base, landing) or loc['version'] == 'publishedVersion':
                continue
            proof = {**basis, 'repository': 'arxiv', 'landing_url': landing,
                     'pdf_url': 'https://arxiv.org/pdf/'+match[1]+suffix}
        elif (re.fullmatch(r'10\.1007/[a-z0-9.-]+', doi) and loc['version'] == 'publishedVersion'
              and pdf == 'https://link.springer.com/content/pdf/'+doi+'.pdf'):
            proof = {**basis, 'repository': 'springer', 'landing_url': 'https://link.springer.com/article/'+doi,
                     'pdf_url': pdf}
        else:
            continue
        if proof['pdf_url'] not in seen:
            seen.add(proof['pdf_url'])
            yield proof


def openaire_locations(client, paper):
    doi, title = paper['doi'], paper['title']
    raw = _read(client, OPENAIRE, media='application/json', params={'pid': doi})
    payload = json.loads(raw)
    results = payload.get('results') if isinstance(payload, dict) else None
    if not isinstance(results, list):
        raise ValueError('Invalid OpenAIRE results')  # noqa: TRY004 - malformed index response
    for record in results[:3]:
        if not isinstance(record, dict) or not isinstance(record.get('originalIds'), list):
            continue
        ids = [i for i in record['originalIds'] if isinstance(i, str)]
        if doi not in {normalize_doi(identifier) for identifier in ids} or _title(record.get('mainTitle')) != _title(title):
            continue
        for identifier in ids:
            if match := re.fullmatch(r'oai:arxiv\.org:(\d{4}\.\d{4,5})', identifier, re.IGNORECASE):
                yield {'indexed_doi': doi, 'indexed_title': record['mainTitle'], 'repository': 'arxiv',
                       'version_kind': 'submittedVersion', 'index': 'OpenAIRE',
                       'landing_url': 'https://arxiv.org/abs/'+match[1], 'pdf_url': 'https://arxiv.org/pdf/'+match[1]}


def dnb_locations(client, paper):
    doi = paper['doi']
    if not re.fullmatch(r'10\.1007/[a-z0-9.-]+', doi):
        return
    raw = _read(client, DNB, media='xml', params={'version': '1.1', 'operation': 'searchRetrieve',
        'query': f'num="{doi}"', 'recordSchema': 'MARC21-xml', 'maximumRecords': 3})
    if b'<!' in raw:
        raise ValueError('Unsupported DNB XML declaration')
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as exc:
        raise ValueError('DNB record could not be read') from exc
    for record in root.iter(MARC+'record'):
        def field(tag, code, record=record):
            return record.findall(f"{MARC}datafield[@tag='{tag}']/{MARC}subfield[@code='{code}']")

        title = next((node.text for node in field('245', 'a')), None)
        dois = {normalize_doi(node.text) for node in field('024', 'a')}
        acl = {node.text for node in field('506', 'u')}
        record_id = record.findtext(MARC+"controlfield[@tag='001']")
        if doi not in dois or _title(title) != _title(paper['title']) or 'http://purl.org/coar/access_right/c_abf2' not in acl:
            continue
        for node in field('856', 'u'):
            if (match := DNB_PDF.fullmatch(node.text or '')) and match[1] == record_id:
                yield {'indexed_doi': doi, 'indexed_title': title, 'repository': 'dnb', 'version_kind': 'publishedVersion',
                       'landing_url': 'https://d-nb.info/'+record_id, 'pdf_url': node.text,
                       'landing_title': title, 'landing_doi': doi}


def verify_landing(client, paper, proof):
    """Confirm title on the official page, alongside any explicit DOI and PDF link."""
    if proof['repository'] == 'dnb':
        return proof  # The library catalogue already ties its PDF to the DOI, title and access rights.
    meta = Page(_read(client, proof['landing_url'], media='text/html').decode('utf-8')).meta
    titles = {_title(title) for title in meta.get('citation_title', ())}
    dois = {normalize_doi(doi) for doi in meta.get('citation_doi', ())}
    if (titles != {_title(paper['title'])} or (dois and dois != {paper['doi']})
            or (proof['repository'] == 'springer' and not dois)):
        raise ValueError('Public PDF landing identity does not match the paper')
    reported_pdf = meta.get('citation_pdf_url')
    if proof['repository'] == 'arxiv':
        match = ARXIV_PDF.fullmatch(proof['pdf_url'])
        base = 'https://arxiv.org/abs/'+match[1]
        canonical, = meta.get('og:url') or ('',)
        if (not re.fullmatch(re.escape(base)+r'v[1-9]\d*', canonical)
                or proof['landing_url'] not in (base, canonical)):
            raise ValueError('arXiv version could not be pinned')
        pdf_base = 'https://arxiv.org/pdf/'+match[1]
        version = canonical.removeprefix(base)
        pinned = pdf_base+version
        if not meta.get('citation_arxiv_id', set()) <= {match[1], match[1]+version}:
            raise ValueError('Conflicting arXiv article identifier')
        if reported_pdf and reported_pdf not in ({pdf_base}, {pinned}):
            raise ValueError('Public PDF page points to a different file')
        proof = {**proof, 'landing_url': canonical, 'pdf_url': pinned}
    elif reported_pdf and reported_pdf != {proof['pdf_url']}:
        raise ValueError('Public PDF page points to a different file')
    return {**proof, 'landing_title': next(iter(meta['citation_title'])), 'landing_doi': next(iter(dois), None)}


def verified_open_pdf_url(paper):
    receipts = [s for s in paper.get('sources', []) if s.get('source') == 'open-access-pdf']
    if len(receipts) != 1:
        return None
    receipt, = receipts
    proof = receipt['metadata_verification']
    url = receipt['url']
    doi = paper['doi']
    title = _title(paper['title'])
    if (paper['paper_id'] != 'doi:'+str(doi) or receipt['paper_id'] != paper['paper_id']
            or receipt['paper_version'] != paper['paper_version'] or paper['paper_version'] not in paper['versions']
            or not title or proof['indexed_doi'] != doi or _title(proof['indexed_title']) != title
            or _title(proof['landing_title']) != title or proof['landing_doi'] not in (doi, None)
            or url != proof['pdf_url']):
        return None
    if (proof['repository'] == 'arxiv' and (match := ARXIV_PDF.fullmatch(url)) and match[2]
            and proof['landing_url'] == 'https://arxiv.org/abs/'+match[1]+match[2]
            and proof['version_kind'] in PUBLIC_VERSIONS[:2]):
        return url
    if (proof['repository'] == 'springer' and re.fullmatch(r'10\.1007/[a-z0-9.-]+', doi)
            and proof['version_kind'] == 'publishedVersion' and proof['landing_doi'] == doi
            and proof['landing_url'] == 'https://link.springer.com/article/'+doi
            and url == 'https://link.springer.com/content/pdf/'+doi+'.pdf'):
        return url
    if (proof['repository'] == 'dnb' and (match := DNB_PDF.fullmatch(url))
            and proof['version_kind'] == 'publishedVersion' and proof['landing_doi'] == doi
            and proof['landing_url'] == 'https://d-nb.info/'+match[1]):
        return url
    return None
