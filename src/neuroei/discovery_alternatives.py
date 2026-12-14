"""Independent metadata for custom venues and failed publisher-index searches."""
import re
from datetime import date
from urllib.parse import quote
from xml.etree import ElementTree as ET

from .journals import clean
from .literature_preferences import JMLR, expected_journal, source_label
from .models import PaperRecord
from .sources import _filter_candidates, normalize_doi, paper_title_text

OPENALEX = 'https://api.openalex.org/'
FIELDS = 'id,title,doi,publication_date,authorships,abstract_inverted_index,primary_location,type,is_retracted'
REPOSITORIES = {'biorxiv': 'S4306402567', 'medrxiv': 'S3005729997'}
CONFERENCES = {'icra': 'S4210217939', 'ieee international conference on robotics and automation': 'S4210217939'}
FEED = 'https://www.jmlr.org/jmlr.xml'


def _json(adapter, endpoint, **params):
    response = adapter.get(OPENALEX + endpoint, params=params)
    if len(response.content) > 5_000_000:
        raise ValueError('Metadata size limit')
    return response.json()


def _source_id(row):
    match = re.fullmatch(r'https://openalex.org/(S\d+)', row.get('id') or '')
    return match[1] if match else ''


def _identity(adapter, venue):
    kind, label = venue['kind'], source_label(venue['name'])
    if kind == 'preprint':
        return REPOSITORIES[label], ''
    if kind == 'journal' and venue['identifier']:
        return '', venue['identifier']
    if kind == 'conference' and label in CONFERENCES:
        return CONFERENCES[label], ''
    if saved := venue.get('verification', {}).get('openalex_id'):
        return saved, ''
    data = _json(adapter, 'sources', search=venue['name'], per_page=20,
                 select='id,display_name,type,issn')
    matches = [row for row in data['results'] if row.get('type') == kind and _source_id(row)
               and source_label(row.get('display_name') or '') == label]
    if len(matches) != 1:
        return '', ''
    row = matches[0]
    return _source_id(row), next(iter(row.get('issn') or []), '') if kind == 'journal' else ''


def _paper(item, origin, preprint=False):
    if item.get('is_retracted') or not (title := clean(paper_title_text(item.get('title')))):
        return None
    doi = normalize_doi(item.get('doi'))
    if doi and re.fullmatch(r'10\.\d{4,9}/\S+', doi):
        key, url = 'doi:'+doi, 'https://doi.org/'+doi
    elif not doi and (match := re.fullmatch(r'https://openalex.org/(W\d+)', item.get('id') or '')):
        key, url = 'openalex:'+match[1], item['id']
    else:
        return None
    published = date.fromisoformat(item['publication_date']).isoformat()
    words = [(pos, word) for word, positions in (item.get('abstract_inverted_index') or {}).items()
             for pos in positions]
    authors = [name for row in item.get('authorships') or []
               if (name := (row.get('author') or {}).get('display_name') or row.get('raw_author_name'))]
    return PaperRecord(paper_id=key, version='metadata', title=title, published=published, doi=doi,
                       abstract=clean(' '.join(word for _, word in sorted(words))), authors=authors,
                       sources=['openalex:'+origin], url=url, is_preprint=preprint)


def resolve_doi(adapter, doi):
    data = _json(adapter, 'works/https://doi.org/'+quote(doi, safe='/'), select=FIELDS)
    if normalize_doi(data.get('doi')) != doi:
        raise ValueError('OpenAlex DOI mismatch')
    origin = (data.get('primary_location') or {}).get('source') or {}
    paper = _paper(data, origin.get('display_name') or '', data.get('type') == 'preprint')
    return [paper] if paper else []


def openalex(adapter, result, venue):
    filters = [f'from_publication_date:{result.since}', f'to_publication_date:{result.until}']
    sid = issn = ''
    if venue:
        sid, issn = _identity(adapter, venue)
        if sid:
            filters.append('primary_location.source.id:'+sid)
        elif issn:
            filters.append('primary_location.source.issn:'+issn)
        else:
            return
    else:
        filters.append('primary_location.source.type:journal|conference')
    query = result.query.strip()
    params = {'search': query} if query else {'sort': 'publication_date:desc'}
    data = _json(adapter, 'works', filter=','.join(filters), per_page=adapter.max_results, select=FIELDS, **params)
    items = data['results']
    result.truncated = int(data['meta']['count']) > len(items)
    seen = set()
    for item in items:
        try:
            origin = (item.get('primary_location') or {}).get('source') or {}
            name = origin.get('display_name') or ''
            if venue:
                kind = venue['kind']
                if origin.get('type') != ('repository' if kind == 'preprint' else kind):
                    continue
                if sid and _source_id(origin) != sid:
                    continue
                if issn and issn not in (origin.get('issn') or []):
                    continue
                if kind == 'journal' and (expected := expected_journal(venue)) and source_label(name) != source_label(expected):
                    continue
                if kind == 'preprint':
                    name = venue['name']
            elif origin.get('type') not in ('journal', 'conference'):
                continue
            paper = _paper(item, name, bool(venue and venue['kind'] == 'preprint'))
            if not paper or not result.since <= paper.published <= result.until or paper.paper_id in seen:
                continue
            if venue:
                paper.sources.append(result.source)
                adapter.resolved_venue = {'openalex_id': _source_id(origin), 'issn': issn}
            seen.add(paper.paper_id)
            result.papers.append(paper)
        except (ValueError, TypeError, AttributeError, KeyError) as exc:
            adapter.source_errors.append('OpenAlex:'+type(exc).__name__)


def europe_pmc(adapter, result, venue):
    preprint = venue['kind'] == 'preprint'
    selector = f'SRC:PPR AND PUBLISHER:"{venue["name"]}"' if preprint else 'ISSN:'+venue['identifier']
    query = selector + f' AND FIRST_PDATE:[{result.since} TO {result.until}]'
    if result.query.strip():
        terms = re.findall(r'\w+', result.query)
        if not terms:
            return
        query += ' AND TITLE_ABS:"'+' '.join(terms)+'"'
    response = adapter.get('https://www.ebi.ac.uk/europepmc/webservices/rest/search',
                           params={'query': query, 'format': 'json', 'resultType': 'core',
                                   'pageSize': min(10 if result.query else 3, adapter.max_results)})
    if len(response.content) > 5_000_000:
        raise ValueError('Metadata size limit')
    data = response.json()
    items = data['resultList']['result']
    result.truncated = int(data['hitCount']) > len(items)
    for item in items:
        try:
            name = venue['name']
            if preprint:
                publisher = (item.get('bookOrReportDetails') or {}).get('publisher', '')
                if item.get('source') != 'PPR' or source_label(publisher) != source_label(name):
                    continue
            else:
                journal = (item.get('journalInfo') or {}).get('journal') or {}
                if venue['identifier'] not in (journal.get('issn'), journal.get('essn')):
                    continue
                name = expected_journal(venue) or journal.get('title') or name
            doi = normalize_doi(item.get('doi'))
            title = clean(paper_title_text(item.get('title')))
            published = date.fromisoformat(item['firstPublicationDate']).isoformat()
            if not (title and re.fullmatch(r'10\.\d{4,9}/\S+', doi or '') and result.since <= published <= result.until):
                continue
            result.papers.append(PaperRecord(paper_id='doi:'+doi, version='metadata', title=title,
                abstract=clean(item.get('abstractText')), published=published, doi=doi, url='https://doi.org/'+doi,
                authors=[a['fullName'] for a in (item.get('authorList') or {}).get('author', []) if a.get('fullName')],
                sources=['europepmc:'+name, result.source], is_preprint=preprint))
        except (ValueError, TypeError, AttributeError, KeyError) as exc:
            adapter.source_errors.append('Europe PMC:'+type(exc).__name__)


def jmlr(adapter, result, venue):
    """The journal publishes a recent-items feed with years, not exact dates."""
    if adapter.jmlr_feed is None:
        xml = adapter.journal_text(FEED, 2_000_000, media=('application/xml', 'text/xml', 'application/rss+xml'))
        feed = ET.fromstring(xml)
        if feed.findtext('channel/title', '').strip() != 'JMLR':
            raise ValueError('Unexpected JMLR feed')
        records = []
        for item in feed.findall('channel/item'):
            url = item.findtext('link', '').strip()
            link = re.fullmatch(r'https?://(?:www\.)?jmlr\.org(/papers/v\d+/[\w.-]+\.html)', url)
            year = item.findtext('pubDate', '').strip()
            title = clean(item.findtext('title', ''))
            if not (link and title and re.fullmatch(r'\d{4}', year)):
                continue
            url = 'https://jmlr.org'+link[1]
            records.append((year, PaperRecord(paper_id='official:'+url, url=url, title=title,
                version='landing-metadata', published='', abstract=clean(item.findtext('description', '')),
                authors=[a.strip() for a in item.findtext('author', '').split(',') if a.strip()],
                sources=['jmlr:'+JMLR, result.source])))
        if not records:
            raise ValueError('No readable JMLR records')
        adapter.jmlr_feed = records
    papers = [p for year, p in adapter.jmlr_feed if result.since[:4] <= year <= result.until[:4]]
    matches, _ = _filter_candidates(papers, result.query)
    result.papers = matches[:adapter.max_results]
    result.truncated = True
