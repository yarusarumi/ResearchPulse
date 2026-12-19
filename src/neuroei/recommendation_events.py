"""Immutable event snapshots; authorization is checked before any module call."""
import hashlib
import json
import re
from copy import deepcopy
from datetime import UTC, datetime
from zoneinfo import ZoneInfo

import httpx

from .contracts import AnalysisResult, Candidate, DiscoveryResult, RecommendationRequest
from .reading_evidence_gaps import evidence_gaps


def event_id(request):
    # Match run_event's wire representation before writing a worker checkpoint.
    # Pydantic serializes +00:00 as Z; hashing the raw payload points at a different row.
    request = RecommendationRequest.model_validate(request).model_dump(mode="json")
    identity = [request[k] for k in ("user_id", "project_id", "direction_id", "mode", "trigger")]
    if request["mode"] in ("direction_bootstrap", "direction_daily"):
        identity.append(request["request_id"])
    if request["mode"] == "direction_daily":
        identity.append(request["publication_window"])
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:32]


def reviewed_event_id(store, request, *, automatic=False):
    key = event_id(request)
    if not automatic and request['mode'] != 'progress':
        return key
    rows = store.select('recommendation_event', ('input',), key=key, decode=('input',))
    questions = sorted(q['id'] for q in request['research_questions'])
    if rows and questions != sorted(q['id'] for q in (rows[0]['input'] or {}).get('research_questions', [])):
        # Keep the first event's ID stable whichever of the manual subset or full report ran first.
        return hashlib.sha256(json.dumps([key, questions]).encode()).hexdigest()[:32]
    return key


def authorize(request, user_id, projects, directions):
    if request["user_id"] != user_id:
        raise PermissionError("Owner mismatch")
    if request["project_id"] and request["project_id"] not in projects:
        raise PermissionError("Project access required")
    if request["direction_id"] and request["direction_id"] not in directions:
        raise PermissionError("Direction access required")


def authorize_event(event, key, user_id, projects, directions):
    request = event['input']
    if event['event_id'] != key or any(event.get(k) != request.get(k)
                                       for k in ('user_id', 'project_id', 'direction_id')):
        raise PermissionError('Event checkpoint identity mismatch')
    authorize(request, user_id, projects, directions)


def _check_discovery(result, request):
    if (result['request_id'], result['user_id']) != (request['request_id'], request['user_id']):
        raise ValueError('Discovery request mismatch')
    refs = {q['id']: set(q['source_refs']) for q in request['research_questions']}
    for row in result['recommendations']:
        ids = set(row['question_ids'])
        if not ids or not ids <= refs.keys():
            raise ValueError('Unknown question reference')
        if ids != row['source_refs'].keys() or any(not values or not set(values) <= refs[qid]
                                                   for qid, values in row['source_refs'].items()):
            raise ValueError('Recommendation question evidence mismatch')


def read_paper(analyze, paper, request, *, question_ids=None, journal_sources=None):
    questions = {q['id'] for q in request['research_questions']}
    if question_ids is not None:
        selected = set(question_ids)
        if not selected or not selected <= questions:
            raise ValueError('Analysis question mismatch')
        if selected != questions:
            constraints = dict(request['constraints'])
            if 'question_evidence_gates' in constraints:
                constraints['question_evidence_gates'] = {
                    qid: gate for qid, gate in constraints['question_evidence_gates'].items() if qid in selected
                }
            queries = request['queries']
            mapping = constraints.get('query_question_ids')
            if isinstance(mapping, dict):
                links = {query: [qid for qid in mapping[query] if qid in selected]
                         for query in queries if isinstance(mapping.get(query), list)}
                constraints['query_question_ids'] = {query: ids for query, ids in links.items() if ids}
                queries = [query for query in queries if query in constraints['query_question_ids']]
            request = {**request, 'queries': queries, 'constraints': constraints, 'research_questions': [
                q for q in request['research_questions'] if q['id'] in selected]}
        questions = selected
    if '_journal_advice_excerpts' in request['constraints']:
        constraints = request['constraints'].copy()
        del constraints['_journal_advice_excerpts']
        request = {**request, 'constraints': constraints}
    if request['mode'] == 'progress' and journal_sources:
        # Only named excerpts from the already authorized event, with no links or locators.
        excerpts = {}
        remaining = 4800
        for question in request['research_questions']:
            quotes = []
            for ref in question['source_refs']:
                quote = (journal_sources.get(ref) or {}).get('quote', '').strip()
                if not quote or remaining <= 0:
                    continue
                excerpt = quote[:min(800, remaining)]
                if excerpt not in quotes:
                    quotes.append(excerpt)
                    remaining -= len(excerpt)
            if quotes:
                excerpts[question['id']] = quotes
        if excerpts:
            request = {**request, 'constraints': {**request['constraints'], '_journal_advice_excerpts': excerpts}}
    reading = AnalysisResult.model_validate(analyze(paper, request)).model_dump(mode='json')
    if (reading['request_id'], reading['user_id'], reading['paper_id'], reading['paper_version']) != (
            request['request_id'], request['user_id'], paper['paper_id'], paper['paper_version']):
        raise ValueError('Analysis identity mismatch')
    if not set(reading['relevance_to_questions']) <= questions:
        raise ValueError('Analysis question mismatch')
    return reading


def resolve_paper_version(store, event, paper, analyze):
    """Enrich only document identity at the reader boundary; keep original recommendation facts."""
    resolve = getattr(analyze, 'resolve_version', None)
    if paper['paper_version'] in paper['versions'] or resolve is None:
        return
    check = {'paper_id': paper['paper_id'], 'checked_at': datetime.now(UTC).isoformat()}
    try:
        wire = resolve(deepcopy(paper), deepcopy(event['input']))
        if hasattr(wire, 'model_dump'):
            wire = wire.model_dump(mode='json')
        updated = Candidate.model_validate(wire).model_dump(mode='json')
        mutable = {'paper_version', 'versions', 'fulltext_links', 'sources'}
        if any(updated[k] != v for k, v in paper.items() if k not in mutable):
            raise ValueError('Version resolution changed original recommendation facts')
        if updated['paper_version'] is None or updated['paper_version'] not in updated['versions']:
            check.update(status='unresolved', reason='version_evidence_unavailable')
        else:
            event.setdefault('version_resolution_originals', {}).setdefault(paper['paper_id'], deepcopy(paper))
            paper.update(updated)
            check.update(status='resolved', paper_version=paper['paper_version'])
    except httpx.HTTPError as exc:
        check.update(status='failed', reason='official_source_unavailable')
        if isinstance(exc, httpx.HTTPStatusError):
            check['http_status'] = exc.response.status_code
    except (ValueError, TypeError):
        check.update(status='failed', reason='version_evidence_invalid')
    except (OSError, RuntimeError):
        check.update(status='failed', reason='version_source_error')
    event.setdefault('version_checks', []).append(check)
    store.audit(event['event_id'], {'event': 'paper_version_resolution', **check})
    store.put('recommendation_event', event['event_id'], event)


def run_event(store, payload, *, user_id, projects, directions=(), discover, analyze=None, basis=None,
              should_stop=None, synthesize=None, automatic=False, on_progress=None, resume_event_id=None):
    request = RecommendationRequest.model_validate(payload).model_dump(mode="json")
    authorize(request, user_id, projects, directions)
    key = reviewed_event_id(store, request, automatic=automatic)
    # A unique database row acts as an idempotency lock, including across processes.
    event = {"event_id": key, "user_id": user_id, "project_id": request["project_id"],
             "created_at": request['as_of'],
             "direction_id": request["direction_id"], "mode": request["mode"],
             "date": datetime.fromisoformat(request["as_of"]).astimezone(ZoneInfo("Asia/Shanghai")).date().isoformat(),
             "status": "processing", "reason": "processing", "input": request,
             "discovery": None, "analyses": [], "errors": [], "basis": basis}
    trigger = (basis or {}).get('trigger_details') or {}
    if trigger.get('selection') == 'dated_catch_up':
        event['date'] = datetime.fromisoformat(trigger['window']['until']).astimezone(ZoneInfo('Asia/Shanghai')).date().isoformat()
    with store.transaction() as db:
        inserted = db.execute("INSERT OR IGNORE INTO objects VALUES (?,?,?)",
                              ("recommendation_event", key, json.dumps(event))).rowcount
    if not inserted:
        event = store.get("recommendation_event", key)
        authorize_event(event, key, user_id, projects, directions)
        # Only a worker that recovered this exact job under its singleton lock may continue it.
        if resume_event_id != key or event['status'] != 'processing':
            return event
        if event['input'] != request:
            raise ValueError('Interrupted recommendation does not match the saved request')
    return _complete_event(store, event, discover=discover, analyze=analyze, should_stop=should_stop,
                           synthesize=synthesize, on_progress=on_progress)


def _mark_incomplete_synthesis(event):
    if (event['status'] == 'completed' and event.get('reason') == 'results'
            and (event.get('synthesis') or {}).get('status') == 'failed'):
        event.update(status='partial', reason='synthesis_incomplete')


def _update_synthesis(event, synthesize):
    try:
        if summary := synthesize(event['input'], event['analyses']):
            event['synthesis'] = summary
    except Exception:  # noqa: BLE001 -- preserve validated results on optional synthesis failure
        event['synthesis'] = {'status': 'failed', 'reason': 'synthesis_failed', 'insights': []}


def _complete_event(store, event, *, discover, analyze=None, should_stop=None, synthesize=None, on_progress=None,
                    rediscover=False):
    request, key = event['input'], event['event_id']
    try:
        saved_discovery = None if rediscover else event.get('discovery')
        result = DiscoveryResult.model_validate(saved_discovery if saved_discovery is not None else
                                                discover(request)).model_dump(mode="json")
        _check_discovery(result, request)
        if rediscover:
            event.update(reason='processing', errors=[])
        event["discovery"] = result
        store.put("recommendation_event", key, event)
        if should_stop and should_stop():
            event.update(status="partial", reason="canceled")
            event["warnings"] = list(dict.fromkeys([*event.get("warnings", []), "canceled_by_user"]))
            store.put("recommendation_event", key, event)
            return event
        papers = {p["paper_id"]: p for p in result["candidates"]}
        recommendations = result["recommendations"]
        processed = {row['paper_id'] for row in (*event['analyses'], *event['errors'])}
        if on_progress and analyze and recommendations:
            on_progress("reading", done=sum(r['paper_id'] in processed for r in recommendations),
                        total=len(recommendations))
        for recommendation in recommendations:
            if should_stop and should_stop():
                event.update(status="partial", reason="canceled")
                event["warnings"] = list(dict.fromkeys([*event.get("warnings", []), "canceled_by_user"]))
                store.put("recommendation_event", key, event)
                return event
            paper = papers[recommendation["paper_id"]]
            if paper['paper_id'] in processed:
                continue
            if analyze:
                resolve_paper_version(store, event, paper, analyze)
                if should_stop and should_stop():
                    break
                if paper['paper_version'] not in paper['versions']:
                    event['errors'].append({'paper_id': paper['paper_id'], 'reason': 'paper_version_unresolved'})
                else:
                    try:
                        reading = read_paper(analyze, paper, request, question_ids=recommendation['question_ids'],
                                             journal_sources=(event.get('basis') or {}).get('source_refs'))
                        event["analyses"].append(reading)
                    except Exception:  # noqa: BLE001 -- isolate third-party failures per paper
                        event["errors"].append({"paper_id": paper["paper_id"], "reason": "analysis_failed"})
                store.put("recommendation_event", key, event)
                processed.add(paper['paper_id'])
                if on_progress:
                    on_progress("reading", done=len(processed), total=len(recommendations))
        if should_stop and should_stop():
            event.update(status="partial", reason="canceled")
            event["warnings"] = list(dict.fromkeys([*event.get("warnings", []), "canceled_by_user"]))
            store.put("recommendation_event", key, event)
            return event
        if synthesize and 'synthesis' not in event:
            _update_synthesis(event, synthesize)
            if 'synthesis' in event:
                store.put("recommendation_event", key, event)
        if should_stop and should_stop():
            event.update(status="partial", reason="canceled")
            event["warnings"] = list(dict.fromkeys([*event.get("warnings", []), "canceled_by_user"]))
            store.put("recommendation_event", key, event)
            return event
        if on_progress:
            on_progress("finalizing")
        event["status"] = result["status"]
        event["reason"] = ("no_results" if not result["recommendations"] else "results") if result["status"] == "completed" else "discovery_incomplete"
        if (result["status"] == "completed" and result["recommendations"]
                and (not analyze or event["errors"] or any(a["status"] != "completed" for a in event["analyses"]))):
            event.update(status="partial", reason="analysis_incomplete")
        if any('model_budget_exhausted' in a['warnings'] for a in event['analyses']):
            event.update(status='partial', reason='budget_exhausted')
        _mark_incomplete_synthesis(event)
    except Exception:  # noqa: BLE001 -- persist a safe failure at the module boundary
        event.update(status="failed", reason="module_failed")
    store.put("recommendation_event", key, event)
    return event


def only_unresolved_recommendations(event):
    discovery = event.get('discovery') or {}
    selected = {r['paper_id'] for r in discovery.get('recommendations', [])}
    unresolved = {e['paper_id'] for e in event.get('errors', []) if e['reason'] == 'paper_version_unresolved'}
    papers = {p['paper_id']: p for p in discovery.get('candidates', [])}
    return bool(selected) and not event['analyses'] and selected <= unresolved and all(
        pid in papers and papers[pid]['paper_version'] not in papers[pid]['versions'] for pid in selected)


def has_resolvable_versions(event, *, open_access=False):
    """Supported publisher identity only; no promise of successful official access."""
    from .pmc_open_pdf import supports_open_pdf
    from .recommendation_reader import crossref_aircc_pdf_url

    selected = {r['paper_id'] for r in event['discovery']['recommendations']}
    return any(p['paper_id'] in selected and p['paper_version'] not in p['versions'] and (
               (re.fullmatch(r'doi:10\.3390/[a-z0-9.-]+', p['paper_id']) and p['paper_id'] == 'doi:'+str(p['doi']))
               or any(s.get('selected_document') and str(s.get('source', '')).startswith(
                   ('official-rss:', 'pmlr:', 'neurips:', 'journal-detail:')) for s in p.get('sources', []))
               or crossref_aircc_pdf_url(p)
               or open_access and supports_open_pdf(p))
               for p in event['discovery']['candidates'])


def _start_recovery(store, event, revision, attempt, **changes):
    # Claim and checkpoint together: an interrupted write must not consume a retry.
    key = event['event_id']
    with store.transaction() as db:
        if not db.execute('INSERT OR IGNORE INTO objects VALUES (?,?,?)',
                          (revision, f'{key}:{attempt}', json.dumps(event))).rowcount:
            raise ValueError('Recovery already claimed; inspect its checkpoint')
        event.update(status='processing', **changes)
        db.execute("UPDATE objects SET body=? WHERE kind='recommendation_event' AND id=?", (json.dumps(event), key))


def recover_discovery(store, key, *, user_id, projects, directions=(), discover, analyze=None, should_stop=None):
    """Retry explicit unsuccessful discovery while retaining every previous attempt."""
    event = store.get('recommendation_event', key)
    authorize_event(event, key, user_id, projects, directions)
    RecommendationRequest.model_validate(event['input'])
    attempts = event.get('discovery_recovery_attempts', 0)
    old = event['discovery']
    if (event['status'] not in ('failed', 'partial') or event['analyses']
            or (old and ((old['recommendations'] and not only_unresolved_recommendations(event))
                         or old['status'] == 'completed'))):
        raise ValueError('Only unsuccessful discovery without paper results can be retried')
    # Keep the source plan until a validated replacement is ready, even on a hard restart.
    _start_recovery(store, event, 'recommendation_discovery_revision', attempts,
                    reason='recovering_discovery', discovery_recovery_attempts=attempts+1)
    recovered = _complete_event(store, event, discover=discover, analyze=analyze, should_stop=should_stop,
                                rediscover=True)
    recovered['discovery_recovered_at'] = datetime.now(UTC).isoformat()
    store.put('recommendation_event', key, recovered)
    return recovered


def recover_analysis(store, key, *, user_id, projects, directions=(), analyze, max_attempts=None, report=None,
                     synthesize=None, should_stop=None):
    """Recover unfinished readings explicitly, retaining useful results and prior attempts."""
    event = store.get('recommendation_event', key)
    request = event['input']
    authorize_event(event, key, user_id, projects, directions)
    if max_attempts is not None and (type(max_attempts) is not int or max_attempts < 1):
        raise ValueError('Recovery attempts must be positive')
    attempts = event.get('recovery_attempts', 0)
    if event['reason'] == 'recovering':
        raise ValueError('Recovery in progress or interrupted; inspect its checkpoint')
    if max_attempts is not None and attempts >= max_attempts:
        raise ValueError('Recovery attempt budget exhausted')
    if not event['discovery']:
        raise ValueError('No discovery checkpoint; do not retry downstream')
    _check_discovery(event['discovery'], request)

    def needs_reading(a):
        if a['status'] == 'partial' and not a['claims'] and 'semantic_review_unavailable' in a['warnings']:
            return True
        return a['status'] in ('failed', 'unavailable') or (a['status'] == 'partial' and not a['claims']
            and any(w.startswith(('model_reading_not_run;', 'model_budget_exhausted', 'stage_failed:',
                                  'input_budget_exceeded;')) for w in a['warnings']))
    kept = [a for a in event['analyses'] if not needs_reading(a)]
    finished = {a['paper_id'] for a in kept}
    papers = {p['paper_id']: p for p in event['discovery']['candidates']}
    question_ids = {r['paper_id']: r.get('question_ids') for r in event['discovery']['recommendations']}
    pending = [papers[pid] for pid in question_ids if pid not in finished]
    if not pending:
        return event
    if getattr(analyze, 'resolve_version', None) is None:
        pending = [p for p in pending if p['paper_version'] in p['versions']]
    if not pending:
        raise ValueError('论文版本尚未核实，暂不能补读；请先核对原始论文资料。')
    _start_recovery(store, event, 'recommendation_revision', attempts,
                    reason='recovering', analyses=kept, recovery_attempts=attempts+1)
    if report:
        report(0, len(pending))
    for done, paper in enumerate(pending, 1):
        if should_stop and should_stop():
            break
        event['errors'] = [e for e in event['errors'] if e['paper_id'] != paper['paper_id']]
        resolve_paper_version(store, event, paper, analyze)
        if should_stop and should_stop():
            break
        if paper['paper_version'] not in paper['versions']:
            event['errors'].append({'paper_id': paper['paper_id'], 'reason': 'paper_version_unresolved'})
        else:
            try:
                event['analyses'].append(read_paper(
                    analyze, paper, request, question_ids=question_ids[paper['paper_id']],
                    journal_sources=(event.get('basis') or {}).get('source_refs')))
            except Exception:  # noqa: BLE001 -- preserve other successful paper checkpoints
                event['errors'].append({'paper_id': paper['paper_id'], 'reason': 'analysis_failed'})
        store.put('recommendation_event', key, event)
        if report:
            report(done, len(pending))
    recovered_claims = any(analysis['paper_id'] not in finished and analysis['claims']
                           for analysis in event['analyses'])
    if synthesize and recovered_claims and not (should_stop and should_stop()):
        _update_synthesis(event, synthesize)
    complete = (event['discovery']['status'] == 'completed' and not event['errors']
                and len(event['analyses']) == len(question_ids)
                and all(a['status'] == 'completed' for a in event['analyses']))
    event.update(status='completed' if complete else 'partial', reason='results' if complete else 'analysis_incomplete')
    if should_stop and should_stop():
        event.update(status='partial', reason='canceled')
        event['warnings'] = list(dict.fromkeys([*event.get('warnings', []), 'canceled_by_user']))
    else:
        event['warnings'] = [w for w in event.get('warnings', []) if w != 'canceled_by_user']
    _mark_incomplete_synthesis(event)
    event['recovered_at'] = datetime.now(UTC).isoformat()
    store.put('recommendation_event', key, event)
    return event


def record_gate(store, *, user_id, projects, project_id, date, source_version, status, input_snapshot,
                reason=None, upstream_reason=None):
    """Record upstream no-update/read-failure without invoking discovery or analysis."""
    if status not in ("skipped", "failed", "partial"):
        raise ValueError("Gate must explicitly describe skipped, failed or partial input")
    if project_id not in projects:
        raise PermissionError("Project access required")
    key = hashlib.sha256(json.dumps([user_id, project_id, date, source_version]).encode()).hexdigest()[:32]
    event = {"event_id": key, "user_id": user_id, "project_id": project_id, "direction_id": None,
             "created_at": input_snapshot.get('as_of', date+'T00:00:00+08:00'),
             "mode": "progress", "date": date, "status": status,
             "reason": reason or ("no_update" if status == "skipped" else "source_failed"),
             "upstream_reason": upstream_reason,
             "input": input_snapshot, "discovery": None, "analyses": [], "errors": []}
    with store.transaction() as db:
        db.execute('INSERT OR IGNORE INTO objects VALUES (?,?,?)',
                   ('recommendation_event', key, json.dumps(event)))
    return store.get('recommendation_event', key)


def visible_events(store, *, user_id, projects):
    from .recommendation_jobs import worker_status
    from .scope_deletion import deleted_scopes, scope_deleted

    worker = worker_status(store)
    open_access = worker['status'] == 'ready' and worker.get('open_access_fulltexts_enabled', False)
    deleted = deleted_scopes(store)
    rows = [e for e in store.list("recommendation_event")
            if e["user_id"] == user_id and not scope_deleted(e, deleted)
            and (not e["project_id"] or projects is None or e["project_id"] in projects)]
    for event in rows:
        if event.get('discovery') and has_resolvable_versions(event, open_access=open_access):
            event['version_resolution_available'] = True
        if event.get('recovery_attempts'):
            original = store.get('recommendation_revision', event['event_id']+':0')
            if original['user_id'] != user_id or original['project_id'] != event['project_id']:
                raise PermissionError('Event revision owner mismatch')
            event['before_recovery'] = original
        if event.get('discovery_recovery_attempts'):
            original = store.get('recommendation_discovery_revision', event['event_id']+':0')
            if original['user_id'] != user_id or original['project_id'] != event['project_id']:
                raise PermissionError('Discovery revision owner mismatch')
            event['before_discovery_recovery'] = original
    return sorted(rows, key=lambda e: (datetime.fromisoformat(
        e.get('created_at', e['date']+'T00:00:00+08:00')).timestamp(), e["event_id"]), reverse=True)


def _member_analysis(analysis, question_ids):
    """Send only blocks actually displayed, keeping the saved reading intact for recovery."""
    row = {key: analysis[key] for key in (
        'paper_id', 'paper_version', 'status', 'methods', 'findings', 'limitations', 'research_suggestions',
        'claims', 'warnings', 'analyzed_at', 'problem', 'relevance_to_questions') if key in analysis}
    scope = analysis.get('reading_scope') or {}
    gaps = evidence_gaps(analysis, question_ids)
    used = {ref['evidence_id'] for claim in analysis.get('claims', []) for ref in claim.get('supports', [])}
    used.update(gap['evidence_id'] for gap in gaps if gap.get('evidence_id'))
    for query in (scope.get('targeted_evidence') or {}).get('queries', []):
        used.update(query.get('evidence_ids', []))
    row['evidence'] = [{key: value for key, value in block.items() if key not in ('file', 'table')}
                       for block in analysis.get('evidence', []) if block['evidence_id'] in used]
    visible = {key: scope[key] for key in (
        'missing', 'fulltext_acquisition', 'targeted_evidence', 'visual_review') if key in scope}
    for key, field in (('scan_ocr_coverage', 'transcribed'), ('scan_visual_coverage', 'reviewed')):
        coverage = scope.get(key) or {}
        pages, count = coverage.get('pages'), coverage.get(field)
        if type(pages) is int and type(count) is int and pages > 0 and 0 <= count <= pages:
            visible[key] = {'pages': pages, field: count}
    checkpoint = scope.get('paperqa_checkpoint') or {}
    visible.update(evidence_gaps=gaps, documents=[None] * len(scope.get('documents', [])),
                   parser={'scan_fallback': bool(scope.get('parser', {}).get('scan_fallback'))},
                   agent_review=bool(scope.get('agent_review')),
                   paperqa_checkpoint={key: [None] * len(checkpoint.get(key, [])) for key in (
                       'provider_validation_rejections', 'condition_validation_rejections', 'semantic_validation_rejections')})
    row['reading_scope'] = visible
    for key in ('rejected_claims', 'rejected_suggestions'):
        row[key] = [None] * len(analysis.get(key, []))
    return row


def member_event(event, *, workbench=False):
    row = dict(event)
    _mark_incomplete_synthesis(row)
    internal = {'required_calls', 'allowed_calls', 'model_calls', 'execution_metadata', 'provider_audit_refs',
                'validation_error'}
    row['input'] = {key: value for key, value in (event.get('input') or {}).items() if key not in internal}
    if discovery := event.get('discovery'):
        audit = discovery.get('audit', {})
        coverage = ('official_source_plan', 'journal_source_plan', 'web_fallback_runs', 'wechat_account_articles')
        row['discovery'] = {**discovery, 'audit': {key: audit[key] for key in coverage if key in audit}}
        if workbench:
            # The history view needs the recommended documents and any records
            # shown in the version, error, synthesis and PubMed panels.
            visible = {item.get('paper_id') for items in (discovery.get('recommendations', []),
                       event.get('version_checks', []), event.get('errors', [])) for item in items}
            visible.update(ref.get('paper_id') for insight in (event.get('synthesis') or {}).get('insights', [])
                           for ref in insight.get('references', []))
            row['discovery']['candidates'] = [paper for paper in discovery.get('candidates', [])
                if paper['paper_id'] in visible or any(s.get('source', '').startswith('pubmed-exact:')
                                                     for s in paper.get('sources', []))]
    if analyses := event.get('analyses'):
        questions = {r['paper_id']: r.get('question_ids', ()) for r in
                     (event.get('discovery') or {}).get('recommendations', [])}
        row['analyses'] = [_member_analysis(a, questions.get(a['paper_id'], ())) for a in analyses]
    for key in ('before_recovery', 'before_discovery_recovery'):
        if key in event:
            row[key] = member_event(event[key], workbench=workbench)
    return row
