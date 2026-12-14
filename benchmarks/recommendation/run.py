"""Run the current production abstract review against fixed public papers."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from time import monotonic

from neuroei import ai_backend
from neuroei.discovery import discover
from neuroei.discovery_contract import RecommendationRequest
from neuroei.discovery_review_provider import FlashAbstractReviewer
from neuroei.discovery_reviewed_ranker import ReviewedPaperFlowRanker
from neuroei.models import PaperRecord, SourceResult
from neuroei.ranking import relevance_metrics
from neuroei.readers import bge_cpu
from neuroei.recommendation_worker import RequestRanker, discovery_review_config
from neuroei.store import Store

if __package__:
    from .fetch import suite
else:
    from fetch import suite


K = 3


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def request_for(case, as_of):
    mode = case.get("mode", "progress")
    window = case.get("window")
    return RecommendationRequest(
        request_id=case["id"], schema_version="1", user_id="public-benchmark", mode=mode,
        project_id="recommended" if mode == "progress" else None,
        direction_id="recommended" if mode != "progress" else None,
        as_of=as_of, timezone="Asia/Shanghai",
        trigger={"source_id": case["id"], "version": "v1", "time": as_of},
        research_questions=[{"id": "q", "description": case["question"], "priority": 1,
                             "source_refs": [case["id"]]}],
        queries=case["queries"], constraints={"query_question_ids": {q: ["q"] for q in case["queries"]}},
        publication_window={"since": window[0], "until": window[1], "date_basis": "published_at"} if window else None,
        max_recommendations=K,
    )


class FixedSource:
    """Replay candidate metadata. Candidate ordering carries no relevance labels."""
    def __init__(self, query, papers):
        self.query, self.papers = query, papers

    def collect(self, name, query, since, until):
        papers = self.papers if query == self.query else []
        return SourceResult(source=name, query=query, since=since, until=until,
                            status="ok" if papers else "empty", papers=papers)


def grade(recommendations, labels):
    ids = [row["paper_id"] for row in recommendations]
    if len(ids) > K or len(ids) != len(set(ids)) or not set(ids) <= labels.keys():
        raise ValueError("Expected at most three distinct eligible paper IDs")
    false_direct = [
        row["paper_id"] for row in recommendations
        if (row.get("applicability_review") or {}).get("applicability") == "direct"
        and labels.get(row["paper_id"], 0) < 2
    ]
    # Keep the historic score comparable. Track misses and unwanted filler separately:
    # a background-only answer can score 100 even for a direct-evidence-only request.
    relevant = {pid for pid, value in labels.items() if value >= 2}
    coverage = {"relevant_total": len(relevant), "relevant_hits": len(relevant.intersection(ids)),
                "nonempty_on_no_answer": bool(ids) if not relevant else None}
    if not relevant:
        return {**coverage, "ndcg_at_3": None, "direct_at_3": 0, "false_direct": false_direct,
                "score": 100 if not false_direct and all(labels.get(pid, 0) == 1 for pid in ids) else 0}
    metrics = relevance_metrics(ids, labels, k=K)["metrics"] if ids else {"ndcg_at_3": 0.0}
    ndcg = metrics["ndcg_at_3"]
    # False direct claims hurt beyond their lower graded relevance.
    score = 100 * ndcg * (1 - len(false_direct) / K)
    return {**coverage, "ndcg_at_3": round(ndcg, 4), "direct_at_3": sum(
                labels[row["paper_id"]] >= 2 and (row.get("applicability_review") or {}).get("applicability") == "direct"
                for row in recommendations),
            "false_direct": false_direct, "score": round(score, 2)}


class RecordedRanker(RequestRanker):
    def __call__(self, request, papers):
        self.rows = super().__call__(request, papers)
        return self.rows


class RecordedReview(ReviewedPaperFlowRanker):
    def __call__(self, request, papers):
        self.rows = super().__call__(request, papers)
        return self.rows


def eligible_labels(case, req, papers):
    return {
        "arxiv:"+pid: label for pid, label in case["labels"].items()
        if not req.publication_window or req.publication_window.since <=
        datetime.fromisoformat(papers[pid]["published"]) < req.publication_window.until
    }


class RecordedScorer:
    """Replay exact BGE/PaperFlow scores to isolate changes to the live reviewer."""
    policy = "benchmark-production-score-replay-v1"

    def __init__(self, saved):
        self.saved = saved

    def __call__(self, request, papers):
        if {p.paper_id for p in papers} != set(self.saved["eligible_labels"]):
            raise ValueError("Frozen score replay candidate mismatch")
        self.ranking_audit = [
            {**row, "stage": row["pre_review_stage"]} for row in self.saved["ranking_audit"]
        ]
        # A model failure is invalid in both variants. There is no fallback ranking in this replay.
        return []


def run_case(case, as_of, papers, encoder, output, replay):
    req = request_for(case, as_of)
    order = sorted(case["labels"])
    pool = [PaperRecord.model_validate(papers[pid]) for pid in order]
    source = FixedSource(req.queries[0], pool)
    store = Store(output / case["id"] / "audit.sqlite3")
    started = monotonic()
    try:
        if replay:
            frozen = read(replay / f"{case['id']}.json")
            client = ai_backend.text_client(discovery_review_config(), store, case["id"],
                                            backend=ai_backend.selected())
            reviewer = FlashAbstractReviewer(client, max_calls=1, max_input_characters=160_000,
                                             max_tokens=client.config.max_tokens)
            ranker = RecordedReview(RecordedScorer(frozen), reviewer)
        else:
            client = None
            ranker = RecordedRanker(store, encoder, revision="BAAI/bge-m3",
                                    audit_ref=case["id"], review_calls=1)
        try:
            result = discover(req, source, source_names=("arxiv",), ranker=ranker)
        finally:
            if client:
                client.close()
        labels = eligible_labels(case, req, papers)
        if not ranker.ranking_audit or any(
                error.get("stage") in {"abstract_review", "paperflow"} for error in ranker.review_errors):
            raise RuntimeError(f"{case['id']} pipeline failure: {result.warnings} {ranker.review_errors}")
        if {row["paper_id"] for row in ranker.ranking_audit} != labels.keys():
            raise ValueError(f"{case['id']} candidates differ from evaluation pool")
        measured = grade(result.recommendations, labels)
        data = {
            "id": case["id"], "split": case["split"], **measured,
            "seconds": round(monotonic()-started, 1), "model_calls": result.audit["paid_model_calls"],
            "warnings": result.warnings, "review_errors": ranker.review_errors,
            "recommendations": result.recommendations, "eligible_labels": labels,
            "ranking_audit": ranker.ranking_audit, "reviewed_rows": ranker.rows,
            "review_policy": ranker.policy,
            "model": client.config.model if client else ranker.policy["review"]["model"],
            "effort": getattr(client.config, "reasoning_effort", None) if client else
                      ranker.policy["review"].get("reasoning_effort"),
        }
        (output / f"{case['id']}.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        return data
    finally:
        store.close()


def validate_snapshot(data, snapshot):
    if snapshot["cases_version"] != data["version"] or set(snapshot["papers"]) != set(data["papers"]):
        raise ValueError("Case/snapshot version or pool mismatch")
    for pid, version in data["papers"].items():
        row = snapshot["papers"][pid]
        if (row["version"] != version or row["paper_id"] != "arxiv:"+pid
                or not row["url"].endswith("/abs/"+pid+version)):
            raise ValueError(f"Snapshot paper identity mismatch: {pid}")


def selected_cases(data, requested=None):
    if requested:
        return [case for case in data["cases"] if case["id"] in requested]
    return [case for case in data["cases"] if case["split"] != "reserve"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--suite", choices=["v1", "v2", "v3", "v4", "v5"], default="v1")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--model", type=Path)
    inputs.add_argument("--replay-scores", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", action="append", help="Only run selected cases")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    data = suite(args.suite)
    snapshot = read(args.snapshot)
    validate_snapshot(data, snapshot)
    cases = selected_cases(data, args.case)
    if not cases or (args.case and set(args.case) != {case["id"] for case in cases}):
        parser.error("No matching cases")
    args.output.mkdir(parents=True, exist_ok=True)
    encoder = None
    if args.model:
        import torch

        torch.set_num_threads(2)
        encoder = bge_cpu(str(args.model))
    all_results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(run_case, case, data["as_of"], snapshot["papers"], encoder, args.output, args.replay_scores): case["id"]
                for case in cases}
        errors = {}
        for task in as_completed(jobs):
            case_id = jobs[task]
            try:
                entry = task.result()
                all_results.append(entry)
                print(case_id, entry["score"], entry["direct_at_3"], entry["false_direct"], entry["seconds"], flush=True)
            except Exception as exc:  # noqa: BLE001 - preserve failures and finish unrelated questions
                errors[case_id] = str(exc)
                print(case_id, "ERROR", errors[case_id], flush=True)
    summary = {"cases_version": data["version"], "backend": ai_backend.selected(),
               "snapshot_fetched_at": snapshot.get("fetched_at"),
               "asked": len(cases), "completed": len(all_results), "errors": errors}
    grouped = {"all": all_results, **{split: [row for row in all_results if row["split"] == split]
                                    for split in ("development", "holdout", "reserve")}}
    for split, rows in grouped.items():
        if rows and not errors:
            summary[split] = round(sum(row["score"] for row in rows) / len(rows), 2)
    summary["questions"] = [{key: row[key] for key in ("id", "score", "ndcg_at_3", "direct_at_3", "false_direct",
                                                       "relevant_hits", "relevant_total", "nonempty_on_no_answer",
                                                       "seconds", "model_calls")}
                            for row in sorted(all_results, key=lambda row: row["id"])]
    (args.output / "scores.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return bool(errors)


if __name__ == "__main__":
    raise SystemExit(main())
