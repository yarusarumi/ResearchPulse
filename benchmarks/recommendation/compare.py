"""Recompute scores on fixed judgements and replay the production ranking change."""
import argparse
import json
from pathlib import Path

from neuroei.discovery import select_recommendations
from neuroei.discovery_contract import Candidate
from neuroei.discovery_review import document_fingerprint
from neuroei.discovery_reviewed_ranker import order_reviewed_matches

if __package__:
    from .run import eligible_labels, grade, read, request_for, selected_cases, suite, validate_snapshot
else:
    from run import eligible_labels, grade, read, request_for, selected_cases, suite, validate_snapshot


def results(directories):
    rows = {}
    for root in directories:
        for path in root.glob("Q[0-9][0-9].json"):
            row = read(path)
            if path.stem in rows or row["id"] != path.stem:
                raise ValueError(f"Duplicate or mismatched result: {path.stem}")
            rows[path.stem] = row
    return rows


def original_order(run, papers):
    """Replay from pre-fusion PaperFlow ranks. Stored reviewed rows may already be fused."""
    rows = run["reviewed_rows"]
    ids = [r["paper_id"] for r in rows]
    if len(ids) != len(set(ids)) or not set(ids) <= papers.keys():
        raise ValueError("Duplicate or unknown reviewed paper")
    for row in rows:
        item = row["applicability_review"]
        if item["document_fingerprint"] != document_fingerprint(papers[row["paper_id"]]):
            raise ValueError("Changed reviewed document")
    return sorted(rows, key=lambda row: row["ranking_basis"]["score_rank"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--suite", choices=["v1", "v2", "v3", "v4", "v5"], default="v1")
    parser.add_argument("--baseline", type=Path, action="append", required=True)
    parser.add_argument("--prompt", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", action="append", help="Explicit frozen subset, repeated for each case")
    args = parser.parse_args()
    fixture = suite(args.suite)
    snapshot = read(args.snapshot)
    validate_snapshot(fixture, snapshot)
    source = snapshot["papers"]
    baseline, prompt = results(args.baseline), results(args.prompt)
    cases = selected_cases(fixture, args.case)
    required = {case["id"] for case in cases}
    if args.case and (set(args.case) != required or len(args.case) != len(cases)):
        parser.error("Unknown or repeated case in subset")
    if set(baseline) != required or (args.prompt and set(prompt) != required):
        parser.error("Each supplied run must cover the selected cases exactly once")
    rows = []
    for case in cases:
        case_id = case["id"]
        req = request_for(case, fixture["as_of"])
        labels = eligible_labels(case, req, source)
        saved = baseline[case_id]
        if any(run[case_id]["eligible_labels"].keys() != labels.keys() for run in (baseline, prompt) if run):
            raise ValueError(f"Changed candidate pool: {case_id}")
        papers = {
            pid: Candidate(
                paper_id=pid, paper_version=paper["version"], title=paper["title"], authors=paper["authors"],
                doi=None, arxiv_id=pid.removeprefix("arxiv:"), venue=None, published_at=paper["published"],
                date_basis="published_at", abstract=paper["abstract"], original_links=[paper["url"]],
                fulltext_links=[], sources=[], versions=[paper["version"]],
            )
            for pid in labels for paper in (source[pid.removeprefix("arxiv:")],)
        }
        ordered = order_reviewed_matches(req, original_order(saved, papers), papers)
        selected = select_recommendations(req, ordered)
        row = {"id": case_id, "split": case["split"], "baseline": grade(saved["recommendations"], labels),
               "hybrid": grade(selected, labels),
               "hybrid_ids": [value["paper_id"] for value in selected],
               "baseline_ids": [value["paper_id"] for value in saved["recommendations"]]}
        if case_id in prompt:
            original_order(prompt[case_id], papers)
            row["prompt"] = grade(prompt[case_id]["recommendations"], labels)
        hard = {"arxiv:" + pid for pid in case.get("hard_negative", {})}
        for variant, chosen in [("baseline", saved["recommendations"]), ("hybrid", selected)]:
            row[variant]["hard_hits"] = sorted(hard.intersection(item["paper_id"] for item in chosen))
        for name, run in (("baseline", baseline), ("prompt", prompt)):
            if run and run[case_id]["eligible_labels"] != labels:
                row[name+"_relabelled"] = [pid for pid, value in labels.items()
                                           if run[case_id]["eligible_labels"][pid] != value]
        rows.append(row)
    summary = {}
    for split, scoped in [("all", rows), *((name, [row for row in rows if row["split"] == name])
                            for name in ("development", "holdout"))]:
        summary[split] = {}
        for variant in ("baseline", "prompt", "hybrid"):
            values = [row[variant] for row in scoped if variant in row]
            if values:
                summary[split][variant] = {
                    "cases": len(values),
                    "score": round(sum(row["score"] for row in values) / len(values), 2),
                    "direct_papers": sum(row["direct_at_3"] for row in values),
                    "relevant_hits": sum(row["relevant_hits"] for row in values),
                    "relevant_total": sum(row["relevant_total"] for row in values),
                    "no_answer_cases": sum(row["nonempty_on_no_answer"] is not None for row in values),
                    "nonempty_on_no_answer": sum(row["nonempty_on_no_answer"] is True for row in values),
                    "false_direct": sum(len(row["false_direct"]) for row in values),
                }
    with args.output.open("x", encoding="utf8") as output:
        json.dump({"summary": summary, "questions": rows}, output, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
