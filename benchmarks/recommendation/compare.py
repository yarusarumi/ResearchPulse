"""Recompute scores on fixed judgements and replay the production ranking change."""
import argparse
import json
from pathlib import Path

from neuroei.discovery import select_recommendations
from neuroei.discovery_contract import Candidate
from neuroei.discovery_reviewed_ranker import order_reviewed_matches

from run import CASES, eligible_labels, grade, read, request_for


def results(directories):
    return {path.stem: read(path) for root in directories for path in root.glob("Q[0-9][0-9].json")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, action="append", required=True)
    parser.add_argument("--prompt", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = read(args.snapshot)["papers"]
    fixture = read(CASES)
    baseline, prompt = results(args.baseline), results(args.prompt)
    rows = []
    for case in fixture["cases"]:
        case_id = case["id"]
        if case_id not in baseline:
            continue
        req = request_for(case, fixture["as_of"])
        labels = eligible_labels(case, req, source)
        saved = baseline[case_id]
        papers = {
            pid: Candidate(
                paper_id=pid, paper_version=paper["version"], title=paper["title"], authors=paper["authors"],
                doi=None, arxiv_id=pid.removeprefix("arxiv:"), venue=None, published_at=paper["published"],
                date_basis="published_at", abstract=paper["abstract"], original_links=[paper["url"]],
                fulltext_links=[], sources=[], versions=[paper["version"]],
            )
            for pid in labels for paper in (source[pid.removeprefix("arxiv:")],)
        }
        ordered = order_reviewed_matches(req, saved["reviewed_rows"], papers)
        selected = select_recommendations(req, ordered)
        row = {"id": case_id, "split": case["split"], "baseline": grade(saved["recommendations"], labels),
               "hybrid": grade(selected, labels),
               "hybrid_ids": [value["paper_id"] for value in selected],
               "baseline_ids": [value["paper_id"] for value in saved["recommendations"]]}
        if case_id in prompt:
            row["prompt"] = grade(prompt[case_id]["recommendations"], labels)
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
                    "false_direct": sum(len(row["false_direct"]) for row in values),
                }
    args.output.write_text(json.dumps({"summary": summary, "questions": rows}, ensure_ascii=False, indent=2),
                           encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
