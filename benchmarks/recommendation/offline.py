"""Repeatable title retrieval baseline. No abstracts, reviewer, weights or API keys."""
import argparse
import json
from pathlib import Path

from rank_bm25 import BM25Okapi

from neuroei.research import tokenize

if __package__:
    from .run import K, eligible_labels, grade, read, request_for, selected_cases, suite
else:
    from run import K, eligible_labels, grade, read, request_for, selected_cases, suite


def evaluate_titles(version="v2"):
    data = suite(version)
    pool = "v3" if version == "v4" else version
    titles = read(Path(__file__).with_name(f"titles-{pool}.json"))
    if titles.keys() != data["papers"].keys():
        raise ValueError("Title pool does not match version manifest")
    papers = {pid: {"published": row[0]} for pid, row in titles.items()}
    rows = []
    for case in selected_cases(data):
        request = request_for(case, data["as_of"])
        labels = eligible_labels(case, request, papers)
        ids = sorted(labels)
        ranker = BM25Okapi([tokenize(titles[pid.removeprefix("arxiv:")][1]) for pid in ids])
        scores = ranker.get_scores(tokenize(" ".join(request.queries)))
        # A title alone cannot warrant a direct-evidence label.
        order = sorted(range(len(ids)), key=lambda i: -scores[i])
        top = [ids[i] for i in order if scores[i] > 0][:K]
        measured = grade([{"paper_id": pid} for pid in top], labels)
        hard = {"arxiv:"+pid for pid in case.get("hard_negative", {})}
        rows.append({"id": case["id"], "split": case["split"], "top": top,
                     "ndcg_at_3": measured["ndcg_at_3"], "hard_hits": sorted(set(top) & hard)})
    summary = {}
    for split in ("all", "development", "holdout"):
        group = [r for r in rows if split == "all" or r["split"] == split]
        scored = [r["ndcg_at_3"] for r in group if r["ndcg_at_3"] is not None]
        summary[split] = {"cases": len(group), "answerable": len(scored),
                          "mean_ndcg_at_3": round(sum(scored)/len(scored), 4) if scored else None,
                          "hard_hits": sum(bool(r["hard_hits"]) for r in group)}
    return {"suite": data["version"], "method": "title-bm25", "summary": summary, "questions": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--suite", choices=["v2", "v3", "v4", "v5"], default="v2")
    args = parser.parse_args()
    report = evaluate_titles(args.suite)
    if args.output:
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
    print(json.dumps(report["summary"], indent=2))
