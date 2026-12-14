"""Calibrate the literal gate, or score an independent review of saved reading outputs."""
import argparse
import json
from pathlib import Path

from neuroei.paper_analysis import Claim, Reading, check_reading, digest

CASES = json.loads(Path(__file__).with_name("cases-v1.json").read_text(encoding="utf8"))
DIMENSIONS = ("事实准确性", "证据完整性", "研究启发性", "实验可行性")


def calibrate():
    rows = []
    for case in CASES:
        record = {"evidence_id": "passage", "text": case["quote"]}
        row = {"id": case["id"], "source": case["source"]}
        for kind in ("supported", "contradiction"):
            claim = Claim(claim_id="c1", kind="paper_conclusion", experimental=False, conditions={},
                          text=case[kind], supports=[{"evidence_id": "passage", "quote": case["quote"]}])
            reading = Reading(problem=[], methods=[], findings=["c1"], limitations=[], claims=[claim],
                              research_suggestions=[], relevance_to_questions={"q": ["c1"]}, unanswered=[])
            _, rejected, _ = check_reading(reading, [record], ["q"])
            row[kind+"_errors"] = rejected[0]["reasons"] if rejected else []
        rows.append(row)
    return {"mode": "synthetic_calibration", "papers": len(rows), "challenges": 2*len(rows),
            "supported_accepted": sum(not row["supported_errors"] for row in rows),
            "contradictions_rejected": sum(bool(row["contradiction_errors"]) for row in rows),
            "dimensions": DIMENSIONS, "rows": rows}


def prepare(case, analysis):
    if any(case[key] != analysis[key] for key in ("paper_id", "paper_version")):
        raise ValueError("Wrong paper or version")
    facts = {c["claim_id"]: {"correct": None, "points": []} for c in analysis["claims"]}
    if len(facts) != len(analysis["claims"]):
        raise ValueError("Ambiguous claim ID")
    return {"input_id": digest([case, analysis]), "facts": facts,
            "suggestions": [{"insight": None, "feasibility": None} for _ in analysis["research_suggestions"]]}


def assess(case, analysis, review):
    """A correct fact may lack evidence. Only a verified, attributed claim covers a required point."""
    expected = prepare(case, analysis)
    if (review["input_id"] != expected["input_id"] or review["facts"].keys() != expected["facts"].keys()
            or len(review["suggestions"]) != len(expected["suggestions"])):
        raise ValueError("Review does not match the frozen reading")
    evidence = [e for e in analysis["evidence"] if all(e.get(k) == case[k] for k in ("paper_id", "paper_version"))]
    claims = [Claim.model_validate({k: c[k] for k in Claim.model_fields if k in c}) for c in analysis["claims"]]
    reading = Reading(problem=[], methods=[], findings=analysis.get("findings", []), limitations=[], claims=claims,
                      research_suggestions=[], relevance_to_questions={}, unanswered=[])
    accepted, _, _ = check_reading(reading, evidence, [])
    linked = {c["claim_id"] for c in accepted}
    accurate, covered = set(), set()
    for cid, verdict in review["facts"].items():
        if type(verdict["correct"]) is not bool or not set(verdict["points"]) <= case["required"].keys():
            raise ValueError("Explicit fact judgement and known evidence points required")
        if verdict["correct"]:
            accurate.add(cid)
            if cid in linked:
                covered.update(verdict["points"])

    ideas, feasible = [], []
    for item, rating in zip(analysis["research_suggestions"], review["suggestions"], strict=True):
        grounded = bool(item["claim_ids"]) and set(item["claim_ids"]) <= (accurate & linked)
        for key, scores in (("insight", ideas), ("feasibility", feasible)):
            value = rating[key]
            if type(value) is not int or value not in (0, 1, 2):
                raise ValueError("Score each suggestion from 0 to 2")
            scores.append(value if grounded else 0)

    return {"id": case["id"], "facts": len(claims), "suggestions": len(ideas),
            "missing_points": sorted(case["required"].keys()-covered),
            "accuracy": len(accurate)/len(claims) if claims else None,
            "evidence": len(covered)/len(case["required"]),
            "insight": sum(ideas)/(2*len(ideas)) if ideas else None,
            "feasibility": sum(feasible)/(2*len(feasible)) if feasible else None}


def evaluate(inputs, reviews=None):
    ids = {case["id"] for case in CASES}
    if set(inputs) != ids or (reviews is not None and set(reviews) != ids):
        raise ValueError("Expected all frozen reading IDs exactly once")
    if reviews is None:
        return {c["id"]: prepare(c, inputs[c["id"]]) for c in CASES}
    rows = [assess(c, inputs[c["id"]], reviews[c["id"]]) for c in CASES]
    summary = {}
    for field in ("accuracy", "evidence", "insight", "feasibility"):
        values = [r[field] for r in rows if r[field] is not None]
        summary[field] = {"papers": len(values), "mean": sum(values)/len(values) if values else None}
    return {"mode": "reviewed", "summary": summary, "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analyses", type=Path)
    parser.add_argument("--review", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.review and not args.analyses:
        parser.error("--review requires --analyses")
    report = (evaluate(json.loads(args.analyses.read_text("utf8")),
                       json.loads(args.review.read_text("utf8")) if args.review else None)
              if args.analyses else calibrate())
    with args.output.open("x", encoding="utf8") as output:
        json.dump(report, output, ensure_ascii=False, indent=2)
    if not args.analyses and not report["supported_accepted"] == report["contradictions_rejected"] == len(CASES):
        raise SystemExit("Calibration failed; inspect the saved report")
