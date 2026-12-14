"""Regression contracts for data frozen before model dispatch and post-reading review."""
import json

import pytest

from benchmarks.reading.evaluate import CASES, assess, calibrate, evaluate, prepare
from benchmarks.recommendation.compare import results
from benchmarks.recommendation.offline import evaluate_titles
from benchmarks.recommendation.run import grade, suite, validate_snapshot
from neuroei.paper_analysis import Reading, check_reading


def test_question_library_keeps_original_split_and_hard_negatives():
    first, expanded = suite("v1"), suite("v2")
    questions = expanded["cases"]
    assert questions[:len(first["cases"])] == first["cases"]
    assert len({q["id"] for q in questions}) == len(questions) == 34
    assert set(expanded["papers"]) == set().union(*(q["labels"] for q in questions))
    for case in questions[10:]:
        assert case["hard_negative"] and all(case["labels"][pid] < 2 and note.strip()
                                             for pid, note in case["hard_negative"].items())
    report = evaluate_titles()
    assert report["summary"]["all"]["answerable"] == 30
    assert report["summary"]["holdout"]["cases"] == 12


def test_frozen_paper_identity_and_duplicate_results(tmp_path):
    data = {"version": "test", "papers": {"1": "v1"}}
    snapshot = {"cases_version": "test", "papers": {
        "1": {"paper_id": "arxiv:2", "version": "v1", "url": "https://arxiv.org/abs/1v1"}}}
    with pytest.raises(ValueError, match="identity"):
        validate_snapshot(data, snapshot)
    (tmp_path / "Q01.json").write_text(json.dumps({"id": "Q01"}), encoding="utf8")
    with pytest.raises(ValueError, match="Duplicate"):
        results([tmp_path, tmp_path])


def test_no_answer_cannot_be_gamed_with_duplicates_or_extra_predictions():
    with pytest.raises(ValueError):
        grade([{"paper_id": "a"}]*2, {"a": 1})
    with pytest.raises(ValueError):
        grade([{"paper_id": i} for i in "abcd"], dict.fromkeys("abcd", 3))
    assert grade([{"paper_id": "a", "applicability_review": {"applicability": "reference"}}],
                 {"a": 3})["direct_at_3"] == 0


def reading(text, quote):
    return Reading(problem=[], methods=["c1"], findings=[], limitations=[], relevance_to_questions={},
                   claims=[{"claim_id": "c1", "text": text, "kind": "paper_conclusion", "experimental": False,
                            "conditions": {}, "supports": [{"evidence_id": "e1", "quote": quote}]}],
                   research_suggestions=[], unanswered=[])


@pytest.mark.parametrize(("quote", "text", "valid"), [
    ("about 0.37 bits per parameter", "平均每个参数节约 0.37 GB。", False),
    ("about 0.37 bits per parameter", "平均节约 0.37 比特。", True),
    ("latency was 15 ms", "延迟为15秒。", False),
    ("latency was 15 ms", "延迟为 15 毫秒。", True),
    ("a gain of 15 percentage points", "收益为 15%。", False),
    ("a gain of 15%", "提高 15 个百分点。", False),
])
def test_numbers_cannot_switch_explicit_units(quote, text, valid):
    accepted, _, _ = check_reading(reading(text, quote), [{"evidence_id": "e1", "text": quote}], [])
    assert bool(accepted) == valid


def test_colliding_block_ids_cannot_override_the_original_quote():
    records = [{"evidence_id": "e1", "text": text} for text in ("original", "unrelated correction")]
    accepted, _, _ = check_reading(reading("来自另一段文字", records[-1]["text"]), records, [])
    assert not accepted


def analysis_for(case):
    claim = reading(case["supported"], case["quote"]).claims[0].model_dump()
    identity = {k: case[k] for k in ("paper_id", "paper_version")}
    return {**identity, "claims": [claim], "evidence": [{**identity, "evidence_id": "e1", "text": case["quote"]}],
            "research_suggestions": [{"text": "保持模型不变，仅改变部署方式。", "claim_ids": ["c1"]}]}


def test_reading_calibration_and_independent_review_metrics():
    calibration = calibrate()
    assert calibration["supported_accepted"] == calibration["contradictions_rejected"] == len(CASES)
    analyses = {c["id"]: analysis_for(c) for c in CASES}
    reviews = evaluate(analyses)
    with pytest.raises(ValueError, match="judgement"):
        evaluate(analyses, reviews)
    for item in reviews.values():
        item["facts"]["c1"] = {"correct": True, "points": ["method"]}
        item["suggestions"][0] = {"insight": 1, "feasibility": 2}
    report = evaluate(analyses, reviews)
    assert [report["summary"][key]["mean"] for key in ("accuracy", "evidence", "insight", "feasibility")] == [
        1, .5, .5, 1]
    analyses["R01"]["claims"][0]["text"] = "这是一份改过的报告"
    with pytest.raises(ValueError, match="frozen"):
        evaluate(analyses, reviews)


def test_review_does_not_reward_suggestions_based_on_foreign_evidence():
    case = CASES[0]
    analysis = analysis_for(case)
    analysis["evidence"][0]["paper_version"] = "v100"
    review = prepare(case, analysis)
    review["facts"]["c1"] = {"correct": True, "points": ["method", "scope"]}
    review["suggestions"][0] = {"insight": 2, "feasibility": 2}
    row = assess(case, analysis, review)
    assert row["accuracy"] == 1 and row["evidence"] == row["insight"] == row["feasibility"] == 0


def test_missing_readings_and_absent_suggestions_are_not_perfect_scores():
    with pytest.raises(ValueError, match="all frozen"):
        evaluate({})
    case = CASES[0]
    analysis = {**analysis_for(case), "claims": [], "research_suggestions": []}
    report = assess(case, analysis, prepare(case, analysis))
    assert report["accuracy"] is None and report["evidence"] == 0 and report["feasibility"] is None
