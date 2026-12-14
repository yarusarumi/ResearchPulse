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


def test_independent_questions_use_new_papers_and_leave_reserve_untouched():
    from benchmarks.recommendation.run import request_for, selected_cases

    old, new = suite("v2"), suite("v3")
    assert new["papers"].keys().isdisjoint(old["papers"])
    active = selected_cases(new)
    reserved = [c for c in new["cases"] if c["split"] == "reserve"]
    assert len(active) == 16 and len(reserved) == 4
    assert len({q["id"] for q in old["cases"] + new["cases"]}) == 54
    assert set().union(*(c["labels"] for c in active)).isdisjoint(
        set().union(*(c["labels"] for c in reserved)))
    assert selected_cases(new, ["Q51"]) == reserved[:1]
    assert set().union(*(c["labels"] for c in new["cases"])) == new["papers"].keys()
    for case in new["cases"]:
        assert set(case["labels"].values()) <= {0, 1, 2, 3}
        assert case["hard_negative"] and all(case["labels"][pid] < 2 and why.strip()
                                             for pid, why in case["hard_negative"].items())
        prompt = request_for(case, new["as_of"]).model_dump_json()
        assert all(note not in prompt for note in case["hard_negative"].values())
    offline = evaluate_titles("v3")
    assert offline["summary"]["all"]["answerable"] == 14
    assert [r["id"] for r in offline["questions"]] == [c["id"] for c in active]
    assert offline["summary"]["development"]["mean_ndcg_at_3"] is None
    assert grade([], {})["ndcg_at_3"] is None


def test_abstract_snapshot_uses_only_the_selected_public_version():
    import httpx

    from benchmarks.recommendation.fetch import read_landing

    page = """<meta name="citation_arxiv_id" content="2601.90001">
    <meta name="citation_title" content="Source &amp; Evidence">
    <meta name="citation_abstract" content="A fixed abstract.">
    <div class="submission-history">[v1] Thu, 1 Jan 2026 00:00:00 UTC
    <strong>[v2]</strong> Fri, 2 Jan 2026 00:00:00 UTC</div>"""

    def get(request):
        return httpx.Response(200, text=page)

    with httpx.Client(transport=httpx.MockTransport(get)) as client:
        as_of = "2026-12-14T00:00:00Z"
        row = read_landing(client, "2601.90001", "v2", as_of)
        assert row["published"] < row["updated"] and row["abstract"] == "A fixed abstract."
        assert row["title"] == "Source & Evidence"
        with pytest.raises(ValueError, match="version"):
            read_landing(client, "2601.90001", "v1", as_of)
        page = page.replace("A fixed abstract.", "")
        with pytest.raises(ValueError, match="Missing abstract"):
            read_landing(client, "2601.90001", "v2", as_of)


def test_new_reading_suite_separates_traps_missing_controls_and_missing_suggestions():
    from benchmarks.reading.evaluate import suite as reading_suite

    cases = reading_suite("v2")
    assert {c["paper_id"] for c in CASES}.isdisjoint(c["paper_id"] for c in cases)
    assert len({c["paper_id"] for c in cases}) == len(cases) == 8
    for case in cases:
        assert case["trap"].strip() and case["experiment_check"].strip()
        assert case["paper_id"].split(":")[1] + case["paper_version"] in case["source"]
    calibration = calibrate(cases)
    assert calibration["supported_accepted"] == calibration["contradictions_rejected"] == len(cases)
    inputs = {c["id"]: analysis_for(c) for c in cases}
    inputs["R09"]["research_suggestions"] = []
    reviews = evaluate(inputs, cases=cases)
    for row in reviews.values():
        row["facts"]["c1"] = {"correct": True, "points": ["method"]}
        for rating in row["suggestions"]:
            rating.update(insight=2, feasibility=2)
    with pytest.raises(ValueError, match="trap"):
        evaluate(inputs, reviews, cases=cases)
    for key, row in reviews.items():
        for rating in row["suggestions"]:
            rating.update(avoids_trap=key != "R10", passes_check=key != "R11")
    reviews["R12"]["facts"]["c1"]["correct"] = False
    results = evaluate(inputs, reviews, cases=cases)
    assert results["summary"]["experiments"] == {
        "papers": 8, "with_suggestion": 7, "with_passing_experiment": 4, "suggestions": 7, "traps_avoided": 6}
    with pytest.raises(ValueError, match="all frozen"):
        evaluate(inputs, reviews, cases=cases + cases[:1])


def test_comparison_suite_keeps_previous_reserve_frozen_and_never_sends_annotations():
    from benchmarks.recommendation.run import request_for, selected_cases

    old, current = suite("v3"), suite("v4")
    previous = [c for c in old["cases"] if c["split"] == "reserve"]
    assert current["papers"] == old["papers"]
    assert current["cases"][:4] == [dict(c, split="holdout") for c in previous]
    assert len({c["id"] for c in current["cases"]}) == 16
    assert not {c["id"] for c in selected_cases(old)} & {c["id"] for c in current["cases"]}
    cases = selected_cases(current)
    assert [c["id"] for c in cases] == [f"Q{i}" for i in range(51, 65)]
    assert sum(2 in c["labels"].values() and 3 in c["labels"].values() for c in cases) == 8
    assert evaluate_titles("v4")["summary"]["all"]["answerable"] == 12
    for c in current["cases"]:
        assert c["labels"].keys() <= current["papers"].keys()
        payload = request_for(c, current["as_of"]).model_dump_json()
        assert all(c["labels"][k] < 2 and text not in payload for k, text in c["hard_negative"].items())


def test_reading_controls_have_distinct_papers_and_versioned_source_anchors():
    from benchmarks.reading.evaluate import suite as reading_suite

    cases = reading_suite("v3")
    used = {c["paper_id"] for c in CASES + reading_suite("v2")}
    assert len({c["paper_id"] for c in cases} - used) == len(cases) == 6
    for c in cases:
        assert c["paper_id"].split(":")[1] + c["paper_version"] + "#page=" in c["source"]
        assert c["trap"] and c["experiment_check"] and set(c["required"]) == {"scope", "method"}
    checks = calibrate(cases)
    assert checks["supported_accepted"] == checks["contradictions_rejected"] == len(cases)
