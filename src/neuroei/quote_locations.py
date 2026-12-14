"""Exact quote binding and separate presentation-only migration diagnostics."""
import re

_QUANTITY = re.compile(r"[+\-−–]?(?:\d+(?:,\d{3})*(?:\.\d+)?|\.\d+)(?:[eE][+\-−–]?\d+)?")


SUPPLEMENT = r"((?<![a-z0-9_])supplementary\s+|补充\s*)?"
REFERENCE_NUMBER = r"(s?\d+(?:\.\d+)*[a-z]?|[IVXLCDM]+)(?![a-z0-9_]|\.\d)"


def reference_number(prefix, number):
    """Treat Supplementary Table 1 and Table S1 as the same reference, distinct from Table 1."""
    return 'S' + number.upper().removeprefix('S') if prefix else number.upper()


def contains_label(label, text):
    """Require whole ASCII method names, including when embedded in Chinese prose."""
    if not label.strip():
        return False
    left = r'(?<![A-Za-z0-9_])' if re.match(r'[A-Za-z0-9_]', label) else ''
    right = r'(?![A-Za-z0-9_])' if re.search(r'[A-Za-z0-9_]$', label) else ''
    return bool(re.search(left + re.escape(label) + right, text))


def presentation_text(text):
    # Only prose typography: do not normalize signs, decimals, equations or units.
    text = re.sub(r"(?<=[A-Za-z])[\u2010\u2011\u2013](?=[A-Za-z])", "-", text)
    text = re.sub(r"(?<=[A-Za-z)])\s+([.,;:!?])(?=\s|$)", r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


def quote_start(quote, text, *, start=0, end=None):
    """Search a supplied interval, checking numbers against the complete source."""
    end = len(text) if end is None else end
    if not quote or not 0 <= start < end <= len(text) or text.find(quote, start, end) < 0:
        return -1
    if quote == text:
        return 0
    interior = {pos for number in _QUANTITY.finditer(text) for pos in range(number.start() + 1, number.end())}
    return next((m.start() for m in re.compile(re.escape(quote)).finditer(text, start, end)
                 if m.start() not in interior and m.end() not in interior), -1)


def contains_quote(quote, text):
    """Allow layout whitespace, but never cut either edge through a number."""
    return quote_start(" ".join(quote.split()), " ".join(text.split())) >= 0


def locate_quote(quote, records, *, original_records=(), expected_anchor=None):
    target = presentation_text(quote)
    result = {"status": "unresolved", "block_ids": [], "original_anchors": [],
              "original_text": None, "expected_anchor": expected_anchor,
              "source_anchor_found": False,
              "historical_anchor_mismatch": False, "semantic_verified": False}
    if not target:
        return result
    hits = [(anchor, text) for anchor, text in original_records if contains_quote(target, presentation_text(text))]
    original_by_anchor = dict(original_records)
    result["source_anchor_found"] = expected_anchor in original_by_anchor
    result["original_text"] = original_by_anchor.get(expected_anchor)
    result["original_anchors"] = [anchor for anchor, _ in hits]
    if hits:
        result["original_text"] = next((t for a, t in hits if a == expected_anchor), hits[0][1])
        result["historical_anchor_mismatch"] = bool(expected_anchor and expected_anchor not in result["original_anchors"])
    exact = [r["block_id"] for r in records if contains_quote(quote, r["text"])]
    if exact:
        return {**result, "status": "exact", "block_ids": exact}
    formatted = [r["block_id"] for r in records if contains_quote(target, presentation_text(r["text"]))]
    if formatted:
        return {**result, "status": "presentation", "block_ids": formatted}
    for i, first in enumerate(records):
        span = [first]
        for following in records[i + 1:i + 3]:
            previous_number = re.fullmatch(r"#/texts/(\d+)", span[-1]["block_id"])
            next_number = re.fullmatch(r"#/texts/(\d+)", following["block_id"])
            if (not previous_number or not next_number or
                    int(next_number[1]) != int(previous_number[1]) + 1 or
                    following.get("section") != first.get("section")):
                break
            span.append(following)
            if contains_quote(target, presentation_text(" ".join(r["text"] for r in span))):
                return {**result, "status": "adjacent", "block_ids": [r["block_id"] for r in span]}
    return {**result, "status": "original_only" if hits else "unresolved"}


def original_html_records(html):
    # Reuse existing located HTML parser for diagnostic comparison only, not table/fulltext fallback.
    from .html_reader import ArxivHTML

    parser = ArxivHTML()
    parser.feed(html)
    return parser.records
