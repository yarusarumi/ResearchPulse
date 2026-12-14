"""Conservative shape checks for parser tables, not an accuracy or visual validator."""
import re


def _rows(text):
    rows = [[cell.strip() for cell in line.strip().strip("|").split("|")]
            for line in text.splitlines() if line.strip().startswith("|")]
    return [row for row in rows if not all(re.fullmatch(r"[:\- ]+", cell) for cell in row)]


def column_conflict(text, quote):
    """Check explicit metric/value pairs only when the quoted table has a unique, simple header."""
    rows = _rows(quote)
    if len(rows) < 2 or len({len(row) for row in rows}) != 1:
        return False
    headers = [h.casefold() for h in rows[0]]
    for index, header in enumerate(headers[1:], 1):
        if not re.fullmatch(r"[a-z][a-z0-9_-]{2,40}", header) or headers.count(header) != 1:
            continue
        pattern = (r"(?<![a-z0-9_-])" + re.escape(header)
                   + r"\s*(?:得分|分数|结果|score)?\s*(?:为|是|[=:：]|is)\s*([+−-]?\d+(?:\.\d+)?)(?![.\d%])")
        for match in re.finditer(pattern, text, re.IGNORECASE):
            value = match[1]
            if any(value in row[1:] for row in rows[1:]) and all(row[index] != value for row in rows[1:]):
                return True
    return False


def table_quality(text):
    rows = _rows(text)
    flags = []
    if len(rows) < 2:
        flags.append("table_rows_missing")
    else:
        widths = {len(row) for row in rows}
        if len(widths) > 1:
            flags.append("table_column_counts_inconsistent")
        if len(rows[0]) < 2:
            flags.append("single_column_table_needs_visual_review")
        if len(rows) == 2 and max(len(cell) for cell in rows[1]) > 180:
            flags.append("possible_collapsed_table_rows")
    return {"status": "needs_visual_review" if flags else "shape_check_only",
        "quality_flags": flags, "body_rows": max(0, len(rows) - 1),
        "limitation": "Well-shaped rows do not prove correct cells, symbols, units, headings or footnotes"}
