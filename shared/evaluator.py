"""
Evaluator for oolong-synth tasks.

Handles four answer types, auto-detected from gold format:
  NUMERIC    — exact integer. Gold: '[19]' or '19'
  COMPARISON — phrase match. Gold: "['less common than']"
  TEMPORAL   — exact date string. Gold: "['January 2021']" or "['2021-03']"
  LABEL      — exact string match. Gold: "['abbreviation']" or "['correct']"
"""

from __future__ import annotations
import re


# ---------------------------------------------------------------------------
# Gold parsing helper
# ---------------------------------------------------------------------------

def _unwrap_gold(gold: str) -> str:
    """Strip list/quote wrapping from gold: "['less common than']" → "less common than"."""
    g = gold.strip()
    if g.startswith("[") and g.endswith("]"):
        g = g[1:-1].strip()
    g = g.strip("'\" ")
    return g.strip()


# ---------------------------------------------------------------------------
# NUMERIC
# ---------------------------------------------------------------------------

_INT_PATTERNS = [
    (re.compile(r"\bFINAL\(\s*(-?\d+)\s*\)", re.IGNORECASE),           "FINAL() call"),
    (re.compile(r"\bFINAL\([^)]*?(-?\d+)\s*\)", re.IGNORECASE),        "FINAL() with phrase"),
    (re.compile(r"\bAnswer\s*(?::|is)\s*(-?\d+)\b", re.IGNORECASE),    "Answer: phrase"),
    (re.compile(r"\b(?:result|count|total|sum)\s*(?:is|:|=)\s*(-?\d+)\b", re.IGNORECASE), "answer phrase"),
    (re.compile(r"=\s*(-?\d+)\s*(?:[.\n,]|$)", re.MULTILINE),          "assignment result"),
    (re.compile(r"^\s*(-?\d+)\s*$", re.MULTILINE),                     "bare integer on line"),
]


def _extract_integer(text: str) -> tuple[str | None, str]:
    if not text or not text.strip():
        return None, "empty response"
    text = text.strip()
    for pattern, label in _INT_PATTERNS:
        matches = pattern.findall(text)
        if len(matches) == 1:
            val = matches[0].strip()
            try:
                int(val)
                return val, f"extracted via: {label}"
            except ValueError:
                continue
    return None, "no unambiguous integer found"


def _evaluate_numeric(model_output: str, gold: str) -> dict:
    extracted, reason = _extract_integer(model_output)
    if extracted is None:
        return {"score": 0.0, "extracted": "", "gold": gold,
                "correct": False, "reason": reason, "mode": "numeric"}
    try:
        pred_int = int(extracted)
        g = _unwrap_gold(gold)
        gold_int = int(g)
    except ValueError as e:
        return {"score": 0.0, "extracted": extracted, "gold": gold,
                "correct": False, "reason": f"int parse failed: {e}", "mode": "numeric"}
    correct = pred_int == gold_int
    return {
        "score": 1.0 if correct else 0.0,
        "extracted": str(pred_int),
        "gold": str(gold_int),
        "correct": correct,
        "reason": reason,
        "mode": "numeric",
    }


# ---------------------------------------------------------------------------
# COMPARISON
# ---------------------------------------------------------------------------

_COMPARISON_KEYWORDS = ["more common", "less common", "same frequency",
                        "more frequent", "less frequent"]
_ALIASES = {
    "same frequency": ["same frequency", "equally common", "the same", "same frequency as"],
}


def _evaluate_comparison(model_output: str, gold: str) -> dict:
    phrase = _unwrap_gold(gold).lower()
    output_lower = model_output.lower()
    aliases = _ALIASES.get(phrase, [phrase])
    matched = any(alias in output_lower for alias in aliases)
    return {
        "score": 1.0 if matched else 0.0,
        "extracted": phrase if matched else "",
        "gold": phrase,
        "correct": matched,
        "reason": f"phrase match: {'found' if matched else 'not found'} '{phrase}'",
        "mode": "comparison",
    }


# ---------------------------------------------------------------------------
# TEMPORAL — exact match on date/period string
# ---------------------------------------------------------------------------

def _parse_datetime_date_gold(gold: str) -> list[str] | None:
    """
    Parse "[datetime.date(2023, 6, 29)]" into multiple date format strings for matching.
    Returns list of equivalent string representations, or None if not this format.
    """
    import calendar as _cal
    m = re.search(r'datetime\.date\((\d+),\s*(\d+),\s*(\d+)\)', gold)
    if not m:
        return None
    year, month, day = int(m.group(1)), int(m.group(2)), int(m.group(3))
    month_name = _cal.month_name[month]
    return [
        f"{month:02d}/{day:02d}/{year}",     # 06/29/2023
        f"{year}-{month:02d}-{day:02d}",     # 2023-06-29
        f"{month_name} {day}, {year}",        # June 29, 2023
        f"{month_name} {day:02d}, {year}",   # June 29, 2023 (zero-padded)
        f"{month_name[:3]} {day:02d}, {year}",  # Jun 29, 2023
        f"{day:02d}/{month:02d}/{year}",     # 29/06/2023 (DD/MM)
        f"{year}/{month:02d}/{day:02d}",     # 2023/06/29
    ]


def _evaluate_temporal(model_output: str, gold: str) -> dict:
    """
    Gold is a date/period string. Handles two gold formats:
      1. "['January 2021']"                   -> month/year string match
      2. "[datetime.date(2023, 6, 29)]"       -> specific date, multiple format match
    """
    output_lower = model_output.lower().strip()

    # Check if gold is a datetime.date object repr
    date_formats = _parse_datetime_date_gold(gold)
    if date_formats is not None:
        # Match any of the equivalent date formats in the model output
        matched = any(fmt.lower() in output_lower for fmt in date_formats)
        gold_display = date_formats[0]  # use MM/DD/YYYY as canonical display
        return {
            "score": 1.0 if matched else 0.0,
            "extracted": gold_display if matched else "",
            "gold": gold_display,
            "correct": matched,
            "reason": f"date match: {'found' if matched else 'not found'} '{gold_display}' (or equivalent)",
            "mode": "temporal",
        }

    # Regular string gold (month/year or before/after)
    gold_phrase = _unwrap_gold(gold).lower().strip()

    matched = (gold_phrase == output_lower) or (gold_phrase in output_lower)

    # Also try extracting via "Answer: X" pattern
    if not matched:
        m = re.search(r"\bAnswer\s*(?::|is)\s*(.+?)(?:\.|$)", model_output, re.IGNORECASE)
        if m:
            extracted = m.group(1).strip().lower()
            matched = gold_phrase in extracted or extracted in gold_phrase

    return {
        "score": 1.0 if matched else 0.0,
        "extracted": gold_phrase if matched else "",
        "gold": gold_phrase,
        "correct": matched,
        "reason": f"temporal match: {'found' if matched else 'not found'} '{gold_phrase}'",
        "mode": "temporal",
    }


# ---------------------------------------------------------------------------
# LABEL — exact string match (e.g. "['abbreviation']", "['correct']")
# ---------------------------------------------------------------------------

def _evaluate_label(model_output: str, gold: str) -> dict:
    """
    Gold is a label string. Case-insensitive word-boundary match in model output.
    Uses word boundaries to avoid 'correct' matching inside 'incorrect'.
    """
    gold_label = _unwrap_gold(gold).lower().strip()
    output_lower = model_output.lower().strip()
    # Exact match first, then word-boundary search to avoid substring false positives
    matched = (gold_label == output_lower) or bool(
        re.search(r'\b' + re.escape(gold_label) + r'\b', output_lower)
    )
    return {
        "score": 1.0 if matched else 0.0,
        "extracted": gold_label if matched else "",
        "gold": gold_label,
        "correct": matched,
        "reason": f"label match: {'found' if matched else 'not found'} '{gold_label}'",
        "mode": "label",
    }


# ---------------------------------------------------------------------------
# Auto-detect gold type and dispatch
# ---------------------------------------------------------------------------

def _detect_gold_type(gold: str) -> str:
    """
    Detect what kind of answer the gold is.
    Returns: "numeric", "comparison", "temporal", "label"
    """
    # datetime.date repr is always temporal
    if "datetime.date(" in gold:
        return "temporal"

    phrase = _unwrap_gold(gold).lower().strip()

    # Numeric: parseable as int
    try:
        int(phrase)
        return "numeric"
    except ValueError:
        pass

    # Comparison: contains comparison keywords
    if any(kw in phrase for kw in ["more common", "less common", "same frequency",
                                    "more frequent", "less frequent"]):
        return "comparison"

    # Temporal: contains month names, year patterns, or before/after
    month_names = ["january", "february", "march", "april", "may", "june",
                   "july", "august", "september", "october", "november", "december"]
    if any(m in phrase for m in month_names):
        return "temporal"
    if re.search(r"\b\d{4}\b", phrase):   # contains a 4-digit year
        return "temporal"
    if phrase in ("before", "after"):
        return "temporal"

    # Default: label (exact string match)
    return "label"


def evaluate_oolong_response(model_response: str, gold_answer: str) -> dict:
    """
    Evaluate a model response against a gold answer.
    Auto-detects answer type from gold format.

    Returns dict with keys:
        score, extracted, gold, correct, reason, mode
    """
    gold_type = _detect_gold_type(gold_answer)

    if gold_type == "numeric":
        return _evaluate_numeric(model_response, gold_answer)
    elif gold_type == "comparison":
        return _evaluate_comparison(model_response, gold_answer)
    elif gold_type == "temporal":
        return _evaluate_temporal(model_response, gold_answer)
    else:
        return _evaluate_label(model_response, gold_answer)


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    cases = [
        # NUMERIC
        ("FINAL(42)",                            "[42]",                    True),
        ("Answer: 17",                           "[17]",                    True),
        ("19",                                   "[19]",                    True),
        ("Answer: 12327",                        "[12327]",                 True),
        ("The answer is -5.",                    "[-5]",                    True),
        ("I think around 50",                    "[99]",                    False),
        ("",                                     "[5]",                     False),
        # COMPARISON
        ("Sports is less common than Sci/Tech",  "['less common than']",    True),
        ("X is more common than Y",              "['more common than']",    True),
        ("negative is more common",              "['more common']",         True),
        ("equally common",                       "['same frequency']",      True),
        ("Answer: less common",                  "['more common']",         False),
        # TEMPORAL
        ("Answer: January 2021",                 "['January 2021']",        True),
        ("January 2021",                         "['January 2021']",        True),
        ("The answer is March 2020",             "['March 2020']",          True),
        ("Answer: February 2019",                "['March 2020']",          False),
        ("before",                               "['before']",              True),
        # LABEL
        ("Answer: abbreviation",                 "['abbreviation']",        True),
        ("correct",                              "['correct']",             True),
        ("incorrect",                            "['correct']",             False),
    ]

    print("Evaluator self-test:")
    all_pass = True
    for resp, gold, expected in cases:
        r = evaluate_oolong_response(resp, gold)
        ok = r["correct"] == expected
        if not ok:
            all_pass = False
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] [{r['mode']:10s}] gold={gold:30s} → "
              f"extracted={r['extracted']!r:20s} correct={r['correct']} | {r['reason']}")
    print(f"\n{'All tests passed ✓' if all_pass else 'SOME TESTS FAILED ✗'}")