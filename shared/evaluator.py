"""
Evaluator for oolong-synth tasks.

Handles two answer types:
  NUMERIC    — exact integer match. Gold stored as '[19]', model outputs '19' or 'FINAL(19)'.
  COMPARISON — phrase match. Gold stored as "['less common than']",
               model outputs natural language containing the phrase.

The evaluate_oolong_response() function auto-detects which mode to use
based on the gold answer format.
"""

from __future__ import annotations
import re


# ---------------------------------------------------------------------------
# NUMERIC extraction
# ---------------------------------------------------------------------------

_INT_PATTERNS = [
    # FINAL(42) — highest confidence
    (re.compile(r"\bFINAL\(\s*(-?\d+)\s*\)", re.IGNORECASE), "FINAL() call"),
    # FINAL(Answer: 42) or FINAL(count: 42)
    (re.compile(r"\bFINAL\([^)]*?(-?\d+)\s*\)", re.IGNORECASE), "FINAL() with phrase"),
    # "Answer: 42" or "Answer is 42"
    (re.compile(r"\bAnswer\s*(?::|is)\s*(-?\d+)\b", re.IGNORECASE), "Answer: phrase"),
    # "result/count/total/sum: 42"
    (re.compile(r"\b(?:result|count|total|sum)\s*(?:is|:|=)\s*(-?\d+)\b", re.IGNORECASE), "answer phrase"),
    # "= 42" at end of line
    (re.compile(r"=\s*(-?\d+)\s*(?:[.\n,]|$)", re.MULTILINE), "assignment result"),
    # Bare integer on its own line
    (re.compile(r"^\s*(-?\d+)\s*$", re.MULTILINE), "bare integer on line"),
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
        # Multiple matches = ambiguous, try next pattern
    return None, "no unambiguous integer found"


def _parse_gold_int(gold: str) -> int | None:
    """Parse gold answer like '[19]' or '19' or '[-5]' to int."""
    g = gold.strip()
    if g.startswith("[") and g.endswith("]"):
        g = g[1:-1].strip()
    g = g.strip("'\" ")
    try:
        return int(g)
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# COMPARISON matching
# ---------------------------------------------------------------------------

_COMPARISON_PHRASES = [
    "more common than",
    "less common than",
    "same frequency as",
    "more common",
    "less common",
    "same frequency",
]

# Canonical forms — model may say these equivalents
_ALIASES = {
    "same frequency": ["same frequency", "equally common", "the same"],
}


def _parse_gold_phrase(gold: str) -> str | None:
    """Parse gold like "['less common than']" → "less common than"."""
    g = gold.strip()
    if g.startswith("[") and g.endswith("]"):
        g = g[1:-1].strip()
    g = g.strip("'\" ")
    return g.lower().strip() if g else None


def _evaluate_comparison(model_output: str, gold: str) -> dict:
    phrase = _parse_gold_phrase(gold)
    if phrase is None:
        return {"score": 0.0, "extracted": "", "gold": gold,
                "correct": False, "reason": "could not parse gold phrase"}

    output_lower = model_output.lower()

    # Check aliases first
    aliases = _ALIASES.get(phrase, [phrase])
    matched = any(alias in output_lower for alias in aliases)

    # Also check if a longer phrase contains the gold phrase
    # e.g. gold="more common", output has "more common than" — still correct
    if not matched and phrase in output_lower:
        matched = True

    return {
        "score":     1.0 if matched else 0.0,
        "extracted": phrase if matched else "",
        "gold":      phrase,
        "correct":   matched,
        "reason":    f"phrase match: {'found' if matched else 'not found'} '{phrase}' in output",
    }


# ---------------------------------------------------------------------------
# Auto-detect and dispatch
# ---------------------------------------------------------------------------

def _is_comparison_gold(gold: str) -> bool:
    """Return True if gold answer looks like a comparison phrase, not an integer."""
    phrase = _parse_gold_phrase(gold)
    if phrase is None:
        return False
    # If it's parseable as int, it's NUMERIC
    try:
        int(phrase)
        return False
    except ValueError:
        pass
    # If it contains a comparison keyword, it's COMPARISON
    return any(kw in phrase for kw in ["common", "frequency", "more", "less", "same"])


def evaluate_oolong_response(model_response: str, gold_answer: str) -> dict:
    """
    Evaluate a model response against gold answer.
    Auto-detects NUMERIC vs COMPARISON based on gold format.

    Returns dict:
        score      float   1.0 correct, 0.0 wrong
        extracted  str     what was extracted from model output
        gold       str     normalised gold value
        correct    bool
        reason     str     explanation
        mode       str     "numeric" or "comparison"
    """
    if _is_comparison_gold(gold_answer):
        result = _evaluate_comparison(model_response, gold_answer)
        result["mode"] = "comparison"
        return result

    # NUMERIC mode
    extracted, reason = _extract_integer(model_response)
    if extracted is None:
        return {"score": 0.0, "extracted": "", "gold": gold_answer,
                "correct": False, "reason": reason, "mode": "numeric"}

    try:
        pred_int = int(extracted)
        gold_int = _parse_gold_int(gold_answer)
        if gold_int is None:
            return {"score": 0.0, "extracted": extracted, "gold": gold_answer,
                    "correct": False, "reason": f"could not parse gold as int: {gold_answer!r}",
                    "mode": "numeric"}
    except ValueError as e:
        return {"score": 0.0, "extracted": extracted, "gold": gold_answer,
                "correct": False, "reason": f"int parse failed: {e}", "mode": "numeric"}

    correct = pred_int == gold_int
    return {
        "score":     1.0 if correct else 0.0,
        "extracted": str(pred_int),
        "gold":      str(gold_int),
        "correct":   correct,
        "reason":    reason,
        "mode":      "numeric",
    }


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    cases = [
        # NUMERIC
        ("FINAL(42)",                            "[42]",                   True),
        ("Answer: 17",                           "[17]",                   True),
        ("19",                                   "[19]",                   True),
        ("8",                                    "[8]",                    True),
        ("Answer: 12327",                        "[12327]",                True),
        ("The answer is -5.",                    "[-5]",                   True),
        ("I think around 50",                    "[99]",                   False),
        ("",                                     "[5]",                    False),
        # COMPARISON
        ("Answer: Sports is less common than X", "['less common than']",   True),
        ("Answer: X is more common than Y",      "['more common than']",   True),
        ("negative is more common",              "['more common']",        True),
        ("Answer: equally common",               "['same frequency']",     True),
        ("Answer: less common",                  "['more common']",        False),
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
              f"extracted={r['extracted']!r:15s} correct={r['correct']} | {r['reason']}")
    print(f"\n{'All tests passed ✓' if all_pass else 'SOME TESTS FAILED ✗'}")