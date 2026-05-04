"""
Evaluator for LongBench-v2 Code repo QA.
Gold answer is always A, B, C, or D.
"""
from __future__ import annotations
import re

_PATTERNS = [
    re.compile(r"^([A-D])\s*$", re.MULTILINE),
    re.compile(r"\bthe\s+answer\s+is\s+([A-D])\b", re.IGNORECASE),
    re.compile(r"\banswer(?:\s+is)?[:\s]+([A-D])\b", re.IGNORECASE),
    re.compile(r"\(([A-D])\)"),
    re.compile(r"^([A-D])[).]\s", re.MULTILINE),
    re.compile(r"\bcorrect\s+(?:answer\s+is\s+)?([A-D])\b", re.IGNORECASE),
    re.compile(r"\b([A-D])\b"),
]


def evaluate_response(model_response: str, gold_answer: str) -> dict:
    """
    Evaluate a model response for a multiple-choice question.
    Gold is a single letter: A, B, C, or D.
    """
    gold = gold_answer.strip().upper()
    output = model_response.strip()

    extracted = None
    for pat in _PATTERNS:
        m = pat.search(output)
        if m:
            extracted = m.group(1).upper()
            break

    if extracted is None:
        return {
            "score": 0.0, "extracted": "", "gold": gold,
            "correct": False, "reason": "no A/B/C/D found in output",
        }

    correct = extracted == gold
    return {
        "score": 1.0 if correct else 0.0,
        "extracted": extracted,
        "gold": gold,
        "correct": correct,
        "reason": f"extracted '{extracted}', gold '{gold}'",
    }


if __name__ == "__main__":
    cases = [
        ("A", "A", True),
        ("The answer is B", "B", True),
        ("Answer: C", "C", True),
        ("(D) is correct", "D", True),
        ("I think A is right", "B", False),
        ("", "A", False),
    ]
    print("Evaluator tests:")
    for resp, gold, expected in cases:
        r = evaluate_response(resp, gold)
        ok = r["correct"] == expected
        print(f"  {'OK' if ok else 'FAIL'} {resp!r:30s} -> {r['extracted']} | {r['reason']}")