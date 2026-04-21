"""
Dataset loader for agent spawning experiments.

dataset_type options:
  "synth"        — oolongbench/oolong-synth
  "hard"         — hard synthetic tasks (generated locally)
  "longbench_code" — LongBench-v2 Code Repository Understanding subset

answer_types for "synth":
  "ANSWER_TYPE.NUMERIC"    — counting tasks  (easiest)
  "ANSWER_TYPE.COMPARISON" — comparison tasks
  "ANSWER_TYPE.TEMPORAL"   — temporal/date tasks (hardest)
  "ANSWER_TYPE.LABEL"      — label prediction tasks
"""

from __future__ import annotations
import random
from typing import Literal


# ---------------------------------------------------------------------------
# OOLONG synth loader
# ---------------------------------------------------------------------------

def _load_oolong_synth(
    num_samples: int,
    seed: int = 42,
    answer_types: list[str] | None = None,
    task_group: str | None = None,
    split: str = "test",
    min_context_tokens: int | None = None,
    max_context_tokens: int | None = None,
) -> list[dict]:
    try:
        from datasets import load_dataset
    except ImportError:
        raise ImportError("Run: pip install datasets")

    if answer_types is None:
        answer_types = ["ANSWER_TYPE.NUMERIC"]

    ds = load_dataset("oolongbench/oolong-synth", split=split)
    print(f"[dataset] oolong-synth split={split!r}  total rows: {len(ds)}")

    # Show available values on first load
    all_types  = sorted(set(str(r.get("answer_type", "")) for r in ds))
    all_groups = sorted(set(str(r.get("dataset", ""))     for r in ds))
    print(f"[dataset] answer_types available: {all_types}")
    print(f"[dataset] task groups available:  {all_groups}")

    # Filter by answer_type
    rows = [r for r in ds if str(r.get("answer_type", "")) in answer_types]
    print(f"[dataset] After answer_types={answer_types}: {len(rows)} rows")

    # Optionally filter by task group
    if task_group is not None:
        rows = [r for r in rows if str(r.get("dataset", "")).lower() == task_group.lower()]
        print(f"[dataset] After task_group={task_group!r}: {len(rows)} rows")

    # Optionally filter by context length (token count)
    if min_context_tokens is not None:
        rows = [r for r in rows if r.get("context_len", 0) >= min_context_tokens]
        print(f"[dataset] After min_context_tokens={min_context_tokens}: {len(rows)} rows")
    if max_context_tokens is not None:
        rows = [r for r in rows if r.get("context_len", 0) <= max_context_tokens]
        print(f"[dataset] After max_context_tokens={max_context_tokens}: {len(rows)} rows")

    if not rows:
        raise ValueError(
            f"No rows found for answer_types={answer_types}, task_group={task_group}.\n"
            f"  Available answer_types: {all_types}\n"
            f"  Available task_groups:  {all_groups}"
        )

    random.seed(seed)
    random.shuffle(rows)
    subset = rows[:num_samples]

    results = []
    for row in subset:
        row = dict(row)
        context  = row.get("context_window_text_with_labels") or row.get("context") or ""
        question = row.get("question") or row.get("query") or ""
        answer   = str(row.get("answer") or "")
        atype    = str(row.get("answer_type", "NUMERIC"))
        group    = str(row.get("dataset", ""))
        results.append({
            "context":     context,
            "question":    question,
            "answer":      answer,
            "dataset":     f"oolong-synth/{group}",
            "answer_type": atype,
            "task_type":   ("temporal" if atype in ("ANSWER_TYPE.DATE", "ANSWER_TYPE.MONTH_YEAR") else atype.replace("ANSWER_TYPE.", "").lower()),
            "context_len": row.get("context_len", len(context)),
            "task_group":  group,
        })

    return results


# ---------------------------------------------------------------------------
# Hard synthetic loader
# ---------------------------------------------------------------------------

def _load_hard(num_samples: int, seed: int = 42) -> list[dict]:
    from shared.hard_task_generator import generate_tasks
    return generate_tasks(num_samples, seed=seed)


# ---------------------------------------------------------------------------
# LongBench-v2 Code Repository loader
# ---------------------------------------------------------------------------

def _load_longbench_code(num_samples: int, seed: int = 42) -> list[dict]:
    """
    Load Code Repository Understanding subset from LongBench-v2.
    Multiple-choice format (A/B/C/D). Evaluator just checks if model
    picks the correct letter.
    """
    try:
        from datasets import load_dataset
    except ImportError:
        raise ImportError("Run: pip install datasets")

    ds = load_dataset("THUDM/LongBench-v2", split="train")
    print(f"[dataset] LongBench-v2 total rows: {len(ds)}")

    # Filter to code repo understanding
    rows = [r for r in ds if r.get("sub_domain") == "Code Repository Understanding"]
    print(f"[dataset] Code Repository Understanding rows: {len(rows)}")

    if not rows:
        all_domains = sorted(set(str(r.get("sub_domain", "")) for r in ds))
        raise ValueError(
            f"No Code Repository Understanding rows found.\n"
            f"  Available sub_domains: {all_domains}"
        )

    random.seed(seed)
    random.shuffle(rows)
    subset = rows[:num_samples]

    results = []
    for row in subset:
        row = dict(row)
        # Build a prompt that shows the choices clearly
        choices_text = (
            f"A) {row.get('choice_A', '')}\n"
            f"B) {row.get('choice_B', '')}\n"
            f"C) {row.get('choice_C', '')}\n"
            f"D) {row.get('choice_D', '')}"
        )
        question = f"{row.get('question', '')}\n\n{choices_text}\n\nAnswer with A, B, C, or D only."
        results.append({
            "context":     row.get("context", ""),
            "question":    question,
            "answer":      str(row.get("answer", "")),   # "A", "B", "C", or "D"
            "dataset":     "longbench-v2/code_repo",
            "answer_type": "MULTIPLE_CHOICE",
            "task_type":   "code_repo_qa",
            "difficulty":  row.get("difficulty", ""),
            "length":      row.get("length", ""),
            "context_len": len(row.get("context", "")),
        })

    return results


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_test_cases(
    dataset_type: Literal["synth", "hard", "longbench_code"] = "synth",
    num_samples: int = 10,
    seed: int = 42,
    answer_types: list[str] | None = None,
    task_group: str | None = None,
    split: str = "test",
    min_context_tokens: int | None = None,
    max_context_tokens: int | None = None,
) -> list[dict]:
    """
    Load test cases.

    Args:
        dataset_type:        "synth" | "hard" | "longbench_code"
        num_samples:         how many samples
        seed:                random seed
        answer_types:        (synth) e.g. ["ANSWER_TYPE.NUMERIC", "ANSWER_TYPE.TEMPORAL"]
        task_group:          (synth) e.g. "trec_coarse", None = all groups
        split:               (synth) "test" or "validation"
        min_context_tokens:  (synth) filter by context_len
        max_context_tokens:  (synth) filter by context_len
    """
    if dataset_type == "synth":
        return _load_oolong_synth(
            num_samples, seed,
            answer_types=answer_types,
            task_group=task_group,
            split=split,
            min_context_tokens=min_context_tokens,
            max_context_tokens=max_context_tokens,
        )
    elif dataset_type in ("hard", "real"):
        return _load_hard(num_samples, seed)
    elif dataset_type == "longbench_code":
        return _load_longbench_code(num_samples, seed)
    else:
        raise ValueError(
            f"Unknown dataset_type: {dataset_type!r}. "
            f"Use 'synth', 'hard', or 'longbench_code'."
        )