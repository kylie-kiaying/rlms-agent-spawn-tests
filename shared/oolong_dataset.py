"""
Dataset loader for agent spawning experiments.
 
dataset_type options:
  "synth"  — oolongbench/oolong-synth, all NUMERIC tasks by default
  "hard"   — purpose-built hard synthetic tasks for agent spawning
 
To explore different task types within oolong-synth, use the answer_types parameter
in load_test_cases(). Available types in the dataset:
  "ANSWER_TYPE.NUMERIC"    — counting tasks (e.g. "how many labelled X?")
  "ANSWER_TYPE.COMPARISON" — comparison tasks (e.g. "is X more common than Y?")
  "ANSWER_TYPE.TEMPORAL"   — temporal tasks (e.g. "how many in month X?")
  "ANSWER_TYPE.USER"       — user tasks (e.g. "how many by user X?")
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
) -> list[dict]:
    """
    Load from oolongbench/oolong-synth.
 
    Args:
        answer_types: list of answer_type strings to include.
                      Default: ["ANSWER_TYPE.NUMERIC"]
                      Options: NUMERIC, COMPARISON, TEMPORAL, USER, LABEL
        task_group:   filter by dataset field (e.g. "trec_coarse", "metaphors").
                      None = all groups.
    """
    try:
        from datasets import load_dataset
    except ImportError:
        raise ImportError("Run: pip install datasets")
 
    if answer_types is None:
        answer_types = ["ANSWER_TYPE.NUMERIC"]
 
    ds = load_dataset("oolongbench/oolong-synth", split="test")
    print(f"[dataset] Total rows: {len(ds)}")
 
    # Show what's available (helpful for exploration)
    all_types   = sorted(set(str(r.get("answer_type", "")) for r in ds))
    all_groups  = sorted(set(str(r.get("dataset", ""))     for r in ds))
    print(f"[dataset] answer_type values: {all_types}")
    print(f"[dataset] task groups:        {all_groups}")
 
    # Filter by answer_type
    rows = [r for r in ds if str(r.get("answer_type", "")) in answer_types]
    print(f"[dataset] After answer_types={answer_types} filter: {len(rows)}")
 
    # Optionally filter by task group
    if task_group is not None:
        rows = [r for r in rows if str(r.get("dataset", "")).lower() == task_group.lower()]
        print(f"[dataset] After task_group='{task_group}' filter: {len(rows)}")
 
    if not rows:
        raise ValueError(
            f"No rows found for answer_types={answer_types} task_group={task_group}.\n"
            f"  Available answer_types: {all_types}\n"
            f"  Available task_groups:  {all_groups}"
        )
 
    random.seed(seed)
    random.shuffle(rows)
    subset = rows[:num_samples]
 
    results = []
    for row in subset:
        row = dict(row)
        context  = (row.get("context_window_text_with_labels")
                    or row.get("context") or "")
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
            "task_type":   atype.replace("ANSWER_TYPE.", "").lower(),  # e.g. "numeric", "temporal"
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
# Public API
# ---------------------------------------------------------------------------
 
def load_test_cases(
    dataset_type: Literal["synth", "hard"] = "synth",
    num_samples: int = 10,
    seed: int = 42,
    answer_types: list[str] | None = None,
    task_group: str | None = None,
) -> list[dict]:
    """
    Load test cases for the experiment.
 
    Args:
        dataset_type:  "synth" = oolong-synth tasks
                       "hard"  = hard synthetic tasks for agent spawning
        num_samples:   how many samples
        seed:          random seed
        answer_types:  (synth only) which task types to include.
                       Default: ["ANSWER_TYPE.NUMERIC"]
                       For all types: ["ANSWER_TYPE.NUMERIC",
                                       "ANSWER_TYPE.COMPARISON",
                                       "ANSWER_TYPE.TEMPORAL",
                                       "ANSWER_TYPE.USER"]
        task_group:    (synth only) e.g. "trec_coarse", None = all groups
    """
    if dataset_type == "synth":
        return _load_oolong_synth(
            num_samples, seed,
            answer_types=answer_types,
            task_group=task_group,
        )
    elif dataset_type in ("hard", "real"):
        return _load_hard(num_samples, seed)
    else:
        raise ValueError(f"Unknown dataset_type: {dataset_type!r}. Use 'synth' or 'hard'.")