"""
Hard synthetic test case generator for agent spawning experiments.

=== Context size calibration ===
Your working oolong-synth experiments used contexts of 76k-131k chars.
Your failing hard tasks had 600k+ chars — 5-8x larger than what worked.

This generator targets 80k-130k chars per task (same range as oolong-synth)
by using ~350-550 records per task instead of 3000.

At this size:
  - T1 (single_label_count): solvable via context.count() — RLM should get 100%
  - T2-T5: require regex or multi-condition logic — RLM struggles, spawning helps
  - Context fits in the RLM REPL variable without issues

=== Gold answer guarantee ===
All gold answers are computed FROM THE CONTEXT STRING after build (not from 
the pre-shuffle record list). Zero mismatch is guaranteed.

=== Task types ===
T1: single_label_count   — easy sanity check, RLM should ace it
T2: two_attribute_count  — hard: label AND source, needs regex
T3: conditional_score    — hard: label + float threshold, needs regex  
T4: id_range_split       — hard: count in ID range [0,N/2) minus [N/2,N)
T5: multi_label_sum      — medium: sum across 3 labels
"""

from __future__ import annotations
import re
import random


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

LABELS  = ["science", "sports", "politics", "entertainment", "finance",
           "health", "technology", "education", "travel", "food"]

SOURCES = ["Reuters", "AP", "BBC", "CNN", "Bloomberg",
           "Guardian", "NYT", "WaPo", "FT", "Economist"]

FILLER_WORDS = (
    "the a this that and or but in on at report analysis study findings "
    "data results significant notable recent major critical key government "
    "market research official new global local annual quarterly weekly special "
    "issued revealed showed confirmed declared noted observed indicated stated "
    "according despite however therefore although because while since "
    "coverage update review assessment statement release publication brief"
).split()

# Context size targets — calibrated to match oolong-synth working range
# 76k-131k chars → ~350-600 records at ~220 chars/record
MIN_RECORDS = 350
MAX_RECORDS = 600


# ---------------------------------------------------------------------------
# Record building
# ---------------------------------------------------------------------------

def _filler(rng: random.Random, n: int = 20) -> str:
    return " ".join(rng.choice(FILLER_WORDS) for _ in range(n))


def _record(idx: int, label: str, source: str, score: float, rng: random.Random) -> str:
    """
    Pipe-delimited. Trailing space before || prevents prefix collisions:
    '|| Label: science ||' won't match '|| Label: science_extra ||'
    """
    return (
        f"|| Record: {idx:06d} "
        f"|| Label: {label} "
        f"|| Source: {source} "
        f"|| Score: {score:.2f} "
        f"|| Text: {_filler(rng)} ||"
    )


def _build_context(records: list[tuple], rng: random.Random) -> str:
    """
    Build context from (idx, label, source, score) tuples.
    Shuffles records. Header uses plain text — no || Record: pattern
    that would inflate counts.
    """
    header = (
        "=== LABELLED DOCUMENT CORPUS ===\n"
        "Each record: Record-ID | Label | Source | Score | Text\n\n"
    )
    lines = [_record(idx, label, source, score, rng)
             for idx, label, source, score in records]
    rng.shuffle(lines)
    return header + "\n".join(lines)


def _make_records(n: int, rng: random.Random) -> list[tuple]:
    return [
        (i, rng.choice(LABELS), rng.choice(SOURCES), round(rng.uniform(0.0, 1.0), 2))
        for i in range(n)
    ]


# ---------------------------------------------------------------------------
# Gold answer computation — always from context string
# ---------------------------------------------------------------------------

def _count_label(context: str, label: str) -> int:
    """Exact count via string search. Space prevents prefix matching."""
    return context.count(f"|| Label: {label} ")


def _count_label_and_source(context: str, label: str, source: str) -> int:
    rows = re.findall(r"\|\| Label: (\S+) \|\| Source: (\S+)", context)
    return sum(1 for l, s in rows if l == label and s == source)


def _count_label_score(context: str, label: str, threshold: float) -> int:
    rows = re.findall(
        r"\|\| Label: (\S+) \|\| Source: \S+ \|\| Score: ([0-9.]+)", context
    )
    return sum(1 for l, sc in rows if l == label and float(sc) > threshold)


def _count_label_id_range(context: str, label: str, id_lo: int, id_hi: int) -> int:
    rows = re.findall(r"\|\| Record: (\d+) \|\| Label: (\S+)", context)
    return sum(1 for rid, l in rows if l == label and id_lo <= int(rid) < id_hi)


# ---------------------------------------------------------------------------
# Task constructors — signature: (context, records, rng) -> dict
# Gold answer ALWAYS computed from context.
# ---------------------------------------------------------------------------

def _t1_single_label(context: str, records: list[tuple], rng: random.Random) -> dict:
    label  = rng.choice(LABELS)
    answer = _count_label(context, label)
    return {
        "task_type": "single_label_count",
        "difficulty": "easy",
        "question": (
            f"How many records in the document are classified with label '{label}'? "
            f"Return only the integer."
        ),
        "answer": str(answer),
        "python_solution": f"context.count('|| Label: {label} ')",
    }


def _t2_two_attribute(context: str, records: list[tuple], rng: random.Random) -> dict:
    label  = rng.choice(LABELS)
    source = rng.choice(SOURCES)
    answer = _count_label_and_source(context, label, source)
    return {
        "task_type": "two_attribute_count",
        "difficulty": "hard",
        "question": (
            f"How many records have label '{label}' AND are sourced from '{source}'? "
            f"Return only the integer count."
        ),
        "answer": str(answer),
        "python_solution": (
            f"import re\n"
            f"rows = re.findall(r'\\|\\| Label: (\\S+) \\|\\| Source: (\\S+)', context)\n"
            f"count = sum(1 for l,s in rows if l=='{label}' and s=='{source}')\n"
            f"print(count)"
        ),
    }


def _t3_conditional_score(context: str, records: list[tuple], rng: random.Random) -> dict:
    label     = rng.choice(LABELS)
    threshold = round(rng.choice([0.3, 0.4, 0.5, 0.6, 0.7]), 1)
    answer    = _count_label_score(context, label, threshold)
    return {
        "task_type": "conditional_score_count",
        "difficulty": "hard",
        "question": (
            f"Among all records labelled '{label}', how many have a Score "
            f"strictly greater than {threshold}? Return only the integer."
        ),
        "answer": str(answer),
        "python_solution": (
            f"import re\n"
            f"rows = re.findall(r'\\|\\| Label: (\\S+) \\|\\| Source: \\S+ \\|\\| Score: ([0-9.]+)', context)\n"
            f"count = sum(1 for l,sc in rows if l=='{label}' and float(sc)>{threshold})\n"
            f"print(count)"
        ),
    }


def _t4_id_range_split(context: str, records: list[tuple], rng: random.Random) -> dict:
    """
    Count label in lower-ID half minus upper-ID half.
    Uses explicit record IDs — unambiguous regardless of shuffle order.
    Natural for agent spawning: Worker A gets ID < split, Worker B gets ID >= split.
    """
    n     = len(records)
    split = n // 2
    label = rng.choice(LABELS)

    count_lo = _count_label_id_range(context, label, 0, split)
    count_hi = _count_label_id_range(context, label, split, n)
    delta    = count_lo - count_hi

    return {
        "task_type": "id_range_split",
        "difficulty": "hard",
        "question": (
            f"Records have IDs from 000000 to {n-1:06d}. "
            f"Count records labelled '{label}' with ID strictly less than {split:06d} (the lower half). "
            f"Then count records labelled '{label}' with ID greater than or equal to {split:06d} (the upper half). "
            f"Return the lower-half count MINUS the upper-half count as a single integer "
            f"(may be negative)."
        ),
        "answer": str(delta),
        "python_solution": (
            f"import re\n"
            f"rows = re.findall(r'\\|\\| Record: (\\d+) \\|\\| Label: (\\S+)', context)\n"
            f"lo = sum(1 for rid,l in rows if l=='{label}' and int(rid)<{split})\n"
            f"hi = sum(1 for rid,l in rows if l=='{label}' and int(rid)>={split})\n"
            f"print(lo - hi)"
        ),
        "shard_hint": (
            f"Worker A: records with ID < {split} | Worker B: records with ID >= {split}"
        ),
    }


def _t5_multi_label_sum(context: str, records: list[tuple], rng: random.Random) -> dict:
    labels = rng.sample(LABELS, 3)
    counts = {l: _count_label(context, l) for l in labels}
    total  = sum(counts.values())
    return {
        "task_type": "multi_label_sum",
        "difficulty": "medium",
        "question": (
            f"What is the combined total count of records labelled "
            f"'{labels[0]}', '{labels[1]}', or '{labels[2]}'? "
            f"Return only the integer."
        ),
        "answer": str(total),
        "python_solution": (
            f"total = sum(context.count(f'|| Label: {{lbl}} ') for lbl in {labels})\n"
            f"print(total)"
        ),
    }


TASK_CONSTRUCTORS = [
    _t1_single_label,
    _t2_two_attribute,
    _t3_conditional_score,
    _t4_id_range_split,
    _t5_multi_label_sum,
]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generate_tasks(
    num_tasks:   int = 20,
    num_records: int = None,   # None = auto (targets 80k-130k chars)
    seed:        int = 42,
    difficulty:  str = "mixed",
) -> list[dict]:
    """
    Generate test cases for agent spawning experiments.

    Context size is calibrated to 80k-130k chars (same as your working
    oolong-synth experiments). This uses ~350-600 records per task.

    Args:
        num_tasks:   number of tasks to generate
        num_records: override records per task (None = auto-calibrated)
        seed:        reproducibility seed
        difficulty:  "easy" (T1 only) | "hard" (T2-T4) | "mixed" (all 5 types)

    Returns list of dicts:
        context, question, answer, dataset, answer_type,
        task_type, difficulty, python_solution, num_records, context_length
    """
    rng = random.Random(seed)

    if difficulty == "easy":
        constructors = [_t1_single_label]
    elif difficulty == "hard":
        constructors = [_t2_two_attribute, _t3_conditional_score,
                        _t4_id_range_split, _t5_multi_label_sum]
    else:
        constructors = TASK_CONSTRUCTORS

    results = []
    for i in range(num_tasks):
        if num_records is not None:
            n = num_records
        else:
            n = rng.randint(MIN_RECORDS, MAX_RECORDS)

        records = _make_records(n, rng)
        context = _build_context(records, rng)   # shuffles records

        constructor = constructors[i % len(constructors)]
        task = constructor(context, records, rng)  # gold from context string

        results.append({
            "context":         context,
            "question":        task["question"],
            "answer":          task["answer"],
            "dataset":         "hard-synthetic-v2",
            "answer_type":     "NUMERIC",
            "task_type":       task["task_type"],
            "difficulty":      task.get("difficulty", "hard"),
            "python_solution": task.get("python_solution", ""),
            "num_records":     n,
            "context_length":  len(context),
            **({"shard_hint": task["shard_hint"]} if "shard_hint" in task else {}),
        })

    return results


# ---------------------------------------------------------------------------
# Sanity check — verifies all generated answers against context
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    tasks = generate_tasks(num_tasks=10, seed=42)
    print(f"Generated {len(tasks)} tasks\n")

    all_ok = True
    for t in tasks:
        context   = t["context"]
        task_type = t["task_type"]
        answer    = t["answer"]
        n         = t["num_records"]
        chars     = t["context_length"]

        if task_type == "single_label_count":
            label = re.search(r"label '(\w+)'", t["question"]).group(1)
            check = _count_label(context, label)
        elif task_type == "two_attribute_count":
            m = re.search(r"label '(\w+)' AND.*from '(\w+)'", t["question"])
            check = _count_label_and_source(context, m.group(1), m.group(2))
        elif task_type == "conditional_score_count":
            m = re.search(r"labelled '(\w+)'.*greater than ([0-9.]+)", t["question"])
            check = _count_label_score(context, m.group(1), float(m.group(2)))
        elif task_type == "multi_label_sum":
            labels = re.findall(r"'(\w+)'", t["question"])
            check = sum(_count_label(context, l) for l in labels)
        elif task_type == "id_range_split":
            m = re.search(r"less than (\d+)", t["question"])
            split = int(m.group(1))
            label = re.search(r"labelled '(\w+)'", t["question"]).group(1)
            lo = _count_label_id_range(context, label, 0, split)
            hi = _count_label_id_range(context, label, split, n)
            check = lo - hi
        else:
            check = "?"

        ok = str(check) == answer
        if not ok:
            all_ok = False
        print(f"  {'✓' if ok else '✗ FAIL'} [{task_type:25s}] "
              f"records={n:4d} chars={chars:7,d} "
              f"gold={answer:5s} check={check}")

    print(f"\n{'All verified ✓' if all_ok else 'SOME FAILED ✗'}")
    sizes = [t["context_length"] for t in tasks]
    print(f"Context range: {min(sizes):,} – {max(sizes):,} chars "
          f"(target: 80k-130k)")
