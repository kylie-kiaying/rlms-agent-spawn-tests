"""
RLM Baseline runner.

Usage:
  python run_rlm_baseline.py                                        # NUMERIC, 10 samples
  python run_rlm_baseline.py --types ANSWER_TYPE.COMPARISON --n 10
  python run_rlm_baseline.py --types ANSWER_TYPE.TEMPORAL --n 10
  python run_rlm_baseline.py --types ANSWER_TYPE.NUMERIC ANSWER_TYPE.COMPARISON --n 20
  python run_rlm_baseline.py --dataset hard --n 10

Logs saved per task type: ./logs/rlm_baseline_synth_numeric/index.jsonl etc.
"""

import os
import time
import json
import argparse

try:
    __import__("_rlm_import_fix")
except ImportError:
    pass

from rlm import RLM
from rlm.logger import RLMLogger
from dotenv import load_dotenv, find_dotenv
from rlm.utils.prompts import RLM_SYSTEM_PROMPT

from shared.oolong_dataset import load_test_cases
from shared.evaluator import evaluate_oolong_response

load_dotenv(find_dotenv(), override=True)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

MODEL_NAME     = "claude-sonnet-4-6"
NUM_QUERIES    = 10
DATASET_TO_USE = "synth"

# ---------------------------------------------------------------------------
# System prompts — one per task type
# ---------------------------------------------------------------------------

# NUMERIC: counting tasks — context.count() is the right approach
NUMERIC_PROMPT = RLM_SYSTEM_PROMPT + """
CRITICAL INSTRUCTIONS FOR COUNTING TASKS:
The context contains data points in the format: || Label: X ||
To count how many are labelled X, use Python in the REPL:

```repl
count = context.count('|| Label: abbreviation ')
print(count)
```
Then call FINAL(count).

Do NOT use llm_query() or rlm_query() for counting — they hallucinate numbers.
Python string counting is always exact.
"""

# COMPARISON: two labels, which is more/less common
COMPARISON_PROMPT = RLM_SYSTEM_PROMPT + """
CRITICAL INSTRUCTIONS FOR COMPARISON TASKS:
The context contains data points in the format: || Label: X ||
To compare which label is more common, count both using Python in the REPL:

```repl
count_positive = context.count('|| Label: positive ')
count_negative = context.count('|| Label: negative ')
print(count_positive, count_negative)
```

Then based on the printed numbers, call FINAL with the result:
- If first count is higher: FINAL(more common than)
- If second count is higher: FINAL(less common than)
- If equal: FINAL(same frequency)

Do NOT use FINAL(count_positive) or any variable name. FINAL() must contain the answer string.
Do NOT guess. Count with Python first, then call FINAL with the comparison result.
"""

# TEMPORAL: date-based questions — need to parse timestamps in the context
TEMPORAL_PROMPT = RLM_SYSTEM_PROMPT + """
CRITICAL INSTRUCTIONS FOR TEMPORAL TASKS:
The context contains data points with timestamps or date fields.
To answer temporal questions, use Python to filter by date in the REPL.

Example — finding which month a label was most common:
```repl
import re
# Extract date and label from each line
entries = re.findall(r'Date: (\S+ \d+, \d+).*?Label: (\w+)', context)
print(entries[:5])  # inspect the format first
```

Then filter, count, and compare as needed. Call FINAL() with the exact answer
(e.g. FINAL("January 2021") or FINAL("before")).

Do NOT guess dates. Use Python to find the answer from the data.
"""

# HARD synthetic tasks
HARD_PROMPT = RLM_SYSTEM_PROMPT + (
    "\n\nCRITICAL OVERRIDE FOR ALL COUNTING TASKS:\n"
    "The document contains structured records:\n"
    "  || Record: 000001 || Label: science || Source: Reuters || Score: 0.72 || Text: ... ||\n\n"
    "You MUST use Python in the REPL. NEVER guess. NEVER use llm_query().\n\n"
    "Single label: context.count('|| Label: science ')\n"
    "Label + source: re.findall(r'\\|\\| Label: (\\S+) \\|\\| Source: (\\S+)', context)\n"
    "Label + score:  re.findall(r'\\|\\| Label: (\\S+) \\|\\| Source: \\S+ \\|\\| Score: ([0-9.]+)', context)\n"
    "Label + ID range: re.findall(r'\\|\\| Record: (\\d+) \\|\\| Label: (\\S+)', context)\n\n"
    "Run in REPL, print result, call FINAL(result).\n"
)


def _get_prompt(dataset_type: str, answer_types: list | None) -> str:
    """Pick the right system prompt based on what task types we're running."""
    if dataset_type == "hard":
        return HARD_PROMPT
    if answer_types and len(answer_types) == 1:
        t = answer_types[0]
        if "COMPARISON" in t:
            return COMPARISON_PROMPT
        if "TEMPORAL" in t or "DATE" in t or "MONTH_YEAR" in t:
            return TEMPORAL_PROMPT
    # Default / NUMERIC / mixed
    return NUMERIC_PROMPT


def _log_dir(dataset_type: str, answer_types: list | None) -> str:
    """Separate log dir per condition so runs don't overwrite each other."""
    if dataset_type == "hard":
        return "./logs/rlm_baseline_hard"
    if answer_types:
        # Normalise: DATE and MONTH_YEAR both map to "temporal" for log naming
        def _normalise(t):
            t = t.replace("ANSWER_TYPE.", "").lower()
            return "temporal" if t in ("date", "month_year") else t
        parts = list(dict.fromkeys(_normalise(t) for t in sorted(answer_types)))  # deduplicate
        suffix = "_".join(parts)
    else:
        suffix = "numeric"
    return f"./logs/rlm_baseline_synth_{suffix}"


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def run_rlm(
    dataset_type: str = DATASET_TO_USE,
    num_queries: int = NUM_QUERIES,
    task_group: str | None = None,
    answer_types: list | None = None,
):
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise ValueError("Set ANTHROPIC_API_KEY in your .env file")

    log_dir    = _log_dir(dataset_type, answer_types)
    index_path = os.path.join(log_dir, "index.jsonl")
    os.makedirs(log_dir, exist_ok=True)

    prompt  = _get_prompt(dataset_type, answer_types)
    # Load more samples than needed so we can filter out huge contexts
    samples_raw = load_test_cases(
        dataset_type=dataset_type,
        num_samples=num_queries * 3,  # load extra to account for filtering
        task_group=task_group,
        answer_types=answer_types,
    )
    # Filter out contexts > 200k chars (1M+ token contexts crash RLM and plain LLM)
    MAX_CONTEXT_CHARS = 200_000
    samples = [s for s in samples_raw if len(s["context"]) <= MAX_CONTEXT_CHARS][:num_queries]
    if len(samples) < num_queries:
        print(f"[warning] Only {len(samples)} samples after filtering contexts > {MAX_CONTEXT_CHARS:,} chars")

    types_label = ", ".join(answer_types) if answer_types else "ANSWER_TYPE.NUMERIC"
    print(f"\n{'='*65}")
    print(f"RLM Baseline  |  {types_label}  |  model={MODEL_NAME}  |  n={num_queries}")
    print(f"Logs → {log_dir}")
    print(f"{'='*65}")

    scores = []
    for i, sample in enumerate(samples):
        ctx_len = sample.get("context_len", len(sample["context"]))
        print(f"\n[{i+1}/{num_queries}]  ({sample.get('task_type', '?')} | {ctx_len:,} chars)")
        print(f"  Q: {sample['question'][:90]}...")

        logger = RLMLogger(log_dir=log_dir, file_name=f"sample_{i:03d}")
        rlm = RLM(
            backend="anthropic",
            backend_kwargs={"api_key": api_key, "model_name": MODEL_NAME},
            logger=logger,
            custom_system_prompt=prompt,
            max_iterations=10,
            verbose=False,  # set True to see full REPL trace
        )

        t0 = time.perf_counter()
        try:
            result   = rlm.completion(prompt=sample["context"], root_prompt=sample["question"])
            response = result.response
            cost     = getattr(result.usage_summary, "total_cost", None) or 0.0
        except Exception as e:
            print(f"  ERROR: {e}")
            continue
        elapsed = time.perf_counter() - t0

        eval_out = evaluate_oolong_response(response, sample["answer"])
        scores.append(eval_out["score"])

        print(f"  Raw output:  {response.strip()[:120]!r}")
        print(f"  Extracted:   '{eval_out['extracted']}' | Gold: '{sample['answer']}' "
              f"| Score: {eval_out['score']}  [{eval_out['mode']}] ({eval_out['reason']})")
        print(f"  Time: {elapsed:.1f}s  Cost: ${cost:.4f}")

        with open(index_path, "a") as f:
            json.dump({
                "sample_index":   i,
                "question":       sample["question"],
                "gold_answer":    sample["answer"],
                "model_response": response,
                "extracted":      eval_out["extracted"],
                "score":          eval_out["score"],
                "correct":        eval_out["correct"],
                "eval_mode":      eval_out["mode"],
                "eval_reason":    eval_out["reason"],
                "elapsed_s":      elapsed,
                "cost_usd":       cost,
                "task_type":      sample.get("task_type", ""),
                "dataset":        sample.get("dataset", dataset_type),
                "model":          MODEL_NAME,
                "condition":      "rlm",
            }, f)
            f.write("\n")

    n = len(scores)
    print(f"\n{'='*65}")
    print(f"RESULT: {sum(scores):.0f}/{n} correct  ({100*sum(scores)/max(n,1):.1f}%)")
    print(f"Logs:   {index_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["synth", "hard"], default=DATASET_TO_USE)
    parser.add_argument("--n",      type=int, default=NUM_QUERIES)
    parser.add_argument("--model",  default=MODEL_NAME)
    parser.add_argument("--types",  nargs="+", default=None,
        help="e.g. --types ANSWER_TYPE.NUMERIC   or   --types ANSWER_TYPE.TEMPORAL")
    parser.add_argument("--group",  default=None,
        help="filter by task group e.g. 'trec_coarse'")
    args = parser.parse_args()
    MODEL_NAME = args.model
    run_rlm(dataset_type=args.dataset, num_queries=args.n,
            task_group=args.group, answer_types=args.types)