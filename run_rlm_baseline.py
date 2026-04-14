"""
RLM Baseline runner.

Runs the RLM scaffold on test cases and logs full results.
This is your CONTROL condition — everything Darryl's agent spawning
gets compared against.

Key fixes:
  - DATASET_TO_USE="hard" by default (the new hard synthetic tasks)
  - Verbose eval output: shows extracted vs gold AND the raw model response
  - Index JSONL includes full model response for post-hoc debugging
  - SYNTH prompt kept exactly as it was (Sonnet was getting 100% with it)
  - HARD prompt uses regex-based Python patterns that actually work

To diagnose why synth scores dropped, set DATASET_TO_USE="synth" and
check the printed "Model output" — if it's truncated or format-changed
that's your bug.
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
# Config — edit these or use CLI args
# ---------------------------------------------------------------------------

MODEL_NAME     = "claude-sonnet-4-6"
NUM_QUERIES    = 10
DATASET_TO_USE = "synth"  # use "hard" only for agent spawning benchmark   # "synth" or "hard"

# ---------------------------------------------------------------------------
# System prompts
# ---------------------------------------------------------------------------

# For oolong-synth: context.count() is the exact right strategy
SYNTH_PROMPT = RLM_SYSTEM_PROMPT + """
CRITICAL OVERRIDE FOR COUNTING TASKS:
When the task asks "how many data points are classified as label X", you MUST:
1. Use Python string counting in the REPL: context.count('|| Label: X ')
   (note the space after X — this prevents partial matches)
   This is exact and deterministic. Do NOT use llm_query() or rlm_query() for counting.

Example:
  ```repl
  count = context.count('|| Label: abbreviation ')
  print(count)
  ```
  Then call FINAL(count).

Python counting is always exact. llm_query() counting is UNRELIABLE. Use Python.
"""

# For hard synthetic tasks — modelled on the old working prompt
HARD_PROMPT = RLM_SYSTEM_PROMPT + (
    "\n\nCRITICAL OVERRIDE FOR ALL COUNTING TASKS:\n"
    "The document contains structured records in this exact format:\n"
    "  || Record: 000001 || Label: science || Source: Reuters || Score: 0.72 || Text: ... ||\n\n"
    "You MUST use Python in the REPL. NEVER guess. NEVER use llm_query() for counting.\n\n"
    "TYPE 1 — single label count:\n"
    "```repl\n"
    "count = context.count('|| Label: science ')\n"
    "print(count)\n"
    "```\n"
    "Then FINAL(count).\n\n"
    "TYPE 2 — label AND source:\n"
    "```repl\n"
    "import re\n"
    + r"rows = re.findall(r'\|\| Label: (\S+) \|\| Source: (\S+)', context)" + "\n"
    "count = sum(1 for label, source in rows if label == 'science' and source == 'Reuters')\n"
    "print(count)\n"
    "```\n"
    "Then FINAL(count).\n\n"
    "TYPE 3 — label AND score threshold:\n"
    "```repl\n"
    "import re\n"
    + r"rows = re.findall(r'\|\| Label: (\S+) \|\| Source: \S+ \|\| Score: ([0-9.]+)', context)" + "\n"
    "count = sum(1 for label, score in rows if label == 'science' and float(score) > 0.5)\n"
    "print(count)\n"
    "```\n"
    "Then FINAL(count).\n\n"
    "TYPE 4 — label in ID range:\n"
    "```repl\n"
    "import re\n"
    + r"rows = re.findall(r'\|\| Record: (\d+) \|\| Label: (\S+)', context)" + "\n"
    "lo = sum(1 for rid, label in rows if label == 'science' and int(rid) < 250)\n"
    "hi = sum(1 for rid, label in rows if label == 'science' and int(rid) >= 250)\n"
    "print(lo - hi)\n"
    "```\n"
    "Then FINAL(lo - hi).\n\n"
    "TYPE 5 — sum across multiple labels:\n"
    "```repl\n"
    "count_a = context.count('|| Label: science ')\n"
    "count_b = context.count('|| Label: sports ')\n"
    "count_c = context.count('|| Label: health ')\n"
    "total = count_a + count_b + count_c\n"
    "print(total)\n"
    "```\n"
    "Then FINAL(total).\n\n"
    "Pick the right pattern, run it in the REPL, and FINAL() with the printed result.\n"
)

# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def run_rlm(dataset_type: str = DATASET_TO_USE, num_queries: int = NUM_QUERIES, task_group: str | None = None, answer_types: list | None = None):
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise ValueError("Set ANTHROPIC_API_KEY in your .env file")

    log_dir    = f"./logs/rlm_baseline_{dataset_type}"
    index_path = os.path.join(log_dir, "index.jsonl")
    os.makedirs(log_dir, exist_ok=True)

    prompt  = SYNTH_PROMPT if dataset_type == "synth" else HARD_PROMPT
    samples = load_test_cases(dataset_type=dataset_type, num_samples=num_queries, task_group=task_group, answer_types=answer_types)

    print(f"\n{'='*65}")
    print(f"RLM Baseline  |  dataset={dataset_type}  |  model={MODEL_NAME}  |  n={num_queries}")
    print(f"{'='*65}")

    scores = []
    for i, sample in enumerate(samples):
        print(f"\n[{i+1}/{num_queries}]  ({sample.get('task_type', '?')} | "
              f"{sample.get('num_records', '?')} records | "
              f"{sample.get('context_length', len(sample['context'])):,} chars)")
        print(f"  Q: {sample['question'][:90]}...")

        logger = RLMLogger(log_dir=log_dir, file_name=f"sample_{i:03d}")
        rlm = RLM(
            backend="anthropic",
            backend_kwargs={"api_key": api_key, "model_name": MODEL_NAME},
            logger=logger,
            custom_system_prompt=prompt,
            max_iterations=10,
            verbose=True,    # shows REPL trace — set False to reduce output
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

        # Show subcall count — 0 means model used REPL only (good for counting tasks)
        num_subcalls = getattr(result, "num_subcalls", "?")
        num_iterations = getattr(result, "num_iterations", "?")
        print(f"  Iterations: {num_iterations}  Subcalls: {num_subcalls}")
        print(f"  Raw output:  {response.strip()[:120]!r}")
        print(f"  Extracted:   '{eval_out['extracted']}' | Gold: '{sample['answer']}' "
              f"| Score: {eval_out['score']}  ({eval_out['reason']})")
        print(f"  Time: {elapsed:.1f}s  Cost: ${cost:.4f}")

        with open(index_path, "a") as f:
            json.dump({
                "sample_index":   i,
                "question":       sample["question"],
                "gold_answer":    sample["answer"],
                "model_response": response,          # full response for debugging
                "extracted":      eval_out["extracted"],
                "score":          eval_out["score"],
                "correct":        eval_out["correct"],
                "eval_reason":    eval_out["reason"],
                "elapsed_s":      elapsed,
                "cost_usd":       cost,
                "task_type":      sample.get("task_type", ""),
                "num_records":    sample.get("num_records", ""),
                "dataset":        sample.get("dataset", dataset_type),
            }, f)
            f.write("\n")

    n = len(scores)
    print(f"\n{'='*65}")
    print(f"RESULT: {sum(scores):.0f}/{n} correct  ({100*sum(scores)/max(n,1):.1f}%)")
    print(f"Logs:   {index_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["synth", "hard"], default=DATASET_TO_USE)
    parser.add_argument("--n", type=int, default=NUM_QUERIES, help="Number of samples")
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--types", nargs="+", default=None,
        help="answer_types to load e.g. --types ANSWER_TYPE.NUMERIC ANSWER_TYPE.TEMPORAL")
    parser.add_argument("--group", default=None,
        help="(synth only) filter by task group, e.g. 'trec_coarse'. "
             "Run once to see available groups printed at load time.")
    args = parser.parse_args()
    MODEL_NAME = args.model
    run_rlm(dataset_type=args.dataset, num_queries=args.n, task_group=args.group, answer_types=args.types)