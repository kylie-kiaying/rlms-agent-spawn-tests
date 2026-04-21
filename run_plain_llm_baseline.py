"""
Plain LLM Baseline runner.

No RLM, no REPL — full context stuffed directly into the attention window.
This is your lowest baseline. Expected to score much lower than RLM on
long-context aggregation tasks.

Usage:
  python run_plain_llm_baseline.py                                        # NUMERIC
  python run_plain_llm_baseline.py --types ANSWER_TYPE.COMPARISON --n 10
  python run_plain_llm_baseline.py --types ANSWER_TYPE.TEMPORAL --n 10

Logs saved per task type: ./logs/plain_llm_synth_numeric/index.jsonl etc.
"""

import os
import json
import time
import argparse

import anthropic
from dotenv import load_dotenv, find_dotenv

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
# System prompt — minimal, no REPL hints, no Python tricks
# The model must answer purely from what it can read in one pass
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are a helpful assistant. Answer the question based on the data provided.
- For counting questions: return only the integer
- For comparison questions: answer with "more common than", "less common than", or "same frequency"
- For temporal questions: return the specific date, month, or period asked for
- For label questions: return the label name only
Be concise and direct."""

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _log_dir(dataset_type: str, answer_types: list | None) -> str:
    if dataset_type == "hard":
        return "./logs/plain_llm_hard"
    if answer_types:
        def _normalise(t):
            t = t.replace("ANSWER_TYPE.", "").lower()
            return "temporal" if t in ("date", "month_year") else t
        parts = list(dict.fromkeys(_normalise(t) for t in sorted(answer_types)))  # deduplicate
        suffix = "_".join(parts)
    else:
        suffix = "numeric"
    return f"./logs/plain_llm_synth_{suffix}"


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def run_plain_llm(
    dataset_type: str = DATASET_TO_USE,
    num_queries: int = NUM_QUERIES,
    answer_types: list | None = None,
    task_group: str | None = None,
):
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise ValueError("Set ANTHROPIC_API_KEY in your .env file")

    client = anthropic.Anthropic(api_key=api_key)

    log_dir    = _log_dir(dataset_type, answer_types)
    index_path = os.path.join(log_dir, "index.jsonl")
    os.makedirs(log_dir, exist_ok=True)

    samples_raw = load_test_cases(
        dataset_type=dataset_type,
        num_samples=num_queries * 3,
        answer_types=answer_types,
        task_group=task_group,
    )
    # Filter out contexts > 200k chars to avoid "prompt too long" API errors
    MAX_CONTEXT_CHARS = 200_000
    samples = [s for s in samples_raw if len(s["context"]) <= MAX_CONTEXT_CHARS][:num_queries]
    if len(samples) < num_queries:
        print(f"[warning] Only {len(samples)} samples after filtering contexts > {MAX_CONTEXT_CHARS:,} chars")

    types_label = ", ".join(answer_types) if answer_types else "ANSWER_TYPE.NUMERIC"
    print(f"\n{'='*65}")
    print(f"Plain LLM  |  {types_label}  |  model={MODEL_NAME}  |  n={num_queries}")
    print(f"No REPL — full context in attention window only.")
    print(f"Logs → {log_dir}")
    print(f"{'='*65}")

    scores = []
    for i, sample in enumerate(samples):
        ctx_len = sample.get("context_len", len(sample["context"]))
        print(f"\n[{i+1}/{num_queries}]  ({sample.get('task_type', '?')} | {ctx_len:,} chars)")
        print(f"  Q: {sample['question'][:90]}...")

        # Full context + question in one message
        user_message = f"{sample['context']}\n\n{sample['question']}"

        t0 = time.perf_counter()
        try:
            # Temporal tasks need more tokens — they require going through data chronologically
            is_temporal = sample.get("task_type", "") == "temporal"
            response = client.messages.create(
                model=MODEL_NAME,
                max_tokens=1024 if is_temporal else 256,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": user_message}],
            )
            model_output  = response.content[0].text.strip()
            input_tokens  = response.usage.input_tokens
            output_tokens = response.usage.output_tokens
        except Exception as e:
            print(f"  ERROR: {e}")
            continue
        elapsed = time.perf_counter() - t0

        eval_out = evaluate_oolong_response(model_output, sample["answer"])
        scores.append(eval_out["score"])

        print(f"  Raw output:  {model_output[:120]!r}")
        print(f"  Extracted:   '{eval_out['extracted']}' | Gold: '{sample['answer']}' "
              f"| Score: {eval_out['score']}  [{eval_out['mode']}] ({eval_out['reason']})")
        print(f"  Tokens: {input_tokens:,} in / {output_tokens} out  |  Time: {elapsed:.1f}s")

        with open(index_path, "a") as f:
            json.dump({
                "sample_index":   i,
                "question":       sample["question"],
                "gold_answer":    sample["answer"],
                "model_response": model_output,
                "extracted":      eval_out["extracted"],
                "score":          eval_out["score"],
                "correct":        eval_out["correct"],
                "eval_mode":      eval_out["mode"],
                "eval_reason":    eval_out["reason"],
                "elapsed_s":      elapsed,
                "input_tokens":   input_tokens,
                "output_tokens":  output_tokens,
                "task_type":      sample.get("task_type", ""),
                "dataset":        sample.get("dataset", dataset_type),
                "context_len":    ctx_len,
                "model":          MODEL_NAME,
                "condition":      "plain_llm",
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
    parser.add_argument("--group",  default=None)
    args = parser.parse_args()
    MODEL_NAME = args.model
    run_plain_llm(dataset_type=args.dataset, num_queries=args.n,
                  answer_types=args.types, task_group=args.group)