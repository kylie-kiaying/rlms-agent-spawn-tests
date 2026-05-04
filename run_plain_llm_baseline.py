"""
Plain LLM baseline for LongBench-v2 Code repo QA.

No REPL, no scaffold — full concatenated repo context stuffed into
the model's attention window in a single API call.

This is your lowest baseline. Expected to struggle on large contexts
because the model has to find the answer in 100k-200k chars of code.

Usage:
    python run_plain_llm_baseline.py --n 10 --trial 1
    python run_plain_llm_baseline.py --n 10 --trial 2
    python run_plain_llm_baseline.py --n 10 --trial 3
"""

import os
import json
import time
import argparse

import anthropic
from dotenv import load_dotenv, find_dotenv

from shared.dataset import load_longbench_code
from shared.evaluator import evaluate_response

load_dotenv(find_dotenv(), override=True)

MODEL    = "claude-sonnet-4-6"
N        = 10
TRIAL    = 1
SEED_MAP = {1: 42, 2: 123, 3: 456}

SYSTEM = (
    "You are a helpful assistant analysing a code repository. "
    "Answer the multiple-choice question based on the code provided. "
    "Respond with only the letter A, B, C, or D."
)


def run(n: int = N, trial: int = TRIAL, model: str = MODEL):
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise ValueError("Set ANTHROPIC_API_KEY in .env")

    client  = anthropic.Anthropic(api_key=api_key)
    seed    = SEED_MAP[trial]
    log_dir = f"./logs/plain_llm_code_trial{trial}"
    os.makedirs(log_dir, exist_ok=True)
    index_path = os.path.join(log_dir, "index.jsonl")

    samples = load_longbench_code(num_samples=n, seed=seed)

    print(f"\n{'='*60}")
    print(f"Plain LLM  |  model={model}  |  n={n}  |  trial={trial}")
    print(f"No REPL — full context in attention window")
    print(f"Logs → {log_dir}")
    print(f"{'='*60}")

    scores = []
    for i, s in enumerate(samples):
        print(f"\n[{i+1}/{n}]  difficulty={s['difficulty']}  "
              f"length={s['length']}  chars={s['context_len']:,}  "
              f"files≈{s['num_files']}")
        print(f"  Q: {s['question'][:80]}...")

        user_msg = f"{s['context']}\n\n{s['question']}"

        t0 = time.perf_counter()
        try:
            resp = client.messages.create(
                model=model,
                max_tokens=1024, # enough for brief reasoning before giving the letter
                system=SYSTEM,
                messages=[{"role": "user", "content": user_msg}],
            )
            output       = resp.content[0].text.strip()
            input_tokens = resp.usage.input_tokens
            out_tokens   = resp.usage.output_tokens
        except Exception as e:
            print(f"  ERROR: {e}")
            continue
        elapsed = time.perf_counter() - t0

        r = evaluate_response(output, s["answer"])
        scores.append(r["score"])

        print(f"  Output: {output!r:6s} | Gold: {s['answer']} | "
              f"{'✓' if r['correct'] else '✗'}  "
              f"tokens={input_tokens:,}  time={elapsed:.1f}s")

        with open(index_path, "a") as f:
            json.dump({
                "sample_index": i,
                "question":     s["question"][:200],
                "gold":         s["answer"],
                "output":       output,
                "extracted":    r["extracted"],
                "score":        r["score"],
                "correct":      r["correct"],
                "difficulty":   s["difficulty"],
                "length":       s["length"],
                "context_len":  s["context_len"],
                "num_files":    s["num_files"],
                "input_tokens": input_tokens,
                "elapsed_s":    elapsed,
                "model":        model,
                "condition":    "plain_llm",
                "trial":        trial,
            }, f)
            f.write("\n")

    n_done = len(scores)
    acc = 100 * sum(scores) / max(n_done, 1)
    print(f"\n{'='*60}")
    print(f"RESULT: {sum(scores):.0f}/{n_done}  ({acc:.1f}%)")
    print(f"Logs:   {index_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n",     type=int, default=N)
    p.add_argument("--trial", type=int, default=TRIAL, choices=[1, 2, 3])
    p.add_argument("--model", default=MODEL)
    args = p.parse_args()
    run(n=args.n, trial=args.trial, model=args.model)