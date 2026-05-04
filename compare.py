"""
Compare results across all three conditions for LongBench Code QA.

Usage:
    python compare.py           # compare all trials
    python compare.py --trial 1 # just trial 1
"""

import json
import os
import math
import argparse
from collections import defaultdict


def load_jsonl(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def ci95(scores: list[float]) -> float:
    n = len(scores)
    if n < 2:
        return 0.0
    mean = sum(scores) / n
    var  = sum((x - mean) ** 2 for x in scores) / (n - 1)
    return 1.96 * math.sqrt(var) / math.sqrt(n)


def summarise(entries: list[dict], label: str) -> dict:
    if not entries:
        print(f"  {label}: no data")
        return {}

    n       = len(entries)
    correct = sum(e["score"] for e in entries)
    acc     = 100 * correct / n
    avg_ctx = sum(e.get("context_len", 0) for e in entries) / n
    avg_tok = sum(e.get("input_tokens", 0) for e in entries) / n
    avg_t   = sum(e.get("elapsed_s", 0) for e in entries) / n

    by_diff = defaultdict(list)
    for e in entries:
        by_diff[e.get("difficulty", "?")].append(e["score"])

    print(f"\n  {label}:  {correct:.0f}/{n}  ({acc:.1f}%)")
    print(f"    Avg context: {avg_ctx:,.0f} chars   "
          f"Avg tokens: {avg_tok:,.0f}   Avg time: {avg_t:.1f}s")
    if len(by_diff) > 1:
        for diff, sc in sorted(by_diff.items()):
            print(f"    [{diff}]  {sum(sc):.0f}/{len(sc)}  "
                  f"({100*sum(sc)/len(sc):.0f}%)")

    return {"acc": acc, "n": n, "correct": correct,
            "avg_tok": avg_tok, "avg_t": avg_t}


def compare(trials: list[int]):
    conditions = [
        ("plain_llm", "plain_llm_code", "Plain LLM"),
        ("rlm",       "rlm_code",       "RLM"),
        ("spawn",     "spawn_code",     "Agent Spawn"),
    ]

    print(f"\n{'='*65}")
    print(f"LongBench-v2 Code repo QA  |  trials={trials}")
    print(f"{'='*65}")

    trial_accs: dict[str, list[float]] = {c[0]: [] for c in conditions}

    for trial in trials:
        print(f"\n--- Trial {trial} ---")
        for cond_key, log_prefix, label in conditions:
            path    = f"./logs/{log_prefix}_trial{trial}/index.jsonl"
            entries = load_jsonl(path)
            stats   = summarise(entries, label)
            if stats:
                trial_accs[cond_key].append(stats["acc"])

    # Summary across trials
    if len(trials) > 1:
        print(f"\n{'='*65}")
        print("SUMMARY (mean ± 95% CI across trials)")
        print(f"{'='*65}")
        print(f"  {'Condition':<20} {'Accuracy':>15} {'Trials':>8}")
        print(f"  {'─'*45}")
        for cond_key, _, label in conditions:
            accs = trial_accs[cond_key]
            if accs:
                mean = sum(accs) / len(accs)
                ci   = ci95(accs)
                print(f"  {label:<20} {mean:.1f}% ± {ci:.1f}%  {len(accs):>6}")
            else:
                print(f"  {label:<20} {'—':>15}")
        print(f"  {'─'*45}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--trial", type=int, default=None,
                   help="Single trial to show (default: all)")
    args = p.parse_args()
    trials = [args.trial] if args.trial else [1, 2, 3]
    compare(trials)