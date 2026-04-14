"""
Compare RLM baseline vs Agent Spawning results side by side.

Usage:
  python compare_results.py               # compare hard dataset by default
  python compare_results.py --dataset synth
"""

import json
import os
import argparse
from collections import defaultdict


def load_jsonl(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def summarise(entries: list[dict], label: str) -> dict:
    if not entries:
        print(f"  {label}: no data at expected path")
        return {}

    n        = len(entries)
    correct  = sum(e["score"] for e in entries)
    acc      = correct / n * 100
    avg_time = sum(e.get("elapsed_s", e.get("elapsed_seconds", 0)) for e in entries) / n

    token_key = next((k for k in ["total_input_tokens", "input_tokens"] if k in entries[0]), None)
    avg_tok   = sum(e.get(token_key, 0) for e in entries) / n if token_key else 0

    by_type = defaultdict(list)
    for e in entries:
        by_type[e.get("task_type", "unknown")].append(e["score"])

    print(f"\n  {label}:")
    print(f"    Accuracy:    {correct:.0f}/{n}  ({acc:.1f}%)")
    print(f"    Avg time:    {avg_time:.1f}s")
    print(f"    Avg tokens:  {avg_tok:,.0f}")
    if len(by_type) > 1:
        print(f"    By task type:")
        for t, sc in sorted(by_type.items()):
            print(f"      {t:30s}  {sum(sc):.0f}/{len(sc)}  ({100*sum(sc)/len(sc):.0f}%)")

    return {"acc": acc, "n": n, "correct": correct, "avg_tok": avg_tok}


def compare(dataset: str):
    rlm_path   = f"./logs/rlm_baseline_{dataset}/index.jsonl"
    spawn_path = f"./logs/agent_spawning_{dataset}/index.jsonl"

    rlm_entries   = load_jsonl(rlm_path)
    spawn_entries = load_jsonl(spawn_path)

    print(f"\n{'='*65}")
    print(f"COMPARISON  |  dataset={dataset}")
    print(f"{'='*65}")

    rlm_stats   = summarise(rlm_entries,   "RLM Baseline")
    spawn_stats = summarise(spawn_entries, "Agent Spawning")

    if rlm_stats and spawn_stats:
        d_acc = spawn_stats["acc"] - rlm_stats["acc"]
        tok_ratio = spawn_stats["avg_tok"] / max(rlm_stats["avg_tok"], 1)
        print(f"\n  Delta (Spawning - Baseline):")
        print(f"    Accuracy:     {d_acc:+.1f}%")
        print(f"    Token ratio:  {tok_ratio:.2f}x  (>1 = spawning uses more tokens)")

    print(f"\n  Log paths:")
    print(f"    RLM:      {rlm_path}  ({len(rlm_entries)} entries)")
    print(f"    Spawning: {spawn_path}  ({len(spawn_entries)} entries)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["synth", "hard"], default="hard")
    args = p.parse_args()
    compare(args.dataset)
