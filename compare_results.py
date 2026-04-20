"""
Compare all three conditions side by side.

Usage:
  python compare_results.py --task numeric
  python compare_results.py --task comparison
  python compare_results.py --task temporal
  python compare_results.py --task all        # shows all three task types
  python compare_results.py --dataset longbench_code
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
        print(f"\n  {label}: no data")
        return {}

    n        = len(entries)
    correct  = sum(e["score"] for e in entries)
    acc      = correct / n * 100
    avg_time = sum(e.get("elapsed_s", e.get("elapsed_seconds", 0)) for e in entries) / n

    tok_key  = next((k for k in ["input_tokens", "total_input_tokens"]
                     if k in entries[0]), None)
    avg_tok  = sum(e.get(tok_key, 0) for e in entries) / n if tok_key else 0

    print(f"\n  {label}:")
    print(f"    Accuracy:   {correct:.0f}/{n}  ({acc:.1f}%)")
    print(f"    Avg time:   {avg_time:.1f}s")
    if avg_tok:
        print(f"    Avg tokens: {avg_tok:,.0f}")

    return {"acc": acc, "n": n, "correct": correct, "avg_tok": avg_tok, "avg_time": avg_time}


def compare_task(task: str, dataset: str = "synth"):
    """Compare plain LLM vs RLM vs agent spawning for one task type."""
    if dataset == "synth":
        plain_path = f"./logs/plain_llm_synth_{task}/index.jsonl"
        rlm_path   = f"./logs/rlm_baseline_synth_{task}/index.jsonl"
        spawn_path = f"./logs/agent_spawning_synth_{task}/index.jsonl"
    else:
        plain_path = f"./logs/plain_llm_{dataset}/index.jsonl"
        rlm_path   = f"./logs/rlm_baseline_{dataset}/index.jsonl"
        spawn_path = f"./logs/agent_spawning_{dataset}/index.jsonl"

    plain_entries = load_jsonl(plain_path)
    rlm_entries   = load_jsonl(rlm_path)
    spawn_entries = load_jsonl(spawn_path)

    print(f"\n{'='*65}")
    print(f"TASK: {task.upper()}  |  dataset: {dataset}")
    print(f"{'='*65}")

    plain_stats = summarise(plain_entries, "Plain LLM (no scaffold)")
    rlm_stats   = summarise(rlm_entries,   "RLM (REPL scaffold)")
    spawn_stats = summarise(spawn_entries, "Agent Spawning (Darryl)")

    available = [(n, s) for n, s in [
        ("Plain LLM",   plain_stats),
        ("RLM",         rlm_stats),
        ("Agent Spawn", spawn_stats),
    ] if s]

    if len(available) >= 2:
        print(f"\n  {'─'*55}")
        print(f"  {'Condition':<20} {'Accuracy':>10} {'Avg Time':>10} {'Avg Tokens':>12}")
        print(f"  {'─'*55}")
        for name, s in available:
            print(f"  {name:<20} {s['acc']:>9.1f}% {s['avg_time']:>9.1f}s {s['avg_tok']:>12,.0f}")
        print(f"  {'─'*55}")

    return {"plain": plain_stats, "rlm": rlm_stats, "spawn": spawn_stats}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--task",    default="numeric",
        choices=["numeric", "comparison", "temporal", "all", "code_repo_qa"],
        help="Which task type to compare")
    p.add_argument("--dataset", default="synth",
        choices=["synth", "hard", "longbench_code"])
    args = p.parse_args()

    if args.task == "all" and args.dataset == "synth":
        for task in ["numeric", "comparison", "temporal"]:
            compare_task(task, args.dataset)
        # Summary table across all task types
        print(f"\n{'='*65}")
        print("SUMMARY ACROSS ALL OOLONG TASK TYPES")
        print(f"{'='*65}")
        print(f"  {'Task':<15} {'Plain LLM':>12} {'RLM':>10} {'Agent Spawn':>13}")
        print(f"  {'─'*52}")
        for task in ["numeric", "comparison", "temporal"]:
            results = {}
            for cond, prefix in [("plain", "plain_llm"), ("rlm", "rlm_baseline"), ("spawn", "agent_spawning")]:
                path = f"./logs/{prefix}_synth_{task}/index.jsonl"
                entries = load_jsonl(path)
                if entries:
                    n = len(entries)
                    acc = 100 * sum(e["score"] for e in entries) / n
                    results[cond] = f"{acc:.0f}%"
                else:
                    results[cond] = "—"
            print(f"  {task:<15} {results.get('plain','—'):>12} {results.get('rlm','—'):>10} {results.get('spawn','—'):>13}")
        print(f"  {'─'*52}")
    else:
        compare_task(args.task, args.dataset)