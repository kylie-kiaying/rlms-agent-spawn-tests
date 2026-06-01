"""
Plain LLM baseline for ansible file localization.

No REPL, no file system access — the model answers from the issue text alone.
This is the lowest baseline. Expected to struggle since it can't explore the repo.

Usage:
    python run_plain_llm_ansible.py --trial 1
    python run_plain_llm_ansible.py --trial 2
    python run_plain_llm_ansible.py --trial 3

Then run: python compute_trial_results.py --condition plain_llm
"""

import os
import json
import time
import argparse

import anthropic
from dotenv import load_dotenv, find_dotenv

load_dotenv(find_dotenv(), override=True)

MODEL    = "claude-sonnet-4-6"
BENCHMARK = "benchmark_ansible.json"

SYSTEM = (
    "You are a software engineering assistant. "
    "Given a GitHub issue for the ansible/ansible repository, "
    "identify which files in the repository would need to be modified to fix the issue. "
    "Include source and documentation files that would be modified. "
    "Do not include test files unless the issue specifically requires changing test infrastructure.\n\n"
    "You do NOT have access to the repository. Use your knowledge of ansible's structure "
    "to make your best guess.\n\n"
    "Respond with ONLY a JSON object in this format:\n"
    '{"files": ["lib/ansible/cli/galaxy.py", "docs/docsite/rst/guide.rst"]}\n\n'
    "Use repo-relative paths. No leading ./ or absolute paths."
)


def extract_files_from_response(response: str) -> list[str]:
    import re, json as _json

    # Try JSON parse first
    try:
        data = _json.loads(response.strip())
        if isinstance(data, dict) and "files" in data:
            return [f.strip() for f in data["files"] if isinstance(f, str)]
    except Exception:
        pass

    # Try to find JSON object in response
    match = re.search(r'\{[^{}]*"files"\s*:\s*\[[^\]]*\][^{}]*\}', response, re.DOTALL)
    if match:
        try:
            data = _json.loads(match.group())
            return [f.strip() for f in data.get("files", [])]
        except Exception:
            pass

    # Fallback: extract file paths
    paths = re.findall(r'[\w/.-]+\.(?:py|yml|yaml|rst|cs|js)\b', response)
    return list(dict.fromkeys(paths))


def evaluate_localization(predicted: list[str], gold: list[str]) -> dict:
    pred_set = set(predicted)
    gold_set = set(gold)
    true_pos  = len(pred_set & gold_set)
    precision = true_pos / len(pred_set) if pred_set else 0.0
    recall    = true_pos / len(gold_set) if gold_set else 0.0
    f1        = (2 * precision * recall / (precision + recall)
                 if (precision + recall) > 0 else 0.0)
    return {
        "precision":   precision,
        "recall":      recall,
        "f1":          f1,
        "true_pos":    true_pos,
        "pred_files":  list(pred_set),
        "gold_files":  list(gold_set),
        "exact_match": pred_set == gold_set,
        "any_correct": true_pos > 0,
    }


def run(trial: int = 1, model: str = MODEL, benchmark_path: str = BENCHMARK):
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise ValueError("Set ANTHROPIC_API_KEY in .env")

    client = anthropic.Anthropic(api_key=api_key)

    with open(benchmark_path) as f:
        benchmark = json.load(f)

    instances = benchmark["instances"]
    log_dir   = f"./logs/plain_llm_ansible_trial{trial}"
    os.makedirs(log_dir, exist_ok=True)
    index_path = os.path.join(log_dir, "index.jsonl")

    print(f"\n{'='*65}")
    print(f"Plain LLM Baseline | ansible/ansible | model={model}")
    print(f"NO REPL — model answers from issue text only (no repo access)")
    print(f"Instances: {len(instances)} | Trial: {trial}")
    print(f"Logs → {log_dir}")
    print(f"{'='*65}")

    results = []
    for i, inst in enumerate(instances):
        print(f"\n[{i+1}/{len(instances)}] [{inst['difficulty'].upper()}] "
              f"{inst['instance_id'][:50]}...")
        print(f"  Q: {inst['problem_statement'][:100]}...")
        print(f"  Gold: {inst['gold_files']}")

        t0 = time.perf_counter()
        try:
            resp = client.messages.create(
                model=model,
                max_tokens=512,
                system=SYSTEM,
                messages=[{"role": "user", "content": inst["problem_statement"]}],
            )
            output        = resp.content[0].text.strip()
            input_tokens  = resp.usage.input_tokens
            output_tokens = resp.usage.output_tokens
            total_tokens  = input_tokens + output_tokens
        except Exception as e:
            print(f"  ERROR: {e}")
            continue
        elapsed = time.perf_counter() - t0

        predicted = extract_files_from_response(output)
        eval_out  = evaluate_localization(predicted, inst["gold_files"])
        results.append({**eval_out, "difficulty": inst["difficulty"]})

        print(f"  Predicted: {predicted}")
        print(f"  P={eval_out['precision']:.2f} R={eval_out['recall']:.2f} "
              f"F1={eval_out['f1']:.2f} | exact={eval_out['exact_match']}")
        print(f"  Tokens: {total_tokens:,} ({input_tokens} in / {output_tokens} out) "
              f"Time: {elapsed:.1f}s")

        with open(index_path, "a") as f:
            json.dump({
                "instance_id":  inst["instance_id"],
                "difficulty":   inst["difficulty"],
                "gold_files":   inst["gold_files"],
                "pred_files":   predicted,
                "true_pos":     eval_out["true_pos"],
                "precision":    eval_out["precision"],
                "recall":       eval_out["recall"],
                "f1":           eval_out["f1"],
                "any_correct":  eval_out["any_correct"],
                "exact_match":  eval_out["exact_match"],
                "elapsed_s":    elapsed,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": total_tokens,
                "model":        model,
                "trial":        trial,
            }, f)
            f.write("\n")

    # Summary
    if results:
        n = len(results)
        total_tp   = sum(r["true_pos"]           for r in results)
        total_pred = sum(len(r["pred_files"])     for r in results)
        total_gold = sum(len(r["gold_files"])     for r in results)
        micro_p  = total_tp / total_pred if total_pred else 0.0
        micro_r  = total_tp / total_gold if total_gold else 0.0
        micro_f1 = 2*micro_p*micro_r/(micro_p+micro_r) if (micro_p+micro_r) else 0.0
        macro_f1 = sum(r["f1"] for r in results) / n
        exact    = sum(1 for r in results if r["exact_match"])
        easy = [r for r in results if r.get("difficulty") == "easy"]
        hard = [r for r in results if r.get("difficulty") == "hard"]

        print(f"\n{'='*65}")
        print(f"RESULTS ({n} instances, trial {trial})")
        print(f"  Micro F1: {micro_f1:.3f}  (P={micro_p:.3f} R={micro_r:.3f})")
        print(f"  Macro F1: {macro_f1:.3f}")
        print(f"  All-gold: {exact}/{n}")
        if easy:
            e_tp = sum(r["true_pos"] for r in easy)
            e_pred = sum(len(r["pred_files"]) for r in easy)
            e_gold = sum(len(r["gold_files"]) for r in easy)
            e_p = e_tp/e_pred if e_pred else 0
            e_r = e_tp/e_gold if e_gold else 0
            e_f1 = 2*e_p*e_r/(e_p+e_r) if (e_p+e_r) else 0
            print(f"  Easy ({len(easy)}): Micro F1={e_f1:.3f}  "
                  f"All-gold={sum(1 for r in easy if r['exact_match'])}/{len(easy)}")
        if hard:
            h_tp = sum(r["true_pos"] for r in hard)
            h_pred = sum(len(r["pred_files"]) for r in hard)
            h_gold = sum(len(r["gold_files"]) for r in hard)
            h_p = h_tp/h_pred if h_pred else 0
            h_r = h_tp/h_gold if h_gold else 0
            h_f1 = 2*h_p*h_r/(h_p+h_r) if (h_p+h_r) else 0
            print(f"  Hard ({len(hard)}): Micro F1={h_f1:.3f}  "
                  f"All-gold={sum(1 for r in hard if r['exact_match'])}/{len(hard)}")
        print(f"  Logs: {index_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--trial",     type=int, default=1, choices=[1, 2, 3])
    p.add_argument("--model",     default=MODEL)
    p.add_argument("--benchmark", default=BENCHMARK)
    args = p.parse_args()
    run(trial=args.trial, model=args.model, benchmark_path=args.benchmark)