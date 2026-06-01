"""
RLM File Localization on Ansible benchmark.

Given a GitHub issue, RLM explores the ansible codebase and identifies
which file(s) need to be modified to fix the issue.

Evaluation: file localization accuracy (precision, recall, F1)
No patch generation, no Docker, no test execution needed.

Usage:
    python run_rlm_ansible.py --benchmark benchmark_ansible.json
    python run_rlm_ansible.py --benchmark benchmark_ansible.json --difficulty hard
    python run_rlm_ansible.py --benchmark benchmark_ansible.json --n 5
"""

import os
import json
import time
import argparse

try:
    __import__("_rlm_import_fix")
except ImportError:
    pass

from rlm import RLM
from rlm.logger import RLMLogger
from rlm.utils.prompts import RLM_SYSTEM_PROMPT
from dotenv import load_dotenv, find_dotenv

load_dotenv(find_dotenv(), override=True)

MODEL    = "claude-sonnet-4-6"
REPO_PATH = "./repos/ansible__ansible"

# RLM system prompt using original PROMPT_TASK + PROMPT_OUTPUT
# Exactly matches his original prompt (before any changes) so results are comparable
PROMPT_TASK = (
    "Identify the repo-relative files that would need to be modified to implement the requested fix. "
    "Include code, test, and documentation files when they would need edits. Do not edit files."
    "Use the repository tools to inspect the codebase. Prefer exact existing file paths."
)
PROMPT_REPL = (
    "\nYou have access to the repository via the REPL.\n"
    "IMPORTANT: Your very first action must be to run this exact setup code:\n"
    "    import os, subprocess\n"
    "    repo_path = './repos/ansible__ansible'\n"
    "Then use repo_path as the base path for all file operations.\n"
)
PROMPT_OUTPUT = (
    "Your final answer must be a Python list of file paths:\n"
    'FINAL(["path/to/file.py", "docs/docsite/rst/guide.rst"])\n'
    "Use exact repo-relative paths. No leading ./ or absolute paths."
)
SYSTEM = RLM_SYSTEM_PROMPT + "\n\n" + PROMPT_TASK + PROMPT_REPL + "\n" + PROMPT_OUTPUT
def extract_files_from_response(response: str) -> list[str]:
    """Extract file paths from RLM's FINAL() call or last list in response."""
    import re
    import ast

    # Try to find a Python list in the response
    # Pattern: ["path/to/file.py", "path/to/other.py"]
    matches = re.findall(r'\[([^\[\]]+)\]', response)
    for match in reversed(matches):  # try last match first
        try:
            items = ast.literal_eval(f'[{match}]')
            if all(isinstance(i, str) for i in items):
                # Clean paths
                cleaned = []
                for path in items:
                    path = path.strip()
                    # Remove leading ./ or repo path prefix
                    if path.startswith('./'):
                        path = path[2:]
                    if 'ansible__ansible/' in path:
                        path = path.split('ansible__ansible/')[-1]
                    cleaned.append(path)
                return cleaned
        except Exception:
            continue

    # Fallback: look for .py file paths in the response
    py_files = re.findall(r'[\w/.-]+\.(?:py|yml|yaml|rst|cs|js)\b', response)
    if py_files:
        return list(dict.fromkeys(py_files))  # deduplicate preserving order

    return []


def evaluate_localization(predicted: list[str], gold: list[str]) -> dict:
    """
    Compute file localization precision, recall, F1.
    Exact file path match (case-sensitive).
    """
    pred_set = set(predicted)
    gold_set = set(gold)

    true_pos  = len(pred_set & gold_set)
    precision = true_pos / len(pred_set) if pred_set else 0.0
    recall    = true_pos / len(gold_set) if gold_set else 0.0
    f1        = (2 * precision * recall / (precision + recall)
                 if (precision + recall) > 0 else 0.0)

    return {
        "precision":  precision,
        "recall":     recall,
        "f1":         f1,
        "true_pos":   true_pos,
        "pred_files": list(pred_set),
        "gold_files": list(gold_set),
        "correct":    pred_set == gold_set,   # exact match
        "any_correct": true_pos > 0,          # at least one file correct
    }


def run(benchmark_path: str, difficulty: str | None = None,
        n: int | None = None, model: str = MODEL, trial: int = 1):

    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise ValueError("Set ANTHROPIC_API_KEY in .env")

    if not os.path.exists(REPO_PATH):
        raise ValueError(
            f"Repo not found at {REPO_PATH}. "
            "Clone: git clone https://github.com/ansible/ansible repos/ansible__ansible"
        )

    with open(benchmark_path) as f:
        benchmark = json.load(f)

    instances = benchmark['instances']

    if difficulty:
        instances = [i for i in instances if i['difficulty'] == difficulty]
    if n:
        instances = instances[:n]

    log_dir = f"./logs/rlm_ansible_trial{trial}"
    os.makedirs(log_dir, exist_ok=True)
    index_path = os.path.join(log_dir, "index.jsonl")

    print(f"\n{'='*65}")
    print(f"RLM File Localization | ansible/ansible | model={model}")
    print(f"Fixed commit: {benchmark['fixed_commit'][:12]}")
    print(f"Instances: {len(instances)} "
          f"({difficulty or 'all'} difficulty)")
    print(f"Logs → {log_dir}")
    print(f"{'='*65}")

    results = []
    for i, inst in enumerate(instances):
        print(f"\n[{i+1}/{len(instances)}] [{inst['difficulty'].upper()}] "
              f"{inst['instance_id'][:50]}...")
        print(f"  Q: {inst['problem_statement'][:100]}...")
        print(f"  Gold files: {inst['gold_files']}")

        logger = RLMLogger(log_dir=log_dir,
                           file_name=f"sample_{i:03d}_{inst['difficulty']}")

        # Pass repo_path as a variable the model can use
        prompt_context = (
            f"import os, subprocess\n"
            f"repo_path = {repr(REPO_PATH)}\n"
            f"print('Ready. repo_path =', repo_path)\n\n"
            f"# Commit: {benchmark['fixed_commit']}\n"
            f"# Use repo_path as the base path for all file operations."
        )

        rlm = RLM(
            backend="anthropic",
            backend_kwargs={"api_key": api_key, "model_name": model},
            logger=logger,
            custom_system_prompt=SYSTEM,
            max_iterations=15,
            verbose=False,
        )

        t0 = time.perf_counter()
        try:
            result = rlm.completion(
                prompt=prompt_context,
                root_prompt=inst['problem_statement'],
            )
            response = result.response
            cost = getattr(result.usage_summary, "total_cost", None) or 0.0
            # Token tracking — sum across all RLM iterations
            total_in  = getattr(result.usage_summary, "total_input_tokens",  0) or 0
            total_out = getattr(result.usage_summary, "total_output_tokens", 0) or 0
            total_tok = total_in + total_out
        except Exception as e:
            print(f"  ERROR: {e}")
            continue
        elapsed = time.perf_counter() - t0

        predicted = extract_files_from_response(response)
        eval_out  = evaluate_localization(predicted, inst['gold_files'])
        results.append(eval_out)

        print(f"  Predicted: {predicted}")
        print(f"  P={eval_out['precision']:.2f} "
              f"R={eval_out['recall']:.2f} "
              f"F1={eval_out['f1']:.2f} "
              f"| any_correct={eval_out['any_correct']} "
              f"| exact={eval_out['correct']}")
        print(f"  Tokens: {total_tok:,} ({total_in:,} in / {total_out:,} out)  "
              f"Time: {elapsed:.1f}s  Cost: ${cost:.4f}")

        with open(index_path, "a") as f:
            json.dump({
                "instance_id":  inst['instance_id'],
                "difficulty":   inst['difficulty'],
                "gold_files":   inst['gold_files'],
                "pred_files":   predicted,
                "precision":    eval_out['precision'],
                "recall":       eval_out['recall'],
                "f1":           eval_out['f1'],
                "any_correct":  eval_out['any_correct'],
                "exact_match":  eval_out['correct'],
                "elapsed_s":    elapsed,
                "cost_usd":     cost,
                "input_tokens": total_in,
                "output_tokens": total_out,
                "total_tokens": total_tok,
                "model":        model,
                "trial":        trial,
            }, f)
            f.write("\n")

    # Summary
    if results:
        n_res = len(results)

        # Macro F1 — average of per-instance F1 scores
        macro_p  = sum(r['precision'] for r in results) / n_res
        macro_r  = sum(r['recall']    for r in results) / n_res
        macro_f1 = sum(r['f1']        for r in results) / n_res

        # Micro F1 — pool all TP/FP/FN then compute once (matches method)
        total_tp   = sum(r['true_pos']            for r in results)
        total_pred = sum(len(r['pred_files'])      for r in results)
        total_gold = sum(len(r['gold_files'])      for r in results)
        micro_p  = total_tp / total_pred if total_pred else 0.0
        micro_r  = total_tp / total_gold if total_gold else 0.0
        micro_f1 = (2 * micro_p * micro_r / (micro_p + micro_r)
                    if (micro_p + micro_r) else 0.0)

        any_c = sum(1 for r in results if r['any_correct'])
        exact = sum(1 for r in results if r['correct'])

        easy = [r for r in results if r.get('difficulty') == 'easy']
        hard = [r for r in results if r.get('difficulty') == 'hard']

        print(f"\n{'='*65}")
        print(f"RESULTS ({n_res} instances)")
        print(f"  Macro F1:  {macro_f1:.3f}  (avg per-instance F1)")
        print(f"  Micro F1:  {micro_f1:.3f}  (pooled TP/FP/FN)")
        print(f"  Macro P/R: {macro_p:.3f} / {macro_r:.3f}")
        print(f"  Micro P/R: {micro_p:.3f} / {micro_r:.3f}")
        print(f"  All-gold:  {exact}/{n_res} ({100*exact/n_res:.0f}%)")
        print(f"  Any correct: {any_c}/{n_res} ({100*any_c/n_res:.0f}%)")
        if easy:
            e_f1 = sum(r['f1'] for r in easy)/len(easy)
            e_ex = sum(1 for r in easy if r['correct'])
            print(f"  Easy — Macro F1: {e_f1:.3f}  All-gold: {e_ex}/{len(easy)}")
        if hard:
            h_f1 = sum(r['f1'] for r in hard)/len(hard)
            h_ex = sum(1 for r in hard if r['correct'])
            print(f"  Hard — Macro F1: {h_f1:.3f}  All-gold: {h_ex}/{len(hard)}")
        print(f"  Logs: {index_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--benchmark", default="benchmark_ansible.json")
    p.add_argument("--difficulty", choices=["easy", "hard"], default=None)
    p.add_argument("--n",    type=int, default=None,
                   help="Limit to first N instances")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--trial", type=int, default=1,
                   help="Trial number — saves to separate log dir")
    args = p.parse_args()
    run(benchmark_path=args.benchmark,
        difficulty=args.difficulty,
        n=args.n,
        model=args.model,
        trial=args.trial)