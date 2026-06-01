"""
RLM File Localization on Ansible benchmark — v2 with full trace logging.

Adds to each instance log:
  - conversation_history (full RLM trace)
  - gold_doc_files / gold_code_files split
  - file_score with missing_files + extra_files
  - doc_file_score and code_file_score breakdowns
  - date, problem_statement, base_commit, num_files, index

Usage:
    python run_rlm_ansible_v2.py --trial 4
    python run_rlm_ansible_v2.py --trial 5
"""

import os, json, time, argparse

try:
    __import__("_rlm_import_fix")
except ImportError:
    pass

from rlm import RLM
from rlm.logger import RLMLogger
from rlm.utils.prompts import RLM_SYSTEM_PROMPT
from dotenv import load_dotenv, find_dotenv
load_dotenv(find_dotenv(), override=True)

MODEL     = "claude-sonnet-4-6"
REPO_PATH = "./repos/ansible__ansible"

PROMPT_TASK = (
    "Identify the repo-relative files that would need to be modified to implement the requested fix. "
    "Include code, test, and documentation files when they would need edits. Do not edit files."
    "Use the repository tools to inspect the codebase. Prefer exact existing file paths."
)
PROMPT_REPL = (
    "\nYou have access to the repository via the REPL. repo_path points to the repository root.\n"
    "Use os.listdir(), subprocess grep, and open() to explore and read files.\n"
)
PROMPT_OUTPUT = (
    "Your final answer must be a Python list of file paths:\n"
    'FINAL(["path/to/file.py", "docs/docsite/rst/guide.rst"])\n'
    "Use exact repo-relative paths. No leading ./ or absolute paths."
)
SYSTEM = RLM_SYSTEM_PROMPT + "\n\n" + PROMPT_TASK + PROMPT_REPL + "\n" + PROMPT_OUTPUT

DOC_PREFIXES = ("docs/", "changelogs/")


def is_doc_file(path):
    return any(path.startswith(p) for p in DOC_PREFIXES)


def score_set(pred_set, gold_set):
    tp = len(pred_set & gold_set)
    fp = len(pred_set - gold_set)
    fn = len(gold_set - pred_set)
    p  = tp / len(pred_set) if pred_set else 0.0
    r  = tp / len(gold_set) if gold_set else 0.0
    f1 = 2*p*r/(p+r) if (p+r) else 0.0
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4),
        "exact_match": pred_set == gold_set,
        "all_gold_found": gold_set.issubset(pred_set),
        "missing_files": sorted(gold_set - pred_set),
        "extra_files":   sorted(pred_set - gold_set),
    }


def extract_files_from_response(response):
    import re, ast
    matches = re.findall(r'\[([^\[\]]+)\]', response)
    for match in reversed(matches):
        try:
            items = ast.literal_eval(f'[{match}]')
            if all(isinstance(i, str) for i in items):
                cleaned = []
                for path in items:
                    path = path.strip()
                    if path.startswith('./'): path = path[2:]
                    if 'ansible__ansible/' in path:
                        path = path.split('ansible__ansible/')[-1]
                    cleaned.append(path)
                return cleaned
        except Exception:
            continue
    py_files = re.findall(r'[\w/.-]+\.(?:py|yml|yaml|rst|cs|js)\b', response)
    return list(dict.fromkeys(py_files)) if py_files else []


def extract_conversation_history(rlm_result):
    """Extract conversation history from RLM result object."""
    history = []
    try:
        # RLM stores conversation in result.messages or result.history
        messages = getattr(rlm_result, 'messages', None) or \
                   getattr(rlm_result, 'history', None) or \
                   getattr(rlm_result, 'conversation', None)
        if messages:
            for msg in messages:
                if hasattr(msg, 'role') and hasattr(msg, 'content'):
                    history.append({"role": msg.role, "content": str(msg.content)[:500]})
                elif isinstance(msg, dict):
                    history.append({"role": msg.get("role","?"), 
                                   "content": str(msg.get("content",""))[:500]})
    except Exception:
        pass
    return history


def run(trial=1, model=MODEL, benchmark_path="benchmark_ansible.json"):
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise ValueError("Set ANTHROPIC_API_KEY in .env")
    if not os.path.exists(REPO_PATH):
        raise ValueError(f"Repo not found at {REPO_PATH}")

    with open(benchmark_path) as f:
        benchmark = json.load(f)

    instances  = benchmark['instances']
    fixed_commit = benchmark['fixed_commit']
    log_dir    = f"./logs/rlm_ansible_trial{trial}"
    os.makedirs(log_dir, exist_ok=True)
    index_path = os.path.join(log_dir, "index.jsonl")

    print(f"\n{'='*65}")
    print(f"RLM File Localization v2 | ansible/ansible | model={model}")
    print(f"Fixed commit: {fixed_commit[:12]}")
    print(f"Instances: {len(instances)} | Trial: {trial}")
    print(f"Logs → {log_dir}")
    print(f"{'='*65}")

    results = []
    for idx, inst in enumerate(instances):
        print(f"\n[{idx+1}/{len(instances)}] [{inst['difficulty'].upper()}] "
              f"{inst['instance_id'][:50]}...")
        print(f"  Q: {inst['problem_statement'][:100]}...")
        print(f"  Gold: {inst['gold_files']}")

        logger = RLMLogger(log_dir=log_dir,
                           file_name=f"sample_{idx:03d}_{inst['difficulty']}")

        prompt_context = (
            f"repo_path = {repr(REPO_PATH)}\n\n"
            f"The repository is checked out at commit: {fixed_commit}\n"
            f"Use repo_path as the base path for all file operations."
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
            response    = result.response
            total_in    = getattr(result.usage_summary, "total_input_tokens",  0) or 0
            total_out   = getattr(result.usage_summary, "total_output_tokens", 0) or 0
            total_tok   = total_in + total_out
            repl_calls  = getattr(result.usage_summary, "total_repl_calls", 0) or 0
            cost        = getattr(result.usage_summary, "total_cost", 0.0) or 0.0
        except Exception as e:
            print(f"  ERROR: {e}")
            continue
        elapsed = time.perf_counter() - t0

        predicted  = extract_files_from_response(response)
        pred_set   = set(predicted)
        gold_set   = set(inst['gold_files'])
        gold_docs  = set(f for f in gold_set  if is_doc_file(f))
        gold_code  = gold_set  - gold_docs
        pred_docs  = set(f for f in pred_set  if is_doc_file(f))
        pred_code  = pred_set  - pred_docs

        file_score      = score_set(pred_set,  gold_set)
        doc_file_score  = score_set(pred_docs, gold_docs)
        code_file_score = score_set(pred_code, gold_code)

        history = extract_conversation_history(result)

        print(f"  Predicted: {predicted}")
        print(f"  P={file_score['precision']:.2f} R={file_score['recall']:.2f} "
              f"F1={file_score['f1']:.2f} | all_gold={file_score['all_gold_found']}")
        print(f"  Missing: {file_score['missing_files']}")
        print(f"  Tokens: {total_tok:,}  Time: {elapsed:.1f}s")

        results.append(file_score)

        with open(index_path, "a") as f:
            json.dump({
                "index": idx,
                "instance_id": inst['instance_id'],
                "date": inst.get('date', ''),
                "difficulty": inst['difficulty'],
                "num_files": len(inst['gold_files']),
                "problem_statement": inst['problem_statement'],
                "gold_files": inst['gold_files'],
                "gold_doc_files": sorted(gold_docs),
                "predicted_files": predicted,
                "base_commit": fixed_commit,
                "actual_commit": fixed_commit,
                "answer": response,
                "file_score": file_score,
                "doc_file_score": doc_file_score,
                "code_file_score": code_file_score,
                "elapsed_s": round(elapsed, 2),
                "total_tokens": total_tok,
                "input_tokens": total_in,
                "output_tokens": total_out,
                "repl_calls": repl_calls,
                "conversation_history": history,
                # Your existing fields
                "precision": file_score['precision'],
                "recall":    file_score['recall'],
                "f1":        file_score['f1'],
                "any_correct": file_score['tp'] > 0,
                "exact_match": file_score['exact_match'],
                "all_gold_found": file_score['all_gold_found'],
                "cost_usd": cost,
                "model": model,
                "trial": trial,
                # backward compat
                "pred_files": predicted,
            }, f)
            f.write("\n")

    # Summary
    if results:
        n = len(results)
        tp_total   = sum(r['tp'] for r in results)
        pred_total = sum(r['tp']+r['fp'] for r in results)
        gold_total = sum(r['tp']+r['fn'] for r in results)
        mp = tp_total/pred_total if pred_total else 0
        mr = tp_total/gold_total if gold_total else 0
        micro_f1 = 2*mp*mr/(mp+mr) if (mp+mr) else 0
        macro_f1 = sum(r['f1'] for r in results) / n
        exact    = sum(1 for r in results if r['all_gold_found'])

        print(f"\n{'='*65}")
        print(f"RESULTS ({n} instances, trial {trial})")
        print(f"  Micro F1:  {micro_f1:.3f}  P={mp:.3f} R={mr:.3f}")
        print(f"  Macro F1:  {macro_f1:.3f}")
        print(f"  All-gold:  {exact}/{n}")
        print(f"  Logs: {index_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--trial", type=int, default=4, choices=[1,2,3,4,5])
    p.add_argument("--model", default=MODEL)
    p.add_argument("--benchmark", default="benchmark_ansible.json")
    args = p.parse_args()
    run(trial=args.trial, model=args.model, benchmark_path=args.benchmark)