"""
RLM baseline for LongBench-v2 Code repo QA.

The full concatenated repo context is stored as a Python variable
in the REPL. The model can search through it programmatically rather
than reading it all at once.

Usage:
    python run_rlm.py --n 10 --trial 1
    python run_rlm.py --n 10 --trial 2
    python run_rlm.py --n 10 --trial 3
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

from shared.dataset import load_longbench_code
from shared.evaluator import evaluate_response

load_dotenv(find_dotenv(), override=True)

MODEL    = "claude-sonnet-4-6"
N        = 10
TRIAL    = 1
SEED_MAP = {1: 42, 2: 123, 3: 456}

SYSTEM = RLM_SYSTEM_PROMPT + """
INSTRUCTIONS FOR CODE REPOSITORY QUESTIONS:
The variable `context` contains a code repository — all files concatenated,
separated by '---' lines.

To find relevant code, search with Python in the REPL:
```repl
# Find lines containing a keyword
hits = [line for line in context.split('\\n') if 'keyword' in line.lower()]
print('\\n'.join(hits[:20]))
```

```repl
# Find a function definition
import re
funcs = re.findall(r'def (\\w+)', context)
print(funcs[:30])
```

```repl
# See which file a section belongs to (files separated by ---)
files = context.split('\\n---\\n')
for idx in range(min(5, len(files))):
    print('File', idx, ':', files[idx][:80])
```

Once you have the answer:
1. Print the letter in the REPL: print("A")  (or B, C, D)
2. Call FINAL with the literal letter — NOT a variable name:
   FINAL(A)   ← correct
   FINAL(i)   ← WRONG — never use a variable name
   FINAL(answer) ← WRONG
   FINAL("The answer is A") ← WRONG
Just FINAL(A) or FINAL(B) or FINAL(C) or FINAL(D). Nothing else.
"""


def run(n: int = N, trial: int = TRIAL, model: str = MODEL):
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise ValueError("Set ANTHROPIC_API_KEY in .env")

    seed    = SEED_MAP[trial]
    log_dir = f"./logs/rlm_code_trial{trial}"
    os.makedirs(log_dir, exist_ok=True)
    index_path = os.path.join(log_dir, "index.jsonl")

    samples = load_longbench_code(num_samples=n, seed=seed, max_context_chars=500_000)

    print(f"\n{'='*60}")
    print(f"RLM Baseline  |  model={model}  |  n={n}  |  trial={trial}")
    print(f"Logs → {log_dir}")
    print(f"{'='*60}")

    scores = []
    for i, s in enumerate(samples):
        print(f"\n[{i+1}/{n}]  difficulty={s['difficulty']}  "
              f"length={s['length']}  chars={s['context_len']:,}  "
              f"files≈{s['num_files']}")
        print(f"  Q: {s['question'][:80]}...")

        logger = RLMLogger(log_dir=log_dir, file_name=f"sample_{i:03d}")
        rlm = RLM(
            backend="anthropic",
            backend_kwargs={"api_key": api_key, "model_name": model},
            logger=logger,
            custom_system_prompt=SYSTEM,
            max_iterations=10,
            verbose=False,
        )

        t0 = time.perf_counter()
        try:
            result  = rlm.completion(
                prompt=s["context"],
                root_prompt=s["question"],
            )
            output = result.response
            cost   = getattr(result.usage_summary, "total_cost", None) or 0.0
        except Exception as e:
            print(f"  ERROR: {e}")
            continue
        elapsed = time.perf_counter() - t0

        r = evaluate_response(output, s["answer"])
        scores.append(r["score"])

        print(f"  Output: {output.strip()[:40]!r} | Gold: {s['answer']} | "
              f"{'✓' if r['correct'] else '✗'}  "
              f"time={elapsed:.1f}s  cost=${cost:.4f}")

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
                "elapsed_s":    elapsed,
                "cost_usd":     cost,
                "model":        model,
                "condition":    "rlm",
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