"""
Dataset loader for LongBench-v2 Code repo QA.

Context format: all repo files concatenated, separated by '---' lines.
Each file section starts with a filename header.

Usage:
    from shared.dataset import load_longbench_code
    samples = load_longbench_code(num_samples=10, seed=42)
"""

from __future__ import annotations
import random


FILE_SEPARATOR = "---"


def load_longbench_code(
    num_samples: int = 10,
    seed: int = 42,
    difficulty: str | None = None,   # "easy", "hard", or None for both
    length: str | None = None,        # "short", "medium", "long", or None
    max_context_chars: int = 500_000, # skip very huge contexts that crash APIs
) -> list[dict]:
    """
    Load Code repo QA samples from LongBench-v2.

    Each returned dict:
        context       str   — concatenated repo files (separated by ---)
        question      str   — question + A/B/C/D choices formatted for the model
        answer        str   — gold letter: A, B, C, or D
        difficulty    str   — "easy" or "hard"
        length        str   — "short", "medium", or "long"
        context_len   int   — char count of context
        num_files     int   — number of --- separators found (approx file count)
        raw_choices   dict  — {"A": ..., "B": ..., "C": ..., "D": ...}
    """
    try:
        from datasets import load_dataset
    except ImportError:
        raise ImportError("pip install datasets")

    ds = load_dataset("THUDM/LongBench-v2", split="train")
    rows = [r for r in ds if r.get("sub_domain") == "Code repo QA"]
    print(f"[dataset] LongBench-v2 Code repo QA: {len(rows)} rows total")

    if difficulty:
        rows = [r for r in rows if r.get("difficulty") == difficulty]
        print(f"[dataset] After difficulty={difficulty!r}: {len(rows)} rows")

    if length:
        rows = [r for r in rows if r.get("length") == length]
        print(f"[dataset] After length={length!r}: {len(rows)} rows")

    if not rows:
        raise ValueError("No rows found with the given filters.")

    random.seed(seed)
    random.shuffle(rows)

    results = []
    for row in rows:
        if len(results) >= num_samples:
            break

        ctx = row.get("context", "")
        if len(ctx) > max_context_chars:
            continue  # skip — would crash API with too many tokens

        choices = {
            "A": row.get("choice_A", ""),
            "B": row.get("choice_B", ""),
            "C": row.get("choice_C", ""),
            "D": row.get("choice_D", ""),
        }

        # Format question with choices for the model
        question = (
            f"{row.get('question', '')}\n\n"
            f"A) {choices['A']}\n"
            f"B) {choices['B']}\n"
            f"C) {choices['C']}\n"
            f"D) {choices['D']}\n\n"
            f"Answer with only the letter A, B, C, or D."
        )

        num_files = ctx.count(f"\n{FILE_SEPARATOR}\n") + 1

        results.append({
            "context":     ctx,
            "question":    question,
            "answer":      str(row.get("answer", "")),
            "difficulty":  row.get("difficulty", ""),
            "length":      row.get("length", ""),
            "context_len": len(ctx),
            "num_files":   num_files,
            "raw_choices": choices,
        })

    print(f"[dataset] Loaded {len(results)} samples "
          f"(skipped {len(rows) - len(results)} oversized contexts)")
    return results


def split_files(context: str) -> list[str]:
    """
    Split a LongBench-v2 Code repo context into individual file chunks.
    Separator is '---' on its own line.
    Returns list of non-empty file content strings.
    """
    parts = context.split(f"\n{FILE_SEPARATOR}\n")
    return [p.strip() for p in parts if p.strip()]


if __name__ == "__main__":
    samples = load_longbench_code(num_samples=3, seed=42)
    print(f"\nLoaded {len(samples)} samples\n")
    for s in samples:
        files = split_files(s["context"])
        print(f"  difficulty={s['difficulty']:5s} length={s['length']:6s} "
              f"chars={s['context_len']:7,d} files≈{s['num_files']:3d}")
        print(f"  Q: {s['question'][:80]}...")
        print(f"  Gold: {s['answer']}")
        print(f"  First file preview: {files[0][:80] if files else '(none)'}...")
        print()