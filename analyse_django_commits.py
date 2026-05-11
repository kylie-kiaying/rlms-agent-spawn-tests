"""
Analyse Django instances in SWE-bench Verified.
Answers:
1. How many unique base commits are there?
2. How spread out are they? (commit drift question)
3. How many instances are easy (1 file) vs hard (2+ files)?
4. Which commit has the most instances? (best candidate for fixed commit)

Run with: python analyse_django_commits.py
"""

from datasets import load_dataset
from collections import Counter
import subprocess
import os

print("Loading SWE-bench Verified...")
ds = load_dataset("princeton-nlp/SWE-bench_Verified", split="test")

# Filter to Django
django = [r for r in ds if r['repo'] == 'django/django']
print(f"\nTotal Django instances: {len(django)}")

# Unique commits
commits = [r['base_commit'] for r in django]
unique_commits = list(set(commits))
print(f"Unique base commits: {len(unique_commits)}")

# Instances per commit
commit_counts = Counter(commits)
print(f"\nInstances per commit distribution:")
print(f"  Max instances on one commit: {max(commit_counts.values())}")
print(f"  Min instances on one commit: {min(commit_counts.values())}")
print(f"  Mean: {sum(commit_counts.values())/len(commit_counts):.1f}")

print(f"\nTop 10 commits by instance count:")
best_commit = None
for commit, count in commit_counts.most_common(10):
    print(f"  {commit[:12]}  →  {count} instances")
    if best_commit is None:
        best_commit = commit

print(f"\nRecommended fixed commit: {best_commit}")
print(f"  ({commit_counts[best_commit]} instances available at this commit)")

# Easy vs hard
def count_files_in_patch(patch):
    if not patch:
        return 0
    return len([l for l in patch.split('\n') if l.startswith('--- a/')])

file_counts = [count_files_in_patch(r['patch']) for r in django]
easy = [(r, f) for r, f in zip(django, file_counts) if f == 1]
hard = [(r, f) for r, f in zip(django, file_counts) if f >= 2]

print(f"\nDifficulty split:")
print(f"  Easy (1 file):  {len(easy):3d}  ({100*len(easy)/len(django):.0f}%)")
print(f"  Hard (2+ files): {len(hard):3d}  ({100*len(hard)/len(django):.0f}%)")

# Commit drift: how different are commits from each other?
# Get the date/order of each unique commit if Django repo is cloned
repo_path = "./repos/django__django"
if os.path.exists(repo_path):
    print(f"\nCommit ordering (oldest → newest):")
    result = subprocess.run(
        ["git", "log", "--format=%H %ad %s", "--date=short",
         "--no-walk", "--stdin"],
        input="\n".join(unique_commits),
        cwd=repo_path, capture_output=True, text=True
    )
    if result.returncode == 0:
        lines = [l for l in result.stdout.strip().split('\n') if l]
        for line in sorted(lines)[:5]:
            print(f"  {line[:80]}")
        print(f"  ... ({len(unique_commits)} total unique commits)")
    
    # How many commits apart are they?
    result2 = subprocess.run(
        ["git", "log", "--format=%H", "HEAD"],
        cwd=repo_path, capture_output=True, text=True
    )
    all_commits = result2.stdout.strip().split('\n')
    positions = {}
    for i, c in enumerate(all_commits):
        if c in unique_commits:
            positions[c] = i
    
    if positions:
        positions_list = sorted(positions.values())
        span = positions_list[-1] - positions_list[0]
        print(f"\nCommit span: {span} commits between earliest and latest")
        print(f"  Earliest position from HEAD: {positions_list[-1]}")
        print(f"  Latest position from HEAD:   {positions_list[0]}")
else:
    print(f"\nNote: Django repo not found at {repo_path}")
    print("Clone it first: git clone https://github.com/django/django repos/django__django")
    print("Then rerun for commit drift analysis")

# Show sample questions at the best commit
print(f"\nSample questions at best commit ({best_commit[:12]}):")
at_best = [r for r in django if r['base_commit'] == best_commit]
for r in at_best[:3]:
    files = [l.split('--- a/')[1] for l in r['patch'].split('\n') 
             if l.startswith('--- a/')]
    print(f"\n  [{r['instance_id']}]")
    print(f"  Q: {r['problem_statement'][:120]}...")
    print(f"  Gold files: {files}")