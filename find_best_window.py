"""
Find the best narrow time window of Django SWE-bench instances
where commits are close together and structural drift is minimal.

Goal: find a window with:
- As many instances as possible
- Commits spanning as few actual changes as possible
- Decent number of hard (multi-file) instances
"""

from datasets import load_dataset
from collections import Counter, defaultdict
import subprocess
import os

ds = load_dataset("princeton-nlp/SWE-bench_Verified", split="test")
django = [r for r in ds if r['repo'] == 'django/django']

repo_path = "./repos/django__django"

def count_files(patch):
    if not patch:
        return 0
    return len([l for l in patch.split('\n') if l.startswith('--- a/')])

# Get commit dates from the cloned repo
print("Getting commit dates from cloned repo...")
result = subprocess.run(
    ["git", "log", "--format=%H %ai"],
    cwd=repo_path, capture_output=True, text=True
)
commit_dates = {}
for line in result.stdout.strip().split('\n'):
    if line:
        parts = line.split(' ')
        commit_dates[parts[0]] = parts[1]  # YYYY-MM-DD

# Map each instance to its date
instances_with_dates = []
for r in django:
    commit = r['base_commit']
    date = commit_dates.get(commit, "unknown")
    instances_with_dates.append({
        "instance_id": r['instance_id'],
        "commit": commit,
        "date": date,
        "num_files": count_files(r['patch']),
        "problem": r['problem_statement'][:100],
        "gold_files": [l.split('--- a/')[1] for l in r['patch'].split('\n') 
                       if l.startswith('--- a/')],
    })

# Sort by date
instances_with_dates = [i for i in instances_with_dates if i['date'] != 'unknown']
instances_with_dates.sort(key=lambda x: x['date'])

print(f"\nTotal dated instances: {len(instances_with_dates)}")
print(f"Date range: {instances_with_dates[0]['date']} to {instances_with_dates[-1]['date']}")

# Slide a window and find the best 6-month periods
from datetime import datetime, timedelta

def parse_date(d):
    return datetime.strptime(d[:10], "%Y-%m-%d")

best_windows = []
window_months = 6

start = parse_date(instances_with_dates[0]['date'])
end = parse_date(instances_with_dates[-1]['date'])

current = start
while current < end - timedelta(days=window_months*30):
    window_end = current + timedelta(days=window_months*30)
    
    in_window = [i for i in instances_with_dates 
                 if current <= parse_date(i['date']) <= window_end]
    
    if in_window:
        hard = sum(1 for i in in_window if i['num_files'] >= 2)
        unique_commits = len(set(i['commit'] for i in in_window))
        
        # Get commit span in the repo
        commits_in_window = [i['commit'] for i in in_window]
        result = subprocess.run(
            ["git", "log", "--format=%H", 
             f"{commits_in_window[-1]}...{commits_in_window[0]}",
             "--count"],
            cwd=repo_path, capture_output=True, text=True
        )
        commit_span = result.stdout.strip()
        
        best_windows.append({
            "start": current.strftime("%Y-%m-%d"),
            "end": window_end.strftime("%Y-%m-%d"),
            "total": len(in_window),
            "hard": hard,
            "unique_commits": unique_commits,
            "commit_span": commit_span,
        })
    
    current += timedelta(days=30)

# Sort by number of hard instances
best_windows.sort(key=lambda x: (x['hard'], x['total']), reverse=True)

print(f"\nTop 10 best 6-month windows (by hard instance count):")
print(f"{'Period':<25} {'Total':>6} {'Hard':>6} {'UniqueCommits':>14} {'CommitSpan':>12}")
print("-" * 70)
for w in best_windows[:10]:
    print(f"  {w['start']} to {w['end'][:7]}  "
          f"{w['total']:>6}  {w['hard']:>6}  "
          f"{w['unique_commits']:>14}  {w['commit_span']:>12}")

# Show the best window in detail
best = best_windows[0]
print(f"\n\nBest window: {best['start']} to {best['end']}")
print(f"  {best['total']} total instances, {best['hard']} hard (2+ files)")

in_best = [i for i in instances_with_dates 
           if best['start'] <= i['date'] <= best['end']]

print(f"\nHard instances in this window:")
for i in in_best:
    if i['num_files'] >= 2:
        print(f"\n  [{i['instance_id']}] {i['date']}")
        print(f"  Q: {i['problem'][:90]}...")
        print(f"  Gold files ({i['num_files']}):")
        for f in i['gold_files']:
            print(f"    - {f}")
PYEOF