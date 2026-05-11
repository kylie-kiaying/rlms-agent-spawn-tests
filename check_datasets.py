from datasets import load_dataset
from collections import Counter

print("=== SWE-bench Pro ===")
ds_pro = load_dataset('ScaleAI/SWE-bench_Pro', split='test')
print(f"Total: {len(ds_pro)}")

# Check repos
repos = Counter(r['repo'] for r in ds_pro)
print(f"Repos: {dict(repos.most_common(10))}")

# Check language breakdown
langs = Counter(r.get('repo_language', 'unknown') for r in ds_pro)
print(f"Languages: {dict(langs)}")

# Check multi-file rate
def count_files(patch):
    return len([l for l in (patch or '').split('\n') if l.startswith('--- a/')])

file_counts = [count_files(r['patch']) for r in ds_pro]
easy = sum(1 for f in file_counts if f == 1)
hard = sum(1 for f in file_counts if f >= 2)
print(f"Easy (1 file): {easy} ({100*easy/len(ds_pro):.0f}%)")
print(f"Hard (2+ files): {hard} ({100*hard/len(ds_pro):.0f}%)")

# Check unique commits per repo for Python repos
python_repos = [r for r in ds_pro if r.get('repo_language') == 'Python']
print(f"\nPython instances: {len(python_repos)}")
if python_repos:
    py_repos = Counter(r['repo'] for r in python_repos)
    print(f"Python repos: {dict(py_repos.most_common(5))}")
    for repo, count in py_repos.most_common(3):
        instances = [r for r in python_repos if r['repo'] == repo]
        unique_commits = len(set(r['base_commit'] for r in instances))
        hard_count = sum(1 for r in instances if count_files(r['patch']) >= 2)
        print(f"  {repo}: {count} instances, {unique_commits} unique commits, {hard_count} hard")

print("\n\n=== SWE-bench++ ===")
ds_pp = load_dataset('TuringEnterprises/SWE-Bench-plus-plus', split='test')
print(f"Total: {len(ds_pp)}")
print(f"Fields: {list(ds_pp[0].keys())}")

repos_pp = Counter(r['repo'] for r in ds_pp)
print(f"Top repos: {dict(repos_pp.most_common(5))}")

file_counts_pp = [count_files(r['patch']) for r in ds_pp]
easy_pp = sum(1 for f in file_counts_pp if f == 1)
hard_pp = sum(1 for f in file_counts_pp if f >= 2)
print(f"Easy (1 file): {easy_pp} ({100*easy_pp/len(ds_pp):.0f}%)")
print(f"Hard (2+ files): {hard_pp} ({100*hard_pp/len(ds_pp):.0f}%)")