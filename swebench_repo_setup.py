from datasets import load_dataset
import subprocess, os

dataset = load_dataset("princeton-nlp/SWE-bench_Lite", split="test")

# get unique repos
unique_repos = set(instance['repo'] for instance in dataset)

os.makedirs("./repos", exist_ok=True)

for repo in unique_repos:
    folder = repo.replace("/", "__")  # "django/django" → "django__django"
    path = f"./repos/{folder}"
    
    if not os.path.exists(path):
        print(f"Cloning {repo}...")
        subprocess.run(["git", "clone", f"https://github.com/{repo}", path])
    else:
        print(f"Already have {repo}, skipping")

print("Done. All repos cloned.")