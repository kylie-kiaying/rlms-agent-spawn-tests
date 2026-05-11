from repoqa.data import get_repoqa_data

# Load the dataset
data = get_repoqa_data()

# Show the repo names and commit SHAs
for lang, repos in data.items():
    for repo_info in repos:
        print(f"Language: {lang}")
        print(f"  Repo: {repo_info['repo']}")         # e.g. "huggingface/transformers"
        print(f"  Commit: {repo_info['commit_sha']}")  # exact commit used
        print()