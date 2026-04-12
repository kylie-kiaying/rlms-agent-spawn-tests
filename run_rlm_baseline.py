import os
import time
import json

try:
    __import__("_rlm_import_fix")
except ImportError:
    pass 

from rlm import RLM
from rlm.logger import RLMLogger
from dotenv import load_dotenv, find_dotenv

from rlm.utils.prompts import RLM_SYSTEM_PROMPT 

from shared.oolong_dataset import load_test_cases
from shared.evaluator import evaluate_oolong_response

load_dotenv(find_dotenv(), override=True)

MODEL_NAME = "claude-sonnet-4-6" 
NUM_QUERIES = 3

# change this to "real" when you want to run the D&D transcripts
DATASET_TO_USE = "synth" 
LOG_DIR = f"./logs/rlm_baseline_{DATASET_TO_USE}"

# this prompt should only be used for oolong sythetic numeric dataset
SYNTH_PROMPT = RLM_SYSTEM_PROMPT + """
CRITICAL OVERRIDE FOR COUNTING TASKS:
When the task asks "how many data points are classified as label X", you MUST:
1. Use Python string counting in the REPL — context.count('|| Label: X')
   This is exact and deterministic. Do NOT use llm_query() or rlm_query() for counting.
2. Example:
```repl
count = context.count('|| Label: abbreviation')
print(count)
```
Then call FINAL(count).

Using llm_query() to count will give wrong answers because LLMs cannot count reliably.
Python counting is always exact. Use it.
"""

REAL_PROMPT = RLM_SYSTEM_PROMPT + """
CRITICAL INSTRUCTIONS:
You must write and execute Python code in the REPL to explore the massive text and calculate the exact answer. Do not guess.
Once you have calculated the final number, use the framework's FINAL() action to submit your answer and stop.
"""

RLM_PROMPT = SYNTH_PROMPT if DATASET_TO_USE == "synth" else REAL_PROMPT

def run_rlm():
    api_key = os.getenv("ANTHROPIC_API_KEY")
    os.makedirs(LOG_DIR, exist_ok=True)
    index_path = os.path.join(LOG_DIR, "index.jsonl")
    samples = load_test_cases(dataset_type=DATASET_TO_USE, num_samples=NUM_QUERIES)
    
    for i, sample in enumerate(samples):
        print(f"\n[{i+1}/{NUM_QUERIES}] Q: {sample['question'][:80]}...")
        
        logger = RLMLogger(log_dir=LOG_DIR, file_name=f"sample_{i:03d}")
        rlm = RLM(
            backend="anthropic",
            backend_kwargs={"api_key": api_key, "model_name": MODEL_NAME},
            logger=logger,
            custom_system_prompt=RLM_PROMPT,
            max_iterations=10,
            verbose=True
        )
        
        t0 = time.perf_counter()
        try:
            result = rlm.completion(prompt=sample["context"], root_prompt=sample["question"])
            response = result.response
            cost = result.usage_summary.total_cost
        except Exception as e:
            print(f"Error: {e}")
            continue
            
        elapsed = time.perf_counter() - t0
        
        eval_out = evaluate_oolong_response(response, sample["answer"])
        print(f"Score: {eval_out['score']} | Time: {elapsed:.1f}s | Cost: ${cost}")

        print(f"Time: {elapsed:.1f}s | Cost: ${cost}")
        print(f"Model Output: {response.strip()}")
        print(f"Extracted: '{eval_out['extracted']}' | Gold Answer: '{sample['answer']}'")
        print(f"Score: {eval_out['score']}")
    
        entry = {
            "sample_index": i,
            "question": sample["question"],
            "score": eval_out["score"],
            "elapsed_seconds": elapsed,
            "cost": cost
        }
        with open(index_path, "a") as f:
            json.dump(entry, f)
            f.write("\n")

if __name__ == "__main__":
    run_rlm()