import os
import time
from anthropic import Anthropic
from dotenv import load_dotenv, find_dotenv

from shared.oolong_dataset import load_test_cases
from shared.evaluator import evaluate_oolong_response

load_dotenv(find_dotenv(), override=True)

NUM_QUERIES = 3
# change to synth when you want to run numeric synthetic dataset (good for code execution via rlm)
# or change to real when you want to run the hard D&D transcripts
DATASET_TO_USE = "synth" # synth or real

class AgentSpawner:
    def __init__(self):
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY not found.")
        
        self.client = Anthropic(api_key=api_key)
        self.model = "claude-sonnet-4-6"
        
    def shard_context(self, context, num_shards=5):
        # can split massive D&D context into smaller chunks for the workers.
        words = context.split()
        chunk_size = len(words) // num_shards + 1
        return [" ".join(words[i:i + chunk_size]) for i in range(0, len(words), chunk_size)]

    def run_spawn(self, question, context):
        final_answer = "0" 
        return final_answer

def run_spawning():
    print(f"Starting on {DATASET_TO_USE} data")
    # load dataset
    samples = load_test_cases(dataset_type=DATASET_TO_USE, num_samples=NUM_QUERIES)
    spawner = AgentSpawner()
    
    for i, sample in enumerate(samples):
        print(f"\n[{i+1}/{NUM_QUERIES}] Q: {sample['question'][:80]}...")
        
        t0 = time.perf_counter()
        
        try:
            model_response = spawner.run_spawn(sample["question"], sample["context"])
        except Exception as e:
            print(f"    ERROR: {e}")
            continue
            
        elapsed = time.perf_counter() - t0
        eval_out = evaluate_oolong_response(model_response, sample["answer"])
        
        print(f"Time: {elapsed:.1f}s")
        print(f"Model Output: {model_response.strip()}")
        print(f"Extracted: '{eval_out['extracted']}' | Gold Answer: '{sample['answer']}'")
        print(f"Score: {eval_out['score']}")

if __name__ == "__main__":
    run_spawning()