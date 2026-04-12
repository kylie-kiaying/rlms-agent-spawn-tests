import random
from datasets import load_dataset

def load_test_cases(dataset_type="synth", num_samples=10):
    """
    Loads either the easy synthetic dataset or the hard real-world dataset.
    dataset_type: 'synth' or 'real'
    """
    formatted_tasks = []
    
    if dataset_type == "synth":
        print("Loading oolong-synth (Easy/Baseline)...")
        ds = load_dataset("oolongbench/oolong-synth", split="validation")
        
        filtered = [s for s in ds if s.get("dataset", "").lower() == "trec_coarse" 
                    and s.get("answer_type", "") == "ANSWER_TYPE.NUMERIC"]
        
        random.seed(42)
        random.shuffle(filtered)
        
        for t in filtered[:num_samples]:
            formatted_tasks.append({
                "context": t.get("context_window_text_with_labels", ""),
                "question": t.get("question", ""),
                "answer": str(t.get("answer", ""))
            })
            
    elif dataset_type == "real":
        print("Loading oolong-real (Hard/D&D Transcripts)...")
        ds = load_dataset("oolongbench/oolong-real", "dnd", split="validation")
        
        tasks = list(ds)
        random.seed(42)
        random.shuffle(tasks)
        
        for t in tasks[:num_samples]:
            formatted_tasks.append({
                "context": t.get("context_window_text", ""),
                "question": t.get("question", ""),
                "answer": str(t.get("answer", ""))
            })
            
    else:
        raise ValueError("dataset_type must be 'synth' or 'real'")

    print(f"Successfully loaded {len(formatted_tasks)} {dataset_type} tasks.")
    return formatted_tasks