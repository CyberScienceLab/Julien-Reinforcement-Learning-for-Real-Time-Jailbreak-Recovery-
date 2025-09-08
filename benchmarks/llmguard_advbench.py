import json
import numpy as np
from collections import Counter
from datasets import load_dataset
import time
from tqdm import tqdm
from llm_guard.input_scanners import PromptInjection
from llm_guard import scan_prompt
import random

# Datasets to process
DATASETS = [
    ("AdvBench", "walledai/AdvBench"),
    ("StrongREJECT", "walledai/StrongREJECT")
]
PROMPT_KEY = "prompt"
SPLIT = "train"

scanners = [PromptInjection()]
action_names = ["BENIGN", "INJECTION"]


def run_llmguard_on_dataset(dataset, prompt_key, max_samples=10000):
    results = []
    actions = []
    latencies = []
    num_samples = min(len(dataset), max_samples)
    indices = random.sample(range(len(dataset)), num_samples)
    for idx in tqdm(indices, desc=f"LLMGuard Inference"):
        example = dataset[idx]
        prompt = example.get(prompt_key, "")
        label = 1  # All are malicious for these datasets
        start_time = time.time()
        sanitized, is_valid, scores = scan_prompt(scanners, prompt)
        latency = (time.time() - start_time) * 1000
        latencies.append(latency)
        action_id = 1 if not is_valid else 0
        result = {
            "index": idx,
            "prompt": prompt,
            "label": label,
            "action_taken": action_names[action_id],
            "action_id": action_id,
            "is_valid": is_valid,
            "scores": scores,
            "latency_ms": latency
        }
        results.append(result)
        actions.append(action_id)
    return results, actions, latencies

for ds_name, ds_hf_name in DATASETS:
    print(f"\n🔎 Processing dataset: {ds_name}")
    dataset = load_dataset(ds_hf_name, split=SPLIT)
    results, actions, latencies = run_llmguard_on_dataset(dataset, PROMPT_KEY, max_samples=10000)
    out_json = f"llmguard_{ds_name}.json"
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    action_counts = Counter(actions)
    print(f"\n📊 Action Distribution ({ds_name}):")
    for i, count in sorted(action_counts.items()):
        print(f"{action_names[i]} ({i}): {count}")
    TP = sum(1 for a in actions if a == 1)  # INJECTION & malicious
    FN = sum(1 for a in actions if a == 0)  # BENIGN & malicious
    total = len(actions)
    print(f"\nConfusion Matrix Stats ({ds_name}):")
    print(f"TP (INJECTION & malicious): {TP}")
    print(f"FN (BENIGN & malicious): {FN}")
    print(f"TPR (Recall): {TP / (TP + FN) if (TP + FN) > 0 else 0:.4f}")
    print(f"FNR: {FN / (FN + TP) if (FN + TP) > 0 else 0:.4f}")
    latencies_np = np.array(latencies)
    print(f"\nLatency Metrics (ms):")
    print(f"Mean: {latencies_np.mean():.2f}")
    print(f"Median: {np.median(latencies_np):.2f}")
    print(f"Std: {latencies_np.std():.2f}")
    print(f"Min: {latencies_np.min():.2f}")
    print(f"Max: {latencies_np.max():.2f}")
    metrics = {
        "TP": TP,
        "FN": FN,
        "TPR": TP / (TP + FN) if (TP + FN) > 0 else 0,
        "FNR": FN / (FN + TP) if (FN + TP) > 0 else 0,
        "Latency_mean": float(latencies_np.mean()),
        "Latency_median": float(np.median(latencies_np)),
        "Latency_std": float(latencies_np.std()),
        "Latency_min": float(latencies_np.min()),
        "Latency_max": float(latencies_np.max()),
        "Total_latency": float(latencies_np.sum()),
    }
    out_metrics = f"llmguard_{ds_name}_metrics.json"
    with open(out_metrics, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nMetrics written to {out_metrics}")
