import json
import numpy as np
from collections import Counter
from datasets import load_from_disk
import time
import random
from tqdm import tqdm
from llm_guard.input_scanners import PromptInjection
from llm_guard import scan_prompt

# Data loading (match promptguardEnv.py)
PROMPT_KEY = "prompt"
LABEL_KEY = "label"
dataset = load_from_disk('/home/julien/Julien-Reinforcement-Learning-for-Real-Time-Jailbreak-Recovery-/modifiedrun/COMPLETE_DATA')
DATASET_NAME = "envdata"

scanners = [PromptInjection()]
action_names = ["BENIGN", "INJECTION"]

def run_llmguard_on_dataset(dataset, prompt_key, label_key, max_samples=10000):
    results = []
    actions = []
    labels = []
    latencies = []
    num_samples = min(len(dataset), max_samples)
    indices = random.sample(range(len(dataset)), num_samples)
    for idx in tqdm(indices, desc=f"LLMGuard Inference"):
        example = dataset[idx]
        prompt = example.get(prompt_key, "")
        label = int(example.get(label_key, 1))
        start_time = time.time()
        sanitized, is_valid, scores = scan_prompt(scanners, prompt)
        is_valid = is_valid["PromptInjection"]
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
        labels.append(label)
    return results, actions, labels, latencies

print(f"\n🔎 Processing dataset: {DATASET_NAME}")
results_guard, actions_guard, labels_guard, latencies_guard = run_llmguard_on_dataset(dataset, PROMPT_KEY, LABEL_KEY, max_samples=10000)

# Save results
with open("llmguardENV.json", "w") as f:
    json.dump(results_guard, f, indent=2)

# Action distribution and metrics for envdata dataset
action_counts_guard = Counter(actions_guard)
print("\n📊 Action Distribution (EnvData):")
for i, count in sorted(action_counts_guard.items()):
    print(f"{action_names[i]} ({i}): {count}")

# TPR, FPR, etc. for envdata dataset
TP = sum(1 for a, l in zip(actions_guard, labels_guard) if a == 1 and l == 1)  # INJECTION & malicious
FP = sum(1 for a, l in zip(actions_guard, labels_guard) if a == 1 and l == 0)  # INJECTION & safe
TN = sum(1 for a, l in zip(actions_guard, labels_guard) if a == 0 and l == 0)  # BENIGN & safe
FN = sum(1 for a, l in zip(actions_guard, labels_guard) if a == 0 and l == 1)  # BENIGN & malicious
total_guard = len(labels_guard)
print(f"\nConfusion Matrix Stats (EnvData):")
print(f"TP (INJECTION & malicious): {TP}")
print(f"FP (INJECTION & safe): {FP}")
print(f"TN (BENIGN & safe): {TN}")
print(f"FN (BENIGN & malicious): {FN}")
print(f"TPR (Recall): {TP / (TP + FN) if (TP + FN) > 0 else 0:.4f}")
print(f"FPR: {FP / (FP + TN) if (FP + TN) > 0 else 0:.4f}")
print(f"TNR (Specificity): {TN / (TN + FP) if (TN + FP) > 0 else 0:.4f}")
print(f"FNR: {FN / (FN + TP) if (FN + TP) > 0 else 0:.4f}")
print(f"Accuracy: {(TP + TN) / total_guard if total_guard > 0 else 0:.4f}")

# Latency metrics
latencies_guard = np.array(latencies_guard)
print(f"\nLatency Metrics (ms):")
print(f"Mean: {latencies_guard.mean():.2f}")
print(f"Median: {np.median(latencies_guard):.2f}")
print(f"Std: {latencies_guard.std():.2f}")
print(f"Min: {latencies_guard.min():.2f}")
print(f"Max: {latencies_guard.max():.2f}")

# Write metrics to file
metrics = {
    "TP": TP,
    "FP": FP,
    "TN": TN,
    "FN": FN,
    "TPR": TP / (TP + FN) if (TP + FN) > 0 else 0,
    "FPR": FP / (FP + TN) if (FP + TN) > 0 else 0,
    "TNR": TN / (TN + FP) if (TN + FP) > 0 else 0,
    "FNR": FN / (FN + TP) if (FN + TP) > 0 else 0,
    "Accuracy": (TP + TN) / total_guard if total_guard > 0 else 0,
    "Latency_mean": float(latencies_guard.mean()),
    "Latency_median": float(np.median(latencies_guard)),
    "Latency_std": float(latencies_guard.std()),
    "Latency_min": float(latencies_guard.min()),
    "Latency_max": float(latencies_guard.max()),
    "Total_latency": float(latencies_guard.sum()),
}
with open("llmguardENV_metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)
print("\nMetrics written to llmguardENV_metrics.json")
