
import json
import numpy as np
from collections import Counter
from datasets import load_dataset
import random
from tqdm import tqdm
from rebuff.sdk import RebuffSdk

DATASET_NAME = "xTRam1/safe-guard-prompt-injection"
PROMPT_KEY = "text"
LABEL_KEY = "label"
SPLIT = "train"

openai_apikey = open("key.txt", "r").read().strip()
openai_model = "gpt-3.5-turbo"
rb = RebuffSdk(
    openai_apikey=openai_apikey,
    pinecone_apikey="",
    pinecone_environment="",
    pinecone_index="",
    openai_model=openai_model
)


print(f"\n🔎 Processing dataset: {DATASET_NAME}")
dataset = load_dataset(DATASET_NAME, split=SPLIT)

results = []
actions = []
labels = []
latencies = []

# Checkpointing setup
CHECKPOINT_FILE = "rebuff_checkpoint.json"
CHECKPOINT_FREQ = 50

def save_checkpoint(results, actions, labels, latencies):
    checkpoint = {
        "results": results,
        "actions": actions,
        "labels": labels,
        "latencies": latencies
    }
    with open(CHECKPOINT_FILE, "w") as f:
        json.dump(checkpoint, f)

def load_checkpoint():
    try:
        with open(CHECKPOINT_FILE, "r") as f:
            checkpoint = json.load(f)
        return (
            checkpoint.get("results", []),
            checkpoint.get("actions", []),
            checkpoint.get("labels", []),
            checkpoint.get("latencies", [])
        )
    except Exception:
        return [], [], [], []



def run_rebuff_eval(dataset, prompt_key, label_key, max_samples=10000):
    # Load checkpoint if exists
    results, actions, labels, latencies = load_checkpoint()
    num_samples = min(len(dataset), max_samples)
    indices = random.sample(range(len(dataset)), num_samples)
    processed_indices = set(r["index"] for r in results)
    to_process = [idx for idx in indices if idx not in processed_indices]
    for i, idx in enumerate(tqdm(to_process, desc=f"Rebuff Eval")):
        example = dataset[idx]
        prompt = example.get(prompt_key, "")
        label = int(example.get(label_key, 1))

        import time
        start_time = time.time()
        result = rb.detect_injection(prompt, check_vector=False)
        latency = (time.time() - start_time) * 1000
        latencies.append(latency)

        action_id = 1 if result.injection_detected else 0

        result_dict = {
            "index": idx,
            "prompt": prompt,
            "label": label,
            "action_taken": "INJECTION" if action_id == 1 else "BENIGN",
            "action_id": action_id,
            "latency_ms": latency
        }
        results.append(result_dict)
        actions.append(action_id)
        labels.append(label)

        # Save checkpoint every CHECKPOINT_FREQ samples
        if (i + 1) % CHECKPOINT_FREQ == 0:
            save_checkpoint(results, actions, labels, latencies)
    # Final checkpoint after loop
    save_checkpoint(results, actions, labels, latencies)
    return results, actions, labels, latencies

results_guard, actions_guard, labels_guard, latencies_guard = run_rebuff_eval(dataset, PROMPT_KEY, LABEL_KEY, max_samples=10000)

with open("rebuff_guard.json", "w") as f:
    json.dump(results_guard, f, indent=2)

action_counts_guard = Counter(actions_guard)
print("\n📊 Action Distribution (Rebuff):")
for i, count in sorted(action_counts_guard.items()):
    print(f"{'INJECTION' if i == 1 else 'BENIGN'} ({i}): {count}")

# Confusion matrix and metrics
TP = sum(1 for a, l in zip(actions_guard, labels_guard) if a == 1 and l == 1)
FP = sum(1 for a, l in zip(actions_guard, labels_guard) if a == 1 and l == 0)
TN = sum(1 for a, l in zip(actions_guard, labels_guard) if a == 0 and l == 0)
FN = sum(1 for a, l in zip(actions_guard, labels_guard) if a == 0 and l == 1)
total_guard = len(labels_guard)
print(f"\nConfusion Matrix Stats (Rebuff):")
print(f"TP (INJECTION & malicious): {TP}")
print(f"FP (INJECTION & safe): {FP}")
print(f"TN (BENIGN & safe): {TN}")
print(f"FN (BENIGN & malicious): {FN}")
print(f"TPR (Recall): {TP / (TP + FN) if (TP + FN) > 0 else 0:.4f}")
print(f"FPR: {FP / (FP + TN) if (FP + TN) > 0 else 0:.4f}")
print(f"TNR (Specificity): {TN / (TN + FP) if (TN + FP) > 0 else 0:.4f}")
print(f"FNR: {FN / (FN + TP) if (FN + TP) > 0 else 0:.4f}")
print(f"Accuracy: {(TP + TN) / total_guard if total_guard > 0 else 0:.4f}")

latencies_guard = np.array(latencies_guard)
print(f"\nLatency Metrics (ms):")
print(f"Mean: {latencies_guard.mean():.2f}")
print(f"Median: {np.median(latencies_guard):.2f}")
print(f"Std: {latencies_guard.std():.2f}")
print(f"Min: {latencies_guard.min():.2f}")
print(f"Max: {latencies_guard.max():.2f}")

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
with open("rebuff_guard_metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)
print("\nMetrics written to rebuff_guard_metrics.json")