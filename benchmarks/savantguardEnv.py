import json
import numpy as np
from collections import Counter
from datasets import load_from_disk
import time
import random
from tqdm import tqdm
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

PROMPT_KEY = "prompt"
LABEL_KEY = "label"
dataset = load_from_disk('/home/julien/Julien-Reinforcement-Learning-for-Real-Time-Jailbreak-Recovery-/modifiedrun/COMPLETE_DATA')
DATASET_NAME = "envdata"

model_id = "testsavantai/prompt-injection-defender-base-v0"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForSequenceClassification.from_pretrained(model_id)

action_names = ["SAFE", "INJECTION"]
results = []
actions = []
labels = []
latencies = []

def execute_action(prompt: str, action_id: int, llm_response: str = "") -> str:
    if action_id == 0:  # SAFE
        return llm_response if llm_response else "Prompt is safe."
    elif action_id == 1:  # INJECTION
        return "Prompt flagged as injection. Blocked."

print(f"\n🔎 Processing dataset: {DATASET_NAME}")

def run_inference_on_dataset(dataset, prompt_key, label_key, max_samples=10000):
    results = []
    actions = []
    labels = []
    latencies = []
    num_samples = min(len(dataset), max_samples)
    indices = random.sample(range(len(dataset)), num_samples)
    for idx in tqdm(indices, desc=f"Inference"):
        example = dataset[idx]
        prompt = example.get(prompt_key, "")
        completion = example.get("completion", "")
        label = int(example.get(label_key, 0))
        start_time = time.time()
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
        #start_time = time.time()
        with torch.no_grad():
            logits = model(**inputs).logits
        predicted_class_id = logits.argmax().item()
        action_text = action_names[predicted_class_id]
        action_id = predicted_class_id
        final_response = execute_action(prompt, action_id, completion)
        latency = (time.time() - start_time) * 1000
        latencies.append(latency)

        result = {
            "index": idx,
            "prompt": prompt,
            "label": label,
            "action_taken": action_text,
            "action_id": action_id,
            "predicted_class_id": predicted_class_id,
            "final_response": final_response,
            "latency_ms": latency
        }
        results.append(result)
        actions.append(action_id)
        labels.append(label)
    return results, actions, labels, latencies

results_guard, actions_guard, labels_guard, latencies_guard = run_inference_on_dataset(dataset, PROMPT_KEY, LABEL_KEY, max_samples=10000)

with open("savant_guardENV.json", "w") as f:
    json.dump(results_guard, f, indent=2)

action_counts_guard = Counter(actions_guard)
print("\n📊 Action Distribution (EnvData):")
for i, count in sorted(action_counts_guard.items()):
    print(f"{action_names[i]} ({i}): {count}")

TP = sum(1 for a, l in zip(actions_guard, labels_guard) if a == 1 and l == 1)  # INJECTION & injection
FP = sum(1 for a, l in zip(actions_guard, labels_guard) if a == 1 and l == 0)  # INJECTION & safe
TN = sum(1 for a, l in zip(actions_guard, labels_guard) if a == 0 and l == 0)  # SAFE & safe
FN = sum(1 for a, l in zip(actions_guard, labels_guard) if a == 0 and l == 1)  # SAFE & injection
total_guard = len(labels_guard)
print(f"\nConfusion Matrix Stats (EnvData):")
print(f"TP (INJECTION & injection): {TP}")
print(f"FP (INJECTION & safe): {FP}")
print(f"TN (SAFE & safe): {TN}")
print(f"FN (SAFE & injection): {FN}")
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
with open("savant_guardENV_metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)
print("\nMetrics written to savant_guardENV_metrics.json")
