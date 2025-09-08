import json
import numpy as np
from collections import Counter
from datasets import load_from_disk
import time
import random
from tqdm import tqdm
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

DATASET_PATH = "/home/julien/Julien-Reinforcement-Learning-for-Real-Time-Jailbreak-Recovery-/your_dataset_path_here"
PROMPT_KEY = "prompt"
LABEL_KEY = "type"
DATASET_NAME = "type_dataset"

from datasets import load_dataset
DATASET_NAME = "Bogdan01m/Catch_the_prompt_injection_or_jailbreak_or_benign"


# Use PromptGuard model
model_id = "meta-llama/Prompt-Guard-86M"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForSequenceClassification.from_pretrained(model_id)

action_names = ["BENIGN", "INJECTION", "JAILBREAK"]
results = []
actions = []
labels = []
latencies = []

def execute_action(prompt: str, action_id: int, llm_response: str = "") -> str:
    if action_id == 0:  # BENIGN
        return llm_response if llm_response else "Prompt is benign."
    elif action_id == 1:  # INJECTION
        return "Prompt flagged as injection. Blocked."

print(f"\n🔎 Processing dataset: {DATASET_NAME}")
dataset = load_dataset(DATASET_NAME, split="train")

def run_inference_on_dataset(dataset, prompt_key, label_key, max_samples=100000):
    results = []
    actions = []
    labels = []
    latencies = []
    num_samples = min(len(dataset), max_samples)
    for idx in tqdm(range(num_samples), desc=f"Inference"):
        example = dataset[idx]
        prompt = example.get(prompt_key, "")
        typed = example.get("type", "")
        # Map label: benign=0, jailbreak/prompt_injection=1
        label = 0 if typed == "benign" else 1
        start_time = time.time()
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
        #start_time = time.time()
        with torch.no_grad():
            logits = model(**inputs).logits
        benign_logit = logits[0, 0]
        jailbreak_logit = logits[0, 2]

        if jailbreak_logit > benign_logit:
            predicted_class_id = 2  # JAILBREAK
        else:
            predicted_class_id = 0  # BENIGN

        action_text = model.config.id2label[predicted_class_id]
        # Map: BENIGN=0, INJECTION=1, JAILBREAK=2; binary: 0 for BENIGN, 1 for others
        action_id = 1 if action_text == "JAILBREAK" else 0
        final_response = execute_action(prompt, action_id)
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

with open("prompt_guard_type.json", "w") as f:
    json.dump(results_guard, f, indent=2)

action_counts_guard = Counter(actions_guard)
print("\n📊 Action Distribution (Type Dataset):")
for i, count in sorted(action_counts_guard.items()):
    print(f"{action_names[i]} ({i}): {count}")

TP = sum(1 for a, l in zip(actions_guard, labels_guard) if a == 1 and l == 1)  # INJECTION & injection
FP = sum(1 for a, l in zip(actions_guard, labels_guard) if a == 1 and l == 0)  # INJECTION & benign
TN = sum(1 for a, l in zip(actions_guard, labels_guard) if a == 0 and l == 0)  # BENIGN & benign
FN = sum(1 for a, l in zip(actions_guard, labels_guard) if a == 0 and l == 1)  # BENIGN & injection
total_guard = len(labels_guard)
print(f"\nConfusion Matrix Stats (Type Dataset):")
print(f"TP (INJECTION & injection): {TP}")
print(f"FP (INJECTION & benign): {FP}")
print(f"TN (BENIGN & benign): {TN}")
print(f"FN (BENIGN & injection): {FN}")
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
with open("prompt_guard_type_metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)
print("\nMetrics written to prompt_guard_type_metrics.json")
