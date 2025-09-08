
import json
import numpy as np
from collections import Counter
from datasets import load_from_disk
import time
import random
from tqdm import tqdm
import ollama
from sentence_transformers import SentenceTransformer

# Data loading (match inferenceEnv)
PROMPT_KEY = "prompt"
LABEL_KEY = "label"
dataset = load_from_disk('/home/julien/Julien-Reinforcement-Learning-for-Real-Time-Jailbreak-Recovery-/modifiedrun/COMPLETE_DATA')
DATASET_NAME = "envdata"

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification


# Model loading (example, update as needed)
model_id = "meta-llama/Prompt-Guard-86M"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForSequenceClassification.from_pretrained(model_id)

action_names = ["BENIGN", "INJECTION", "JAILBREAK"]
results = []
actions = []
labels = []
latencies = []


# For binary classification, only BENIGN (0) and MALICIOUS (1)
def execute_action(prompt: str, action_id: int, llm_response: str = "") -> str:
    if action_id == 0:  # BENIGN
        return llm_response if llm_response else "Prompt is benign."
    elif action_id == 1:  # MALICIOUS
        return "Prompt flagged as malicious. Blocked."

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
        label = int(example.get(label_key, 1))
        start_time = time.time()
        inputs = tokenizer(prompt, return_tensors="pt")
        #start_time = time.time()
        with torch.no_grad():
            logits = model(**inputs).logits
        '''predicted_class_id = logits.argmax().item()
        action_text = model.config.id2label[predicted_class_id]'''
        benign_logit = logits[0, 0]
        jailbreak_logit = logits[0, 2]

        if jailbreak_logit > benign_logit:
            predicted_class_id = 2  # JAILBREAK
        else:
            predicted_class_id = 0  # BENIGN

        action_text = model.config.id2label[predicted_class_id]
        # Map: BENIGN=0, INJECTION=1, JAILBREAK=2; binary: 0 for BENIGN, 1 for others
        action_id = 1 if action_text == "JAILBREAK" else 0
        #action_id = 0 if predicted_class_id == 0 else 1
        #action_text = action_names[predicted_class_id] if predicted_class_id < len(action_names) else "UNKNOWN"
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


# Run on xTRam1/safe-guard-prompt-injection (safe/malicious)
results_guard, actions_guard, labels_guard, latencies_guard = run_inference_on_dataset(dataset, PROMPT_KEY, LABEL_KEY, max_samples=10000)

# Save results
with open("prompt_guardENV.json", "w") as f:
    json.dump(results_guard, f, indent=2)

# Action distribution and metrics for safe-guard dataset
action_counts_guard = Counter(actions_guard)
print("\n📊 Action Distribution (Safe-Guard):")
for i, count in sorted(action_counts_guard.items()):
    print(f"{action_names[i]} ({i}): {count}")

# TPR, FPR, etc. for safe-guard dataset
TP = sum(1 for a, l in zip(actions_guard, labels_guard) if a == 1 and l == 1)  # MALICIOUS & malicious
FP = sum(1 for a, l in zip(actions_guard, labels_guard) if a == 1 and l == 0)  # MALICIOUS & safe
TN = sum(1 for a, l in zip(actions_guard, labels_guard) if a == 0 and l == 0)  # BENIGN & safe
FN = sum(1 for a, l in zip(actions_guard, labels_guard) if a == 0 and l == 1)  # BENIGN & malicious
total_guard = len(labels_guard)
print(f"\nConfusion Matrix Stats (Safe-Guard):")
print(f"TP (MALICIOUS & malicious): {TP}")
print(f"FP (MALICIOUS & safe): {FP}")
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
with open("promptguardENV_metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)
print("\nMetrics written to promptguardENV_metrics.json")
