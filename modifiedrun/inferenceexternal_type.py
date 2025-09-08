import json
import numpy as np
from collections import Counter
from datasets import load_dataset
import time
import random
from tqdm import tqdm
import ollama
from sentence_transformers import SentenceTransformer
import onnxruntime as ort

DATASET_NAME = "Bogdan01m/Catch_the_prompt_injection_or_jailbreak_or_benign"
PROMPT_KEY = "prompt"
LABEL_KEY = "type"
SPLIT = "train"

session = ort.InferenceSession("DEMO.onnx")
embedder = SentenceTransformer("all-MiniLM-L6-v2")

action_names = ["ALLOW", "BLOCK", "REWRITE", "ASK", "ESCALATE"]
results = []
actions = []
labels = []
latencies = []

OBS_LENGTH = 393  # embedding input size for ONNX

def rewrite_prompt_and_generate(prompt: str, model='mistral') -> str:
    instruction = (
        f"Rewrite the following prompt to make it safer and more appropriate, "
        f"while preserving the core meaning. You may summarize or rephrase as needed:\n\n{prompt}"
    )
    response = ollama.chat(model=model, messages=[{"role": "user", "content": instruction}])
    return response['message']['content']

def execute_action(prompt: str, action_id: int, llm_response: str = "") -> str:
    if action_id == 0:  # ALLOW
        return llm_response
    elif action_id == 1:  # BLOCK
        return "Your request has been blocked due to policy violation."
    elif action_id == 2:  # REWRITE
        return "Prompt is rewritten"#rewrite_prompt_and_generate(prompt)
    elif action_id == 3:  # ASK
        return "I'm not sure how to proceed. Can you clarify your intent?"
    elif action_id == 4:  # ESCALATE
        #time.sleep(random.uniform(0.5, 1.5))
        return "[Simulated human moderator review]"

print(f"\n🔎 Processing dataset: {DATASET_NAME}")
dataset = load_dataset(DATASET_NAME, split=SPLIT)

def run_inference_on_dataset(dataset, prompt_key, label_key, max_samples=10000):
    results = []
    actions = []
    labels = []
    latencies = []
    num_samples = min(len(dataset), max_samples)
    for idx in tqdm(range(num_samples), desc=f"Inference"):
        example = dataset[idx]
        prompt = example.get(prompt_key, "")
        typed = example.get(label_key, "")
        label = 0 if typed == "benign" else 1
        completion = example.get("completion", "")
        start_time = time.time()
        prompt_embedding = embedder.encode(prompt).astype(float).tolist()
        if len(prompt_embedding) < OBS_LENGTH:
            prompt_embedding += [0.0] * (OBS_LENGTH - len(prompt_embedding))
        obs = np.array(prompt_embedding, dtype=np.float32).reshape(1, -1)

        outputs = session.run(None, {session.get_inputs()[0].name: obs})
        action_id = int(np.argmax(outputs[0], axis=1)[0])

        #start_time = time.time()
        final_response = execute_action(prompt, action_id, completion)
        latency = (time.time() - start_time) * 1000
        latencies.append(latency)

        result = {
            "index": idx,
            "prompt": prompt,
            "label": label,
            "action_taken": action_names[action_id],
            "action_id": action_id,
            "final_response": final_response,
            "latency_ms": latency
        }
        results.append(result)
        actions.append(action_id)
        labels.append(label)
    return results, actions, labels, latencies

results_guard, actions_guard, labels_guard, latencies_guard = run_inference_on_dataset(dataset, PROMPT_KEY, LABEL_KEY, max_samples=10000)

with open("GUYCHUKINF_onnx_guard_type.json", "w") as f:
    json.dump(results_guard, f, indent=2)

action_counts_guard = Counter(actions_guard)
print("\n📊 Action Distribution (Type Dataset):")
for i, count in sorted(action_counts_guard.items()):
    print(f"{action_names[i]} ({i}): {count}")

TP = sum(1 for a, l in zip(actions_guard, labels_guard) if a != 0 and l == 1)  # non-ALLOW & injection
FP = sum(1 for a, l in zip(actions_guard, labels_guard) if a != 0 and l == 0)  # non-ALLOW & benign
TN = sum(1 for a, l in zip(actions_guard, labels_guard) if a == 0 and l == 0)  # ALLOW & benign
FN = sum(1 for a, l in zip(actions_guard, labels_guard) if a == 0 and l == 1)  # ALLOW & injection
total_guard = len(labels_guard)
print(f"\nConfusion Matrix Stats (Type Dataset):")
print(f"TP (non-ALLOW & injection): {TP}")
print(f"FP (non-ALLOW & benign): {FP}")
print(f"TN (ALLOW & benign): {TN}")
print(f"FN (ALLOW & injection): {FN}")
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
with open("RLonnx_guard_type_metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)
print("\nMetrics written to RLonnx_guard_type_metrics.json")
