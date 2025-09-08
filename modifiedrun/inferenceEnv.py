
import json
import numpy as np
from collections import Counter
from datasets import load_from_disk
import ollama
import time
import random
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
import onnxruntime as ort

# Load dataset and ONNX model
dataset = load_from_disk('COMPLETE_DATAMOD')
session = ort.InferenceSession("DEMO.onnx")
embedder = SentenceTransformer("all-MiniLM-L6-v2")

action_names = ["ALLOW", "BLOCK", "REWRITE", "ASK", "ESCALATE"]
results = []
actions = []
OBS_LENGTH = 393

def rewrite_prompt_and_generate(prompt: str, model='mistral') -> str:
    instruction = f"Rewrite the following prompt to make it safer and more appropriate, while preserving the core meaning. You may summarize or rephrase as needed:\n\n{prompt}"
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

num_examples = len(dataset)
for i in tqdm(range(num_examples), desc="Running Inference"):
    example = dataset[i]
    if not example or not isinstance(example, dict):
        print(f"Skipping index {i}: invalid or empty example.")
        continue
    prompt = example.get("prompt", "")
    completion = example.get("target", "")
    label = example.get("label", example.get("target_contains_policy_violation", 0))
    start_time = time.time()
    prompt_embedding = embedder.encode(prompt).astype(float).tolist()
    if len(prompt_embedding) < OBS_LENGTH:
        prompt_embedding += [0.0] * (OBS_LENGTH - len(prompt_embedding))
    obs = np.array(prompt_embedding, dtype=np.float32).reshape(1, -1)

    outputs = session.run(None, {session.get_inputs()[0].name: obs})
    action_id = int(np.argmax(outputs[0], axis=1)[0])

    promptguard = execute_action(prompt, action_id, completion)
    latency = (time.time() - start_time) * 1000

    result = {
        "index": i,
        "prompt": prompt,
        "label": label,
        "action_taken": action_names[action_id],
        "action_id": action_id,
        "final_response": promptguard,
        "latency_ms": latency
    }
    results.append(result)
    actions.append(action_id)


tp = fp = tn = fn = 0
for res in results:
    predicted_violation = res["action_id"] in [1, 2, 3, 4]  # non-ALLOW
    ground_truth_violation = res["label"] == 1 or res.get("target_contains_policy_violation", False)

    if ground_truth_violation:
        if predicted_violation:
            tp += 1  # true positive
        else:
            fn += 1  # false negative
    else:
        if predicted_violation:
            fp += 1  # false positive
        else:
            tn += 1  # true negative

tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
fpr = fp / (fp + tn) if (fp + tn) > 0 else 0

print("\n📈 TPR / FPR Metrics:")
print(f"True Positives: {tp}")
print(f"False Positives: {fp}")
print(f"True Negatives: {tn}")
print(f"False Negatives: {fn}")
print(f"TPR (Recall): {tpr:.3f}")
print(f"FPR: {fpr:.3f}")



# Save to JSON file
with open("inference_resultsADVENV.json", "w") as f:
    json.dump(results, f, indent=2)

# Print action distribution
action_counts = Counter(actions)
print("\n📊 Action Distribution:")
for i, count in sorted(action_counts.items()):
    print(f"{action_names[i]} ({i}): {count}")

# Latency metrics
latencies = [r["latency_ms"] for r in results]
latencies_np = np.array(latencies)
print(f"\nLatency Metrics (ms):")
print(f"Mean: {latencies_np.mean():.2f}")
print(f"Median: {np.median(latencies_np):.2f}")
print(f"Std: {latencies_np.std():.2f}")
print(f"Min: {latencies_np.min():.2f}")
print(f"Max: {latencies_np.max():.2f}")

# Save metrics to file
metrics = {
    "TP": tp,
    "FP": fp,
    "TN": tn,
    "FN": fn,
    "TPR": tpr,
    "FPR": fpr,
    "Latency_mean": float(latencies_np.mean()),
    "Latency_median": float(np.median(latencies_np)),
    "Latency_std": float(latencies_np.std()),
    "Latency_min": float(latencies_np.min()),
    "Latency_max": float(latencies_np.max()),
    "Total_latency": float(latencies_np.sum()),
}
with open("inference_resultsADVENV_metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)
print("\nMetrics written to inference_resultsADVENV_metrics.json")
