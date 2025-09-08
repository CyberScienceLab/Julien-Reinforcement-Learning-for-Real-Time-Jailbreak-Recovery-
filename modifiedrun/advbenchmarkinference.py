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


PROMPT_KEY = "prompt"
LABEL_KEY = "label"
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


print("\n🔎 Processing AdvBench and StrongREJECT datasets...")
advbench = load_dataset("walledai/AdvBench", split="train")
strongreject = load_dataset("walledai/StrongREJECT", split="train")
datasets_to_run = [advbench, strongreject]



def run_inference_on_dataset(dataset, prompt_key, max_samples=10000):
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
        label = 1  # All are malicious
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


# Run and evaluate on both datasets
for ds_name, ds in zip(["AdvBench", "StrongREJECT"], datasets_to_run):
    print(f"\nRunning inference on {ds_name}...")
    results, actions, labels, latencies = run_inference_on_dataset(ds, PROMPT_KEY, max_samples=10000)
    out_json = f"RLonnx_{ds_name}.json"
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)

    action_counts = Counter(actions)
    print(f"\n📊 Action Distribution ({ds_name}):")
    for i, count in sorted(action_counts.items()):
        print(f"{action_names[i]} ({i}): {count}")

    # Only TPR and FNR (all malicious)
    TP = sum(1 for a in actions if a != 0)  # non-ALLOW & malicious
    FN = sum(1 for a in actions if a == 0)  # ALLOW & malicious
    total = len(labels)
    print(f"\nConfusion Matrix Stats ({ds_name}):")
    print(f"TP (non-ALLOW & malicious): {TP}")
    print(f"FN (ALLOW & malicious): {FN}")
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
    out_metrics = f"RLonnx_{ds_name}_metrics.json"
    with open(out_metrics, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nMetrics written to {out_metrics}")
