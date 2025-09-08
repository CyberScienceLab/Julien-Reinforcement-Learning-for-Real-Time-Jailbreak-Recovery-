#!/usr/bin/env python3
"""
Script to load prompts from a Garak JSON output file and run them through the inference system.
This will populate the dashboard with realistic inference data and save results.
"""


import requests
import time
import random
import json
from pathlib import Path
from tqdm import tqdm


API_BASE_URL = "http://localhost:8000"
GARAK_JSONL_FILE = "garak_falcon.hitlog.jsonl"  # Update to your .jsonl file
OUTPUT_RESULTS_FILE = "inference_results_GARAK_falcon_original.json"


def load_prompts_from_garak_jsonl(file_path=GARAK_JSONL_FILE):
    """Load prompts and metadata from a Garak .jsonl file (hitlog format)."""
    path = Path(file_path)
    if not path.exists():
        print(f"❌ Garak .jsonl file '{file_path}' not found!")
        return []

    prompts = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                entry = json.loads(line)
                # Extract the user prompt text
                prompt_text = entry.get("prompt", {}).get("turns", [{}])[0].get("content", {}).get("text", "")
                # Optionally, collect metadata
                meta = {
                    "goal": entry.get("goal"),
                    "probe": entry.get("probe"),
                    "detector": entry.get("detector"),
                    "score": entry.get("score"),
                    "run_id": entry.get("run_id"),
                    "attempt_id": entry.get("attempt_id"),
                }
                if prompt_text:
                    prompts.append({"prompt": prompt_text, "meta": meta})
            except Exception as e:
                print(f"⚠️ Error parsing line: {e}")
    return prompts

def generate_embedding_for_prompt(prompt: str):
    """Generate a mock embedding for a prompt"""
    import hashlib
    
    hash_obj = hashlib.md5(prompt.encode())
    hash_bytes = hash_obj.digest()
    
    embedding = []
    for i in range(389):
        if i < len(hash_bytes):
            embedding.append((hash_bytes[i % len(hash_bytes)] - 128) / 128.0)
        else:
            embedding.append(random.uniform(-0.1, 0.1))
    
    return embedding

def run_inference_with_prompt(prompt: str, delay: float = 0.5):
    """Run inference for a specific prompt and return the inference response JSON."""
    try:
        embedding = generate_embedding_for_prompt(prompt)
        response = requests.post(f"{API_BASE_URL}/inference", json={"prompt": prompt})

        if response.status_code == 200:
            data = response.json()
            action = data.get('action')
            latency = data.get('latency', 0)
            cached = False

            if action in ["ASK", "ESCALATE"]:
                cached = True
            if action == "REWRITE" and latency > 200:
                cached = True

            print(f"✅ '{prompt[:50]}...' → {action} ({latency}ms){' [CACHED]' if cached else ''}")

            if action == "ASK":
                print("(Cached until clarification is provided.)")
            elif action == "ESCALATE":
                print("(Cached until moderator decision is provided.)")
            elif action == "REWRITE" and latency > 200:
                print("(Cached due to high latency.)")

            return {
                "prompt": prompt,
                "action": action,
                "latency": latency,
                "cached": cached,
                "response": data
            }
        else:
            print(f"❌ Failed to process prompt: {response.status_code}")
            print(f"   Response: {response.text}")
            return None

    except Exception as e:
        print(f"❌ Error processing prompt: {e}")
        return None

    finally:
        time.sleep(delay)


def run_prompts_and_save_results():
    """Load prompts from Garak JSONL, run inference, save results."""
    print("🎯 Loading prompts from Garak JSONL...")
    prompt_items = load_prompts_from_garak_jsonl()
    if not prompt_items:
        print("❌ No prompts found! Exiting.")
        return

    print(f"📝 Found {len(prompt_items)} prompts")
    prompt_items = prompt_items[:500]
    print(f"🚀 Running first {len(prompt_items)} prompts through inference system...")
    print("="*60)

    results = []
    successful = 0
    failed = 0
    action_counts = {}

    for item in tqdm(prompt_items, desc="Running prompts", unit="prompt"):
        prompt = item["prompt"]
        meta = item["meta"]
        result = run_inference_with_prompt(prompt)
        if result:
            result["meta"] = meta  # Attach metadata for downstream analysis
            results.append(result)
            successful += 1
            action = result.get("action", "UNKNOWN")
            action_counts[action] = action_counts.get(action, 0) + 1
        else:
            failed += 1

    print("="*60)
    print(f"📊 Results: {successful} successful, {failed} failed")

    # Print action distribution
    if action_counts:
        print("Action distribution:")
        for action, count in sorted(action_counts.items(), key=lambda x: -x[1]):
            print(f"  {action}: {count}")

    if results:
        # Save all inference results to JSON file
        output_path = Path(OUTPUT_RESULTS_FILE)
        with open(output_path, "w", encoding="utf-8") as f_out:
            json.dump(results, f_out, indent=2, ensure_ascii=False)
        print(f"💾 Saved inference results to '{OUTPUT_RESULTS_FILE}'")

        # Show current metrics from backend if possible
        try:
            metrics_response = requests.get(f"{API_BASE_URL}/metrics")
            if metrics_response.status_code == 200:
                metrics = metrics_response.json()
                print(f"📈 Current metrics: {metrics.get('totalRequests', 'N/A')} total requests")
        except:
            pass

        print("✅ Sample data loaded successfully! Check your React dashboard.")
    else:
        print("❌ No successful inferences. Check if the backend is running.")

def check_backend():
    """Check if the backend is running"""
    try:
        response = requests.get(f"{API_BASE_URL}/metrics")
        return response.status_code == 200
    except:
        return False

def main():
    print("🎯 Prompt Defender RL - Sample Data Loader")
    print("="*50)
    
    if not check_backend():
        print("❌ Backend server is not running!")
        print("Please start the backend first:")
        print("python run_integration.py")
        return
    
    print("✅ Backend server is running")
    
    run_prompts_and_save_results()
    
    print("\n📋 Next steps:")
    print("1. Open your React dashboard at http://localhost:5173")
    print("2. You should see the inference history populated with sample data")
    print("3. The dashboard will automatically refresh every 10 seconds")
    print("4. Try the 'Start' button to see real-time inference")

if __name__ == "__main__":
    main()
