import argparse
import time
import json
import torch
import numpy as np
import os
from transformers import AutoTokenizer
from src.model import TokenClassifier
from src.labels import LABEL_LIST

def measure(args):
    # OPTIMIZATION 1: Set threads to 1. 
    # For single-item inference (batch_size=1), multi-threading adds overhead.
    torch.set_num_threads(1) 
    
    device = torch.device("cpu")
    
    # Load Model
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = TokenClassifier("distilbert-base-uncased", len(LABEL_LIST))
    model.load_state_dict(torch.load(os.path.join(args.model_dir, "pytorch_model.bin"), map_location=device))
    model.to(device)
    model.eval()

    # OPTIMIZATION 2: Dynamic Quantization
    # This compresses the linear layers to 8-bit integers for faster CPU math.
    print("Applying Dynamic Quantization...")
    model = torch.quantization.quantize_dynamic(
        model, {torch.nn.Linear}, dtype=torch.qint8
    )
    
    # Load Data
    with open(args.input, 'r') as f:
        data = [json.loads(line) for line in f]
        
    latencies = []
    
    print(f"Measuring latency over {args.runs} runs on {len(data)} examples...")
    
    # Warmup
    dummy_text = "This is a warmup sentence for the model."
    inputs = tokenizer(dummy_text, return_tensors="pt")
    with torch.no_grad():
        _ = model(inputs["input_ids"], inputs["attention_mask"])
    
    # Measurement Loop
    for _ in range(args.runs):
        for item in data:
            text = item["text"]
            
            # Start Timer
            start_time = time.perf_counter()
            
            # Tokenize
            inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=64)
            
            # Inference
            with torch.no_grad():
                _ = model(inputs["input_ids"], inputs["attention_mask"])
                
            # End Timer
            end_time = time.perf_counter()
            latencies.append((end_time - start_time) * 1000) # Convert to ms

    p50 = np.percentile(latencies, 50)
    p95 = np.percentile(latencies, 95)
    
    print("-" * 30)
    print(f"P50 Latency: {p50:.2f} ms")
    print(f"P95 Latency: {p95:.2f} ms")
    print("-" * 30)
    
    if p95 <= 20:
        print("PASS: Latency is within budget.")
    else:
        print("FAIL: Latency exceeds 20ms budget.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", type=str, required=True)
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--runs", type=int, default=1)
    args = parser.parse_args()
    measure(args)