import argparse, json, torch, os
from transformers import AutoTokenizer
from src.model import TokenClassifier
from src.labels import LABEL_LIST, ID2LABEL, is_pii_label

def decode_spans(offset_mapping, preds):
    spans = []
    current_ent = None
    for idx, (start, end) in enumerate(offset_mapping):
        if start == end: continue 
        label_str = ID2LABEL[preds[idx]]
        
        if label_str.startswith("B-"):
            if current_ent: spans.append(current_ent)
            current_ent = {"label": label_str[2:], "start": start, "end": end}
        elif label_str.startswith("I-") and current_ent and current_ent["label"] == label_str[2:]:
            current_ent["end"] = end
        else:
            if current_ent: spans.append(current_ent)
            current_ent = None
    if current_ent: spans.append(current_ent)
    
    for s in spans: s["pii"] = is_pii_label("B-" + s["label"])
    return spans

def predict(args):
    device = torch.device("cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = TokenClassifier("distilbert-base-uncased", len(LABEL_LIST))
    model.load_state_dict(torch.load(os.path.join(args.model_dir, "pytorch_model.bin"), map_location=device))
    model.to(device).eval()

    with open(args.input, 'r') as f: data = [json.loads(line) for line in f]
    preds_out = []

    for item in data:
        inputs = tokenizer(item["text"], return_offsets_mapping=True, padding="max_length", 
                           truncation=True, max_length=256, return_tensors="pt")
        with torch.no_grad():
            _, logits = model(inputs["input_ids"], inputs["attention_mask"])
        
        preds = torch.argmax(logits, dim=2)[0].tolist()
        spans = decode_spans(inputs["offset_mapping"][0].tolist(), preds)
        preds_out.append({"id": item["id"], "text": item["text"], "entities": spans})

    with open(args.output, 'w') as f: json.dump(preds_out, f, indent=2)
    print(f"Saved to {args.output}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    predict(args)