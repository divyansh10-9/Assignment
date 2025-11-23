import argparse, json
from src.labels import PII_TRUE

def get_metrics(gold, pred, filter_pii=False):
    tp, fp, fn = 0, 0, 0
    for g_item, p_item in zip(gold, pred):
        g_spans = {(e["start"], e["end"], e["label"]) for e in g_item["entities"] if not filter_pii or e["label"] in PII_TRUE}
        p_spans = {(e["start"], e["end"], e["label"]) for e in p_item["entities"] if not filter_pii or e["label"] in PII_TRUE}
        tp += len(g_spans & p_spans)
        fp += len(p_spans - g_spans)
        fn += len(g_spans - p_spans)
    
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
    return prec, rec, f1

def main(args):
    with open(args.gold, 'r') as f: gold = sorted([json.loads(line) for line in f], key=lambda x: x["id"])
    with open(args.pred, 'r') as f: pred = sorted(json.load(f), key=lambda x: x["id"])

    p, r, f1 = get_metrics(gold, pred, False)
    print(f"Overall F1: {f1:.4f} (P: {p:.4f}, R: {r:.4f})")
    
    p_pii, r_pii, f1_pii = get_metrics(gold, pred, True)
    print(f"PII F1:     {f1_pii:.4f} (P: {p_pii:.4f}, R: {r_pii:.4f})")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold", required=True)
    parser.add_argument("--pred", required=True)
    args = parser.parse_args()
    main(args)