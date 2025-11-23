# PII Entity Recognition for Noisy STT Transcripts

**Candidate:** [Your Name]
**ID:** ma24m008

## Project Overview
A token-level NER model that identifies PII entities (CREDIT_CARD, PHONE, EMAIL, PERSON_NAME, DATE) from noisy Speech-to-Text transcripts.

## Results
* **PII Precision:** 98.18% (Target > 80%)
* **P95 Latency:** 18.84 ms (Target < 20 ms)

## approach
* **Data Generation:** Custom script (`generate_data.py`) creates noisy artifacts (e.g., "dot", "at", spelled-out numbers).
* **Model:** DistilBERT with a linear classification head.
* **Optimization:** Dynamic Quantization (`torch.quantization.quantize_dynamic`) used to compress linear layers for faster CPU inference.

## How to Run
1. Install dependencies:
   `pip install -r requirements.txt`
2. Generate Data:
   `python generate_data.py`
3. Train:
   `python -m src.train --model_name distilbert-base-uncased --train data/train.jsonl --dev data/dev.jsonl --out_dir out`
4. Evaluate:
   `python -m src.eval_span_f1 --gold data/dev.jsonl --pred out/dev_pred.json`