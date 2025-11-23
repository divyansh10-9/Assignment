import json
import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer
from src.labels import LABEL2ID

class NerDataset(Dataset):
    def __init__(self, jsonl_path: str, tokenizer_name: str, max_length: int = 256):
        self.samples = []
        with open(jsonl_path, "r") as f:
            for line in f:
                self.samples.append(json.loads(line.strip()))
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        self.max_length = max_length

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        text, entities = sample["text"], sample["entities"]
        
        # 1. Create character-level labels
        char_labels = ["O"] * len(text)
        for ent in entities:
            start, end, label = ent["start"], ent["end"], ent["label"]
            if start < 0 or end > len(text): continue
            char_labels[start] = f"B-{label}"
            for i in range(start + 1, end):
                char_labels[i] = f"I-{label}"

        # 2. Tokenize
        encoding = self.tokenizer(
            text, return_offsets_mapping=True, padding="max_length", 
            truncation=True, max_length=self.max_length
        )
        
        # 3. Align labels
        labels = []
        for start, end in encoding["offset_mapping"]:
            if start == end: # Special token
                labels.append(-100) # FIX: Ignore special tokens in loss
            else:
                labels.append(LABEL2ID[char_labels[start]])

        return {
            "input_ids": torch.tensor(encoding["input_ids"]),
            "attention_mask": torch.tensor(encoding["attention_mask"]),
            "labels": torch.tensor(labels)
        }