import argparse, os, torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import AutoTokenizer
from tqdm import tqdm
from src.dataset import NerDataset
from src.model import TokenClassifier
from src.labels import LABEL_LIST

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)
    
    # Save tokenizer for prediction later
    AutoTokenizer.from_pretrained(args.model_name).save_pretrained(args.out_dir)

    train_ds = NerDataset(args.train, args.model_name)
    dev_ds = NerDataset(args.dev, args.model_name)
    
    # Custom collator since we return tensors in dataset
    def collate(batch):
        return {k: torch.stack([x[k] for x in batch]) for k in batch[0]}

    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, collate_fn=collate)
    dev_loader = DataLoader(dev_ds, batch_size=16, collate_fn=collate)

    model = TokenClassifier(args.model_name, len(LABEL_LIST)).to(device)
    optimizer = AdamW(model.parameters(), lr=5e-5)

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
            optimizer.zero_grad()
            batch = {k: v.to(device) for k, v in batch.items()}
            loss, _ = model(**batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Train Loss: {total_loss/len(train_loader):.4f}")

        # Save model at end of epoch
        torch.save(model.state_dict(), os.path.join(args.out_dir, "pytorch_model.bin"))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--train", type=str, required=True)
    parser.add_argument("--dev", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()
    train(args)