"""
Phase 3: fine-tune a pretrained transformer on the real corpus.

Phases 1 and 2 learned everything from 548 documents, starting from nothing.
DistilBERT arrives already trained on a large amount of English text. We only
adjust it to our task. That is the whole idea of transfer learning, and the
question this phase answers is whether it beats models trained from scratch
at this corpus size.

WARNING: on a CPU this takes roughly 15-40 minutes. The first run also
downloads the model (~260 MB).
"""

import csv
import time

import torch
from torch.utils.data import TensorDataset, DataLoader
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification


# ----------------------------------------------------------------------
# 1. Load the same splits phases 0-2 used
# ----------------------------------------------------------------------
def load_split(filename):
    texts, labels = [], []
    with open(filename, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            texts.append(row["text"])
            labels.append(int(row["label"]))
    return texts, labels


train_texts, train_labels = load_split("phase0_corpus/train.csv")
test_texts, test_labels = load_split("phase0_corpus/test.csv")

print(f"Train documents: {len(train_texts)}")
print(f"Test documents:  {len(test_texts)}")
print()


# ----------------------------------------------------------------------
# 2. Tokenize
# ----------------------------------------------------------------------
MAX_LENGTH = 256   # abstracts are long; 256 tokens covers most of them

tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")


def encode(texts, labels):
    enc = tokenizer(
        texts,
        max_length=MAX_LENGTH,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )
    return TensorDataset(
        enc["input_ids"],
        enc["attention_mask"],
        torch.tensor(labels),
    )


train_dataset = encode(train_texts, train_labels)
test_dataset = encode(test_texts, test_labels)

BATCH_SIZE = 8
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE)

print(f"Tokenized. Each document is now {MAX_LENGTH} token IDs.")
print()


# ----------------------------------------------------------------------
# 3. Load the pretrained model
# ----------------------------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

model = DistilBertForSequenceClassification.from_pretrained(
    "distilbert-base-uncased",
    num_labels=2,
)
model.to(device)

n_params = sum(p.numel() for p in model.parameters())
print(f"Model parameters: {n_params:,}")
print("(Phase 2's MLP had roughly 95,000.)")
print()


# ----------------------------------------------------------------------
# 4. Fine-tune
# ----------------------------------------------------------------------
EPOCHS = 2
optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)

print("Training...")
start = time.time()

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0.0

    for step, (input_ids, attention_mask, labels) in enumerate(train_loader):
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )
        loss = outputs.loss

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        if step % 10 == 0:
            elapsed = time.time() - start
            print(f"  epoch {epoch + 1}, step {step:3d}/{len(train_loader)}, "
                  f"loss {loss.item():.4f}, {elapsed:.0f}s elapsed")

    avg_loss = total_loss / len(train_loader)
    print(f"Epoch {epoch + 1} finished. Average loss: {avg_loss:.4f}")
    print()

print(f"Training took {time.time() - start:.0f} seconds.")
print()


# ----------------------------------------------------------------------
# 5. Evaluate on the held-out test set
# ----------------------------------------------------------------------
model.eval()
correct = 0
total = 0

with torch.no_grad():
    for input_ids, attention_mask, labels in test_loader:
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        labels = labels.to(device)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        predictions = outputs.logits.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

accuracy = correct / total

print("=" * 55)
print(f"DistilBERT test accuracy: {accuracy:.4f}")
print("=" * 55)
print()
print("For comparison:")
print("  Majority-class baseline  0.690")
print("  Logistic regression      0.973")
print("  Neural network (MLP)     0.978")
print("  Random forest            0.984")
print()
print("Put this number into compare_all_phases.py as DISTILBERT_ACC.")