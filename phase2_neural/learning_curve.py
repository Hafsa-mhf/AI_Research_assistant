import csv
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import TfidfVectorizer


def load_split(filename):
    docs, labels = [], []
    with open(filename, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            docs.append(r["text"])
            labels.append(int(r["label"]))
    return docs, labels


train_docs, train_labels = load_split("phase0_corpus/train.csv")
test_docs, test_labels = load_split("phase0_corpus/test.csv")

vectorizer = TfidfVectorizer(min_df=3, max_features=3000)
X_train_full = vectorizer.fit_transform(train_docs).toarray()
X_test = vectorizer.transform(test_docs).toarray()

X_test_t = torch.tensor(X_test, dtype=torch.float32)
y_test_t = torch.tensor(test_labels, dtype=torch.float32).unsqueeze(1)


class MLP(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.layer1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.layer2 = nn.Linear(hidden_size, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        return self.sigmoid(self.layer2(self.relu(self.layer1(x))))


sizes = [50, 100, 200, 300, 400, len(train_docs)]
results = []

for n in sizes:
    X_sub = torch.tensor(X_train_full[:n], dtype=torch.float32)
    y_sub = torch.tensor(train_labels[:n], dtype=torch.float32).unsqueeze(1)

    model = MLP(input_size=X_train_full.shape[1], hidden_size=32)
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(100):
        optimizer.zero_grad()
        loss = criterion(model(X_sub), y_sub)
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        preds = (model(X_test_t) > 0.5).float()
        acc = (preds == y_test_t).float().mean().item()

    print(f"Training size {n}: test accuracy = {acc:.3f}")
    results.append((n, acc))

print("\nFull curve:", results)