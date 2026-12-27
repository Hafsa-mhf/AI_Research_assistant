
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
X_train = vectorizer.fit_transform(train_docs).toarray()
X_test = vectorizer.transform(test_docs).toarray()

X_train_t = torch.tensor(X_train, dtype=torch.float32)
y_train_t = torch.tensor(train_labels, dtype=torch.float32).unsqueeze(1)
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
        x = self.layer1(x)
        x = self.relu(x)
        x = self.layer2(x)
        x = self.sigmoid(x)
        return x


model = MLP(input_size=X_train.shape[1], hidden_size=32)
criterion = nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

for epoch in range(100):
    optimizer.zero_grad()
    outputs = model(X_train_t)
    loss = criterion(outputs, y_train_t)
    loss.backward()
    optimizer.step()
    if epoch % 10 == 0:
        print(f"Epoch {epoch}, train loss: {loss.item():.4f}")

with torch.no_grad():
    test_preds = model(X_test_t)
    predicted_labels = (test_preds > 0.5).float()
    accuracy = (predicted_labels == y_test_t).float().mean().item()

print(f"\nNeural network test accuracy: {accuracy:.3f}")
print("Compare to phase 1: baseline=0.690  logreg=0.973  rf=0.984")