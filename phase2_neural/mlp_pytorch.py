import torch
import torch.nn as nn
from sklearn.feature_extraction.text import TfidfVectorizer

docs = [
    "the cat sat", "the dog sat", "the cat ran",
    "a dog ran fast", "the cat slept", "a bird flew",
    "the dog slept", "a cat jumped", "the bird sang",
    "a dog barked",
]
labels = [1, 1, 0, 0, 1, 0, 1, 1, 0, 0]

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(docs).toarray()

X_tensor = torch.tensor(X, dtype=torch.float32)
y_tensor = torch.tensor(labels, dtype=torch.float32).unsqueeze(1)  # shape (10, 1)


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


model = MLP(input_size=X.shape[1], hidden_size=8)
criterion = nn.BCELoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.5)

for epoch in range(200):
    optimizer.zero_grad()
    outputs = model(X_tensor)
    loss = criterion(outputs, y_tensor)
    loss.backward()
    optimizer.step()
    if epoch % 20 == 0:
        print(f"Epoch {epoch}, loss: {loss.item():.4f}")

print("\nFinal predictions:")
with torch.no_grad():
    preds = model(X_tensor)
    for i in range(len(docs)):
        print(f"  true={labels[i]}, predicted={preds[i].item():.3f}")