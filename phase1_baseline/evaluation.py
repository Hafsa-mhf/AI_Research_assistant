import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from collections import Counter

docs = [
    "the cat sat", "the dog sat", "the cat ran",
    "a dog ran fast", "the cat slept", "a bird flew",
    "the dog slept", "a cat jumped", "the bird sang",
    "a dog barked",
]
labels = [1, 1, 0, 0, 1, 0, 1, 1, 0, 0]

y = np.array(labels)

# split: 7 train, 3 test (never touched until the very end)
train_docs, test_docs = docs[:7], docs[7:]
y_train, y_test = y[:7], y[7:]

# the baseline: always predict the majority class from training data
majority_label = Counter(y_train).most_common(1)[0][0]
baseline_preds = [majority_label] * len(y_test)
baseline_acc = sum(p == t for p, t in zip(baseline_preds, y_test)) / len(y_test)

print("Majority class:", majority_label)
print("Baseline predictions:", baseline_preds)
print("True test labels:", list(y_test))
print("Baseline accuracy:", baseline_acc)

# now fit TF-IDF and logistic regression on the SAME split
vectorizer = TfidfVectorizer()
X_train = vectorizer.fit_transform(train_docs)
X_test = vectorizer.transform(test_docs)

clf = LogisticRegression()
clf.fit(X_train, y_train)

model_preds = clf.predict(X_test)
model_acc = sum(p == t for p, t in zip(model_preds, y_test)) / len(y_test)

print("\nModel predictions:", list(model_preds))
print("True test labels:", list(y_test))
print("Model accuracy:", model_acc)
print(f"\nBaseline: {baseline_acc:.2f}  |  Model: {model_acc:.2f}")

"""
Phase 1 result: on a 7-train / 3-test split of 10 toy documents,
baseline (majority class) accuracy = 0.33.
Logistic regression + TF-IDF accuracy = <your number>.
"""

"""
Phase 1 result: on a 7-train / 3-test split of 10 toy documents,
baseline (majority class) accuracy = 0.33.
Logistic regression + TF-IDF accuracy = 0.33 — no improvement.

Why: 10 toy documents and 12+ vocabulary features give the model
too little signal to learn anything beyond the majority class.
This is expected at this scale. The real test of this pipeline
needs phase 0's labeled corpus (~300 real abstracts), where there's
enough data for the model to actually separate from the baseline.
"""