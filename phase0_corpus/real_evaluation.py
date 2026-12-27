import csv
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier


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

# TF-IDF: fit on train only, transform both
vectorizer = TfidfVectorizer(min_df=3, max_features=3000)
X_train = vectorizer.fit_transform(train_docs)
X_test = vectorizer.transform(test_docs)

print(f"Vocabulary size: {len(vectorizer.vocabulary_)}")

# honest baseline: always predict the majority class
majority = Counter(train_labels).most_common(1)[0][0]
baseline_preds = [majority] * len(test_labels)
baseline_acc = sum(p == t for p, t in zip(baseline_preds, test_labels)) / len(test_labels)
print(f"\nBaseline (majority={majority}) accuracy: {baseline_acc:.3f}")

# logistic regression
clf = LogisticRegression(max_iter=1000)
clf.fit(X_train, train_labels)
lr_preds = clf.predict(X_test)
lr_acc = sum(p == t for p, t in zip(lr_preds, test_labels)) / len(test_labels)
print(f"Logistic regression accuracy: {lr_acc:.3f}")

# random forest
rf = RandomForestClassifier(random_state=42)
rf.fit(X_train, train_labels)
rf_preds = rf.predict(X_test)
rf_acc = sum(p == t for p, t in zip(rf_preds, test_labels)) / len(test_labels)
print(f"Random forest accuracy: {rf_acc:.3f}")

print(f"\nSummary: baseline={baseline_acc:.3f}  logreg={lr_acc:.3f}  rf={rf_acc:.3f}")