import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

docs = [
    "the cat sat", "the dog sat", "the cat ran",
    "a dog ran fast", "the cat slept", "a bird flew",
    "the dog slept", "a cat jumped", "the bird sang",
    "a dog barked",
]
labels = [1, 1, 0, 0, 1, 0, 1, 1, 0, 0]

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(docs).toarray()

print("Shape:", X.shape)

y = np.array(labels)

# first 6 documents train the classifier, last 4 calibrate the conformal wrapper
X_train, y_train = X[:6], y[:6]
X_cal, y_cal = X[6:], y[6:]

clf = LogisticRegression()
clf.fit(X_train, y_train)

print("Train labels:", y_train)
print("Calibration labels:", y_cal)

# predicted probabilities for the calibration set
probs_cal = clf.predict_proba(X_cal)
print("Calibration probabilities:\n", probs_cal)

# non-conformity score: 1 - probability the model gave to the TRUE label
scores = []
for i in range(len(y_cal)):
    true_label = y_cal[i]
    p_true = probs_cal[i, true_label]
    score = 1 - p_true
    scores.append(score)

print("Non-conformity scores:", scores)

# threshold for 90% coverage
q = np.quantile(scores, 0.9)
print("Threshold q:", q)


def prediction_set(clf, x, q):
    probs = clf.predict_proba(x.reshape(1, -1))[0]
    pred_set = []
    for label in [0, 1]:
        score = 1 - probs[label]
        if score <= q:
            pred_set.append(label)
    return pred_set


print("\nPrediction sets on calibration documents:")
for i in range(len(X_cal)):
    pset = prediction_set(clf, X_cal[i], q)
    print(f"  true={y_cal[i]}, predicted set={pset}")

# check the coverage guarantee
covered = 0
for i in range(len(X_cal)):
    pset = prediction_set(clf, X_cal[i], q)
    if y_cal[i] in pset:
        covered += 1

coverage = covered / len(X_cal)
print(f"\nCoverage: {covered}/{len(X_cal)} = {coverage:.2f} (target: 0.90)")