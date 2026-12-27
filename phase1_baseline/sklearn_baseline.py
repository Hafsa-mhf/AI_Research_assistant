
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier



docs = ["the cat sat", "the dog sat", "the cat ran"]

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(docs)

print("Vocabulary:", vectorizer.vocabulary_)
print("Matrix:")
print(X.toarray())

# toy labels: pretend "sat" means relevant, so docs 1 and 2 are relevant
labels = [1, 1, 0]

clf = LogisticRegression()
clf.fit(X, labels)

predictions = clf.predict(X)
print("Predictions:", predictions)
print("Probabilities:", clf.predict_proba(X))

rf = RandomForestClassifier(random_state=42)
rf.fit(X, labels)
print("RF predictions:", rf.predict(X))