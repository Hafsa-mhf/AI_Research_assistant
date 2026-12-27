import csv
import random

random.seed(42)  # fixed seed so the split is reproducible every time

with open("phase0_corpus/raw_papers.csv", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    rows = list(reader)

# combine title + summary into one text field per document
documents = []
labels = []
for r in rows:
    text = r["title"] + " " + r["summary"]
    documents.append(text)
    labels.append(int(r["label"]))

print(f"Total documents: {len(documents)}")

# shuffle both lists together, so text and label stay matched
combined = list(zip(documents, labels))
random.shuffle(combined)
documents, labels = zip(*combined)

# split: 60% train, 20% calibration, 20% test
n = len(documents)
n_train = int(n * 0.6)
n_cal = int(n * 0.2)

train_docs, train_labels = documents[:n_train], labels[:n_train]
cal_docs, cal_labels = documents[n_train:n_train+n_cal], labels[n_train:n_train+n_cal]
test_docs, test_labels = documents[n_train+n_cal:], labels[n_train+n_cal:]

print(f"Train: {len(train_docs)}")
print(f"Calibration: {len(cal_docs)}")
print(f"Test: {len(test_docs)}")


def save_split(filename, docs, labs):
    with open(filename, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["text", "label"])
        for d, l in zip(docs, labs):
            writer.writerow([d, l])


save_split("phase0_corpus/train.csv", train_docs, train_labels)
save_split("phase0_corpus/calibration.csv", cal_docs, cal_labels)
save_split("phase0_corpus/test.csv", test_docs, test_labels)

print("\nSaved train.csv, calibration.csv, test.csv")