import csv
import random

with open("phase0_corpus/raw_papers.csv", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    rows = list(reader)

print(f"Total rows: {len(rows)}")

positives = [r for r in rows if r["label"] == "1"]
negatives = [r for r in rows if r["label"] == "0"]
print(f"Positive (label=1): {len(positives)}")
print(f"Negative (label=0): {len(negatives)}")

print("\n--- 5 random POSITIVE samples ---")
for r in random.sample(positives, 5):
    print(f"\nTitle: {r['title']}")
    print(f"Summary: {r['summary'][:150]}...")

print("\n--- 5 random NEGATIVE samples ---")
for r in random.sample(negatives, 5):
    print(f"\nTitle: {r['title']}")
    print(f"Summary: {r['summary'][:150]}...")