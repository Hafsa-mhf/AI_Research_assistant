"""
Phase 3 closing: all four approaches on the same test set.

Fill in DISTILBERT_ACC from the fine-tuning run, then run this.
"""

BASELINE = 0.690      # majority class
LOGREG = 0.973        # phase 1, scratch gradients
NEURAL = 0.978        # phase 2, PyTorch MLP
FOREST = 0.984        # phase 1, random forest
DISTILBERT_ACC = None # phase 3 - fill this in

results = [
    ("Majority-class baseline", BASELINE),
    ("Logistic regression (TF-IDF)", LOGREG),
    ("Neural network (MLP)", NEURAL),
    ("Random forest (TF-IDF)", FOREST),
    ("DistilBERT (fine-tuned)", DISTILBERT_ACC),
]

print("Test accuracy, 184 held-out documents")
print("-" * 45)
for name, acc in results:
    if acc is None:
        print(f"{name:32s} not run yet")
    else:
        print(f"{name:32s} {acc:.3f}")
print("-" * 45)
print()

if DISTILBERT_ACC is None:
    raise SystemExit("Fill in DISTILBERT_ACC first.")

best_classical = max(LOGREG, NEURAL, FOREST)

if DISTILBERT_ACC > best_classical:
    print(f"DistilBERT wins: {DISTILBERT_ACC:.3f} vs {best_classical:.3f}.")
    print("Pretraining on outside text supplied knowledge that 548")
    print("documents could not.")
else:
    print(f"DistilBERT did NOT win: {DISTILBERT_ACC:.3f} vs {best_classical:.3f}.")
    print()
    print("This is a real result, not a bug. Two honest reasons it can happen:")
    print("  1. The task is easy. Negative examples are from unrelated fields,")
    print("     so keyword-level features are already almost sufficient, and")
    print("     TF-IDF captures keywords perfectly well.")
    print("  2. Two epochs on 548 documents is very little fine-tuning.")
    print()
    print("Report it as it is. The interesting phase-3 finding may be that")
    print("a 66-million-parameter model buys nothing here, which is itself")
    print("worth knowing before building the retrieval system on top.")