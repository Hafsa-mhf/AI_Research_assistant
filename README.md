# AI Research Assistant

A literature-review assistant for computational quantum foundations (Bell nonlocality, Local Friendliness, polytope geometry), built from first principles, phase by phase, to learn the full ML/AI stack hands-on rather than through a single tutorial.

## Status: Phase 2 of 8 complete

| Phase | What it builds | Status |
|---|---|---|
| 0 | Corpus: 914 labeled arXiv papers, fetched via the arXiv API | ✅ Done |
| 1 | Classical baseline: TF-IDF, logistic regression, random forest, conformal prediction, evaluation — all from scratch | ✅ Done |
| 2 | Neural network (PyTorch MLP), compared honestly against phase 1 | ✅ Done |
| 3 | Fine-tuned pretrained transformer (DistilBERT), LoRA, quantisation | Next |
| 4 | Semantic search over the corpus | — |
| 5 | RAG: answers with citations, refuses when unsure | — |
| 6 | Agent: tool calling, autonomous search loops | — |
| 7 | Reading under a budget: sequential decision-making | — |
| 8 | Domain-specific extraction and tuned Q&A (optional) | — |

## Key results so far

On a held-out test set of real arXiv abstracts (548 train / 182 calibration / 184 test):

| Model | Test accuracy |
|---|---|
| Majority-class baseline | 0.690 |
| Logistic regression (TF-IDF) | 0.973 |
| Neural network (PyTorch MLP) | 0.978 |
| Random forest (TF-IDF) | 0.984 |

**Honest finding:** the neural network did not meaningfully outperform the classical baselines. At this data size (548 training documents), deep learning has no clear advantage over well-regularized logistic regression — a real, measured result, not an assumption. A learning-curve experiment (`phase2_neural/learning_curve.py`) confirms accuracy does not improve cleanly with more data at this scale, within the noise of a single training run per size.

Conformal prediction (`phase1_baseline/conformal_scratch.py`) wraps any of these classifiers with a calibrated coverage guarantee, returning a prediction *set* (e.g. `{relevant}`, `{not relevant}`, or `{both}` when genuinely unsure) rather than a single overconfident label.

## Repository structure

```
phase0_corpus/      arXiv fetching, corpus building, train/cal/test split
phase1_baseline/    TF-IDF, logistic regression, random forest, conformal prediction, evaluation
phase2_neural/      PyTorch MLP, learning curve, phase 1 vs phase 2 comparison
```

## Known limitations

- **Labels are keyword-derived, not manually verified.** Papers were labeled by which arXiv search query matched them, not by reading each abstract individually. A spot-check of 5 random positive examples found 1 likely mislabel (~20% noise in a small sample) — a real, acknowledged limitation of this labeling strategy, not a hidden flaw.
- **The classification task is comparatively easy.** Negative examples come from topics with minimal vocabulary overlap with the positive class (e.g. topological insulators, robotics), which likely inflates accuracy relative to a harder, more realistic task using adjacent quantum-physics subfields as negatives.
- **The learning curve is based on single runs per training size**, not averaged over multiple seeds, so some of its non-monotonic behavior is noise rather than signal.

## Author

Hafsa — third-year Computer Science (mathematics minor), Al Akhawayn University.