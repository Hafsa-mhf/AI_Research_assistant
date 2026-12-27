# AI Research Assistant

I'm building this to actually learn how the ML/AI stack works, end to end, by rebuilding each layer myself instead of trusting a library I don't understand. The project is a literature-review tool for my own research area — Bell nonlocality, Local Friendliness, and polytope geometry — because I have real literature reviews sitting in front of me, and I'd rather do that work by building something than by hand.

Each phase has to produce a real, working piece before I move to the next one. Nothing gets built on top of something I don't understand yet.

## Where this stands

I've finished the classical baseline and the neural network comparison — phases 0 through 2 of an 8-phase plan. Phase 3, fine-tuning a pretrained transformer, is next.

**The corpus:** 914 real arXiv abstracts, pulled through the arXiv API across 32 search queries covering my actual subfields (Wigner's friend, local polytopes, PR boxes, the inflation technique), labeled by topic and split into train/calibration/test sets.

**The baseline, built from scratch — no libraries for the math itself:** TF-IDF, logistic regression with hand-derived gradients, conformal prediction for calibrated uncertainty, and an honest evaluation against a majority-class baseline.

**The neural network, in PyTorch, compared honestly against the baseline:**

```
Majority-class baseline     0.690
Logistic regression         0.973
Neural network (MLP)        0.978
Random forest                0.984
```

The neural net didn't beat the classical models. That's a real result, not a bug — with only 548 training documents, deep learning doesn't have the data advantage it's known for. I'd rather report that honestly than pretend the fancier model won.

## Where this is going

The point isn't a classifier that sorts "relevant" from "not relevant." That's the scaffolding. What I actually want at the end is something that helps *me* get through my own literature reviews faster, specifically for Bell nonlocality / Local Friendliness work:

- **Phase 3 — pretrained models.** Fine-tune a transformer (DistilBERT) on the same corpus and see if transfer learning beats what I built from scratch, and at what data size it starts to matter.
- **Phase 4 — retrieval.** Turn the corpus into something searchable by meaning, not keyword — ask "papers that argue against superdeterminism" and get the right abstracts back, not just ones containing that word.
- **Phase 5 — Q&A over the corpus.** A real question-answering layer on top of retrieval: ask a question about the literature, get an answer grounded in actual abstracts, with sources.
- **Phase 6–7 — robustness and interface.** Stress-test it against ambiguous or adversarial queries, then wrap it so it's actually usable instead of a script I run from the terminal.
- **Phase 8 — domain-specific extraction (the part only I can build).** Pull structured facts out of each abstract in the terms my subfield actually uses — scenario size (N=2, N=3...), which inequality is being tested, which method (inflation technique, PANDA, SDP) — and let the Q&A layer use those fields instead of just raw text. This is the version of the tool nobody else would build, because it needs the domain knowledge to know what's worth extracting.

The honest endpoint: a tool that can answer "what has been done on N=3 Local Friendliness scenarios using the inflation technique?" by actually reading the corpus, not by me remembering which of 900 abstracts said that.

## What's actually in here

```
phase0_corpus/      fetching papers from arXiv, building and splitting the corpus
phase1_baseline/    TF-IDF, logistic regression, random forest, conformal prediction, evaluation
phase2_neural/      the PyTorch model, a learning-curve experiment, the final comparison
```

## What I already know is imperfect about it

The labels come from which search query matched a paper, not from me reading all 914 abstracts — a quick spot-check of 5 random "relevant" papers found one that didn't actually belong there. The negative examples are also from topics far enough from mine (topological insulators, robotics) that the task is probably easier than a real-world version would be, where the hard negatives would be *adjacent* physics, not unrelated fields. Both are known weaknesses I'm leaving visible rather than hiding.

— Hafsa, third-year Computer Science student (Mathematics minor), Al Akhawayn University