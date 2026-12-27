# AI Research Assistant

I'm building this to actually learn how the ML/AI stack works, end to end, by rebuilding each layer myself instead of trusting a library I don't understand. The project is a literature-review tool for my own research area — Bell nonlocality, Local Friendliness, and polytope geometry — because I have real literature reviews sitting in front of me, and I'd rather do that work by building something than by hand.

Each phase has to produce a real, working piece before I move to the next one. Nothing gets built on top of something I don't understand yet.

## Progress

| Phase | Goal | Status |
|---|---|---|
| 0 | Real corpus — 914 arXiv abstracts, 32 search queries, train/cal/test split | Done |
| 1 | Classical baseline from scratch — TF-IDF, logistic regression, random forest, conformal prediction | Done |
| 2 | Neural network (PyTorch MLP), compared honestly against phase 1 | Done |
| 3 | Fine-tune a pretrained transformer (DistilBERT) | Next |
| 4 | Semantic retrieval over the corpus | Planned |
| 5 | Q&A layer grounded in retrieved abstracts | Planned |
| 6 | Robustness — ambiguous/adversarial queries | Planned |
| 7 | Usable interface, not just a terminal script | Planned |
| 8 | Domain-specific extraction (scenario size, inequality, method) feeding structured Q&A | Planned |

## Results so far

| Model | Test accuracy |
|---|---|
| Majority-class baseline | 0.690 |
| Logistic regression (from scratch) | 0.973 |
| Neural network (MLP) | 0.978 |
| Random forest | 0.984 |

The neural net didn't beat the classical models. That's a real result, not a bug — with only 548 training documents, deep learning doesn't have the data advantage it's known for. I'd rather report that honestly than pretend the fancier model won.

## Where this is going

The point isn't a classifier that sorts "relevant" from "not relevant" — that's just the scaffolding. What I want at the end is a tool that can answer something like *"what has been done on N=3 Local Friendliness scenarios using the inflation technique?"* by actually reading the corpus, not by me remembering which of 900 abstracts said that. Phase 8 especially is the version of this tool nobody else would build, because it needs the domain knowledge to know what's worth extracting.

## Repo structure

| Folder | Contents |
|---|---|
| `phase0_corpus/` | Fetching papers from arXiv, building and splitting the corpus |
| `phase1_baseline/` | TF-IDF, logistic regression, random forest, conformal prediction, evaluation |
| `phase2_neural/` | PyTorch model, learning-curve experiment, final comparison |

## Known limitations

| Limitation | Why it's there |
|---|---|
| ~1 in 5 labels may be noisy | Labels come from which search query matched, not from reading all 914 abstracts — a spot-check of 5 "relevant" samples found 1 mislabeled |
| Task may be easier than it should be | Negative examples (topological insulators, robotics) are far from the positive class — a harder test would use adjacent quantum subfields instead |

— Hafsa, third-year Computer Science student (Mathematics minor), Al Akhawayn University