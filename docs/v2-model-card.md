# Model card · Can a retriever tell the original fact from the latest one?

[Training code](../v2/train.py) · [Data generator](../v2/train_data.py) · [Results](../results/v2/training.json) · [Gold ranks](../results/v2/train_ranks.json)

The site for Clear Square in 2002 was Delhi. In 2003 it was Sydney. Asking for the *original* site should rank Delhi first. Changing one word to *latest* should rank Sydney first. We give the retriever both messages plus six distractors in shuffled order, then score **both questions over that same history**.

BM25 finds the correct record in its first three results every time on this controlled test. Yet it puts the correct record first for exactly one question per pair. Paired success exposes its inability to switch dates. A grammar-aware parser that extracts the requested field, matches the full project name and sorts the years answers both questions perfectly. The learned encoders measure what supervision induces when they see only free text.

In the opening example (seed 13, test question 0), the bi-encoder places Delhi first. The cross-encoder subsequently promotes Sydney. Both facts made the shortlist. The failure occurs during reranking. Use the example command below to inspect the records and the two orderings.

## Held-out results

Means over 5 training seeds. The three deterministic controls run once. The final column applies the same models after moving each year 40 years earlier.

| Scorer | Recall@1 | Recall@3 | MRR@8 | Both at rank 1 | Shifted Recall@1 |
|:--|--:|--:|--:|--:|--:|
| BM25 | 50.00% | 100.00% | 0.7500 | 0.00% | 50.00% |
| Project + field + date rule | 100.00% | 100.00% | 1.0000 | 100.00% | 100.00% |
| Frozen bi-encoder | 47.57% | 96.53% | 0.7104 | 6.60% | 46.70% |
| Bi-encoder · random | 83.26% | 99.20% | 0.9095 | 72.50% | 75.69% |
| Bi-encoder · hard | 78.85% | 98.44% | 0.8827 | 62.36% | 70.10% |
| Cross-encoder · random | 61.01% | 100.00% | 0.8045 | 28.19% | 60.90% |
| Cross-encoder · hard | 72.78% | 99.90% | 0.8615 | 50.35% | 67.60% |
| Cascade · hard | 74.58% | 98.44% | 0.8680 | 54.44% | 67.95% |

The bi-encoder trained with random negatives had the best learned Recall@1 at 83.26%. Moving the years back four decades reduced it to 75.69% despite identical relative ordering. The known date rule retained 100% on both sets. In this grammar, an explicit sort remains the strongest choice.

### Matched comparisons

Changes in Recall@1 in percentage points with paired history bootstrap intervals.

| Comparison | Change | 95% interval |
|:--|--:|--:|
| Hard vs random · bi-encoder | -4.41 | [-5.97, -2.85] |
| Hard vs random · cross-encoder | +11.77 | [+9.79, +13.78] |
| Hard vs frozen · bi-encoder | +31.28 | [+27.92, +34.76] |
| Cascade vs bi-encoder · hard | -4.27 | [-6.60, -1.98] |

Hard negatives improved the cross-encoder by 11.77 points and reduced the bi-encoder by 4.41 points under these settings. Applying the hard-trained reranker to the hard-trained retriever's shortlist cost another 4.27 points. A stronger standalone reranker does not guarantee a stronger cascade.

### Do nearby dates confuse the models?

As an exploratory check, we grouped histories by the distance between the original and latest dates. Each cell requires ranking both editions correctly. No additional histories were sampled.

| Date gap | Histories | Bi · random | Bi · hard | Cross · random | Cross · hard |
|:--|--:|--:|--:|--:|--:|
| 1–4 years | 61 | 30.49% | 17.38% | 17.38% | 26.89% |
| 5–29 years | 227 | 83.79% | 74.45% | 31.10% | 56.65% |

## Data and controls

The [generator](../v2/train_data.py) uses English templates, two fields (owner and site), fictional projects and a closed vocabulary of names and cities. For each history the target project has two dates for each field. Other projects share a word with its name or have a different name. A single record is relevant to each question. The models see the query and raw sentences. They receive neither project metadata nor the gold index as input. Time, field and project tokens remain in the text.

| Fold | Histories | Questions | Dates | Role |
|---|---:|---:|---|---|
| Train | 768 | 1,536 | 1990–2019 | Optimize the encoders |
| Development | 192 | 384 | 1990–2019 | Select checkpoints by MRR |
| Test | 288 | 576 | 1990–2019 | Score unseen projects and templates |
| Counterfactual | Same 288 | Same 576 | 1950–1979 | Replay after subtracting 40 years from every record |

Project prefixes, full project names and sentence templates are disjoint across the first three folds. Suffixes, field names, temporal cues and candidate values can recur. Every history contributes an original/latest pair. We keep their shuffle, predictions and labels aligned through the date shift. The probe preserves the chronological order and changes the year tokens. It cannot isolate every possible temporal shortcut.

### Training

Both models initialize from [Google's two-layer uncased BERT](https://huggingface.co/google/bert_uncased_L-2_H-128_A-2/tree/30b0a37ccaaa32f332884b96992754e246e48c5f). The loader checks SHA-256 for the vocabulary, configuration and safetensors. The two 128-wide Transformer blocks update. Token, position and segment embeddings and embedding normalization stay frozen. The pooler and pretraining heads are discarded.

- **Bi-encoder** · 4,369,408 total parameters, 396,544 trainable. A shared encoder maps queries and documents independently into normalized, attention-mask mean-pooled vectors. The contrastive loss uses cosine similarity divided by 0.06.
- **Cross-encoder** · 4,369,536 total parameters, 396,672 trainable. A bias-free linear head scores each jointly encoded question and candidate using its first token.
- **Optimization** · Both use a four-way softmax loss over the correct document and three negatives, AdamW at 0.0002, weight decay 0.01, gradient norm clipping at 1, batches of 32 questions and three epochs. Each trial makes 144 updates. Each model uses the earliest checkpoint with the highest development MRR.
- **Ablation** · The random arm uniformly samples three distinct negatives from seven once per training seed. These may include difficult cases. The hard arm always uses the opposite edition, a different field of the same project and the requested field from a similarly named project. The generator fixes this triplet per question. Both arms use matched question permutations and batch sizes. The contrast tests the whole sampling strategy, including repeated exposure to fixed triplets.

Each independent candidate score is computed before the loss sees the label. During training the positive occupies the first column for indexing convenience. The model has no column embeddings and no attention between candidate columns. Evaluation ranks all eight items in their shuffled order. The frozen control uses the same mean pooling as the trained bi-encoder. The cascade uses the hard-trained bi-encoder's top three, reorders them by the hard-trained cross-encoder and keeps the tail. The archived comparison reuses full-list scores. The single-example command below performs actual three-pair inference.

### Scope and uncertainty

Recall@1 equals top-one accuracy for this single-positive task. Paired success requires both editions at rank one. MRR@8 averages reciprocal rank across all eight candidates. We average each paired difference across matched training seeds, keep both questions together and resample 288 histories with replacement 5,000 times (seed 741). The descriptive 95% percentile intervals condition on those seeds and this synthetic generator. These intervals omit optimization-seed uncertainty and multiple-comparison adjustment. Per-seed scores are available in the [summary](../results/v2/training.json).

This diagnostic measures controlled retrieval. Its results alone offer no estimate of conversational QA, behavior on arbitrary natural language or production latency. Use a structured date rule wherever the records and grammar allow one. The checkpoints are experimental and remain local. The main public-data comparisons use their own retrieval models.

## Reproduction

The offline audit needs Python and NumPy from the main environment. Each line of digits in the rank archive encodes the gold document's one-based rank for successive questions, in the generator's order. Each trained method has one string per listed training seed. Deterministic controls have one string. The audit regenerates split fingerprints and checks checkpoint selection, rank metrics and paired intervals. Independent verification of the actual model predictions requires retraining.

```sh
python -m v2.train_audit
```

For training use Python 3.12, curl and a separate CPU environment. The first invocation downloads the pinned base model. On the reference Apple M4 system the default configuration used two PyTorch threads. Numerical precision and optimized kernels can vary by environment.

```sh
python3.12 -m venv .cache/v2train-env
source .cache/v2train-env/bin/activate
python -m pip install -r requirements-train.txt
python -m v2.train --fetch --seeds 13 29 41 59 83
python -m v2.train --replay --seeds 13 29 41 59 83
python -m v2.train --seeds 13 --example 0
python -m v2.train_audit --root runs/encoder --gaps
python -m unittest tests.test_v2_train -v
```

By default the training command saves individual checkpoints, per-seed ranking arrays, `training.json` and `train_ranks.json` under `runs/encoder/`. Replay checks the saved weights against local checkpoint hashes and recomputes metrics from the cached rankings. The example command loads the two hard-trained models and prints zero-based document indices. Use example 1 for the other edition of the same fact. The repository carries aggregate metrics and anonymous gold ranks only.
