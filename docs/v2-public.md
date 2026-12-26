# Can reranking recover more evidence across long dialogues?

[Aggregate results](../results/v2/public.json) · [Replay code](../v2/public.py) · [Independent checks](../tests/test_v2_public.py)

This study measures recovery of annotated turns. A language model can still fail after all evidence has been retrieved. For downstream answer experiments see the [reader protocol](llm.md).

## Results

| Dataset | Method | Recall@5 | All evidence@5 | nDCG@5 | MRR@10 | Mean returned tokens |
|:--|:--|--:|--:|--:|--:|--:|
| LoCoMo | BM25 | 45.07% | 41.39% | 0.3672 | 0.3705 | 160.5 |
| LoCoMo | MiniLM | 37.50% | 33.53% | 0.2879 | 0.2927 | 137.6 |
| LoCoMo | Hybrid RRF | 46.71% | 42.11% | 0.3750 | 0.3838 | 152.4 |
| LoCoMo | Reranked RRF | 53.01% | 48.07% | 0.4721 | 0.4893 | 164.5 |
| LongMemEval-S | BM25 | 67.34% | 56.38% | 0.6037 | 0.6573 | 1013.2 |
| LongMemEval-S | MiniLM | 67.05% | 51.91% | 0.5519 | 0.5905 | 1075.0 |
| LongMemEval-S | Hybrid RRF | 68.66% | 56.60% | 0.6042 | 0.6531 | 1125.6 |
| LongMemEval-S | Reranked RRF | 71.13% | 59.57% | 0.6237 | 0.6721 | 1076.3 |

### How often did reordering actually help?

Changes are paired percentage points in mean Recall@5, with wins and losses counted per question. Each row compares reranked RRF with the named reference.

| Dataset | Reference | Change | 95% interval | Wins / ties / losses | Holm-adjusted p |
|:--|:--|--:|:--|:--|--:|
| LoCoMo | Hybrid RRF | +6.30 | [+5.00, +7.38] | 144 / 1358 / 25 | 0.007812 |
| LoCoMo | BM25 | +7.94 | [+4.91, +11.37] | 263 / 1173 / 91 | 0.007812 |
| LongMemEval-S | Hybrid RRF | +2.47 | [+0.32, +4.63] | 56 / 386 / 28 | 0.02405 |
| LongMemEval-S | BM25 | +3.79 | [+1.31, +6.34] | 62 / 376 / 32 | 0.007812 |

### Where did the evidence disappear?

For each question we compute the best possible Recall@5 given the number of gold turns still in the pool. With eight gold turns and four of those in the pool, the ceiling is 4/8. With six of eight still available the ceiling is 5/8. Each stage loses only the difference between consecutive ceilings. The final step compares the best five available turns with the five actually returned. These are diagnostics using the gold labels.

| Dataset | Five-turn limit | BM25 shortlist | Hybrid top-ten cutoff | Final reordering | Total gap |
|:--|--:|--:|--:|--:|--:|
| LoCoMo | 0.50% | 0.00% | 43.72% | 2.77% | 46.99% |
| LongMemEval-S | 0.21% | 16.05% | 5.24% | 7.36% | 28.87% |

On LoCoMo, 21 questions require more than five turns. The hybrid top-ten cutoff accounts for 43.72 of the 46.99 missing recall points. Even perfect reordering of those ten could recover only 2.77 points. A larger or more diverse candidate set could recover more of that gap.

LongMemEval-S has 465 answer-session groups. Its BM25 shortlist retains 83.74% mean recall before neural scoring. All missed gold turns remain in the denominator. Rounding can cause small differences in table totals.

## What was eligible?

| Source | Eligible questions | Exclusions | Search pool |
|:--|--:|:--|:--|
| [LoCoMo](https://github.com/snap-research/locomo) | 1,527 | 446 adversarial, 13 empty or unresolved evidence lists | Full associated dialogue |
| [LongMemEval-S](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned) | 470 | 30 abstention items, following the [retrieval protocol](https://github.com/xiaowu0162/LongMemEval) | BM25 over the complete history. Neural stages score a 24-word window from each of its first 20 turns. |

The two sources give **1,997 eligible questions**. The v1 study sampled 60 from each source. Those 120 questions recur here, leaving **1,877 additional questions**. The current means weight each eligible question equally. The earlier study balanced categories. A change in the headline number can reflect that weighting alone.

LoCoMo has only ten dialogues. All ten were represented in the earlier sample. On LongMemEval-S the analysis joins questions with overlapping answer session IDs into connected components. Shared distractors and template similarities can still correlate outcomes. The saved `overlap` section separates question reuse and group reuse. Its counts come from replaying the v1 sampler with seed 72 and verifying its ID fingerprints.

The source adapters pass only question text and turn text with a speaker or role prefix into the rankers. Dates stored outside message text, annotation flags, answer keys, reference IDs and question categories remain unavailable. This can make explicit temporal reasoning harder. The data cannot establish generalization to fresh users, production traffic, unanswerable requests or languages outside these corpora.

## Compute budget

The first LongMemEval-S attempt hit memory pressure on the local machine. The complete run therefore uses length-sorted microbatches of up to three and query-dependent excerpts. For each shortlisted turn, the neural model sees a contiguous window of at most 24 whitespace-delimited words, plus the role prefix. Selection maximizes distinct case-folded query terms of length three or greater. The earliest window wins a tie. Shorter turns are preserved intact. A late fact can move inside this window or fall outside it. Query-dependent windows require new document embeddings for different queries.

The sparse rankings, relevance labels and returned token counts use the original turns. All three neural methods use the same excerpts. Their comparison against BM25 includes the effect of excerpt selection. Only the rerank versus hybrid comparison isolates reordering of the top ten within this pipeline. LoCoMo uses unwindowed turn text and encoder batches of up to 32. Both encoders cap their input at 256 wordpieces. The LongMemEval-S excerpts and batch composition differ from v1, so changes in scores across releases cannot be attributed to model quality.

## How to reproduce

Use Python 3.12 in the project environment. Run from the repository root after reviewing the upstream terms.

```sh
python -m pip install -r requirements.txt
python -m tools.fetch_data
python -m tools.fetch_models
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 RAYON_NUM_THREADS=1 python -m v2.public --out runs/v2/public.json
python -m unittest tests.test_v2_public -v
```

The first tokenizer use may download the cl100k vocabulary. The runner verifies dataset and ONNX asset digests before inference. It starts with an empty in-memory encoder cache and processes the source files in a fixed order. The [quantized encoders](search.md) can be sensitive to batch composition and platform differences.

A default replay writes per-question diagnostics to `.cache/v2-public-rows.jsonl` and source metadata to `.cache/v2-public-rows.meta.json`. The local rows contain pseudonymous IDs, grouping, question type, feature values, overlap flags and per-action outcomes. They omit the questions, conversations and answers. These files stay out of version control. The public JSON includes aggregate metrics, the row digest and sufficient statistics for paired tests.

```sh
# Optional unwindowed LME ablation with the original 256-wordpiece encoder cap.
# Keep the output separate. This setting was not used for the archived scores.
python -m v2.public --lme-window-words 0 --rows .cache/v2-unwindowed.jsonl --out runs/unwindowed.json

# Regenerate the aggregate JSON from existing local outcomes.
python -m v2.public --summarize-only --out runs/public-v2.json
# Recheck the four comparisons from the archived counts, offline.
python -m unittest tests.test_v2_public.PublicReplayTests.test_archived_cluster_counts_reproduce_all_comparisons
```

## Ranking and scoring

1. BM25 scores all turns in the history. The neural pool on LongMemEval-S is the first 20 turns in that ranking. Evidence outside the pool still counts in the denominator.
2. MiniLM encodes the question and candidate texts with a 256-wordpiece limit. FAISS computes exact inner products of normalized vectors. Reciprocal rank fusion uses offset 60. Sparse statistics are recomputed inside the neural candidate pool, with no vote from zero-overlap turns.
3. A cross-encoder scores the first ten fused candidates and orders them by descending score. Ties favor the earlier original turn. Reranking can move evidence up or down within those ten. It cannot add unseen turns.
4. Each question supplies six action outcomes. The suffix in `bm25_3`, `bm25_5`, `dense_5`, `hybrid_3`, `hybrid_5` and `rerank_5` is the returned turn budget. Retrieved-token count is the sum of independently encoded cl100k turn lengths. This excludes other prompt text and decoding costs.

Each question has a set of gold turn IDs. Recall measures the fraction recovered. All-evidence coverage requires the complete set. Reciprocal rank is zero if there is no hit inside the cutoff. Binary nDCG divides discounted hit gain by the ideal gain for up to the smaller of budget and gold count. The JSON records means at each action budget and at depth ten.

The hindsight diagnostic selects the best recall among all six actions for each question with access to gold labels. It bounds the performance of these choices alone. The policy experiments can train from all six outcomes on training folds, with held-out choices evaluated afterward.

## Sampling uncertainty

The analysis compares reranked top five with hybrid top five and with BM25 top five, separately on each corpus. Each effect is a paired difference in mean question recall. The code resamples entire groups with replacement 5,000 times, dividing summed differences by resampled question count. The reported intervals are marginal 95% percentile intervals.

For each comparison, a two-sided randomization check swaps the two methods together for every question in a group. It enumerates all swaps for up to 16 groups and otherwise samples 20,000 sign patterns with a plus-one correction. Holm adjustment covers the family of four comparisons. The random seed is 72. The exchangeability assumption for group-level swaps is stronger than equality of average recall. Especially with ten dialogues, treat intervals and p-values as exploratory sensitivity checks. They describe group variation under these assumptions, while the observed scores on these fixed benchmark files are exact.

Each archived `cluster_counts` row records the number of questions in a group, the sum of the paired differences and the number of groups sharing those two values. This frequency table lets the tests replay the uncertainty calculations offline without downloading conversations.
