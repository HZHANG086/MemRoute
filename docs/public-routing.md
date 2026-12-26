# Can query features select a retrieval budget on public dialogue?

[Saved aggregates](../results/public/route.json) · [Training and evaluation](../memroute/public_router.py) · [Cohort and retrieval methods](benchmarks.md)

A small regression tree selects a retrieval method and turn budget using only the question and the number of turns in its conversation. This separate diagnostic retrains a policy on LoCoMo. It does not transfer the synthetic router's weights.

## Results

| Policy | Mean turns | Evidence recall | All evidence found | Cost proxy | Utility |
|---|---:|---:|---:|---:|---:|
| BM25 top 3 | 3 | 30.68% | 26.67% | 0.030 | 0.2768 |
| Hybrid top 3 | 3 | 33.58% | 26.67% | 0.040 | 0.2958 |
| Hybrid top 5 | 5 | 37.75% | 30.00% | 0.060 | 0.3175 |
| Rerank top 5 | 5 | 40.25% | 33.33% | 0.100 | 0.3025 |
| Tree across held-out conversations | 3.73 | 36.08% | 28.33% | 0.056 | 0.3048 |

The learned policy chose hybrid top 3 on 34 questions, hybrid top 5 on eight, reranking on 14 and BM25 on four. Hybrid top 5 achieved the highest mean utility under these costs. Reranking recovered the most evidence. The learned policy saved 1.27 returned turns per question compared with hybrid top 5 and lost 1.67 percentage points of recall. These results favor a strong fixed baseline at this sample size.

## Protocol

The study reuses all 60 questions from the [LoCoMo retrieval sample](../results/public/summary.json) with the same cohort fingerprint, rankings and public annotations. Count them once when reporting the number of questions. Each trial holds out one entire dialogue, trains on the other nine and predicts the held-out retrieval action. Across ten folds every question receives exactly one held-out decision. No question from the held-out conversation contributes to the tree's fitting data.

The four features are word count, distinct word count after case folding, presence of a temporal cue and conversation length. The last feature can correlate with a dialogue's identity, so the split uses conversations as groups. The multi-output decision tree has maximum depth two, at least eight examples per leaf and random seed 72. It predicts each action's utility and chooses the largest, breaking ties in table order.

For each question, recall is the fraction of gold evidence turns retrieved. All-evidence coverage requires every gold turn. Metrics average equally over questions. Utility subtracts 0.01 per returned turn from recall, plus 0.01 for dense encoding in either hybrid or reranked retrieval and 0.04 for reranking. These illustrative penalties represent design assumptions. They do not measure milliseconds, tokens or currency. All four actions are computed offline to supply training examples and score held-out decisions.

Only ten dialogues contribute, with two to twelve sampled questions per dialogue. The cohort was previously used for descriptive comparisons. Treat this as exploratory cross-validation. No independent external validation or statistical significance is implied. The outcomes describe evidence retrieval only.

## Reproduce

Use the environment, LoCoMo archive and neural weights described in the [public retrieval guide](benchmarks.md). The command writes aggregate numbers without conversation text or question IDs.

~~~sh
python -m memroute.public_router --out runs/public/route.json
python -m unittest tests.test_public_router -v
~~~
