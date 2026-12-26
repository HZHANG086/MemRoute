# When is a second retrieval decision worth making?

[Training and live search](../v2/policy.py) · [Full results](../results/v2/policy.json) · [Retrieval protocol](v2-public.md) · [Tests](../tests/test_v2_policy.py)

On 1,527 LoCoMo questions, the cascade requested a cross-encoder on **1,061 questions**. Relative to reranking every question, this saved **466 calls (30.52%)** and lost **1.08 percentage points** of mean evidence recall. The quality difference matters. Even with a charge for reranking, the estimated utility advantage over always reranking was small and its paired interval included zero.

These are decisions replayed against precomputed rankings. The benchmark computed every action for every question to make paired comparisons possible. The call counts describe how often a deployed policy would request each action. The live search method below actually skips the unused stages.

## What the controls reveal

On LoCoMo the strongest learned utility came from **one linear model**. Ridge selected reranking on 850 of 1,527 questions. It recovered 52.43% of annotated evidence on average while avoiding 44.34% of cross-encoder calls compared with always reranking. The linear result is an exploratory comparison among several controls.

| LoCoMo policy | Mean evidence recall | All evidence | Returned tokens | Utility |
|:--|--:|--:|--:|--:|
| Fixed hybrid top 5 | 46.71% | 42.11% | 152.4 | 0.4071 |
| Fixed rerank top 5 | 53.01% | 48.07% | 164.5 | 0.4301 |
| Ridge | 52.43% | 47.68% | 159.0 | 0.4451 |
| Decision tree | 49.81% | 44.99% | 158.9 | 0.4225 |
| MLP | 51.71% | 47.02% | 159.1 | 0.4371 |
| One-stage forest | 50.55% | 46.23% | 157.5 | 0.4281 |
| Two stages without confidence cutoff | 50.77% | 46.37% | 157.1 | 0.4311 |
| Two stages with confidence cutoff | 51.93% | 47.28% | 158.2 | 0.4332 |

Against fixed hybrid top 5, the two-stage policy increased mean recall by **5.22 points** (paired 95% interval +4.04 to +6.46) and utility by **0.0261** (+0.0148 to +0.0378). It spent 5.8 more evidence tokens per question. Doubling all cost penalties reduced the utility difference to 0.00003. Against fixed reranking, the utility difference was +0.0031 (−0.0018 to +0.0078). Different valuations of the same actions can change which policy to use.

Only 93 questions stopped at BM25, with 78 complete evidence sets. Across all decisions the Brier score was 0.2080 and ECE was 0.0381. Two-stage recall ranged from 51.45% to 51.93% over five seeds. On the 1,467 questions outside the earlier pilot it was 52.34%, compared with 47.08% for fixed hybrid top 5.

## Does the result carry over?

LongMemEval-S contributed 470 questions in 465 groups. The cascade requested reranking just 50 times. The difference in recall versus fixed hybrid top 5 was +0.70 points (95% interval −1.12 to +2.52), and the utility difference was +0.0047 (−0.0134 to +0.0227). Both intervals span zero. The cascade recovered **all** required turns on 17 fewer questions than fixed reranking, a practical drawback for tasks that need multiple supporting facts.

| LongMemEval-S policy | Mean evidence recall | All evidence | Returned tokens | Utility |
|:--|--:|--:|--:|--:|
| Fixed hybrid top 5 | 68.66% | 56.60% | 1,125.6 | 0.6266 |
| Fixed rerank top 5 | 71.13% | 59.57% | 1,076.3 | 0.6113 |
| Ridge | 69.90% | 56.81% | 1,073.9 | 0.6392 |
| Decision tree | 69.20% | 56.38% | 1,047.4 | 0.6307 |
| MLP | 70.02% | 57.45% | 1,057.1 | 0.6415 |
| One-stage forest | 69.21% | 55.74% | 1,068.4 | 0.6329 |
| Two stages without confidence cutoff | 68.55% | 55.11% | 1,068.2 | 0.6254 |
| Two stages with confidence cutoff | 69.36% | 55.96% | 1,076.3 | 0.6313 |

The LongMemEval-S Brier score was 0.1852 and ECE was 0.0550. Two-stage recall ranged from 68.05% to 69.38% over five seeds. Training the cascade exclusively on LoCoMo yielded 68.53% recall on LongMemEval-S. In the opposite direction, training on LongMemEval-S yielded only 42.68% on LoCoMo, below the 46.71% of fixed hybrid retrieval. This failure would be easy to miss in a single aggregate score.

## The two decisions

1. **Start with BM25.** Measure query length, vocabulary size, a temporal cue, archive length, the first score, its absolute and relative gap over second place, the count of positive matches and query overlap with the first turn. A forest predicts utility and the probability of retrieving every required turn for six actions. Stop if the best expected utility belongs to BM25 top 3 or 5 and the probability for that action reaches 0.70.
2. **Escalate uncertain requests.** Compute a dense ranking and reciprocal rank fusion. Add the top hybrid score, its lead over the runner-up and the fraction of shared top-five results between sparse and hybrid search. A second forest chooses among dense top 5, hybrid top 3 or 5, and reranking the first ten hybrid results to return five. Only the last action invokes the cross-encoder. The policy cannot claim the cost of a sparse action after seeing neural signals.

Each Extra Trees model uses 48 trees, depth at most 8, and at least 10 training questions per leaf. Both regressors fit all twelve outputs on the full *training fold*. The second model can learn from the potential outcomes of questions that the first model might have skipped. Decisions break exact ties in the action order listed above. The confidence cutoff is a fixed design choice. Its value has no coverage guarantee.

We reused the [earlier utility function](public-routing.md). For each action, subtract 0.01 per returned turn, 0.01 for using a neural encoder, and 0.04 for running the cross-encoder from the fraction of gold turns recovered. These are illustrative penalties. They leave out the routing models' own runtime. Evidence token counts use cl100k_base on the returned turns, summed before prompt assembly. They exclude question, instructions and generated answer. The score tables distinguish this length from the utility penalty.

## Evaluation boundaries

- All targets are turn-retrieval outcomes. The probability estimate refers to **finding all labeled evidence**. We do not measure final-answer quality, hallucination or business outcomes here.
- LoCoMo holds out one whole conversation per fold. LongMemEval-S uses five group folds. Questions that share a labeled answer session are joined transitively before splitting. Distractor sessions may recur, and the data do not establish unique users. Session identities, corpus, question category, gold annotations and sample membership stay out of both feature vectors.
- Each of the 1,997 questions receives one out-of-fold decision per model. The previous 60 questions per corpus appear once in those totals. The JSON also reports the remaining questions and, separately, questions from groups entirely absent from the previous sample. All ten LoCoMo conversations had appeared previously. These subsets are diagnostics on the same fitted folds.
- `transfer` fits both forests on the other corpus and evaluates on the entire target corpus. This changes the data distribution **and** the candidate protocol. On LongMemEval-S the neural stages operate on query-matched windows of up to 24 words from the initial BM25 top 20. Token counts cover the full turns returned to a reader. LoCoMo uses the whole dialogue as its candidate pool. Both datasets were already familiar during development.
- The primary comparison uses the two-stage policy versus fixed hybrid top 5 on utility, seed 72. The paired percentile intervals resample complete held-out groups with replacement 5,000 times, weighting questions equally. They condition on the fitted predictions. Shared training folds and just ten LoCoMo groups limit the precision of these intervals. There is no independent replication or multiplicity-adjusted claim for the exploratory contrasts.
- Seeds 72–76 vary the two forests while keeping folds and rankings fixed. `utility_delta_at_cost_multiplier` changes the valuation of the saved decisions. The models are not refit at each price. Both oracle baselines choose with hindsight on each question and are excluded from deployable models.

## Controls and diagnostics

All direct learned controls use only stage-one inputs. Ridge regression and the two-layer MLP standardize features on the training fold. A depth-four decision tree and a one-stage Extra Trees model provide nonlinear baselines. `train_best_fixed` chooses a single action from mean training utility in each fold. `no_confidence_gate` allows every predicted sparse winner to stop. `query_gate` restricts stage one to three query features while preserving the stage-two model. The report includes the selected action counts and mean reciprocal rank truncated at that action's returned depth.

Probability diagnostics use the action actually chosen on each held-out query. We clip probabilities to [0, 1], then report the Brier score and ten-bin expected calibration error. Each bin stores its count, total predicted probability and observed successes. A separate breakdown covers the early BM25 stops. The gate can select an easier subset, so its success rate cannot be compared directly with the all-question success rate.

## Reproduce

Use the repository's Python environment and [public retrieval setup](v2-public.md). The first command creates the local counterfactual table. Skip it if the complete table is already present. The second command fits all the policies and writes the aggregate report.

```sh
python -m v2.public --out runs/v2/public.json
python -m v2.policy --out runs/v2/policy.json
python -m unittest tests.test_v2_policy -v
```

Check that `row_sha256` agrees across the two reports. The offline tests cross-check the published tables in `results/v2/`, including fixed-action means, calibration bins and the utility calculation. The model weights, source dialogues and local per-question records stay outside version control.

### Execute one live route

This example fits on all the local LoCoMo rows for use on a **new** question. Only the separate grouped procedure above produces the reported held-out metrics.

```python
import numpy as np
from v2.public import ReplaySearch
from v2.policy import Cascade, load_cohorts

cohort = load_cohorts()["locomo"]
router = Cascade.fit(cohort, np.arange(len(cohort.groups)))
turns = [
    "Lee: The meeting is on Friday.",
    "Jo: I reserved Room 10.",
    "Lee: The vendor will join by phone.",
    "Jo: Room 10 has a broken projector.",
    "Lee: Move the Friday meeting to Room 12.",
    "Jo: I will update the invite.",
]
engine = ReplaySearch(persistent=False)
try:
    result = router.search(engine, "Which room is the Friday meeting in?", turns)
    print(result["action"], result["p_all_evidence"])
    print([turns[i] for i in result["indices"]])
finally:
    engine.close()
```

Use at least five turns. For the LongMemEval-S protocol, fit on the `longmemeval` cohort, set `engine.small_batches = True` and pass `shortlist=20` to `router.search`. Dynamic quantization can produce small changes if the order and cache history of encoder requests change. This example returns ranked evidence. A downstream reader must still reason about the correction.

To try the linear baseline, replace the router construction with `Cascade.direct(cohort, np.arange(len(cohort.groups)), model="ridge")`. It chooses once using the cheap features and runs the chosen retrieval path.
