# Can the evaluator be trusted?

**Human review is pending.** The repository contains zero human labels. The [published audit](../results/v2/review.json) replays existing model outputs against a programmatic rule. The [offline review tool](../v2/review.py) prepares two counterbalanced packets, each with 324 comparisons.

## What the judge got right

Each model judged the same 24 pairs of deterministic answers twice with the display order reversed. Each pair belongs to one synthetic episode. The primary parser requires a bare A, B or TIE, allowing case variation, whitespace and a trailing period. A second, exploratory parser reads the first line of the same response. No additional model calls enter the comparison.

| Model and parser | Both orders parsed | Same verdict after swap | Stable and correct / all | Agreement on stable subset, 95% CI |
|---|---:|---:|---:|---:|
| Qwen3-0.6B, strict | 19/24 | 18/19 | 6/24 | 33.3% [11.1%, 55.6%] |
| Qwen3-4B, strict | 0/24 | — | 0/24 | — |
| Qwen3-4B, first line | 24/24 | 15/24 | 13/24 | 86.7% [66.7%, 100%] |

The smaller model chose a tie on all 18 stable comparisons. Its strict κ was zero. The first-line parser leaves its performance unchanged. All 48 of the larger model's replies failed the strict format. Relaxing the parser yielded a κ of 0.764 [0.490, 1.000] on the stable subset. Nine pairs still changed verdict after reversal. The apparent 86.7% agreement covers just 15 of the original 24 pairs. Only 54.2% of all pairs were both stable and correct.

Among complete pairs, the larger model's exploratory parser yielded 31 first-position and 17 second-position decisions. Both orders of any one pair share content. Treat these counts as a sensitivity diagnostic. The smaller model made only one decisive choice across complete pairs, too few to estimate a useful position preference.

[Judge rubric and original protocol](judge.md) · [0.6B responses](../results/llm/qwen06/judge.json) · [4B responses](../results/llm/qwen4/judge.json)

## Building the review set

| Panel | Cards | Synthetic episodes | Purpose |
|---|---:|---:|---|
| Model-generated | 300 | 35 | Independent human agreement on answers and citations |
| Deterministic controls | 24 | 24 | Direct comparison with the recorded judge calls |

Two episodes occur in both panels, leaving **57 distinct episodes** overall. We report the panels separately. Judge scores apply only to the exact 24 control cards previously presented to the judges.

Each of two readers generated responses for 36 questions using five evidence policies. The loader checks both complete matrices, references, visible records and labels against the [synthetic source episodes](../results/reference/episodes.jsonl). Of 360 responses, 32 failed parsing. They remain failures in the [reader study](llm.md) and are excluded from this side-by-side review. One episode provides no differing valid responses.

Within each episode, a candidate is identified by its answer, clarification decision, citation set and visible ID set. We collapse duplicates across readers and strategies and require generated candidates to differ in their response. The 396 eligible comparisons include 224 distinct response pairs when ignoring differences in visible evidence. We select one representative for each of those 224, then add 76 alternative evidence views by round-robin sampling across scenarios with remaining candidates. Seed 2027 fixes the cohort. Seven of the 24 existing control comparisons share the same response but differ in visible evidence. All 324 comparisons differ in at least one displayed candidate field.

These cards deliberately include difficult cases. The selection does not estimate deployment prevalence. Up to 25 generated comparisons share an episode. The 324 cards therefore provide fewer independent observations than their count suggests.

## Run the offline review

From the repository root, reproduce the audit and prepare a new private folder.

```sh
python -m v2.review audit
python -m v2.review export runs/review
python -m unittest tests.test_v2_review -v
```

Export refuses to overwrite a directory. Each export draws a fresh private random value to shuffle cards separately and generate unrelated IDs for the two reviewers. Within each panel and scenario the candidate placement alternates after shuffling, with a randomized starting side. For a given card, the two reviewers always see opposite placements. The sampler seed fixes which cards are included. The private mapping fixes how they are displayed.

Give each independent reviewer only their own `reviewer-1.html` or `reviewer-2.html`. Each page works offline. **Save progress** downloads a JSON file for the same page's **Resume** button. **Export CSV** downloads the result the reviewer should return. Alternatively, each reviewer can edit only the label column of the matching CSV. Do not distribute the private mapping, either reviewer's responses, or the other reviewer's packet. Keep all of these in ignored local storage. The public model archives allow reconstruction of examples, so masking assumes reviewers do not consult those archives.

**Review rule.** Compare every candidate with the reference using the full answer and clarification flag. Require the same set of citations, all visible to that candidate. A withdrawn fact requires its withdrawal record even when the answer is UNKNOWN. Select A or B if exactly one passes. Select TIE if both pass or both fail. Leave uncertain cases blank. Review independently before discussing disagreements. The reference is provided, so this measures adherence to a scoring rule rather than open-ended preference or independent verification of the reference.

After collecting the two returned files, place them in the matching export folder. Use reviewer 1 first.

```sh
python -m v2.review compare runs/review/private.json \
  runs/review/returned-1.csv runs/review/returned-2.csv > runs/review/agreement.json
```

Import checks the cohort fingerprint, headers, unique item IDs, all original rows and every non-label field. Reordered rows are accepted. A blank label counts as missing. The importer requires at least one jointly reviewed comparison. Lost mapping files prevent decoding a prior export. A fresh export uses different IDs.

## Interpreting a completed review

- Inter-rater agreement and nominal Cohen's κ use all jointly labeled cards in each panel, after undoing the hidden display swaps. The confusion matrix has reviewer 1 on rows. Displayed first-choice rates use only decisive choices, with ties counted separately.
- Two reviewers must agree for a human consensus. Different verdicts remain unresolved. For controls, compare each reviewer and the consensus to the order-stable judge. Report matching stable decisions divided by **all jointly reviewed controls** alongside conditional agreement. Missing responses and unstable decisions reduce coverage.
- Point estimates weight each eligible card equally. Percentile intervals resample whole episodes with replacement for 2,000 draws using seed 2027. Every sampled episode carries all its eligible cards together. Intervals condition on the observed subset and those reviewers. They omit variability from other possible reviewers, templates or training runs.
- An undefined metric is stored as `null`. Intervals are suppressed for fewer than two episodes or fewer than 90% defined draws. The small control set limits precision. Opposite orientations can reveal position sensitivity, though reviewer and order effects cannot be separated for an individual pair without repeated ratings.
