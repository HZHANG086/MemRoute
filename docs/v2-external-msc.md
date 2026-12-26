# Does earlier conversation help identify a reply?

This is a custom lexical diagnostic on the [Multi-Session Chat](https://parl.ai/projects/msc/) session five test archive. Given a conversation prefix and ten possible replies, BM25 ranks the reply that actually followed the prefix against nine alternatives. Other plausible replies receive no credit. This setup measures how easily the recorded continuation can be identified within this particular pool. The dataset supplies no gold memory-turn IDs for this test. The experiment generates no answers and provides no measure of factuality.

[Aggregate results](../results/v2/external-msc.json) · [Evaluation code](../v2/external_msc.py) · [Offline tests](../tests/test_v2_external_msc.py)

## Results

The session prefix ranked the observed reply first most often. Adding three retrieved turns from the same dialogue reduced top-one identification by 5.32 percentage points compared with the prefix alone, yet it beat adding three turns from a different dialogue by 3.53 points. Both differences kept the same sign in all five candidate draws.

| BM25 query | Mean top-one | Seed range | Mean reciprocal rank |
|:--|--:|--:|--:|
| Session five prefix | 38.34% | 37.65%–38.86% | 0.5532 |
| Latest utterance | 37.62% | 37.34%–37.91% | 0.5416 |
| Prefix + three retrieved turns from earlier sessions | 33.03% | 31.88%–34.50% | 0.5113 |
| Prefix + three retrieved turns from another dialogue | 29.49% | 28.16%–30.21% | 0.4810 |
| Prefix + all earlier sessions | 24.90% | 24.73%–25.14% | 0.4422 |
| Uniform random choice | 10.00% | Exact expectation | 0.2929 |

## Design

- All 501 dialogues have distinct source IDs and distinct previous histories. Session five contributes 2,965 complete consecutive pairs. The first four pairs each have 501 examples, the fifth has 489 and the sixth has 472. We exclude 15 trailing turns with no reply. Twelve dialogues had been used for the earlier adapter smoke check. No ranker parameters are trained or selected on this split.
- Each pair uses the prefix ending at the opening utterance of the pair. The observed reply appears only among the candidate documents. Earlier replies in this session are available once they have occurred. No personas, IDs, future context or answer labels enter the query.
- At each pair position, we shuffle all eligible dialogue IDs into a ring. The next nine dialogues provide distractors at that same reply position. One further dialogue supplies the unrelated history control, so its own reply is absent from this candidate set. Each observed reply appears as a target once and a distractor nine times. We shuffle the ten options together. The experiment rejects identical normalized replies within each position.
- All variants use the same candidate pool. The first two queries contain just the latest utterance or the full session five prefix. Two more variants append three turns ranked by prefix-to-history BM25, drawn either from the dialogue’s own four previous sessions or from the unrelated control. The final variant appends all four previous sessions. BM25 gives each distinct query term one vote and fits its document frequencies on the ten candidates.
- We round scores to 12 decimal places and average over all possible orderings within ties. Top-one identification and reciprocal rank are first averaged inside each dialogue, then equally across dialogues. We repeat with seeds 11, 37, 72, 113 and 157. Repetitions share the same underlying replies. Seed ranges summarize sensitivity to the distractors and control history. Overlapping candidate pools preclude interpreting the trials as independent samples.

## Interpretation

A long history can introduce vocabulary that also occurs in unrelated candidates. The control history helps separate useful user-specific terms from the effect of simply adding text. This is a contrast between query constructions under lexical scoring. A generative reader or harder, topic-matched distractors could change the ordering.

## Reproduce

Use Python 3.12 from the repository root. The evaluator accepts a local, checksum-verified copy of the original archive. If needed, review the source terms and fetch only the MSC archive with the existing download helper.

```sh
python -c 'from pathlib import Path; from tools.smoke_extra import archive; p=Path(".cache/extras"); p.mkdir(exist_ok=True, parents=True); archive(p, "msc.tar.gz")'
python -m unittest tests.test_v2_external_msc -v
python -m v2.external_msc --out runs/v2/external-msc.json
```

The archived JSON contains the source hash, candidate plan hashes, counts and aggregate metrics. It omits raw replies, user IDs and dialogue histories.
