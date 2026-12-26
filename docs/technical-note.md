# What changed when two irrelevant messages disappeared?

MemRoute studies whether a policy can choose how much conversational history an agent needs. The most useful finding came from changing the history while holding the answer fixed. A router that passed 172 of 180 synthetic tasks had learned to treat short histories as a signal that the answer was missing.

[Interactive report](../results/report.html) · [Training objective](router.md) · [Paired edits](../results/stress/pairs.jsonl) · [Saved reader inputs and outcomes](../results/llm/)

## 1. Start with a failure

In episode `test-f080ebfd6c2ca4b6`, the user asks where the workshop for Rose Lake is taking place. Two retrieved venues belong to Rose Bay and Jade Lake. A third record mentions Rose Lake but describes someone’s home. The reader answers UNKNOWN. That value is correct, yet it cannot cite e016, the withdrawal that makes it correct.

This distinction explains all eight strict failures of the original tree on the held-out templates. All eight involved withdrawals. Answer accuracy alone would have hidden them. In the offline report, select **Traces**, choose **Learned router** and **Full context**, filter to **Revoke** and **First method failed**, and inspect the record IDs.

## 2. Compare with the strongest relevant controls

The [synthetic experiment](../results/reference/scores.csv) uses a controlled English grammar, 12 equally weighted scenarios and a deterministic reader. Training, selection and evaluation use 360, 96 and 180 episodes. Each pass requires the entire correct answer, clarification status, exact citation set and access to every cited record.

| Policy | Passed / 180 | Mean tokens | Search invoked |
|---|---:|---:|---:|
| BM25 | 144 | 247.3 | 100% |
| Dense | 170 | 249.7 | 100% |
| Hybrid RRF | 163 | 249.1 | 100% |
| Fixed adaptive | 172 | 237.4 | 83.3% |
| Original reward tree | 172 | 232.1 | 75.0% |
| LinUCB | 180 | 257.7 | 89.4% |
| Full history | 180 | 586.5 | 0% |

The original tree gained 5.0 percentage points over hybrid retrieval, with a scenario-stratified paired bootstrap interval of +2.78 to +7.78 points. This comparison changes multiple components. Fixed adaptive shares the versioned archive and weighting with the tree and ties it on strict passes. In the fixed policy ablations, disabling versioning cost six passes and disabling weighting cost five. Their effects can overlap.

The action set includes larger budgets and reranking, but neither won the training utility comparison on any episode. LinUCB did recover all the required evidence using a higher token budget at test time. Its feedback came from simulation. A perfect score on these templates offers little evidence about natural chat.

## 3. Test the apparent saving

The tree used the number of mentions of the target project to skip retrieval. In training, three mentions often accompanied an unanswered question. On a different seed we removed up to two irrelevant messages about that project. The full-history reader checked that the answer and required evidence stayed unchanged. Of 120 generated histories, 110 admitted this edit.

| Policy | Before edit | After edit | Changed action | Previously successful cases lost |
|---|---:|---:|---:|---:|
| Original | 104/110 | 40/110 | 70 | 64 |
| Retrained without archive counts | 104/110 | 108/110 | 0 | 0 |

The revised model uses question and inline-context features with the same depth and training rewards. Its unchanged decisions follow from those input features staying fixed. Its retrieval stage can still change after the edit. Four additional tasks passed after the candidate set shrank. This is a post hoc robustness test on a specific perturbation. A new independent corpus is needed to evaluate generalization.

## 4. Measure model-generated answers separately

Each local 4-bit MLX model answered the same 36 synthetic questions, three per scenario. Each question was evaluated with five evidence policies. The 360 completions are paired across policies. Each entry below counts strict passes out of 36.

| Reader | BM25 | Hybrid | Fixed adaptive | Original tree | Full history | Revised tree, reused |
|---|---:|---:|---:|---:|---:|---:|
| [Qwen3-0.6B](../results/llm/qwen06/summary.json) | 10 | 6 | 12 | 15 | 1 | 12 |
| [Qwen3-4B](../results/llm/qwen4/summary.json) | 17 | 17 | 28 | 31 | 16 | 28 |

The revised tree and fixed adaptive strategy produced [identical prompts](../results/stress/matched.json) on all 180 test questions. The final column reuses the 36 corresponding fixed-policy generations per model. It contributes no additional samples. For each model all three extra passes of the original tree arose on missing-fact questions where the mention-count shortcut removed the entire context.

On the original 4B tree, [two failures](../results/llm/qwen4/errors.json) lacked the required evidence, and three occurred with sufficient evidence but a wrong answer. The fixed adaptive 4B prompts averaged 262.1 total tokens per call versus 658.0 with full history. Full history produced 14 invalid replies on 0.6B and none on 4B. A greedy, small-sample experiment is sensitive to prompt wording and exact-match rules.

## 5. Check external evidence retrieval

The [public study](benchmarks.md) uses balanced subsets of 60 questions each. Reranking raised mean turn-level Recall@5 over BM25 from 37.76% to 40.25% on LoCoMo and from 71.14% to 76.22% on LongMemEval-S. On the latter corpus, neural methods operate on the top 20 BM25 candidates. These numbers measure evidence retrieval only.

A [separate tree](public-routing.md) trained on nine LoCoMo dialogues at a time returned 3.73 turns per query on average across held-out conversations. Hybrid top-5 returned five with 37.75% recall, compared with 36.08% for the tree. The additional recall outweighed the chosen cost penalties. The current evidence favors fixed hybrid for that objective. The MSC and MemoryAgentBench adapters have loading and retrieval checks only.

## 6. Audit the evaluator

Each judge saw 24 pairs of **deterministic** answers twice with positions exchanged. An automatic reference prefers the only strict pass and marks two passes or two failures as a tie. Each response must be a bare label. Swapped presentations must identify the same underlying candidate or both tie.

| Model and parser | Valid pairs | Stable pairs | Correct among stable | Correct and stable across all | Cohen’s κ on stable |
|---|---:|---:|---:|---:|---:|
| 0.6B, strict | 19 | 18 | 6/18 | 6/24 | 0.000 |
| 4B, strict | 0 | 0 | — | 0/24 | — |
| 0.6B, first line | 19 | 18 | 6/18 | 6/24 | 0.000 |
| 4B, first line | 24 | 15 | 13/15 | 13/24 | 0.764 |

The 4B judge appended explanations to its labels. All 48 replies failed the original contract. An exploratory replay accepted a standalone label on the first nonempty line. Nine pairs still changed verdict after the swap. The 13 correct stable decisions cover only 54.2% of all pairs. No human annotations were collected. The [blind review workflow](judge.md) keeps these comparisons separate.

## Verification

Run these from the project root after following the [setup guide](../README.md). The first command needs the retrieval models. The judge replays and grading tests read local files only.

~~~sh
python -m memroute.matched --out runs/matched.json
python -m memroute.judge_replay results/llm/qwen06
python -m memroute.judge_replay results/llm/qwen4
python -m unittest tests.test_replay -v
~~~

Report timings with the cache conditions. On [24 paired queries](../results/reference/timing.json) the original router's median time was 53.87 ms with empty encoder caches and 0.17 ms with primed caches. Both measurements start after model loading and use the rules reader. The separate Qwen wall times cover model reading and decoding. Neither measures end-to-end service latency.
