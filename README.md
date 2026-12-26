<h1 align="center">MemRoute 2.0</h1>
<p align="center"><strong>When should an AI agent search again, and which record should it trust?</strong></p>
<p align="center">
  <a href="https://hzhang086.github.io/MemRoute/">Interactive demo</a> ·
  <a href="docs/v2-report.pdf">Technical report</a> ·
  <a href="https://hzhang086.github.io/MemRoute/memroute-demo.mp4">2-minute video</a> ·
  <a href="docs/v2-reproduce.md">Reproduce</a> ·
  <a href="docs/v2-zh.md">中文</a> ·
  <a href="https://github.com/HZHANG086/MemRoute/actions/workflows/tests.yml">CI checks</a>
</p>

[![A simulated campaign can allocate $440 by effective date. Reading the most recent arrival instead allocates $1,740.](docs/v2-atlas.png)](https://hzhang086.github.io/MemRoute/)

A merchant lowers a campaign cap to **$3,100**. Two weeks later an older instruction arrives with a **$4,400** cap. The agent has already spent $2,660. Which amount will it allocate next?

MemRoute lets you replay both decisions, inspect the supporting records and check what changed in the simulated account. Separate experiments test retrieval on public dialogue, train temporal rankers and measure whether a model follows a correction when the answer options change.

## Replay the decision

Use Python 3.12 from a fresh clone. The two commands after cloning need no packages, model weights or keys.

```sh
git clone https://github.com/HZHANG086/MemRoute.git
cd MemRoute
python3 -m v2
python3 -m v2.verify
```

The first command compares two policies on the same ledger. The second checks the [archived results](results/v2) against a file manifest and verifies that the policy and retrieval studies used the same questions. Try `python3 -m v2 --scenario revoked --policies no_authority adaptive` to replay a permission change. To view the web demo offline, [download the ZIP](https://github.com/HZHANG086/MemRoute/archive/refs/heads/main.zip), extract it and open `docs/index.html`.

## How much reranking can we skip?

On **1,527 LoCoMo questions**, a linear policy selected the cross-encoder 850 times. That is **44.34% fewer reranking calls** than always reranking, at a cost of **0.58 percentage points of mean evidence recall**. The more complex two-stage policy recovered less evidence while requesting more reranking on this dataset.

| Retrieval policy | LoCoMo recall | Rerank calls | LongMemEval-S recall | Rerank calls |
|:--|--:|--:|--:|--:|
| Fixed hybrid top 5 | 46.71% | 0 | 68.66% | 0 |
| Always rerank top 5 | **53.01%** | 1,527 | **71.13%** | 470 |
| Ridge | 52.43% | 850 | 69.90% | 34 |
| Two-stage forest | 51.93% | 1,061 | 69.36% | 50 |

Each learned policy chooses between three and five returned turns. Counts come from offline replay of held-out decisions. They describe model use, not measured speedups. We held out whole dialogues on LoCoMo and grouped overlapping answer sessions on LongMemEval-S. The latter uses BM25 to shortlist 20 turns, then scores a query-dependent 24-word excerpt per turn.

Across the two corpora we scored **1,997 eligible questions**. Reranking improved mean Recall@5 over fixed hybrid by **6.30 points** on LoCoMo (paired 95% interval +5.00 to +7.38) and **2.47 points** on LongMemEval-S (+0.32 to +4.63). Ten LoCoMo dialogues limit the scope of the first estimate. Neither measure establishes answer accuracy.

[Ranking and eligibility](docs/v2-public.md) · [Cross-validation, calibration and transfer](docs/v2-policy.md) · [Rerun the policy](v2/policy.py)

<details>
<summary><strong>Does the 24-word excerpt change the result?</strong></summary>

In this supplementary run we removed excerpt selection for all 470 LongMemEval-S questions. Both runs retain the BM25 shortlist of 20 and the 256-wordpiece encoder limit. The table reports mean Recall@5. Differences in points subtract the primary excerpt run from the rerun. The 95% intervals use 5,000 paired resamples of 465 groups. Holm adjustment covers the three additional comparisons.

| Ranking | Excerpt | No excerpt | Change (pp) | 95% interval | Adjusted p |
|:--|--:|--:|--:|:--|--:|
| MiniLM | 67.05% | 63.77% | -3.28 | [-6.13, -0.57] | 0.060447 |
| Hybrid RRF | 68.66% | 68.02% | -0.65 | [-2.48, +1.16] | 0.48798 |
| Reranked RRF | 71.13% | 72.58% | +1.45 | [-0.59, +3.53] | 0.33068 |

[Matched sensitivity results](results/v2/windows.json) · [Protocol and checks](v2/window_audit.py)

None of the three Holm-adjusted p-values fell below 0.05. The data still allow meaningful changes in either direction for reranking. Longer input also changes batch padding and can affect quantized scores. The comparison measures the pipeline under these two input settings, with no retraining of the routing policy. The main leaderboard retains the excerpt setting.

</details>

## What failed under closer inspection?

| Experiment | Finding |
|:--|:--|
| [Temporal retrieval training](docs/v2-model-card.md) | On 576 synthetic held-out questions, bi-encoder fine-tuning raised mean Recall@1 from 47.57% to 83.26% across five seeds. Moving all dates 40 years earlier reduced it to 75.69%. A date rule solved the controlled grammar. |
| [Qwen3 LoRA](docs/v2-lora.md) | Four-way action accuracy rose from 52/192 to 102/192. The adapter got both sides right on **0/96** pairs where a changed memory required a changed action. |
| [Five local readers](docs/v2-readers.md) | 250 campaigns generated 10,000 first-token decisions across states, evidence views, answer orders and checkpoints. Two models always picked A. |
| [Merchant tool loop](docs/v2-merchant.md) | Adaptive retrieval passed 11,193 of 12,000 edited scenarios, with 807 abstentions. Filtering by trusted source and effective date before ranking passed all 12,000. The sandbox has structured metadata and no real transactions. |
| [Conflict resolution](docs/v2-external.md) | A task-specific graph reader answered 586/800 questions. A BM25 shortlist cut this to 414/800. All 172 losses were multi-hop questions. |
| [Multi-Session Chat](docs/v2-external-msc.md) | In a ten-way reply identification probe across 501 dialogues, adding the full history reduced accuracy from 38.34% to 24.90%. |
| [Judge audit](docs/v2-review.md) | A first-line parser recovered 24/24 judge pairs from a strict parser's 0/24. Only 13/24 were both stable and aligned with the rule-based reference. Two blind review packets are available to generate. No human ratings have been collected. |

## Run the systems experiments

- [FastAPI and Compose](docs/v2-service.md) cover scoped event storage, revision-aware caching, local traces and simulated tool execution. The 8,000-request loopback test validates HTTP responses under shared-host load.
- [C++17 index](docs/v2-scale.md) compares three implementations at 10k, 100k and one million synthetic events. All 6,144 timed top-five results matched. The index benchmark excludes HTTP and model inference.
- [MCP server](v2/merchant_mcp.py) exposes sandbox tools over standard input and output. Use `python3 -m v2.merchant_mcp` in a compatible client.

The [original synthetic study](docs/technical-note.md), [editable memory playground](docs/demo.md), [offline benchmark report](results/report.html) and [v1 setup guide](docs/zh-CN.md) remain available. The [version 2 reproduction guide](docs/v2-reproduce.md) lists runtime environments, datasets, tests and scope limits.
