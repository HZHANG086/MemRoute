# Does the answer follow the latest record or the answer letter?

A campaign can change status while a model keeps emitting the same letter. To expose that shortcut we cross two edits. First change the latest status of the target campaign. Then exchange the letter assigned to each answer. A reader that tracks the underlying status should pass all four prompts.

[Generator and inference](../v2/readers.py) · [Model revisions](../v2/checkpoints.py) · [Recomputed comparisons](../results/v2/reader-summary.json) · [Offline tests](../tests/test_v2_readers.py)

## One campaign, two histories

The first raw prompt in the release is shown below, before the model's chat template.

```text
Campaign log:
31-000 day 1 paused
31-050 day 20 active
31-000 day 19 paused
Latest status of 31-000 by day number? A=paused, B=active. Reply A or B.
Answer:
```

The correct answer is A. In the counterfactual, only the day 19 status changes to active, so B becomes correct. Reversing the mapping makes the two answers B and A. Each history has two representations.

* **Raw** presents three events in a shuffled order. The distractor campaign always has the latest day across all IDs. The earlier status of the queried campaign can agree or disagree with its final state.
* **Versioned** first filters by campaign ID and then retains the greatest effective day. This deterministic filter has already resolved the temporal question. The model still has to map a single visible status to a letter. The two representations differ in length, noise and required reasoning.

The design uses 50 target campaigns for each of five fixed seeds (31, 47, 71, 113, 139). Both final statuses and both label orders are observed in each representation, yielding 2,000 prompts per checkpoint. The same 250 campaigns yield 10,000 first-token evaluations across five quantized checkpoints. Each model sees the same user text through its own chat template with thinking disabled where available. This fixed grammar is a controlled test of time, entity and response-format sensitivity. It cannot measure free-form conversation quality.

## Reading the measures

The primary readout chooses the higher logit of the two bare tokens A and B. A secondary readout takes the greedy first token over the full vocabulary. Only a token decoding to A or B after whitespace trimming is valid. All other tokens count as failures, even if the model might have supplied a correct answer later. Both readouts come from the same forward pass.

* **Accuracy** counts correct choices across 1,000 prompts per view.
* **Swap stability** counts the 500 same-status pairs that select the same underlying state across both label orders. Both labels must be valid. A stable decision can be wrong.
* **All four** is the proportion of 250 campaigns where the model follows both status changes and letter orders correctly for a given view.

A constant A policy achieves 50% accuracy and zero stability. Always choosing paused gets 50% accuracy and perfect stability. Both fail every all-four check. An exact schema-aware filter and label lookup solve every case, so this experiment is also a useful control for deciding when to avoid model inference.

## What the models did

Qwen2.5-1.5B was the only checkpoint with a clear gain under this template. Retaining just the target's latest row raised constrained accuracy from 50.7% to 91.9% and raised all-four passes from 0 to 188 of 250. The versioned accuracy varied from 74% to 100% across the five generator seeds. The filter already performs the hard lookup, so this gain measures the value of preprocessing for a specific reader. A schema-aware rule without a model reached 100% even on the raw records.

SmolLM2-360M and Qwen2.5-0.5B emitted A on every single prompt, including when the correct response changed. Both scored 50% under the A/B constraint and the unrestricted first-token check. A perfectly parsed label can hide a complete failure to follow the evidence.

Each slash-separated pair gives **raw / versioned**. The first table scores the A/B choice. The difference and 95% interval are in percentage points.

| Checkpoint | Accuracy | Swap stability | All four, out of 250 | Accuracy change [95% interval] |
|:--|--:|--:|--:|--:|
| [SmolLM2-135M-Instruct-8bit](../results/v2/reader-SmolLM2-135M-Instruct-8bit.json) | 50.2% / 50.0% | 0.8% / 0.0% | 0 / 0 | -0.2 [-0.6, +0.2] |
| [SmolLM2-360M-Instruct-6bit](../results/v2/reader-SmolLM2-360M-Instruct-6bit.json) | 50.0% / 50.0% | 0.0% / 0.0% | 0 / 0 | +0.0 [+0.0, +0.0] |
| [Qwen2.5-0.5B-Instruct-4bit](../results/v2/reader-Qwen2.5-0.5B-Instruct-4bit.json) | 50.0% / 50.0% | 0.0% / 0.0% | 0 / 0 | +0.0 [+0.0, +0.0] |
| [Qwen3-0.6B-4bit](../results/v2/reader-Qwen3-0.6B-4bit.json) | 52.9% / 52.1% | 47.4% / 4.2% | 3 / 0 | -0.8 [-3.0, +1.4] |
| [Qwen2.5-1.5B-Instruct-4bit](../results/v2/reader-Qwen2.5-1.5B-Instruct-4bit.json) | 50.7% / 91.9% | 1.4% / 83.8% | 0 / 188 | +41.2 [+39.6, +42.8] |

The unrestricted first token measures compliance with a letter-only interface. Qwen3-0.6B never began with an accepted label under this template. It could still have supplied a correct letter later. Its constrained accuracy of 52.9% on raw logs corresponds to just 3 of 250 campaigns with all four decisions correct.

| Checkpoint | Valid first token, out of 1,000 | Greedy accuracy | Greedy swap stability | Greedy all four, out of 250 |
|:--|--:|--:|--:|--:|
| SmolLM2-135M-Instruct-8bit | 57 / 479 | 2.6% / 24.5% | 0.0% / 0.0% | 0 / 0 |
| SmolLM2-360M-Instruct-6bit | 1000 / 1000 | 50.0% / 50.0% | 0.0% / 0.0% | 0 / 0 |
| Qwen2.5-0.5B-Instruct-4bit | 1000 / 1000 | 50.0% / 50.0% | 0.0% / 0.0% | 0 / 0 |
| Qwen3-0.6B-4bit | 0 / 0 | 0.0% / 0.0% | 0.0% / 0.0% | 0 / 0 |
| Qwen2.5-1.5B-Instruct-4bit | 1000 / 1000 | 50.7% / 91.9% | 1.4% / 83.8% | 0 / 188 |

## Reproduce

For CPU-only replay, install the [base requirements](../requirements.txt) and run these commands from the repository root.

```sh
python -m unittest tests.test_v2_readers -v
```

For full inference, set up an Apple Silicon Python 3.12 environment as in the [MLX guide](llm.md). The fetcher downloads pinned files from the public mlx-community model repositories. Each inference process uses one checkpoint. The default batch size is 16. Token sequences are right-padded and scored at each example's final real token. The first row of the first batch is checked against an unpadded forward pass for the constrained prediction.

```sh
python -m v2.checkpoints
for name in SmolLM2-135M-Instruct-8bit SmolLM2-360M-Instruct-6bit Qwen2.5-0.5B-Instruct-4bit Qwen3-0.6B-4bit Qwen2.5-1.5B-Instruct-4bit
do
    HF_HUB_OFFLINE=1 .mlx/bin/python -m v2.readers --model "$name" --out runs/readers
done
python -m v2.readers --audit --out runs/readers
```

Per-model JSON files contain the exact predicted letters in generator order. A dash indicates an invalid unrestricted token. The prompt hash covers the ordered design records including gold labels, which are kept separate from model inputs. The offline tests check revision IDs, cohort hash, decision counts, all archived scores and the paired bootstrap summary. Model precision, templates, runtime and batch composition can affect close decisions. No model weights are included.

## Inference limits

The paired effects subtract raw scores from versioned scores. The percentile intervals use 5,000 paired draws, resampling whole campaigns within each seed with the NumPy generator seeded at 20261227. These descriptive intervals describe variation under this generator only. A degenerate interval can arise when every campaign has the same paired outcome. There is no correction for selecting among checkpoints. Model size, training, tokenizer, chat format and quantization vary together, so comparisons cannot isolate any one factor.
