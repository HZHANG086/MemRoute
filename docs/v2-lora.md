# Can a small model decide how to handle a missing owner?

[Training and scoring](../v2/lora.py) · [Measurements](../results/v2/lora.json) · [Paired predictions](../results/v2/lora-predictions.json) · [Offline checks](../tests/test_v2_lora.py)

A blank answer can have several causes. A named project might never have appeared in memory, its assignment might have been withdrawn, or the user might have left out the project name. Each calls for a different action. This probe fine-tunes Qwen3 to emit **one decision token**. It measures policy selection only. No lookup, generated answer or tool execution follows the decision.

## Results

**Higher action accuracy concealed a complete failure to follow ownership reversals.** The selected checkpoint gained 50 correct test decisions. Clarification alone contributed a net gain of 48, and the model stopped choosing the answer action altogether. In 96 pairs where the right action changed between answering and abstaining, neither model got both sides right. These findings limit the adapter to diagnostic use.

| Model | Original correct | Macro F1 | Edited correct | Both right when action must flip | Both right when action should stay |
|---|---:|---:|---:|---:|---:|
| Base | 52/192 (27.08%) | 0.159 | 50/192 | 0/96 | 41/96 |
| LoRA, step 100 | 102/192 (53.13%) | 0.453 | 106/192 | 0/96 | 54/96 |
| Schema-aware rule | 192/192 | 1.000 | 192/192 | 96/96 | 96/96 |

Original test accuracy rose by 26.04 percentage points, with a paired 95% bootstrap interval of +21.88 to +30.21 points. Unrestricted first-token greedy decoding returned one of the four letters on every evaluated test prompt. Constraining the token set left the accuracy unchanged. The independent rule check validates all labels on both versions. The two checkpoint losses were 1.422 and 0.866 nats on development.

| Correct decisions by class | Answer | Retrieve | Abstain | Clarify |
|---|---:|---:|---:|---:|
| Base | 9/48 | 43/48 | 0/48 | 0/48 |
| LoRA | 0/48 | 15/48 | 39/48 | 48/48 |

The model often abstained even on a current owner (36/48). On structured tables with this exact schema, the deterministic control is the practical choice. A future experiment could balance counterfactual pairs within each training batch and reserve fresh table layouts to test whether the adapter learns to bind the right project to its latest event.

## A paired test for memory use

Each table contains four shuffled rows about two projects. Both have an early event and a later event. On the latest day one has an owner and the other has a withdrawal. All four questions share that table.

| Letter | Decision | Condition |
|---|---|---|
| A | Answer | Latest record names an owner |
| B | Retrieve | Named project missing from the table |
| C | Abstain | Latest record explicitly withdraws ownership |
| D | Clarify | No specific project named |

The paired intervention exchanges the two latest **values**, keeping dates, early events, entity IDs, question wording and row order fixed. A and C must switch. B and D must stay unchanged. A model that always outputs the same label for a given question can look consistent while failing every required switch. The paired metric counts success only when **both** decisions in a pair are correct.

| Split | Distinct tables | Questions | Wording templates |
|---|---:|---:|---:|
| Train | 100 | 400 | 4 |
| Development | 20 | 80 | 2 |
| Test | 48 | 192 | 3 |
| Edited test | Same 48 groups | 192 paired variants | Same 3 |

Entity ID ranges and question templates are disjoint across training, development and test. The instruction, table format, event grammar and balanced class frequencies stay fixed. Project IDs, owner IDs and events are synthetic. The test covers only 48 independent table groups. Template transfer within this grammar provides limited evidence about realistic dialogue. The schema-aware rule parses project IDs and takes the latest value. It checks label construction and sets a strong control for this task.

## Adapter and scoring

The base is [MLX Qwen3-0.6B 4-bit](https://huggingface.co/mlx-community/Qwen3-0.6B-4bit/tree/73e3e38d981303bc594367cd910ea6eb48349da8). All base parameters are frozen. Rank-8 LoRA on the query and value projections in the last eight transformer blocks adds 327,680 trainable parameters. MLX uses a low-rank update scale of 8 and zero dropout. Adam performs 100 steps with learning rate 0.0002 and batch size four, one pass through the training split. The data and MLX seeds are 197. Training minimizes full-vocabulary negative log likelihood of the first action token. Prompt tokens and right padding contribute no losses.

Both models use the same non-thinking chat template and read only the prompt. A causal forward pass at the last real token supplies the next-token distribution. The main score takes the highest-logit token among A, B, C and D. We also retain unconstrained greedy first-token decisions, marking any other token with `?`. These are two views of the same logits. No multi-token formatting, free-form QA or language generation accuracy is inferred. Each held-out prompt receives a separate forward prediction from both the original and adapted model. No response is copied across policies.

The development checkpoint with the lower mean full-vocabulary loss at step 50 or 100 is selected automatically. The base predictions are computed before training and play no part in this selection. For the original test accuracy difference, 5,000 paired bootstrap draws resample whole tables and keep all four questions together. The interval covers table sampling under this generator. There is one adapter fit, so training-seed uncertainty is outside its scope.

## Run

On Apple silicon, from the repository root, use a dedicated Python 3.12 environment.

```sh
python3.12 -m venv .mlx
.mlx/bin/python -m pip install -r requirements-lora.txt
.mlx/bin/python -m tools.fetch_llm Qwen3-0.6B-4bit
.mlx/bin/python -m v2.lora --out runs/v2-lora
```

Skip the fetch step if the pinned weights are already available. Training and evaluation use local files with Hugging Face offline mode enabled. Choose a fresh output directory on every run. It contains `adapters.safetensors`, `adapter_config.json`, `predictions.json` and `lora.json`. The adapter stays local. The two JSON files are archived as `lora-predictions.json` and `lora.json`. They include action outputs and hashes for the corpus, base weights, selected adapter and prediction file. Hardware, MLX versions and floating-point kernels can affect exact results and model hashes.

To regenerate the test labels and check confusion matrices, accuracy, macro-F1, paired interventions and the confidence interval against the saved action tokens, run the following with standard Python. Rechecking losses requires model inference.

```sh
python -m unittest tests.test_v2_lora -v
```
