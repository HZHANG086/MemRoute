# Reproducing MemRoute 2.0

[Overview](../README.md) · [Technical report](v2-report.pdf) · [中文](v2-zh.md) · [Result manifest](../results/v2/manifest.json)

## Start with the archived evidence

From the root of a fresh checkout, use Python 3.12. Both commands work offline with only the standard library.

```sh
python3 -m v2 --scenario late --policies arrival adaptive
python3 -m v2.verify
```

Look for $1,740 and an overspend in the first trace, then $440 in the second. The verifier checks file membership and SHA-256 digests, compares the policy and retrieval cohorts, totals scenario counts, checks model revisions and replays the demo. A matching manifest detects stale results. Independent verification of inference requires running the models again.

## Follow one question through the retriever

```mermaid
flowchart LR
  Q[Question and history] --> B[BM25]
  B --> R{First decision}
  R -->|Confident| S[Sparse top 3 or 5]
  R -->|Continue| H[Dense search and rank fusion]
  H --> D{Second decision}
  D --> M[Dense or hybrid top 3 or 5]
  D --> C[Cross-encoder on 10 candidates]
  C --> T[Reranked top 5]
```

During evaluation we compute all six actions per question. On a held-out group, the controller sees only signals available at each decision. Its score comes from looking up the selected action afterward. The [policy guide](v2-policy.md) explains how live inference skips unused stages. Dense search always returns five when selected. Hybrid and sparse search support both budgets.

## Dataset card

| Study | Unit and construction | Main limitation |
|:--|:--|:--|
| [LoCoMo and LongMemEval-S](v2-public.md) | 1,527 and 470 eligible evidence questions. Group by dialogue or overlapping answer sessions. | 120 questions overlap the pilot. Ten LoCoMo dialogues. LongMemEval-S excludes abstentions and uses a 20-turn shortlist. |
| [MemoryAgentBench](v2-external.md) | 800 questions on four distinct conflict-resolution contexts. | A task-specific grammar developed on the shortest context. |
| [Multi-Session Chat](v2-external-msc.md) | 501 session-five dialogues with sampled alternatives. | Matching the observed reply among ten options measures identification. Other replies may also be valid. |
| [Temporal ranking](v2-model-card.md) | 768 training, 192 development and 288 test histories, each with two questions. | Closed vocabulary, synthetic projects and template-based dates. The shifted test reuses the histories. |
| [Merchant accounts](v2-merchant.md) | 12,000 simulated campaigns with paired clean and edited records across six scenarios. | Known source and date fields favor explicit filters. No money changes hands. |
| [Action tuning](v2-lora.md) and [readers](v2-readers.md) | 192 held-out four-way decisions in the LoRA study. Separately, 250 campaigns yield 2,000 binary prompts per checkpoint. | Evidence views, order swaps and checkpoints share examples. The 10,000 decisions are dependent. |
| [Review](v2-review.md) | 300 response comparisons and 24 controls drawn from 57 distinct episodes. | The reference is visible. Human agreement remains unmeasured. |

The studies measure different tasks. Pooling their denominators would incorrectly count repeated observations as independent. The public dataset guides link to the original repositories. Check their licenses and the applicable model terms before downloading or redistributing anything. The release includes synthetic examples, generators, model identifiers, predictions and aggregate statistics. It omits upstream conversation archives, trained weights, private review keys and local caches.

## Run the CPU suite

A C++17 compiler is needed for the native checks. Start separate virtual environments for the optional stacks below.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m membench.native build
python -m unittest discover -v
python -m v2.train_audit
python -m v2.review audit
python -m tools.v2_demo
git diff --exit-code -- docs/v2-demo.data.js
```

The test suite replays statistics from archived cluster counts and scores the saved model outputs. Optional training and HTTP tests can skip when dependencies are missing. The last two commands rebuild the static demo from the simulation and archived results and check for drift.

## Recompute the retrieval results

Review the [input protocol](v2-public.md) before downloading. The fetchers verify upstream assets. Initial tokenizer use may also require network access.

```sh
python -m tools.fetch_data
python -m tools.fetch_models
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 RAYON_NUM_THREADS=1
python -m v2.public --out runs/v2/public.json
python -m v2.policy --out runs/v2/policy.json
python -m v2.window_audit --out runs/v2/windows.json
```

Run in order. Both later commands use the first command's local per-question file in `.cache/`. Check that the two aggregate `row_sha256` fields match. Different platforms and quantized batch shapes can change near-ties. The last command repeats LongMemEval-S without the 24-word excerpt. It retains the 256-wordpiece encoder limit and checks the question order, group, label counts, BM25 top-20 statistics and sparse baseline.

## Run each extension separately

| Goal | Setup and instructions |
|:--|:--|
| Train both encoder architectures, with two negative samplers and five seeds | [PyTorch model card](v2-model-card.md) · [CPU packages](../requirements-train.txt) |
| Train a LoRA adapter or evaluate frozen checkpoints | [LoRA](v2-lora.md) · [Five readers](v2-readers.md) · [Apple Silicon packages](../requirements-lora.txt) |
| Inspect tool use and regenerate the paired trials | [Sandbox and MCP examples](v2-merchant.md) · [Simulation evaluation](../v2/merchant_eval.py) |
| Generate two masked review packets, then measure agreement | [Offline review instructions](v2-review.md) |
| Benchmark structured lookup up to one million events | [Python and C++17 comparison](v2-scale.md) |
| Run a local HTTP service or test PostgreSQL and Redis | [FastAPI, Compose and load test](v2-service.md) · [Stack verification](../v2/check_stack.py) |

The [workflow](../.github/workflows/tests.yml) exercises the CPU suite and a disposable service stack. Large datasets, model downloads and training stay outside CI. The static demonstration runs from `docs/index.html` and never needs the local service.
