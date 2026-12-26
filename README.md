<h1 align="center"><img src="docs/mark.svg" alt="" width="34" height="34"> MemRoute</h1>

<p align="center"><strong>When a user takes back a fact, which memory should an AI agent trust?</strong></p>
<p align="center">
  <a href="#try-it">Quickstart</a> ·
  <a href="docs/technical-note.md">Technical report</a> ·
  <a href="docs/overview.png">Benchmark preview</a> ·
  <a href="docs/zh-CN.md">中文指南</a>
</p>

On day 4, Dana becomes the owner of Rose Park. On day 30, the user withdraws the assignment. Ask who owns the project and BM25 still surfaces Dana. **The router answers UNKNOWN and cites the withdrawal.**

[![Two paths through the same conversation. The learned router cites the withdrawal on day 30. BM25 cites the original assignment on day 4.](docs/playground.png)](docs/demo.md)

MemRoute is a reproducible experiment in **long-term memory for AI agents**. It separates the decision to search, the evidence retrieved, the answer and the citations. You can inspect all four on the same question.

## What broke the router?

The first tree passed **172 of 180** held-out synthetic tasks, tying a fixed adaptive policy while searching less often. A closer look revealed a shortcut. The tree used the number of times a project appeared in the archive to guess whether the answer was missing.

We removed up to two unrelated messages from each of 110 new histories. The answers and required citations stayed the same.

| Routing policy | Passed before | Passed after | Changed decisions | Lost passes |
|:--|--:|--:|--:|--:|
| Original tree | 104/110 | 40/110 | 70 | 64 |
| Retrained without archive counts | 104/110 | **108/110** | **0** | **0** |

Removing those features made the decision independent of this edit. The retrieved evidence could still change. Four more questions passed when fewer irrelevant messages competed for the same retrieval slots.

This was a follow-up diagnostic with a rule-based reader. The playground uses the revised tree. The original results remain available for comparison.

[Inspect paired edits](results/stress/pairs.jsonl) · [Read the training protocol](docs/router.md) · [See the failure analysis](docs/technical-note.md)

## Try it

**Explore the recorded experiment without installing anything.** [Download the project ZIP](https://github.com/HZHANG086/MemRoute/archive/refs/heads/main.zip), extract it and open `results/report.html` in a browser. Select **Inspect 8 failures** to see where the original router answered correctly but missed the citation.

<details>
<summary>Preview the interactive report</summary>

[![Episode map and sortable comparison of 12 memory strategies](docs/overview.png)](results/report.html)

The HTML file contains the results and runs offline. GitHub's file viewer shows its source.

</details>

**Run the editable playground** with Python 3.12 and curl.

```sh
git clone https://github.com/HZHANG086/MemRoute.git
cd MemRoute
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m tools.fetch_models
python -m memroute.demo
```

Open [localhost on port 8765](http://127.0.0.1:8765/) and choose **Owner withdrawn**. Change the question to *As of day 10, who is the owner for project Rose Park?* The answer should switch from UNKNOWN to Dana and the citation from `e007` to `e001`.

The demo runs two small ONNX retrieval models locally and uses a controlled English grammar to read the records. No API key is needed. The [Qwen3 experiments](docs/llm.md) run separately.

## How it works

| Stage | Approach | Implementation |
|:--|:--|:--|
| Update memory | Replay corrections, withdrawals and late events using source priority and effective dates. | [Versioned archive](memroute/memory.py) |
| Choose a budget | Predict the reward for skipping, clarifying, retrieving three or five records, or reranking. Compare a regression tree with simulated LinUCB feedback. | [Routing policies](memroute/router.py) |
| Find evidence | Combine BM25 and MiniLM embeddings with FAISS and reciprocal rank fusion. Optionally rerank with a cross-encoder. | [Search](memroute/search.py) |
| Read and verify | Check the answer, clarification flag, exact citations and whether every cited record was visible. | [Reader](memroute/lab.py) · [Scoring](memroute/metrics.py) |

## Results beyond the synthetic reader

### Can reranking recover more evidence?

Each dataset contributes 60 stratified questions. The metric is mean turn-level **Recall@5**. LongMemEval-S uses the top 20 BM25 results as the candidate pool for neural methods.

| Dataset | BM25 | Dense | Hybrid RRF | Cross-encoder rerank |
|:--|--:|--:|--:|--:|
| LoCoMo | 37.76% | 35.33% | 37.75% | **40.25%** |
| LongMemEval-S | 71.14% | 74.42% | 71.56% | **76.22%** |

A [separate tree trained on LoCoMo](docs/public-routing.md) returned 3.73 turns per question across ten held-out conversations. Its recall fell to 36.08%. Fixed hybrid top-5 had the highest utility under the stated cost assumptions.

[Sampling and methodology](docs/benchmarks.md) · [Retrieval scores](results/public/scores.csv)

### What changes with a language model?

Two local 4-bit Qwen3 models answered the same **36 synthetic questions** under five evidence policies. Each cell counts correct answers with complete, visible citations.

| Reader | Full history | BM25 | Hybrid RRF | Fixed adaptive | Original tree |
|:--|--:|--:|--:|--:|--:|
| [Qwen3-0.6B](results/llm/qwen06/summary.json) | 1 | 10 | 6 | 12 | 15 |
| [Qwen3-4B](results/llm/qwen4/summary.json) | 16 | 17 | 17 | 28 | 31 |

For both models, the original tree's three extra passes over the fixed policy came entirely from missing-fact questions affected by the shortcut. The revised tree produced [identical prompts](results/stress/matched.json) to the fixed policy, so the corresponding results reuse the same generations.

The [judge audit](docs/judge.md) also checks how often swapping answer order changes the verdict. The reference labels are programmatic. These small experiments do not establish human agreement or production accuracy.

## Reproduce the experiments

After installing the dependencies above, run the following commands from the repository root.

```sh
# Offline smoke test using lexical retrieval
python -m memroute run --mode lexical --tokenizer regex_proxy --train 72 --dev 24 --test 24

# Train, select and evaluate the policies, then run ablations and stress tests
sh scripts/reproduce.sh

# Rebuild the combined dashboard from the archived results
python -m memroute report --root results --out runs/report.html

# Optional C++17 baseline and test suite
python -m membench.native build
python -m unittest discover -v
```

The main experiment uses 360 training, 96 development and 180 test episodes across 12 scenarios. New runs go under `runs/`. The neural run may fetch the tokenizer vocabulary once. Model weights and raw public datasets are downloaded separately.

[Search and caching](docs/search.md) · [Memory semantics](docs/memory.md) · [NLI conflict probe](docs/nli.md) · [C++ baseline](native/README.md) · [Python environment](docs/reference-environment.txt) · [MLX environment](docs/mlx-environment.txt)
