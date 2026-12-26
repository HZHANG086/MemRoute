# Public dialogue retrieval

[Saved aggregate scores](../results/public/scores.csv) · [Breakdown and cohort fingerprints](../results/public/summary.json)

These are retrieval diagnostics. Each trial asks which utterances support a question. There is no response generation or automatic answer judge in this experiment. The router trained on synthetic histories does not participate in these rankings.

## Reproduce the saved cohorts

From the repository root, with the project environment active, run

```sh
python tools/fetch_models.py
python tools/fetch_data.py
python -m memroute.public_eval --n 60 --seed 72 --lme-shortlist 20 --out runs/public
```

The data fetcher requires Python 3.11+ and curl. It verifies SHA-256 for the two upstream JSON files and puts about 280 MB of data in the ignored local directory `.cache/data`. Review each source's terms before downloading or using it. The repository includes only aggregate metrics. To run BM25 without neural weights, skip the first step and add `--lexical` to the last. Running without `--lme-shortlist` searches the full pool for all methods. This is a different, substantially more expensive LongMemEval experiment.

## Sampling and relevance

- [LoCoMo](https://github.com/snap-research/locomo) uses its ten-dialogue file. A turn is the speaker name and original utterance. The relevant items are exact dialogue IDs in each question's evidence list. We exclude 446 adversarial items and 13 items whose evidence is empty or not fully resolvable. Of 1,527 remaining questions, 15 from each of categories 1–4 enter the cohort. Search covers the full associated conversation for each question. This gives 34,979 candidate occurrences across 60 questions. Some questions share a conversation.
- [LongMemEval-S](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned) uses the cleaned full S archive with distractor sessions. The [upstream retrieval protocol](https://github.com/xiaowu0162/LongMemEval) excludes abstention items. We skip the 30 IDs ending in `_abs`, then draw ten questions from each of six types among the 470 remaining questions. A turn is a role and message. We score against the original boolean `has_answer` flags across all 29,421 candidate occurrences. Each question uses its own complete archive at the BM25 stage.
- Both samples use a deterministic per-group reservoir, shuffle each reservoir and draw in sorted round-robin order. Seed 72 and the input and sample hashes identify the cohorts. The group sizes are deliberately balanced. They do not follow the source category proportions.
- Ranking receives only the question and candidate strings. Session IDs, question type, answers, dates outside the message, reference IDs, evidence flags, conversation summaries and question metadata stay out of the ranker. Omitting explicit session times can disadvantage chronological questions.

## Ranking protocol

Each method sees the same underlying history. BM25 ranks the entire pool. On LoCoMo the neural methods also search the full dialogue. On LongMemEval-S only, the **saved run** uses a BM25 shortlist of 20 for all neural methods. Its mean evidence recall is 87.14%, so evidence outside that pool cannot be recovered. Metrics always use all gold turns as their denominator, including missed candidates.

1. Dense ranks the candidate pool using normalized MiniLM embeddings with FAISS.
2. Hybrid combines BM25 and dense rankings using reciprocal rank fusion. For a shortlist, BM25 statistics at this stage are recomputed within that pool.
3. Rerank reorders the first ten hybrid candidates using a cross-encoder. It can change the first relevant rank without bringing in new candidates.

The two 60-question cohorts include 101 and 107 relevant turn annotations respectively. Rerunning on a partly populated cache can slightly change quantized scores because batch membership affects dynamic quantization. See the [encoder notes](search.md#caching-and-repeatability) before comparing small differences.

The neural encoder limits the input to 256 wordpieces and the cross-encoder fits the question and turn into that budget. This matters for lengthy assistant messages. Unlike recall on an oracle subset, the saved scores include retrieval misses caused by distractors and initial pruning.

## Reading the numbers

For each question, Recall@k is the fraction of its unique relevant turn indices among the first k results. MRR@10 is the reciprocal of the first relevant rank up to 10, or zero. All@5 is one only when every required turn appears in the first five. Each metric is averaged over questions, so multi-evidence questions carry the same weight as single-evidence questions.

| Dataset | BM25 R@5 | Dense R@5 | Hybrid R@5 | Reranked R@5 | Reranked All@5 |
|---|---:|---:|---:|---:|---:|
| LoCoMo | 37.76% | 35.33% | 37.75% | 40.25% | 33.33% |
| LongMemEval-S, BM25 shortlist of 20 | 71.14% | 74.42% | 71.56% | 76.22% | 63.33% |

On LoCoMo, reranking improved MRR@10 from 0.300 (BM25) to 0.456. Only 20 of 60 questions had complete evidence in the reranked top five. The distinction matters when a correct answer requires multiple turns. The runs are small, stratified samples with different candidate budgets by dataset. They support within-cohort comparisons only and cannot be reported as full published benchmark scores or evidence of model or router performance.

## Optional local prompt adapters

`external_prompts` also reads local UTF-8 JSON arrays and JSON Lines. The [real-data smoke check](../results/public/adapters.json) verified the complete Conflict_Resolution split of MemoryAgentBench (8 contexts, 800 QA pairs) and the first 12 test dialogues from session 5 of [ParlAI MSC v0.1](https://parl.ai/projects/msc/) (72 next-response prompts). It validated reference alignment, history lengths and the candidate indices returned by BM25 for the first prompt of each source row. These 20 search probes establish interface compatibility only. No retrieval or QA score is assigned because the prompt adapters do not provide comparable gold turn labels.

To repeat the checks, install the optional Parquet reader and run the helper in the project environment. It downloads about 53 MB into the ignored local cache, verifies both SHA-256 values and emits aggregate counts only.

```sh
python -m pip install duckdb==1.3.2
python -m tools.smoke_extra --out runs/public/adapters.json
```

- For [MemoryAgentBench](https://huggingface.co/datasets/ai-hyz/MemoryAgentBench), export records with `context`, `questions`, and `answers` to JSON. Each question shares the same token-independent whitespace chunks of 120 words by default. The target preserves the original answer format.
- For [Multi-Session Chat](https://github.com/facebookresearch/ParlAI/tree/main/parlai/tasks/msc), supply ParlAI dialogue records with `previous_dialogs[*].dialog[*].text` and `dialog[*].text`. Each current-session utterance pair yields the first utterance as the prompt and the second as the reference response. History ends immediately before the prompt.

```python
from memroute.public_eval import external_prompts

for item in external_prompts("local/msc.jsonl", "msc"):
    history, query, reference = item["history"], item["question"], item["target"]
    # Send only history and query to a retrieval method. Keep reference for scoring.
```
