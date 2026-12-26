# Model reader and pairwise judge

The reader and judge are separate experiments. The reader receives the selected records and question. The judge audits pairs of **deterministic** predictions with a reference answer. The automated agreement numbers do not involve human labels.

## Local run on Apple silicon

From the project root, use a separate environment to avoid potential tokenizer version conflicts with the retrieval stack.

~~~sh
python3.12 -m venv .mlx
.mlx/bin/python -m pip install 'mlx-lm==0.28.3' 'transformers==4.57.3' 'numpy==1.26.4'
.mlx/bin/python -m tools.fetch_llm Qwen3-0.6B-4bit
.mlx/bin/python -m memroute.lab \
  --model .cache/llms/Qwen3-0.6B-4bit \
  --traces results/reference/traces.jsonl --out runs/llm/qwen06 \
  --strategies bm25 adaptive router --per-scenario 1 --judge-pairs 12
~~~

The fetch script downloads pinned tokenizer files and SafeTensors weights. Local inference only loads a directory, using offline mode. For a larger model, fetch Qwen3-4B-4bit, change the model directory, and save to a separate output directory. Keep the input traces, method names and sample counts identical.

Local runs use greedy decoding with thinking disabled for Qwen3. The generation caps are 72 tokens for each answer and 10 for each judge decision. The tokenizer counts the formatted chat template and the model reports generated tokens. Latency includes prompt tokenization, local prefill and decoding, and output parsing. Model loading, upstream retrieval and scoring are excluded. Timings include the first inference. Use a fresh output directory for each run.

## Optional Chat Completions endpoint

A compatible server may host other models such as an 8B Qwen or Llama. Pass its served name and an explicit API root. For example, with a server already running on localhost, the following example runs two methods over the first episode of each of twelve scenarios.

~~~sh
python3 -m memroute.lab --base-url http://127.0.0.1:8000/v1 \
  --model local-model --out runs/llm/server \
  --strategies bm25 router --per-scenario 1 --judge-pairs 0
~~~

Remote services receive the prompts, including synthetic records and reference answers for judge calls. Hosted usage can cost money. The adapter requires HTTPS outside loopback. If set, MEMBENCH_API_KEY goes to the selected server. Clear that variable for a server requiring no key. The default 24-call cap applies only to the endpoint backend. Planned calls equal matched episodes × methods + twice the sampled judge pairs. Increase --max-requests explicitly when necessary. Temperature is zero, output limits follow server configuration, and counts use provider usage when available. Missing usage produces a null mean.

## Interpretation and artifacts

The first N trace IDs per scenario in file order are shared across methods. All traces must include every requested strategy. The reader sees its visible records in trace order. The prompt does not include the gold answer, scenario or retrieval method. Its only response is a JSON object with an answer string and an evidence list. CLARIFY indicates an underspecified question, and UNKNOWN represents missing information or a withdrawal. Only a withdrawal requires a supporting ID among the two UNKNOWN conditions.

- **predictions.jsonl** records raw model output, parsed predictions, visible evidence, labels, time and usage. Invalid output fails all accuracy checks.
- **summary.json** records sample size, input fingerprint, method-level exact answer accuracy, exact task success, invalid rate and reader latency. A multi-field answer must match as a whole. Strict success also requires exactly the correct citation set and that every cited record be visible. These are small, paired diagnostics. Compare only matching reader experiments, since deterministic scores can use a different unit of analysis.
- **pairs.json** and **pairs.jsonl** contain selected pairs. Sampling uses seed 42 across all deterministic methods in the input traces, independently of the reader subset. It aims to balance A wins, B wins and ties with at most one pair per episode. This intentional diagnostic sampling cannot estimate the natural frequency of ties or judge failures.
- **judge.json** includes two calls per pair, swapped outputs, coverage, position bias, parse failures and agreement. Disagreement following a swap leaves the consensus unresolved. Read consensus agreement together with coverage and all-pairs stable correctness. See the [annotation guide](judge.md) for blinded human labeling.

A twelve-episode run is a smoke test. The generation model and the judge may be the same checkpoint. No inference about production accuracy or independent human agreement follows from this sample.

## Reproduce the paired run in this repository

The saved experiment uses three examples from each scenario for a total of 36 matched questions per reader, five evidence policies and 24 diagnostic judge pairs. The small model is [Qwen3-0.6B, 4-bit MLX](https://huggingface.co/mlx-community/Qwen3-0.6B-4bit/tree/73e3e38d981303bc594367cd910ea6eb48349da8). The larger model is [Qwen3-4B, 4-bit MLX](https://huggingface.co/mlx-community/Qwen3-4B-4bit/tree/4dcb3d101c2a062e5c1d4bb173588c54ea6c4d25). The downloader checks assets against these revisions. Allow approximately 2.6 GB for the two model directories and extra temporary space during assembly.

~~~sh
python3.12 -m venv .mlx
.mlx/bin/python -m pip install -r requirements-mlx.txt
.mlx/bin/python -m tools.fetch_llm Qwen3-0.6B-4bit
.mlx/bin/python -m tools.fetch_llm Qwen3-4B-4bit
sh scripts/local_models.sh
~~~

To evaluate new traces, set TRACES to the new JSONL file. The dashboard verifies its SHA-256 against each model run. A regenerated benchmark has new timing values and consequently a different fingerprint. Pair it with newly evaluated models. The archived report always uses the original trace bytes.

The error audit gives evidence availability priority. If the required citation was absent, even a malformed response is first attributed to missing evidence. Among the remaining failures it checks formatting, then answer correctness, then citation errors. For this reason the number of invalid outputs in the raw summary can exceed the mutually exclusive format errors in the diagnostic table.
