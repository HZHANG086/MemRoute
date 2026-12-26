# What the router learns

A router has to spend computation before it knows what the agent will answer. MemRoute tests whether features available at that point predict the value of consulting more evidence.

## Inputs and training

All 636 episodes are independently authored by a seeded synthetic generator, with 360 training examples, 96 for development and 180 for testing. Each of the 12 scenarios appears equally often within a split. Project-name prefixes and surface templates vary by split. The same handcrafted reader can parse the language of all splits, so full-context accuracy is a grammar check. The router has no access to a gold answer, scenario tag or held-out reward.

The initial tree uses query cues, inline coverage, the archive length and counts of mentions, edits and guest messages for the named project. Counts are computed when building the archive. The revised tree in the stress study drops these four count features.

| Action | Behavior |
|---|---|
| skip | Use only the current context, returning UNKNOWN if it is empty |
| clarify | Request the missing project with the CLARIFY control output |
| top3 and top5 | Retrieve the requested number of records after consolidating versions |
| cross3 | Rerank the first ten hybrid candidates with a cross-encoder, then return three after weighting |

The main reader consumes selected records in arrival order. It compares authority, effective dates, corrections, duplicate claims and withdrawals. The separate generative experiment uses the same selected records as evidence for a model. For all actions, including skip and clarify, the model sees the question and the visible evidence. It must infer the response itself.

## Evidence scoring

The fixed adaptive strategy checks whether the query needs clarification or already has sufficient inline evidence. Otherwise it retrieves three records. The top-3, top-5 and cross-encoder actions use the same memory update and secondary scoring policy. This policy first ranks documents with the requested method and then ranks at most ten candidates by

~~~text
0.68 / (1 + 0.32 × zero-based rank)
  + 0.10 × exp(−|reference day − event day| / 25)
  + 0.12 × edit cue
  + 0.10 × user source
~~~

Edit cues recognize corrections, withdrawals, removals and moves. The reference day is the requested cutoff or latest active event day. The coefficients are fixed heuristics. The router learns the choice of action. No encoder or base language model is fine-tuned. The standard BM25, dense, RRF and cross-encoder baselines operate on raw histories at depth 3. The three ablations disable one component of fixed adaptive retrieval at a time. Removing versioning at retrieval still lets the common reader resolve conflicts among visible records.

## Objective and model selection

Training executes all five actions per episode. For a strict pass P, an unsupported non-abstaining answer H, input plus output tokens T, a search call S and cross-encoder use C, the training target is

~~~text
U = P − 0.25 H − 0.0004 T − 0.01 S − 0.035 C
~~~

The penalties are illustrative, fixed before scoring. S and C are cost proxies. Timing is measured separately. A multi-output regression tree predicts the five rewards. Candidate depths 2, 3, 4 and 6 have a minimum of five examples per leaf. Highest mean utility on development selects depth 4, preferring the shallower candidate on a tie. Each prediction takes the largest estimated reward.

The tree used only skip, clarify and top-3 on test. No training episode had top-5 or cross3 as its highest-utility action. This constrains what one can infer about budget adaptation. The separate disjoint LinUCB policy receives the chosen reward once per training row, with standardized features, a unit ridge term and exploration coefficient 0.45. Testing uses the frozen greedy policy. This is a simulated contextual bandit. There is no online traffic.

## Measurement

- Factual accuracy checks the entire answer string and clarification flag. Task success also requires the exact citation set and visibility of every cited record. An UNKNOWN due to withdrawal needs a citation.
- Evidence recall pools the required historical IDs across questions. Inline IDs are excluded. Its denominator in the main run is 150. Public retrieval instead reports the mean of per-question recall.
- Hallucination rate counts wrong or unsupported non-abstaining outputs among all non-abstaining outputs. A correct value with the wrong citation counts. Empty denominators produce null.
- Token counts for the rules experiment use cl100k_base on the shared prompt and serialized answer. Output from each actual Qwen run uses the corresponding model tokenizer. These numbers represent length, not a price.
- Per-episode warm time is the median of three runs from routing through reading, with randomized policy order. The 95th percentile uses nearest rank. It excludes loading, archive construction, precomputing model scores, token counting and grading. A [separate timing study](../results/reference/timing.json) compares empty and primed encoder caches across 24 questions with models loaded.
- The 95% interval for learned router minus fixed hybrid uses 2,000 paired bootstrap draws stratified by scenario. It describes variability under these templates. Cross-domain reliability needs separate validation.

## Why the live demo uses a different tree

The training generator often produced exactly three project mentions for an unknown fact. The first tree learned that fewer than four mentions justified skipping search. To test this shortcut, a separate seed (91) generated 120 cases. Removing up to two same-project messages about unrelated attributes left 110 editable pairs. A full-history replay checked that every original answer and citation set was still correct. No replacement information was added.

| Policy | Before | After | Changed action | Lost a previous pass |
|---|---:|---:|---:|---:|
| Original tree | 104/110 | 40/110 | 70 | 64 |
| Tree without archive counts | 104/110 | 108/110 | 0 | 0 |

The revised tree reuses the original training rewards and depth, with all four archive count features excluded. Removing unrelated documents can free up retrieval capacity and allow new successes. The experiment is a post hoc diagnostic. The original experiment and model comparisons keep their original tree. The [playground](demo.md) defaults to the revised tree. See [all paired decisions](../results/stress/pairs.jsonl).
