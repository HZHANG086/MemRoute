# When does a short list lose the answer?

[Results](../results/v2/external.json) · [Reader](../v2/external.py) · [Unit tests](../tests/test_v2_external.py) · [MSC reply identification](v2-external-msc.md)

Consider a fictional update. Sam Reed held citizenship in Lime, then in Coral. A later question asks for the capital of Sam Reed’s country. A lexical search for the name can find the citizenship update and still miss the separate statement about Coral’s capital. A two-step lookup can follow the updated value to a new subject.

We tested this distinction on all 800 questions in the [MemoryAgentBench](https://huggingface.co/datasets/ai-hyz/MemoryAgentBench) Conflict_Resolution split. The reader parses the benchmark’s controlled English into an ordered graph of facts. The outcome is **answer exact match** against the supplied references. No LLM or learned router participated. This task has no common gold turn annotations with the separate dialogue retrieval study.

| Available statements | Version per subject and relation | Maximum hops | Single / 400 | Multi / 400 | Overall / 800 |
|---|---|---:|---:|---:|---:|
| All | First | 1 | 124 | 0 | 124 |
| All | First | 4 | 124 | 0 | 124 |
| All | Latest | 1 | 387 | 0 | 387 |
| BM25 top 20 | Latest | 4 | 387 | 27 | 414 |
| All | Latest | 4 | 387 | 199 | 586 |

**The single-hop result hides the cost of pruning.** Using all statements and the same four-hop rule gave identical per-question correctness on the single-hop subset. On the multi-hop subset, the full graph won 172 times, tied 228 times and lost zero times against the shortlist. The shortlist comparison was added after inspecting the full-graph scores. It changes the available facts and the size of the graph. A different selected subject can also change an answer. This comparison cannot attribute every miss to an absent intermediate fact or establish a latency advantage.

The full-graph result is 73.25% overall, with 96.75% on single-hop and 49.75% on multi-hop questions. With the same hop limit, the latest-value rule won 469 cases and lost seven against first-value selection. A rule that treats the final numbered assertion as current may fail when observations arrive out of order.

## Contexts and overlap

The eight source rows contain **four distinct context strings**. Each context supplies two sets of 100 questions. The labels below follow the source file’s size names. Counts under “Parsed” refer to numbered statements accepted by the parser. “Conflicts” counts parsed subject-relation keys with more than one distinct normalized object.

| Context | Parsed / total | Conflicts | Single, full | Multi, full | Multi, top 20 |
|---|---:|---:|---:|---:|---:|
| 6k, development | 455 / 455 | 161 | 100 | 54 | 16 |
| 32k | 2,281 / 2,310 | 827 | 97 | 46 | 3 |
| 64k | 4,520 / 4,580 | 1,671 | 96 | 59 | 5 |
| 262k | 18,070 / 18,332 | 7,126 | 94 | 40 | 3 |

We based the grammar and cue vocabulary on the shortest context and its questions. We inspected file structure and a few example inputs in every row. No references enter parsing, linking, traversal or ranking. The three larger contexts serve as a descriptive transfer check. The latest-value four-hop rule matched 432 of their 600 answers. This is within a shared benchmark grammar and should not be interpreted as blind cross-domain validation.

The archive contains 760 unique normalized question strings. Removing transfer questions whose wording also appears in development leaves 411 matches out of 568. Additionally excluding questions whose linked starting entity occurs as a parsed development subject leaves 386 out of 536. Unlinked questions remain errors. Other entities, templates and underlying facts may still overlap. The JSON records both sensitivity checks separately. These subsets reuse trials, and four contexts give little support for population-level confidence intervals.

## Reader protocol

1. Parse numbered assertions into subject, relation and object. Keep all versions in file order. Keep the first or most recent object of each key at lookup. Skip unsupported assertion templates. Never recover missing objects from an answer list.
2. Link the longest contiguous subject token sequence in the question, preferring the rightmost occurrence on a tie. Mask its span when detecting relation cues. Nine questions lacked a full-graph subject and count as errors.
3. Explore outgoing relations in reverse question order. Each successive hop must match an earlier non-overlapping cue. Stop expanding if the path returns to a visited subject. Rank paths by the count of matched cues, then the earliest final cue and a fixed relation-name tie break. An uncued first step is a fallback. Every question receives every policy independent of its source label.
4. For the shortlist diagnostic, apply BM25 once to statement text without line numbers. Preserve source order within the chosen 20 statements. Rebuild the graph on these statements, then use the same four-hop reader. Indexing matches the repository’s BM25 tokenization, parameters and source-order tie break.
5. Compare answers to any supplied reference after Unicode NFC normalization, case folding and whitespace collapse. Keep punctuation. Report the number correct with every question in the denominator. All exports are aggregates.

## Reproduce

Use the project Python 3.12 environment from the repository root. Check the dataset terms before use. The existing downloader fetches the Parquet file only if absent and checks its SHA-256 before opening it. The eight synthetic tests need no network, source archive or DuckDB installation.

```sh
python -m unittest tests.test_v2_external -v
python -m pip install duckdb==1.3.2
python -m v2.external --out runs/external.json
cmp results/v2/external.json runs/external.json
```
