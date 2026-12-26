# Pairwise evidence audit

The judge compares two answers to the same question and reference. It sees each candidate's answer, clarification flag, citations and visible record IDs, with a shared record dictionary. Method names, episode labels and task success flags stay hidden. Records are synthetic and may describe fictional people.

## Protocol

The default rubric requires a correct answer, a correct clarification decision and an exact citation set whose records the candidate actually saw. A withdrawn fact requires its withdrawal record even if the answer is UNKNOWN. Pick the only candidate that passes. Use TIE when both pass or both fail.

Each pair gets two independently prompted completions with A and B exchanged. The callback should start a fresh conversation each time. It must return a bare A, B or TIE. Case, surrounding whitespace and a final period are ignored. Any other output is a parse failure. Exceptions from inference propagate to the caller.

~~~python
import json
from pathlib import Path
from memroute.judge import run_judge

# Supply a local inference function complete(prompt: str) -> str.
pairs = json.loads(Path("pairs.json").read_text())
results = run_judge(pairs, complete)
Path("judge.json").write_text(json.dumps(results, indent=2))
~~~

The optional `rubric` keyword can change the instruction text. The automated comparison target always derives from strict candidate success flags. If a new rubric changes the goal, interpret disagreement with this target accordingly. One pair requires two completions. This module has no provider client and does not transmit data.

## Reading results

| Field | Meaning |
|---|---|
| n_pairs, n_calls, parse_failures | Pair count, completion count and number of invalid replies |
| valid_pairs | Both replies parsed |
| swap_consistency | Share of valid pairs that choose the same underlying answer, including two ties |
| first_position_rate | Share of decisive choices picking displayed A, across complete pairs and both orders. Always selecting the first option gives 1.0. |
| coverage | Stable pairs divided by all pairs |
| reference_agreement, cohen_kappa | Agreement and unweighted Cohen's κ against deterministic success preferences on stable pairs only |
| all_pairs_stable_correct_rate | Fraction of all pairs with an order-stable, correct decision. Failed parses and disagreements receive zero credit. |
| by_order | Per-order and consensus sample sizes, agreement, κ and confusion counts. Rows are reference labels. Columns are canonical judge labels. |

A swap disagreement is unresolved, never a tie. The reverse preference is mapped back to the original candidate IDs before scoring. κ uses the observed marginal label frequencies and is null for zero comparisons or perfect expected agreement. Report coverage and the number of observations beside agreement. An apparently perfect score on a handful of stable pairs may be uninformative. Temperature, decoding variation and prompt order can all affect consistency. A self-judge may favor a model's own outputs.

## Blinded human review

The following is a workflow for collecting independent human labels. Automated results and unit-test fixtures contain no human judgments.

~~~sh
python -m memroute.judge export pairs.json --sheet cards.csv --key private.json --seed 42
python -m memroute.judge compare judge.json --sheet cards.csv --key private.json
~~~

Use an existing writable directory for the CSV and key. Export accepts a JSON array or one pair per line in JSONL. It refuses to overwrite either destination. Keep the private mapping file with the evaluator and share only the CSV and rubric with a reviewer. The seed controls randomized row order and candidate placement for reproducibility. Use a different seed and filenames for each independent reviewer.

The reviewer fills only the label column, using A, B or TIE according to the displayed order. Leave unreviewed rows blank. The comparison command expects the original JSON returned by run_judge. It reverses hidden swaps, verifies the card contents and compares actual annotations against the judge and the deterministic reference. The output reports the number of reviewed items. Only after collecting those labels can the result be described as human agreement.
