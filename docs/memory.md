# Reading and updating memory from text

MemRoute's synthetic histories contain only record IDs and English utterances. One history illustrates how the pieces interact.

~~~json
{"id":"e002","text":"Day 13 · User: For project Amber Ridge, the owner is Milo."}
{"id":"e005","text":"Day 21 · User: For project Amber Ridge, the owner has been withdrawn."}
{"id":"e006","text":"Day 22 · Guest: For project Amber Ridge, the owner is Nora."}
~~~

On day 13 the owner is Milo, supported by e002. In the current view the withdrawal e005 still stands, so the answer is UNKNOWN with citation e005. A guest cannot reverse a user's decision. A question about an attribute that was never observed also produces UNKNOWN but has an empty citation list. A request with unclear project scope should prompt the caller for clarification.

## Replay policy

The archive is immutable. Each query reconstructs a snapshot through its requested date. A grammar extracts the project, attribute, value, effective day and source from each visible utterance. The project and field are never passed into the reader as prefilled keys. The operation log carries a record ID, operation and reason.

| Operation | Interpretation |
| --- | --- |
| ADD | First value for a project and attribute |
| UPDATE | A higher-priority claim supersedes the active version |
| DELETE | A withdrawal creates a retained tombstone |
| NOOP | Out-of-scope dates, unsupported text, lower authority, stale writes or duplicates |

For a given key, user statements outrank guest statements. The greatest eligible day wins within that authority level. Later arrivals break same-day ties. A duplicate leaves the first citation intact and advances the effective-date watermark. Residence and temporary travel use different attributes, so a business trip cannot overwrite a move. Travel records express the most recently reported destination and have no automatic expiry. Unparsed messages stay available for downstream retrieval.

The view retains active records for every project in original arrival order. It does not preselect the requested project or attribute. The deterministic reader separately applies the grammar to the evidence actually returned, plus current-turn context. When multiple fields are requested, it reports owner then venue separated by ` | `. A result can be factually correct while citing the wrong source.

## Corpus design

`generate(split, n, seed=42)` takes a total episode count. Each complete cycle contains all twelve scenarios in shuffled order. Every episode has 12–24 historical records plus at most one inline update. Synthetic project names overlap within histories, so a match on one word often finds the wrong project. The delayed event scenario places an older effective day at the end of the arrival stream.

| Group | Scenarios |
| --- | --- |
| Availability | recall, unknown, in_context, ambiguous |
| Change | correction, revoke, duplicate, out_of_order |
| Reasoning | historical, multi_fact, temporary, source_conflict |

Gold labels refer directly to the records authored for the scenario. The generator attaches IDs after chronological interleaving and never calls the reader to obtain answers. The train, dev and test vocabularies use disjoint project names and split-specific utterance and question templates. They share values, date framing, withdrawal logic, scenario design and an intentionally finite grammar. The reader supports all three sets of templates. Full-context replay is a consistency control, so its score measures whether that grammar covers these templates. This evaluation isolates evidence selection, temporal conflict handling and the cost of routing. Generalization to unrestricted human conversation requires separate evaluation.

## Minimal check

~~~python
from memroute.corpus import generate
from memroute.memory import consolidate, read

episode = next(e for e in generate("test", 12) if e["scenario"] == "revoke")
snapshot, operations = consolidate(episode["history"], episode["question"])
prediction = read(episode["question"], snapshot + episode["context"])
assert prediction == episode["gold"]
print(prediction)
~~~

Run `python -m unittest discover -s tests -p test_memory.py -v` for authority, tie-breaking, time travel, duplicate and scope tests.
