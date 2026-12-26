# Can a contradiction detector decide which memories to replace?

[Experiment summary](../results/nli/summary.json) · [All pair-level predictions](../results/nli/pairs.jsonl) · [Source](../memroute/nli.py)

A short business trip to Warsaw is compatible with living in Bergen. The classifier called those statements contradictory. This is why a positive contradiction flag triggers a review suggestion only. The diagnostic never changes a stored fact, its priority or its timestamp.

## Run locally

With the neural retrieval environment active, run

~~~sh
python tools/fetch_nli.py
python -m memroute.nli --out runs/nli
python -m unittest tests.test_nli -v
~~~

The downloader retrieves a 27 MB quantized ONNX graph, its tokenizer and configuration from [a pinned MobileBERT MNLI conversion](https://huggingface.co/Xenova/mobilebert-uncased-mnli/tree/8b0ea66ab7b190bba77418ba03b67d69cfc9a1ee). SHA-256 checks cover all three assets. Inference runs locally with ONNX Runtime on CPU. The model's configuration defines the class order. Each pair is encoded independently, with a combined limit of 256 wordpieces.

~~~python
from memroute.nli import ConflictProbe

model = ConflictProbe()
signal = model.classify(incoming="I am on a short business trip to Warsaw.",
                        belief="I live in Bergen.")
print(signal["predicted"], signal["review_conflict"])
~~~

The incoming message is the premise. The earlier belief is the hypothesis. A prediction of entailment suggests that the belief still holds. A neutral prediction leaves the belief unresolved. Contradiction suggests checking the entity, date, source authority and scope before updating anything. The scores are softmax outputs without probability calibration.

## Evaluation

Twelve hand-authored English premise groups cover withdrawals, sole authority, travel and revised details. Each has one entailed, one independent and one contradicted belief. These evaluation-only examples are separate from the synthetic routing splits. The classifier sees just the two sentences. It receives no topic or class label.

| Expected ∖ predicted | Entailment | Neutral | Contradiction |
|---|---:|---:|---:|
| Entailment | 12 | 0 | 0 |
| Neutral | 0 | 7 | 5 |
| Contradiction | 0 | 0 | 12 |

The reference run classified 31 of 36 pairs correctly (86.11% accuracy, 85.48% macro F1). It found all 12 contradictions and raised five false alarms, so only 12 of 17 alerts were correct. All three neutral travel pairs triggered false alarms. The other two errors involved independent details of a project or retreat after a withdrawal.

These small, correlated examples measure sentence relations. A model can correctly identify a conflict while having no basis for deciding which source to trust. The probe has no training on user histories, no external validation and no authority over memory writes. Its accuracy should be kept separate from the end-to-end task score and the public retrieval metrics.
