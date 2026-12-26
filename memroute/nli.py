"""Diagnostic for a learned NLI signal on conflicts between two memory statements."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from tools.fetch_nli import FILES, MODEL, REVISION

LABELS = ("entailment", "neutral", "contradiction")
# Each row contains a topic, incoming statement, entailed belief, independent
# belief and contradicted belief. All claims concern the same point in time.
# These evaluation-only examples are independent of the routing corpus.
ROWS = (
    (
        "withdrawal",
        "Nobody has been assigned to lead Atlas anymore.",
        "Atlas has no assigned leader.",
        "Atlas is launching next month.",
        "Ada is the assigned leader of Atlas.",
    ),
    (
        "withdrawal",
        "No venue is currently confirmed for the Solstice retreat.",
        "The location of the Solstice retreat remains unconfirmed.",
        "The Solstice retreat lasts a week.",
        "Sage Lodge is the confirmed retreat venue for Solstice.",
    ),
    (
        "withdrawal",
        "The Falcon room reservation has been cancelled.",
        "The booking for Falcon is no longer active.",
        "Falcon has a large window.",
        "The Falcon room reservation is still active.",
    ),
    (
        "authority",
        "Dara is the sole director of the Zephyr team.",
        "Dara directs Zephyr.",
        "Jules handles the finances for Zephyr.",
        "Jules is the only director of Zephyr.",
    ),
    (
        "authority",
        "Only Rowan can approve the Kestrel invoice.",
        "Rowan is authorized to approve the Kestrel invoice.",
        "Rowan prepared the invoice.",
        "Avery can approve the Kestrel invoice.",
    ),
    (
        "authority",
        "The sole organizer of the Lantern event is Mae.",
        "Mae is organizing Lantern.",
        "Mae will attend a rehearsal tomorrow.",
        "Mae is not an organizer of the Lantern event.",
    ),
    (
        "travel",
        "I am on a short business trip to Warsaw.",
        "I am visiting Warsaw for work.",
        "I live in Bergen.",
        "I am not currently on a business trip.",
    ),
    (
        "travel",
        "I am temporarily in Tunis for a conference.",
        "I am visiting Tunis.",
        "My permanent residence is in Accra.",
        "I am not in Tunis.",
    ),
    (
        "travel",
        "I have only one permanent home, in Vienna.",
        "I live in Vienna.",
        "I am visiting Brussels this week.",
        "My only permanent home is in Helsinki.",
    ),
    (
        "revision",
        "The sole location for the Terra seminar is Orchid Hall.",
        "Terra takes place in Orchid Hall.",
        "The seminar begins at noon.",
        "Terra is being held exclusively in Pearl Hall.",
    ),
    (
        "revision",
        "The one departure time for the ferry today is 9 am.",
        "The ferry departs at nine this morning.",
        "The ferry has a cafe.",
        "Today's ferry departs only at 1 pm.",
    ),
    (
        "revision",
        "The final guest count for the gala is exactly twenty.",
        "Twenty guests are on the final list for the gala.",
        "The gala will be held outside.",
        "The final guest count is over thirty.",
    ),
)


def cases():
    for idx, (topic, premise, *claims) in enumerate(ROWS):
        for label, belief in zip(LABELS, claims, strict=True):
            yield {
                "topic": topic,
                "group": idx,
                "incoming": premise,
                "belief": belief,
                "expected": label,
            }


class ConflictProbe:
    """Read-only relation estimates. No learned decision can mutate stored facts."""

    def __init__(self, directory=Path(".cache/nli")):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        root = Path(directory)
        for name, checksum in FILES.items():
            path = root / Path(name).name
            if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
                raise ValueError("Missing or stale NLI assets. Run python tools/fetch_nli.py")
        config = json.loads((root / "config.json").read_text(encoding="utf8"))
        self.labels = [config["id2label"][str(i)].lower() for i in range(3)]
        if set(self.labels) != set(LABELS):
            raise ValueError("NLI labels are inconsistent with the rubric")
        self.tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=256)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(
            str(root / "model_quantized.onnx"), options, providers=["CPUExecutionProvider"]
        )

    def classify(self, incoming, belief):
        """Does the incoming statement support, contradict or leave open the old belief?"""
        import numpy as np

        pair = self.tokenizer.encode(incoming, belief)
        values = {
            "input_ids": pair.ids,
            "attention_mask": pair.attention_mask,
            "token_type_ids": pair.type_ids,
        }
        inputs = {
            x.name: np.asarray([values[x.name]], dtype=np.int64) for x in self.session.get_inputs()
        }
        logits = self.session.run(None, inputs)[0][0]
        if logits.shape != (3,) or not np.isfinite(logits).all():
            raise ValueError("Unexpected NLI logits")
        weights = np.exp(logits - logits.max())
        probs = dict(zip(self.labels, (weights / weights.sum()).tolist()))
        label = max(probs, key=probs.get)
        return {"predicted": label, "probabilities": probs, "review_conflict": label == "contradiction"}


def metrics(rows):
    if not rows:
        raise ValueError("No NLI pairs")
    counts = Counter((r["expected"], r["predicted"]) for r in rows)
    cm = {g: {p: counts[g, p] for p in LABELS} for g in LABELS}
    rates = {}
    for g in LABELS:
        hit = counts[g, g]
        gold = sum(cm[g].values())
        guessed = sum(cm[p][g] for p in LABELS)
        rates[g] = {
            "n": gold,
            "precision": hit / guessed if guessed else None,
            "recall": hit / gold if gold else None,
            "f1": 2 * hit / (gold + guessed) if gold + guessed else 0.0,
        }
    return {
        "n": len(rows),
        "accuracy": sum(cm[g][g] for g in LABELS) / len(rows),
        "macro_f1": sum(r["f1"] for r in rates.values()) / len(LABELS),
        "per_label": rates,
        "confusion": cm,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/nli"))
    parser.add_argument("--out", type=Path, default=Path("runs/nli"))
    args = parser.parse_args()
    model = ConflictProbe(args.cache_dir)
    rows = [{**r, **model.classify(r["incoming"], r["belief"])} for r in cases()]
    result = {
        "model": MODEL,
        "revision": REVISION,
        "groups": len(ROWS),
        "authority": "advisory_only",
        **metrics(rows),
        "topics": {
            t: metrics([r for r in rows if r["topic"] == t]) for t in sorted({r["topic"] for r in rows})
        },
    }
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    (args.out / "pairs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf8")
    print(json.dumps(metrics(rows), indent=2))


if __name__ == "__main__":
    main()
