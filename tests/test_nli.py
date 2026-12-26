"""Held-out conflict probe checks. No network access."""

import importlib.util
import json
import unittest
from collections import Counter
from pathlib import Path

from memroute.nli import LABELS, ConflictProbe, cases, metrics
from tools.fetch_nli import FILES, REVISION

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache" / "nli"
READY = all((CACHE / Path(f).name).exists() for f in FILES) and all(
    importlib.util.find_spec(m) is not None for m in ("numpy", "onnxruntime", "tokenizers")
)


class NliTests(unittest.TestCase):
    def test_balanced_unique_pairs(self):
        pairs = list(cases())
        self.assertEqual(len({(x["incoming"], x["belief"]) for x in pairs}), 36)
        self.assertEqual(Counter(x["expected"] for x in pairs), {label: 12 for label in LABELS})
        self.assertEqual(len({r["incoming"] for r in pairs}), 12)

    def test_zero_support_is_not_perfect_accuracy(self):
        score = metrics([dict(expected="neutral", predicted="contradiction")])
        self.assertEqual(score["accuracy"], 0)
        self.assertEqual(score["macro_f1"], 0)
        self.assertIsNone(score["per_label"]["neutral"]["precision"])
        self.assertIsNone(score["per_label"]["contradiction"]["recall"])
        with self.assertRaises(ValueError):
            metrics([])

    def test_trace_audit(self):
        directory = ROOT / "results" / "nli"
        saved = json.loads((directory / "summary.json").read_text(encoding="utf8"))
        rows = [
            json.loads(s) for s in (directory / "pairs.jsonl").read_text(encoding="utf8").splitlines()
        ]
        self.assertEqual(saved["revision"], REVISION)
        self.assertEqual(len(rows), len(list(cases())))
        for r, case in zip(rows, cases()):
            self.assertEqual({k: r[k] for k in case}, case)
            self.assertAlmostEqual(sum(r["probabilities"].values()), 1, places=5)
            self.assertEqual(r["predicted"], max(r["probabilities"], key=r["probabilities"].get))
            self.assertEqual(r["review_conflict"], r["predicted"] == "contradiction")
        for k, value in metrics(rows).items():
            self.assertEqual(value, saved[k])

    @unittest.skipUnless(READY, "Optional ONNX weights unavailable")
    def test_local_inference(self):
        probe = ConflictProbe(CACHE)
        result = probe.classify("The Falcon booking was canceled.", "The Falcon booking is active.")
        self.assertEqual(set(result["probabilities"]), set(LABELS))
        self.assertIn(result["predicted"], LABELS)
        self.assertAlmostEqual(sum(result["probabilities"].values()), 1, places=5)


if __name__ == "__main__":
    unittest.main()
