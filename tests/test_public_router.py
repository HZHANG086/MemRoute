"""No raw public records or model files required for these checks."""

import json
import unittest
from pathlib import Path

from memroute.public_eval import Case
from memroute.public_router import ACTIONS, choose, rewards


class Fixed:
    def rank(self, query, texts, method, k):
        return [(i, 0.0) for i in range(8)]


class PublicRouteTests(unittest.TestCase):
    def test_budget(self):
        c = Case("0/0", "g", "When?", tuple("abcdefgh"), frozenset([0, 4]))
        scores = rewards(Fixed(), c)
        self.assertEqual(scores["bm25_3"]["recall"], 0.5)
        self.assertEqual(scores["hybrid_3"]["all_evidence"], 0)
        self.assertEqual(scores["hybrid_5"]["all_evidence"], 1)
        self.assertAlmostEqual(scores["rerank_5"]["utility"], 0.9)

    def test_other_dialogue_only(self):
        cases = [Case(f"{i // 10}/{i}", "g", "Day?", ("one",), frozenset([0])) for i in range(20)]

        def fake(preferred):
            return {k: {"utility": float(k == preferred)} for k in ACTIONS}

        picks, sizes = choose(cases, [fake("bm25_3")] * 10 + [fake("hybrid_3")] * 10)
        self.assertEqual(sizes, [10, 10])
        self.assertEqual(picks, ["hybrid_3"] * 10 + ["bm25_3"] * 10)

    def test_saved_cohort(self):
        root = Path(__file__).resolve().parents[1] / "results/public"
        study = json.loads((root / "route.json").read_text())
        source = json.loads((root / "summary.json").read_text())["datasets"]["locomo"]
        self.assertEqual(source["sample_sha256"], study["sample_sha256"])
        self.assertEqual(source["n"], sum(study["fold_sizes"]))
        self.assertEqual(source["n"], sum(study["action_counts"].values()))
        for key, (method, k, _) in ACTIONS.items():
            self.assertAlmostEqual(
                source["methods"][method][f"recall_at_{k}"], study["methods"][key]["recall"]
            )
