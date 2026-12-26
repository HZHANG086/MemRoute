"""All labels in this test module are simulated fixtures."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

from memroute.judge import COLUMNS, SWAP
from v2 import review
from v2.review_ui import page


def sheet(path, cards):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(cards)
    return path


class ReviewProtocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel, cls.design = review.make_panel()
        cls.tables = review.judges()
        cls.private = {"nonce": "test-only", "fingerprint": cls.design["fingerprint"]}
        cls.packets = [list(review.tasks(cls.panel, "test-only", side)) for side in range(2)]

    def test_validate_full_panel(self):
        self.assertEqual(len(self.panel), 324)
        self.assertEqual(self.design["source_completions"], 360)
        self.assertEqual(self.design["invalid_excluded"], 32)
        self.assertEqual(self.design["unique_episodes"], 57)
        generated = [p for p in self.panel if p["panel"] == "generated"]
        keys = set()
        for pair in generated:
            a, b = sorted(review.signature(pair[s]) for s in ("a", "b"))
            self.assertNotEqual(a[0], b[0])
            keys.add((pair["episode"], a[0], b[0]))
        self.assertEqual(len(keys), 224)
        self.assertEqual(len(generated), 300)

    def test_replay_judges_and_archived_intervals(self):
        data = review.audit(self.design, self.tables)
        self.assertEqual(data["human_labels"], 0)
        self.assertEqual(data["judges"]["qwen4_strict"]["stable"], 0)
        self.assertEqual(data["judges"]["qwen4_first_line_exploratory"]["stable"], 15)
        self.assertEqual(data, review.load(review.ROOT / "v2/review.json"))

    def test_blind_and_opposite(self):
        left, right = [{uid: (swap, card) for uid, swap, card in packet} for packet in self.packets]
        self.assertEqual(left.keys(), right.keys())
        for uid, (swap, card) in left.items():
            self.assertNotEqual(swap, right[uid][0])
            self.assertNotEqual(card["item"], right[uid][1]["item"])
            self.assertEqual(card["A"], right[uid][1]["B"])
            self.assertEqual(card["B"], right[uid][1]["A"])
            self.assertEqual(card["label"], "")
            self.assertEqual(set(card), set(COLUMNS))
            for side in ("A", "B"):
                self.assertEqual(set(json.loads(card[side])), {"answer", "clarify", "cite", "seen"})

    def test_missing_or_altered_cards_and_wrong_side_fail(self):
        packet = self.packets[0][:3]
        cards = [dict(card, label="TIE") for _, _, card in packet]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "simulated.csv"
            for invalid in (cards[:-1], cards + [cards[0]], [dict(x, label="other") for x in cards],
                            [dict(x, A="{}") for x in cards], [dict(x, label="") for x in cards]):
                with self.assertRaises(ValueError):
                    review.labels(sheet(path, invalid), packet)
            with self.assertRaises(ValueError):
                review.labels(sheet(path, cards), self.packets[1][:3])
            with self.assertRaises(ValueError):
                review.export(Path(tmp) / "public", self.panel, self.design)

    def test_import_restores_canonical_labels_and_excludes_blanks(self):
        # Two generated and two control items exercise both paths using fixture labels.
        sub = self.panel[:2] + self.panel[-2:]
        fixtures = {pair["id"]: label for pair, label in zip(sub, ("A", "", "B", "TIE"))}
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for side in range(2):
                cards = []
                for uid, swapped, card in review.tasks(sub, "test-only", side):
                    value = fixtures[uid]
                    cards.append(dict(card, label=SWAP[value] if swapped and value else value))
                paths.append(sheet(Path(tmp) / str(side), cards[::-1]))
            data = review.compare(sub, self.design, self.tables, self.private, paths)
            self.assertEqual(data["overlap"], 3)
            self.assertEqual(data["generated"]["inter_rater"]["agreement"], 1)
            self.assertEqual(data["control"]["inter_rater"]["cohen_kappa"], 1)
            self.assertNotIn("human_vs_judge", data["generated"])
            self.assertEqual(
                data["control"]["human_vs_judge"]["qwen4_strict"]["consensus_vs_stable"]["n"],
                0,
            )
            with self.assertRaises(ValueError):
                review.compare(sub, self.design, self.tables, dict(self.private, fingerprint=""), paths)

    def test_cluster_resampling_does_not_split_episodes(self):
        one = review.estimate([("q1", "A", "A"), ("q1", "A", "B")])
        self.assertIsNone(one["agreement_ci95"])
        self.assertEqual(one["episodes"], 1)
        balanced = review.estimate(
            [("q1", "A", "A"), ("q1", "A", "B"), ("q2", "A", "B"), ("q2", "A", "A")],
            draws=100,
        )
        self.assertEqual(balanced["agreement_ci95"], [0.5, 0.5])

    def test_html_keeps_question_text_out_of_script_markup(self):
        html = page([{"question": "</script><script>injected</script>"}])
        self.assertEqual(html.count("</script>"), 1)
        self.assertIn("textContent", html)
        self.assertIn("default-src 'none'", html)
