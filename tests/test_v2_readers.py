"""Checks on the crossed campaign design. No model or downloaded data required."""

import json
import unittest
from collections import Counter, defaultdict
from pathlib import Path

from v2.readers import REVISIONS, SEEDS, audit, by_day, cases, compare, summarize


class ReaderTests(unittest.TestCase):
    def setUp(self):
        self.data = list(cases(2))

    def test_release_cohort(self):
        records = list(cases())
        self.assertEqual(len(REVISIONS), 5)
        self.assertEqual(
            Counter(x["seed"] for x in records), Counter({s: 400 for s in SEEDS})
        )
        self.assertEqual(len({x["item"] for x in records}), 250)
        self.assertEqual(len({x["prompt"] for x in records}), 2000)
        self.assertEqual(records, list(cases()))

    def test_history_and_counterfactual(self):
        paired = defaultdict(dict)
        for row in self.data:
            first_line, tail = row["prompt"].split("\nLatest")
            lines = first_line.splitlines()[1:]
            self.assertEqual(len(lines), 3 if row["mode"] == "raw" else 1)
            named = [
                (int(parts[2]), parts[3])
                for parts in (line.split() for line in lines)
                if parts[0] == row["item"]
            ]
            self.assertEqual(max(named)[1], row["truth"])
            self.assertIn(f"{row['gold']}={row['truth']}", tail)
            paired[(row["item"], row["mode"], row["first"])][row["truth"]] = lines
        for pair in paired.values():
            self.assertEqual(set(pair), {"active", "paused"})
            self.assertEqual(
                sum(
                    a != b for a, b in zip(pair["active"], pair["paused"], strict=True)
                ),
                1,
            )

    def test_label_and_state_shortcuts(self):
        always_a = summarize(self.data, ["A"] * len(self.data))
        always_paused = summarize(
            self.data, ["A" if r["first"] == "paused" else "B" for r in self.data]
        )
        for mode in ("raw", "versioned"):
            self.assertEqual(always_a[mode]["accuracy"], 0.5)
            self.assertEqual(always_a[mode]["stable"], 0)
            self.assertEqual(always_paused[mode]["accuracy"], 0.5)
            self.assertEqual(always_paused[mode]["stable"], 1)
            self.assertEqual(always_paused[mode]["all_four"], 0)

    def test_incomplete_and_invalid(self):
        for bad in ("X" * len(self.data), [], ["A"]):
            with self.assertRaises(ValueError):
                summarize(self.data, bad)
        with self.assertRaises(ValueError):
            summarize(self.data[:-1], ["B"] * (len(self.data) - 1))
        invalid = summarize(self.data, "-" * len(self.data))
        for stats in invalid.values():
            self.assertEqual(stats["valid"], 0)
            self.assertEqual(stats["stable"], 0)
            self.assertEqual(stats["accuracy"], 0)

    def test_paired_effect_keeps_all_four_together(self):
        pred = [r["gold"] if r["mode"] == "versioned" else "A" for r in self.data]
        stats = compare(self.data, pred, draws=100)
        self.assertEqual(stats["accuracy"]["ci95"], [0.5, 0.5])
        self.assertEqual(stats["all_four"]["ci95"], [1.0, 1.0])
        self.assertEqual(stats["all_four"]["win"], 2 * len(SEEDS))

    def test_grammar_control(self):
        for row in cases():
            self.assertEqual(by_day(row["prompt"]), row["gold"])

    def test_archive_replay(self):
        folder = Path(__file__).resolve().parents[1] / "results/v2"
        actual = audit(folder)
        expected = json.loads(
            (folder / "reader-summary.json").read_text(encoding="utf-8")
        )
        self.assertEqual(actual, expected)
        self.assertEqual(actual["controls"]["max_day"]["raw"]["all_four"], 1)
        self.assertEqual(actual["prompts_per_model"] * len(actual["models"]), 10000)


if __name__ == "__main__":
    unittest.main()
