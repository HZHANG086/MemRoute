"""Deterministic calibration fixtures. No model or human evaluation in these tests."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

from memroute.judge import (
    agreement,
    cohen_kappa,
    compare_human,
    export_blind,
    parse_label,
    prompt,
    run_judge,
)


def pair(key="hidden-1", correct="A"):
    gold = dict(answer="UNKNOWN", clarify=False, evidence=["e5"])
    records = [dict(id="e5", text="The owner appointment was withdrawn.")]
    yes = dict(prediction=gold.copy(), success=True, visible=records, method="PRIVATE_A")
    no = dict(prediction=dict(gold, evidence=[]), success=False, visible=[], method="PRIVATE_B")
    return dict(
        id=key,
        question="Who is in charge?",
        gold=gold,
        a=yes if correct == "A" else no,
        b=yes if correct == "B" else no,
    )


class JudgeTests(unittest.TestCase):
    def test_kappa(self):
        self.assertAlmostEqual(cohen_kappa(["A", "A", "B", "B"], ["A", "B", "B", "B"]), 0.5)
        self.assertEqual(cohen_kappa(["A", "B"], ["B", "A"]), -1)
        self.assertEqual(cohen_kappa(["A", "B", "TIE"], ["A", "B", "TIE"]), 1)
        self.assertIsNone(cohen_kappa(["A"], ["A"]))
        self.assertIsNone(cohen_kappa([], []))
        with self.assertRaises(ValueError):
            agreement(["A"], [])
        with self.assertRaises(ValueError):
            agreement(["A"], ["?"])

    def test_label_parser(self):
        for invalid in ("", "B because ...", "not A", "A or B", None, "tie?"):
            self.assertIsNone(parse_label(invalid))
        self.assertEqual(parse_label("  tie.\n"), "TIE")

    def test_blind_prompt_and_swap(self):
        first, second = prompt(pair()), prompt(pair(), swapped=True)
        for word in ("PRIVATE_", "hidden-1", "success"):
            self.assertNotIn(word, first)
        self.assertIn("withdrawn", first)
        self.assertIn("e5", first)
        self.assertNotEqual(first, second)
        self.assertEqual(first.splitlines()[-3][2:], second.splitlines()[-2][2:])

    def test_correct_and_tie(self):
        responses = iter(("A", "B", "B", "A", "TIE", "TIE"))
        samples = [pair("id1"), pair("id2", "B"), pair("id3", "TIE")]
        result = run_judge(samples, lambda _: next(responses))
        self.assertEqual(result["n_calls"], 6)
        self.assertEqual(result["reference_agreement"], 1)
        self.assertEqual(result["cohen_kappa"], 1)
        self.assertEqual(result["swap_consistency"], 1)
        self.assertEqual(result["first_position_rate"], 0.5)
        self.assertEqual(result["all_pairs_stable_correct_rate"], 1)

    def test_position_and_parse_failures_are_not_ties(self):
        responses = iter(("A", "A", "A", "A or B", "B", "A"))
        result = run_judge([pair("a"), pair("b"), pair("c")], lambda _: next(responses))
        self.assertEqual(result["valid_pairs"], 2)
        self.assertEqual(result["coverage"], 1 / 3)
        self.assertEqual(result["swap_consistency"], 0.5)
        self.assertEqual(result["parse_failures"], 1)
        self.assertEqual(result["first_position_rate"], 0.75)
        self.assertEqual(result["by_order"]["forward"]["n"], 3)
        self.assertEqual(result["by_order"]["reverse_canonical"]["n"], 2)
        self.assertEqual(result["by_order"]["consensus"]["n"], 1)
        self.assertEqual(result["reference_agreement"], 0)
        self.assertEqual(result["all_pairs_stable_correct_rate"], 0)

    def test_empty_and_bad_inputs(self):
        self.assertIsNone(run_judge([], lambda _: "A")["coverage"])
        self.assertIsNone(run_judge([pair()], lambda _: "??")["cohen_kappa"])
        with self.assertRaises(ValueError):
            run_judge([pair(), pair()], lambda _: "A")
        with self.assertRaises(ValueError):
            run_judge([pair()], lambda _: "A", rubric="")
        conflict = pair()
        conflict["b"]["visible"] = [{"id": "e5", "text": "different"}]
        with self.assertRaises(ValueError):
            prompt(conflict)

    def test_annotation_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            sheet, key = Path(d) / "rater.csv", Path(d) / "key.json"
            pairs = [pair("hidden-1"), pair("hidden-2", "B"), pair("hidden-3", "TIE")]
            labels = iter(("A", "B", "B", "A", "TIE", "TIE"))
            results = run_judge(pairs, lambda _: next(labels))
            export_blind(pairs, sheet, key)
            with self.assertRaises(ValueError):
                export_blind(pairs, sheet, key)
            with self.assertRaises(ValueError):
                compare_human(results, sheet, key)
            cards = sheet.read_text()
            for word in ("PRIVATE_", "hidden-", "success", "digest"):
                self.assertNotIn(word, cards)
            with sheet.open() as f:
                rows = list(csv.DictReader(f))
            for row in rows:
                a, b = (json.loads(row[t])["cite"] for t in ("A", "B"))
                row["label"] = "TIE" if a == b else "A" if a else "B"

            def save(cards):
                with sheet.open("w", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=rows[0])
                    writer.writeheader()
                    writer.writerows(cards)

            save(rows[::-1])
            stats = compare_human(results, sheet, key)
            self.assertEqual(stats["human_vs_judge"]["consensus"]["cohen_kappa"], 1)
            self.assertEqual(stats["human_vs_reference"]["agreement"], 1)
            save(rows[:1])
            self.assertEqual(compare_human(results, sheet, key)["annotated"], 1)
            save(rows + rows[:1])
            with self.assertRaises(ValueError):
                compare_human(results, sheet, key)
            save(rows)
            results["rows"][0]["digest"] = "stale"
            with self.assertRaises(ValueError):
                compare_human(results, sheet, key)


if __name__ == "__main__":
    unittest.main()
