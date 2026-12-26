"""Offline checks for the controlled MSC reply identification experiment."""

import json
import random
import unittest
from collections import Counter
from statistics import mean

from v2.external_msc import (
    SIZE,
    Dialogue,
    evaluate,
    pools,
    prepare,
    queries,
    tie_scores,
)


def synthetic_rows():
    return [
        Dialogue(
            (f"private previous {i}", "red", "white", "yellow"),
            (f"question {i}", f"reply {i}", f"more {i}", f"followup {i}", "unpaired"),
        )
        for i in range(13)
    ]


class MSCProbeTests(unittest.TestCase):
    def test_balanced_distinct_donors_and_control(self):
        rows = synthetic_rows()
        counts = Counter()
        for source, choices, control in pools(rows, 1, random.Random(7)):
            self.assertEqual(len(set(choices)), SIZE)
            self.assertIn(source, choices)
            self.assertNotIn(control, choices)
            counts.update(choices)
        self.assertEqual(counts, Counter({i: SIZE for i in range(len(rows))}))

    def test_target_and_future_are_unavailable(self):
        rows = synthetic_rows()
        first = queries(rows[0], 1, rows[1].prior)
        altered = Dialogue(rows[0].prior, (rows[0].current[0], "secret", "later"))
        self.assertEqual(first, queries(altered, 1, rows[1].prior))
        self.assertEqual(first["session"], "question 0")
        self.assertEqual(
            queries(rows[0], 3, rows[1].prior)["session"], "question 0 reply 0 more 0"
        )
        self.assertNotIn("previous 0", first["session_other_top3"])
        self.assertIn("previous 0", first["session_top3"])

    def test_tie_expectations(self):
        self.assertEqual(tie_scores([3, 3, 1], 1), (0.5, 0.75))
        self.assertEqual(tie_scores([2, 1, 1], 2), (0, mean([1 / 2, 1 / 3])))
        self.assertEqual(tie_scores([1, 2, 0], 1), (1, 1))

    def test_duplicate_reply_or_context_rejected(self):
        rows = synthetic_rows()
        rows[1] = Dialogue(rows[1].prior, ("trigger", "REPLY 0!"))
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            list(pools(rows, 1, random.Random(1)))
        with self.assertRaisesRegex(ValueError, "Insufficient"):
            list(pools(rows[:5], 1, random.Random(1)))
        sample = {
            "metadata": {"initial_data_id": 1},
            "previous_dialogs": [{"dialog": [{"text": "older"}]}],
            "dialog": [{"text": "question"}, {"text": "reply"}],
        }
        with self.assertRaisesRegex(ValueError, "distinct"):
            prepare([sample, sample])

    def test_determinism_pair_boundaries_and_privacy(self):
        rows = synthetic_rows()
        rows[0] = Dialogue(rows[0].prior, rows[0].current[:2])
        data = evaluate(rows, seeds=(11, 37))
        self.assertEqual(data, evaluate(rows, seeds=(11, 37)))
        self.assertEqual(data["dialogues"], 13)
        self.assertEqual(data["distinct_paired_positions"], 25)
        self.assertEqual(data["unpaired_final_turns"], 12)
        self.assertEqual(data["dialogues_by_pair"], {1: 13, 2: 12})
        self.assertNotIn("private", json.dumps(data))
        self.assertNotIn("followup", json.dumps(data))
        self.assertNotEqual(*[r["candidate_plan_sha256"] for r in data["runs"]])
