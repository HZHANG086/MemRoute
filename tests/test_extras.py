"""The extra-data validation tests run offline without DuckDB or source archives."""

import json
import tempfile
import unittest

from tools.smoke_extra import diagnose


class SmokeTests(unittest.TestCase):
    def test_export_excludes_text(self):
        row = {
            "context": "private context",
            "questions": ["q", "q2"],
            "answers": [["private answer"], ["another answer"]],
        }
        with tempfile.TemporaryDirectory() as tmp:
            stats = diagnose([row], "memoryagentbench", tmp)
        self.assertEqual(stats["prompts_checked"], 2)
        self.assertEqual(stats["bm25_candidate_list_checks"], 1)
        self.assertNotIn("private", json.dumps(stats))

    def test_heldout_responses(self):
        row = {
            "previous_dialogs": [{"dialog": [{"text": "prior"}]}],
            "dialog": [{"text": str(i)} for i in range(4)],
        }
        with tempfile.TemporaryDirectory() as tmp:
            stats = diagnose([row], "msc", tmp)
        self.assertEqual(stats["min_history_items"], 1)
        self.assertEqual(stats["max_history_items"], 3)
        self.assertEqual(stats["prompts_checked"], 2)

    def test_invalid_pair(self):
        with tempfile.TemporaryDirectory() as tmp:
            row = {"context": "context", "questions": ["q"], "answers": []}
            with self.assertRaises(ValueError):
                diagnose([row], "memoryagentbench", tmp)
