"""Black-box contracts for the text-only corpus and memory reader."""

import unittest
from collections import Counter
from copy import deepcopy
from math import isfinite

from memroute.corpus import generate
from memroute.memory import consolidate, features, read


class TextMemoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.splits = {s: generate(s, 48, seed=12) for s in ("train", "dev", "test")}

    def test_seeded_generation_and_disjoint_splits(self):
        ids = set()
        for split, cases in self.splits.items():
            self.assertEqual(generate(split, 48, seed=12), cases)
            self.assertNotEqual(generate(split, 48, seed=13), cases)
            self.assertEqual(len(cases), 48)
            counts = Counter(c["scenario"] for c in cases)
            self.assertGreaterEqual(len(counts), 8)
            self.assertLessEqual(max(counts.values()) - min(counts.values()), 1)
            for case in cases:
                self.assertNotIn(case["id"], ids)
                ids.add(case["id"])
        self.assertEqual(len(generate("test", 17)), 17)

    def test_invalid_generation_requests(self):
        self.assertEqual(generate("test", 0), [])
        for args in (("prod", 4), ("dev", -1), ("train", True), ("test", 5, 1.5)):
            with self.assertRaises((TypeError, ValueError)):
                generate(*args)

    def test_inputs_contain_only_text_and_record_ids(self):
        for cases in self.splits.values():
            for case in cases:
                self.assertIsInstance(case["question"], str)
                records = case["history"] + case["context"]
                ids = {r["id"] for r in records}
                self.assertEqual(len(ids), len(records))
                for record in records:
                    self.assertEqual(set(record), {"id", "text"})
                    self.assertTrue(record["text"].strip())
                gold = case["gold"]
                self.assertEqual(set(gold), {"answer", "evidence", "clarify"})
                self.assertTrue(set(gold["evidence"]) <= ids)
                self.assertEqual(gold["clarify"], gold["answer"] == "CLARIFY")
                if gold["answer"] not in ("UNKNOWN", "CLARIFY"):
                    self.assertTrue(gold["evidence"])
                row = features(case["question"], case["context"])
                self.assertTrue(row)
                self.assertTrue(all(isfinite(x) for x in row.values()))

    def test_replay_preserves_evidence_and_original_records(self):
        operations = set()
        for cases in self.splits.values():
            for case in cases:
                with self.subTest(episode=case["id"], scenario=case["scenario"]):
                    original = deepcopy(case)
                    history, question = case["history"], case["question"]
                    active, log = consolidate(history, question)
                    operations.update(item["op"] for item in log)
                    self.assertEqual(active, [r for r in history if r in active])
                    for visible in (history, active):
                        result = read(question, visible + case["context"])
                        self.assertEqual(result["answer"], case["gold"]["answer"])
                        self.assertEqual(result["clarify"], case["gold"]["clarify"])
                        self.assertCountEqual(result["evidence"], case["gold"]["evidence"])
                    self.assertEqual(case, original)
        self.assertEqual(operations, {"ADD", "UPDATE", "DELETE", "NOOP"})

    def test_no_access_to_hidden_answers(self):
        cases = self.splits["test"]
        for case in cases:
            if case["gold"]["answer"] not in ("UNKNOWN", "CLARIFY"):
                empty = read(case["question"], [])
                self.assertEqual(empty, {"answer": "UNKNOWN", "evidence": [], "clarify": False})

    def test_project_names_are_held_out(self):
        import re

        seen = set()
        for cases in self.splits.values():
            names = {
                m.group(1)
                for case in cases
                for record in case["history"]
                for m in re.finditer(r"\bproject ([A-Z][a-z]+ [A-Z][a-z]+)\b", record["text"])
            }
            self.assertTrue(names)
            self.assertFalse(names & seen)
            seen.update(names)


def turn(event_id, day, statement, source="User"):
    return {"id": event_id, "text": f"Day {day} · {source}: For project Amber Ridge, {statement}."}


class MemorySemanticsTests(unittest.TestCase):
    question = "Who is the owner of project Amber Ridge?"

    def check_view(self, history, expected, citation, question=None):
        query = question or self.question
        active, log = consolidate(history, query)
        for visible in (history, active):
            self.assertEqual(
                read(query, visible),
                {
                    "answer": expected,
                    "evidence": [citation] if citation else [],
                    "clarify": False,
                },
            )
        return [x["op"] for x in log]

    def test_authority_ties_and_delayed_arrival(self):
        history = [
            turn("e009", 13, "the owner is Milo"),
            turn("e004", 13, "the owner is Eva"),
            turn("e001", 12, "the owner is Rana"),
            turn("e011", 22, "the owner is Nora", source="Guest"),
        ]
        self.check_view(history, "Eva", "e004")
        self.check_view(
            history, "Rana", "e001", "As of day 12, who is the owner of project Amber Ridge?"
        )

    def test_duplicate_then_withdrawal(self):
        history = [
            turn("e001", 13, "the owner is Milo"),
            turn("e002", 19, "the owner is Milo"),
            turn("e003", 21, "the owner has been withdrawn"),
            turn("e004", 22, "the owner is Nora", source="Guest"),
        ]
        self.assertEqual(self.check_view(history, "UNKNOWN", "e003"), ["ADD", "NOOP", "DELETE", "NOOP"])
        self.check_view(
            history, "Milo", "e001", "As of day 20, who is the owner of project Amber Ridge?"
        )
        self.check_view(history[:1], "Milo", "e001")
        self.check_view([], "UNKNOWN", None)

    def test_duplicate_advances_watermark_without_changing_citation(self):
        history = [
            turn("e001", 1, "the owner is Eva"),
            turn("e002", 9, "the owner is Eva"),
            turn("e003", 4, "the owner is Kai"),
        ]
        self.check_view(history, "Eva", "e001")
        self.check_view(history, "Kai", "e003", "As of day 7, who is the owner of project Amber Ridge?")

    def test_features_and_reader_use_only_matching_inline_facts(self):
        exact = turn("e001", 9, "the owner is Luna")
        other = {"id": "e002", "text": "Day 10 · User: For project Amber Point, the owner is Leo."}
        historical = "As of day 8, who is the owner of project Amber Ridge?"
        self.assertEqual(features(self.question, [exact])["inline_coverage"], 1)
        self.assertEqual(features(self.question, [other])["inline_coverage"], 0)
        self.assertEqual(features(historical, [exact])["inline_coverage"], 0)
        self.check_view([exact, other], "Luna", "e001")
        self.check_view([other], "UNKNOWN", None)
        self.check_view([exact, other], "UNKNOWN", None, historical)

    def test_unrecognized_memory_survives_compaction(self):
        free_text = {"id": "e001", "text": "Sketch a route along the river."}
        active, log = consolidate([free_text], self.question)
        self.assertEqual(active, [free_text])
        self.assertEqual(log[0]["op"], "NOOP")

    def test_temporary_visit_does_not_override_residence(self):
        history = [
            turn("e001", 2, "I moved to Quito"),
            turn("e002", 3, "I am visiting Paris for a conference"),
        ]
        self.check_view(history, "Quito", "e001", "Where do I live for project Amber Ridge?")
        self.check_view(history, "Paris", "e002", "Which city am I visiting for project Amber Ridge?")

    def test_ambiguity_requires_clarification(self):
        self.assertEqual(
            read("Who is the owner?", []), {"answer": "CLARIFY", "evidence": [], "clarify": True}
        )


if __name__ == "__main__":
    unittest.main()
