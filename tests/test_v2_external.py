"""Small synthetic fixtures for the conflict audit. No archive required."""

import json
import unittest

from memroute.search import bm25
from v2.external import POLICIES, FactSearch, Graph, evaluate, matches, summarize


class ConflictReaderTests(unittest.TestCase):
    def setUp(self):
        self.context = (
            "0. Sam is a citizen of Blue.\n"
            "1. Sam Reed is a citizen of Lime.\n"
            "2. The capital of Lime is Meadow.\n"
            "3. Sam Reed is a citizen of Coral.\n"
            "4. The capital of Coral is Riverton.\n"
            "5. Sam Reed was born in the city of Wake.\n"
            "6. Sam Reed is a citizen of Coral.\n"
            "7. An unsupported sentence.\n"
        )
        self.graph = Graph(self.context)

    def test_versioning_and_path_depth_are_independent(self):
        pred = self.graph.predict(
            "What is the capital of the country of citizenship of Sam Reed?"
        )
        self.assertEqual(
            pred,
            {
                "first_1": "Lime",
                "first_4": "Meadow",
                "latest_1": "Coral",
                "latest_4": "Riverton",
            },
        )
        self.assertEqual(
            self.graph.versions(),
            {"numbered_statements": 8, "parsed": 7, "conflicting_keys": 1},
        )
        self.assertEqual(
            self.graph.predict("Where was Sam Reed born?")["latest_4"], "Wake"
        )
        self.assertEqual(
            self.graph.predict("What is Sam's citizenship?")["latest_1"], "Blue"
        )

    def test_missing_subject_abstains_and_counts_as_wrong(self):
        missing = self.graph.predict("Who is the spouse of Dew?")
        self.assertTrue(all(value is None for value in missing.values()))
        self.assertFalse(matches(None, ["Dew"]))
        result = summarize([{**dict.fromkeys(POLICIES, False), "unanchored": True}])
        self.assertEqual(result["unanchored"], 1)
        self.assertEqual(result["methods"]["latest_4"]["em"], 0)

    def test_path_cannot_repeat_a_cue_or_exceed_four_edges(self):
        g = Graph(
            "\n".join(
                f"{i}. {x} is married to {y}."
                for i, (x, y) in enumerate(zip("ABCDE", "BCDEF", strict=True))
            )
        )
        self.assertEqual(g.predict("Spouse of A?")["latest_4"], "B")
        self.assertEqual(
            g.predict("Spouse of spouse of spouse of spouse of spouse of A?")[
                "latest_4"
            ],
            "E",
        )

    def test_no_partial_or_punctuation_credit(self):
        self.assertTrue(matches("Éléa    Jr.", ["Other", "e\u0301léA Jr."]))
        self.assertFalse(matches("José", ["José Jr."]))
        self.assertFalse(matches("Jr.", ["Jr"]))
        self.assertEqual(
            Graph("0. Sam's child is Reed Jr..").predict("Sam's child?")["first_1"],
            "Reed Jr.",
        )
        for bad in ([""], [], "a", [None]):
            with self.assertRaises(ValueError):
                matches("a", bad)

    def test_parser_rejects_missing_statements_and_empty_input(self):
        for malformed in ("", "1. Sam is a citizen of Blue.", "0. No relation."):
            with self.assertRaises(ValueError):
                Graph(malformed)

    def test_inverted_top20_matches_direct_bm25(self):
        documents = self.graph.statements + [f"Word {i}." for i in range(60)]
        index = FactSearch(documents)
        for question in [
            "Sam Sam Reed citizen?",
            "Capital of Coral?",
            "Word 2.",
            "???",
        ]:
            expected = [i for i, _ in bm25(question, documents)[:20]]
            self.assertEqual(index.rank(question), expected)
        with self.assertRaises(ValueError):
            FactSearch([])

    def test_shortlist_preserves_source_order_and_empty_reader(self):
        # A later update outranks the original on text match, so reordering
        # by relevance before taking the final value would reverse it.
        facts = [
            "Nova was born in the city of Long Lake.",
            "Nova was born in the city of York.",
        ]
        index = FactSearch(facts)
        self.assertEqual(index.rank("Where was Nova born?"), [1, 0])
        self.assertEqual(index.predict("Where was Nova born?"), "York")
        self.assertIsNone(FactSearch(["Unknown template."]).predict("Who?"))

    def test_grouping_and_development_exclusions(self):
        qs = ["Citizenship of Sam?", "Where was Sam Reed born?", "Citizenship of Kai?"]
        rows = [
            ("0. Sam is a citizen of Blue.", [qs[0]], [["Blue"]], "test_sh_a"),
            (
                "0. Sam is a citizen of Blue.",
                ["Citizenship of Dew?"],
                [["T"]],
                "test_mh_a",
            ),
            (self.context, qs, [["Blue"], ["Wake"], ["Lime"]], "test_sh_b"),
            (self.context, ["Is Sam a citizen?"], [["Blue"]], "test_mh_b"),
        ]
        report = evaluate(rows)
        self.assertEqual(report, evaluate(list(reversed(rows))))
        self.assertEqual(len(report["contexts"]), 2)
        cohorts = report["cohorts"]
        self.assertEqual(cohorts["transfer"]["questions"], 4)
        self.assertEqual(cohorts["transfer_excluding_dev_questions"]["questions"], 3)
        self.assertEqual(
            cohorts["transfer_excluding_dev_questions_and_linked_subjects"][
                "questions"
            ],
            2,
        )
        self.assertNotIn("Sam", json.dumps(report))
        self.assertNotIn("Wake", json.dumps(report))
        with self.assertRaises(ValueError):
            evaluate(rows[:2])
        with self.assertRaises(ValueError):
            evaluate(rows + [rows[-1]])
        rows[-1] = (self.context, ["Is Sam a citizen?"], [], "test_mh_b")
        with self.assertRaises(ValueError):
            evaluate(rows)


if __name__ == "__main__":
    unittest.main()
