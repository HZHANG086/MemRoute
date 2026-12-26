import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from memroute.public_eval import (
    Case,
    evaluate,
    external_prompts,
    locomo,
    longmemeval,
    quality,
    read_rows,
    sample,
)


class PublicTests(unittest.TestCase):
    def test_locomo_exclusions(self):
        excluded = Counter()
        turns = [{"speaker": "A", "dia_id": "D1:1", "text": "Hello!"}]
        row = {
            "conversation": {"session_1": turns, "session_1_date_time": "2024"},
            "qa": [
                {"question": "q", "evidence": [e], "category": c}
                for e, c in [("D1:1", 1), ("D1:1", 5), ("missing", 2)]
            ],
        }
        cases = list(locomo([row], excluded))
        self.assertEqual(len(cases), 1)
        self.assertEqual(cases[0].texts, ("A: Hello!",))
        self.assertEqual(cases[0].relevant, {0})
        self.assertEqual(excluded, {"adversarial": 1, "unresolved_or_empty": 1})

    def test_longmemeval_excludes_abstention_and_hides_labels(self):
        excluded = Counter()
        row = {
            "question_id": "q1",
            "question_type": "x",
            "question": "When?",
            "answer": "secret gold",
            "answer_session_ids": ["private annotation"],
            "haystack_sessions": [
                [{"role": "user", "content": "yesterday", "has_answer": True}],
                [{"role": "assistant", "content": "ok"}],
            ],
        }
        cases = list(longmemeval([row, dict(row, question_id="q1_abs")], excluded))
        self.assertEqual(len(cases), 1)
        self.assertEqual(excluded["abstention"], 1)
        self.assertEqual(cases[0].texts, ("user: yesterday", "assistant: ok"))
        self.assertEqual(cases[0].query, "When?")
        self.assertEqual(cases[0].relevant, {0})

    def test_sampling(self):
        cases = [Case(str(i), str(i % 3), "q", ("d",), frozenset({0})) for i in range(48)]
        chosen, _ = sample(iter(cases), 12, 8)
        self.assertEqual(Counter(c.group for c in chosen), {"0": 4, "1": 4, "2": 4})
        self.assertEqual(chosen, sample(iter(cases), 12, 8)[0])
        self.assertEqual(len(set(c.uid for c in chosen)), 12)
        with self.assertRaises(ValueError):
            sample(iter(cases), 49, 8)

    def test_shortlist_does_not_shrink_denominator(self):
        class SearchFixture:
            @staticmethod
            def rank(question, texts, method, k):
                return [(i, 1.0) for i in range(min(k, len(texts)))]

        case = Case("test", "test", "x", tuple(map(str, range(14))), frozenset([0, 13]))
        stats = evaluate(SearchFixture(), [case], ["bm25", "dense"], 10)
        self.assertEqual(stats["shortlist_recall"], 0.5)
        self.assertEqual(stats["methods"]["dense"]["recall_at_5"], 0.5)
        self.assertEqual(stats["methods"]["bm25"]["all_at_5"], 0)

    def test_metrics(self):
        stats = quality({2, 3}, [1, 2, 3])
        self.assertEqual(stats["mrr_at_10"], 0.5)
        self.assertEqual(stats["recall_at_1"], 0)
        self.assertEqual(stats["all_at_5"], 1)
        with self.assertRaises(ValueError):
            quality({1}, [1, 1])

    def test_file_adapters(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tiny.json"
            mab = {"context": "A B C", "questions": ["q"], "answers": [["x"]]}
            path.write_text(json.dumps([mab]))
            self.assertEqual(
                next(external_prompts(path, "memoryagentbench", 2)),
                {"history": ("A B", "C"), "question": "q", "target": ["x"]},
            )
            msc = {
                "previous_dialogs": [{"dialog": [{"text": "before"}]}],
                "dialog": [{"text": str(i)} for i in range(4)],
            }
            path.write_text(json.dumps(msc) + "\n")
            self.assertEqual(
                list(external_prompts(path, "msc"))[1],
                {"history": ("before", "0", "1"), "question": "2", "target": "3"},
            )
            path.write_text(json.dumps([{"value": "a" * (2**20 + 5)}, mab]))
            self.assertEqual(list(read_rows(path))[1], mab)
