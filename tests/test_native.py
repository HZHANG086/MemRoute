import unittest

from membench.dataset import generate
from membench.native import NativeRanker, available
from membench.retrieval import POLICIES, Memory


@unittest.skipUnless(available(), "optional kernel requires python3 -m membench.native build")
class NativeTest(unittest.TestCase):
    def test_full_corpus(self):
        for episode in generate():
            reference = Memory(episode["history"])
            native = Memory(episode["history"], backend="cpp")
            self.assertIsInstance(native.index.native, NativeRanker)
            for policy in POLICIES:
                for k in (1, 2, 3, 5):
                    args = policy, episode["query"], episode["context"], k
                    self.assertEqual(
                        native.retrieve(*args), reference.retrieve(*args), (episode["id"], policy, k)
                    )

    def test_filters_ties_and_unknown_terms(self):
        vs = [{"a": 1.0}, {"b": 1.0}, {"a": 1.0}, {}]
        ranker = NativeRanker(vs)
        vs[0].clear()  # Original Python dictionaries no longer affect packed rows.
        self.assertEqual(ranker.top({"a": 1.0}, iter([1, 2, 0]), 2), [2, 0])
        self.assertEqual(ranker.top({"a": 1.0}, [3, 0, 1], 8), [0, 3, 1])
        self.assertEqual(ranker.top({"unknown": 1.0}, range(4), 2), [3, 2])
        self.assertEqual(ranker.top({}, [], 1), [])
        self.assertEqual(NativeRanker([]).top({}, [], 2), [])
        self.assertEqual(NativeRanker([{}, {}]).top({}, range(2), 2), [1, 0])

    def test_invalid_indices_and_k(self):
        ranker = NativeRanker([{}])
        for invalid in (-1, 1, 2**100):
            with self.assertRaises(IndexError):
                ranker.top({}, [invalid], 1)
        with self.assertRaises(ValueError):
            ranker.top({}, [0], 0)


if __name__ == "__main__":
    unittest.main()
