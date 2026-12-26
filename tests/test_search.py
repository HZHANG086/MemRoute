"""Offline checks. Neural integration tests activate once models are downloaded."""

import importlib.util
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from memroute.search import Search, bm25, fuse


class SparseTests(unittest.TestCase):
    def test_term_frequency_length_and_zero_overlap(self):
        docs = ["Cup", "cup cup", "tea", "cup tea cake pie bread"]
        self.assertEqual([i for i, _ in bm25("CUP", docs)], [1, 0, 3, 2])
        self.assertEqual(bm25("cup", []), [])
        self.assertEqual(bm25("?", ["", ""]), [(0, 0.0), (1, 0.0)])

    def test_rank_fusion(self):
        sparse = [(2, 8.0), (1, 3.0), (0, 0.0)]
        dense = [(1, 0.85), (0, 0.75), (2, 0.14)]
        result = fuse(sparse, dense)
        self.assertEqual([i for i, _ in result], [1, 2, 0])
        self.assertAlmostEqual(result[-1][1], 1 / 62)
        self.assertEqual(fuse([], []), [])

    def test_lexical_only(self):
        engine = Search(mode="lexical")
        self.assertEqual(engine.rank("a", [], "bm25", 3), [])
        self.assertEqual(engine.rank("a", ["a"], "bm25", 5), bm25("a", ["a"]))
        for method in ("dense", "hybrid", "rerank", "bad"):
            with self.assertRaises(ValueError):
                engine.rank("a", ["a"], method, 1)
        with self.assertRaises(ValueError):
            engine.rank("a", ["a"], "bm25", 0)


MODELS = Path(".cache/models")
NEURAL = all(
    (MODELS / name / file).exists()
    for name in ("dense", "rerank")
    for file in ("model.onnx", "tokenizer.json")
) and all(importlib.util.find_spec(d) for d in ("faiss", "tokenizers", "onnxruntime", "numpy"))


@unittest.skipUnless(NEURAL, "run tools/fetch_models.py with neural dependencies installed")
class NeuralTests(unittest.TestCase):
    query = "What is the capital of France?"
    docs = ["Lima is in Peru.", "Paris is the capital of France.", "The city of London is in the UK."]

    def test_real_neural_inference(self):
        engine = Search(persistent=False)
        engine.warm(self.docs)
        for method in ("dense", "hybrid", "rerank"):
            matches = engine.rank(self.query, self.docs, method, 3)
            self.assertEqual(matches[0][0], 1)
            self.assertEqual({i for i, _ in matches}, {0, 1, 2})
            self.assertTrue(all(math.isfinite(s) for _, s in matches))
        self.assertAlmostEqual(engine.rank(self.docs[0], self.docs, "dense", 1)[0][1], 1.0, places=5)

    def test_persistent_cache(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for name in ("dense", "rerank"):
                (root / name).symlink_to((MODELS / name).resolve(), target_is_directory=True)
            first = Search(cache_dir=root)
            expected = first.rank(self.query, self.docs, "rerank", 2)
            first.close()
            second = Search(cache_dir=root)
            try:
                with patch("memroute.search._Encoder.run", side_effect=AssertionError("cache miss")):
                    self.assertEqual(second.rank(self.query, self.docs, "rerank", 2), expected)
            finally:
                second.close()


if __name__ == "__main__":
    unittest.main()
