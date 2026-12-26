"""Regression checks for exact merchant-scoped retrieval at a historical cutoff."""
from array import array
import os
from pathlib import Path
import shutil
import tempfile
import unittest

from v2 import index_scale as bench


class IndexTest(unittest.TestCase):
    def setUp(self):
        # Two tied events, a different merchant, a lower hit and a future event.
        self.events = array("I", [
            0, 10, 25, 1, 3, 7,
            1, 10, 25, 1, 3, 7,
            0, 10, 25, 1, 3, 7,
            0, 20, 25, 1, 3, 7,
            0, 10, 25, 1, 3, 7,
        ])
        self.idx = bench.python_index(self.events)

    def test_as_of_and_tie(self):
        query = (0, 4, 10, 25, 1, 3, 7)
        self.assertEqual(bench.lookup(self.idx, query, 5), [(19, 2), (19, 0), (11, 3)])
        self.assertEqual(bench.lookup(self.idx, query, 1), [(19, 2)])
        self.assertEqual(bench.lookup(self.idx, (0, 0, *query[2:]), 1), [])
        self.assertEqual(bench.lookup(self.idx, (1, 5, *query[2:]), 5), [(19, 1)])

    def test_omitted_fields_and_miss(self):
        for term in (0, 2049):
            self.assertEqual(bench.lookup(self.idx, (0, 5, term, 0, 0, 0, 0), 5), [])
        self.assertEqual(bench.lookup(self.idx, (0, 5, 10, 0, 0, 0, 0), 5),
                         [(8, 4), (8, 2), (8, 0)])

    def test_python_versus_brute_force(self):
        for seed in (2, 71, 100):
            events, queries = bench.workload(350, 100, seed)
            index = bench.python_index(events)
            for query in queries:
                for k in (1, 3, 12):
                    self.assertEqual(bench.lookup(index, query, k), bench.exhaustive(events, query, k))

    def test_nearest_rank_and_rate(self):
        stats = bench.latency([1000 * t for t in range(100, 0, -1)])
        self.assertEqual([stats[f"p{q}_us"] for q in (50, 95, 99)], [50., 95., 99.])
        self.assertEqual(stats["qps"], 19802.0)

    @unittest.skipUnless(os.name == "posix" and shutil.which(os.environ.get("CXX", "c++")),
                         "needs a C++17 compiler and POSIX resource reporting")
    def test_cpp_postings_and_scoped_scan(self):
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "bench"
            fixture = Path(tmp) / "events"
            bench.compile_index(binary)
            queries = [(0, cutoff, item, 25, 1, 3, 7) for cutoff in range(6)
                       for item in (10, 0, 20)]
            queries += [(0, 5, 0, 0, 0, 0, 0), (1, 5, 2049, 0, 0, 0, 0)]
            bench.measure(self.events, queries, 0, 1, binary, fixture)
            events, queries = bench.workload(1024, 130, seed=9)
            for k in (1, 5, 32):
                result = bench.measure(events, queries, 10, k, binary, fixture)
                self.assertEqual(result["exact_matches"], 120)
                self.assertEqual(result["python_scan_checks"], 5)


if __name__ == "__main__":
    unittest.main()
