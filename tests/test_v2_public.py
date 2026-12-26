"""Public evaluation safeguards. These tests require no model or benchmark downloads."""
import hashlib
import json
import math
import unittest
from unittest.mock import patch
from pathlib import Path

from memroute.public_eval import Case, sample
from v2.public import (
    ACTIONS,
    ReplaySearch,
    adjust_holm,
    cluster_stats,
    connected_groups,
    metrics,
    paired,
    score,
    stage_losses,
    v1_cohort,
    window,
)


class ReverseRank:
    def rank(self, query, candidates, method, k):
        return [(i, float(i)) for i in reversed(range(len(candidates)))][:k]

    def _features(self, pairs, pair):
        return list(range(len(pairs)))


class PublicReplayTests(unittest.TestCase):
    def test_budget_and_candidate_pool_loss_are_disjoint(self):
        row = dict(dataset="longmemeval", relevant=10, bm25_at20={"recall": 0.4},
                   at10={"hybrid": {"recall": 0.3}}, actions={"rerank_5": {"recall": 0.1}})
        losses = stage_losses(row)
        self.assertAlmostEqual(sum(losses.values()), 0.9)
        self.assertEqual(losses["budget_limit"], 0.5)
        self.assertAlmostEqual(losses["shortlist_loss"], 0.1)
        self.assertAlmostEqual(losses["fusion_cutoff_loss"], 0.1)
        self.assertAlmostEqual(losses["reranking_loss"], 0.2)
        self.assertEqual(stage_losses(dict(row, dataset="locomo"))["shortlist_loss"], 0)
        with self.assertRaises(ValueError):
            stage_losses(dict(row, bm25_at20={"recall": 0.1}))

    def test_query_window_respects_word_budget_and_first_tie(self):
        text = "assistant: red red blue GREEN then blue green"
        self.assertEqual(window("red green blue", text, 3), "assistant: red blue GREEN")
        self.assertEqual(window("blue green", text, 2), "assistant: blue GREEN")
        self.assertEqual(window("it", text, 2), "assistant: red red")
        self.assertEqual(window("red", text, 0), text)
        self.assertEqual(window("q", "a  b", 3), "a  b")
        with self.assertRaises(ValueError):
            window("q", text, -1)

    def test_window_does_not_shrink_returned_costs(self):
        class Spy(ReverseRank):
            def __init__(self):
                self.views = []
                self.pairs = []

            def rank(self, query, candidates, method, k):
                self.views.extend(candidates)
                return super().rank(query, candidates, method, k)

            def _features(self, pairs, pair):
                self.pairs.extend(pairs)
                return super()._features(pairs, pair)

        engine = Spy()
        texts = tuple("user: " + "background " * 40 + f"{i} target" for i in range(30))
        case = Case("id", "type", "target", texts, {0})
        row = score(case, engine, "longmemeval", set(), "a", len, window_words=3)
        self.assertEqual(len(engine.views), 20)
        self.assertTrue(all(v.endswith("target") and len(v.split()) == 4 for v in engine.views))
        self.assertEqual(len(engine.pairs), 10)
        self.assertTrue(all(t in engine.views for _, t in engine.pairs))
        self.assertGreater(row["actions"]["rerank_5"]["tokens"], 2000)
        full = Spy()
        score(case, full, "longmemeval", set(), "a", len, window_words=0)
        self.assertTrue(all(t in texts for t in full.views))
        self.assertTrue(all(t in texts for _, t in full.pairs))

    def test_length_buckets_restore_original_order(self):
        requests = []

        def encode(items, pair):
            requests.append(len(items))
            return [len(item[1]) if pair else len(item) for item in items]

        engine = ReplaySearch(mode="lexical")
        engine.small_batches = True
        texts = ["four", "1", "22", "three", "x", "sixsix", "abc"]
        expected = list(map(len, texts))
        with patch("memroute.search.Search._features", side_effect=encode):
            self.assertEqual(engine._features(texts), expected)
            self.assertEqual(engine._features([("q", t) for t in texts], True), expected)
        self.assertEqual(requests, [3, 3, 1] * 2)

    def test_groups_share_answer_sessions_transitively(self):
        ids = {"a": ["x"], "b": ["y"], "c": ["x", "y"], "d": ["z"],
               "e_abs": ["x", "z"]}
        clusters = connected_groups(
            {"question_id": uid, "answer_session_ids": s} for uid, s in ids.items()
        )
        self.assertEqual(set(clusters), {"a", "b", "c", "d"})
        self.assertEqual(clusters["a"], clusters["b"])
        self.assertEqual(clusters["b"], clusters["c"])
        self.assertNotEqual(clusters["a"], clusters["d"])
        row = {"question_id": "x", "answer_session_ids": ["a"]}
        with self.assertRaises(ValueError):
            connected_groups([row, row])

    def test_v1_membership_replays_original_sampler(self):
        cases = [Case(str(i), str(i % 2), "q", ("t",), {0}) for i in range(300)]
        old, _ = sample(iter(cases), 60, 72)
        members, fingerprint = v1_cohort(iter(cases))
        self.assertEqual(members, {c.uid for c in old})
        self.assertEqual(fingerprint, hashlib.sha256("\n".join(c.uid for c in old).encode()).hexdigest())

    def test_shortlist_cannot_remove_gold_from_denominator(self):
        case = Case("secret-id", "type", "any match?", tuple(f"content {i}" for i in range(24)),
                    {0, 23})
        row = score(case, ReverseRank(), "longmemeval", {"secret-id"}, "a", len)
        self.assertTrue(row["seen_v1"])
        self.assertEqual(row["bm25_at20"]["recall"], 0.5)
        self.assertEqual(row["actions"]["bm25_3"]["recall"], 0.5)
        self.assertEqual(row["actions"]["dense_5"]["recall"], 0)
        self.assertEqual(row["actions"]["hybrid_5"]["turns"], 5)
        self.assertEqual(row["features"]["bm25_ratio"], 0)
        for text in ("secret-id", "any match?", "content"):
            self.assertNotIn(text, json.dumps(row))
        self.assertEqual(tuple(row["actions"]), ACTIONS)
        other = score(case.__class__("other", "else", case.query, case.texts, {23}),
                      ReverseRank(), "longmemeval", set(), "b", len)
        self.assertEqual(row["features"], other["features"])

    def test_rr_and_ndcg_respect_action_budget(self):
        result = metrics({2, 3}, [1, 2, 3], 2)
        self.assertAlmostEqual(result["ndcg"], 1 / (1 + math.log2(3)))
        self.assertEqual(result["rr"], 1 / 2)
        self.assertEqual(result["recall"], 1 / 2)
        self.assertEqual(result["all_evidence"], 0)
        self.assertEqual(metrics({2, 3}, [1, 2, 3], 1)["rr"], 0)
        self.assertEqual(metrics({1, 2, 3}, [1, 2], 2)["ndcg"], 1)
        with self.assertRaises(ValueError):
            metrics({1}, [1, 1], 2)

    def test_paired_cluster_bootstrap_and_exact_sign_flips(self):
        def trial(cluster, a, b):
            return {"group": cluster, "actions": {
                "rerank_5": {"recall": a}, "hybrid_5": {"recall": b}}}
        rows = [trial("x", 1, 0), trial("x", 1, 1), trial("y", 0.5, 0)]
        stats = paired(rows, "hybrid_5", 13, 500)
        self.assertEqual(stats["delta_recall"], 0.5)
        self.assertEqual(stats["bootstrap95"], [0.5, 0.5])
        self.assertEqual(stats["sign_flips"], 4)
        self.assertEqual(stats["group_sign_flip_p"], 0.5)
        unequal = cluster_stats([[2, 2.0, 1], [1, -1.0, 1]], 72, 200)
        self.assertEqual(unequal["delta_recall"], 1 / 3)
        self.assertEqual(stats["ties"], 1)
        with self.assertRaises(ValueError):
            paired(rows[:2], "hybrid_5", 13)

    def test_holm_is_monotone_in_p(self):
        tests = [{"group_sign_flip_p": x} for x in [0.99, 0.02, 0.021, 0.5]]
        adjust_holm(tests)
        self.assertEqual([t["holm_p"] for t in tests], [1, 0.08, 0.08, 1])

    def test_archived_cluster_counts_reproduce_all_comparisons(self):
        root = Path(__file__).resolve().parents[1]
        saved = json.loads((root / "results/v2/public.json").read_text())
        previous = json.loads((root / "results/public/summary.json").read_text())
        self.assertEqual(saved["row_count"], 1997)
        rebuilt, archived = [], []
        for key, ds in saved["datasets"].items():
            self.assertEqual(ds["v1_sample_sha256"], previous["datasets"][key]["sample_sha256"])
            self.assertEqual(ds["overlap"]["seen_v1"]["n"], 60)
            self.assertAlmostEqual(
                sum(ds["rerank_recall_loss"].values()), 1 - ds["methods"]["rerank_5"]["recall"]
            )
            for label, stats in ds["contrasts"].items():
                replay = cluster_stats(stats["cluster_counts"], stats["seed"], stats["bootstrap_draws"])
                self.assertEqual(sum(stats[k] for k in ("wins", "ties", "losses")), ds["n"])
                _, baseline = label.split("_minus_")
                delta = ds["methods"]["rerank_5"]["recall"] - ds["methods"][baseline]["recall"]
                self.assertAlmostEqual(replay["delta_recall"], delta)
                self.assertAlmostEqual(replay["group_sign_flip_p"], stats["group_sign_flip_p"])
                for value, expected in zip(replay["bootstrap95"], stats["bootstrap95"], strict=True):
                    self.assertAlmostEqual(value, expected)
                rebuilt.append(replay)
                archived.append(stats)
        adjust_holm(rebuilt)
        self.assertEqual([c["holm_p"] for c in rebuilt], [c["holm_p"] for c in archived])


if __name__ == "__main__":
    unittest.main()
