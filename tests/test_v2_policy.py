"""Leakage, routing and uncertainty checks. No model or dataset downloads."""
import json
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from v2.policy import (
    ACTIONS, CHEAP, DEEP, N, Cascade, Cohort, calibration, grouped_splits, paired_ci,
    predictions, summarize,
)


def row(i):
    actions = {}
    for j, a in enumerate(ACTIONS):
        value = int((j // 2) == (i % 3))
        actions[a] = dict(
            recall=value, all_evidence=value, rr=value, ndcg=value,
            tokens=20 * int(a[-1]), turns=int(a[-1]),
        )
    return dict(
        id=str(i), group=str(i // 5), seen_v1=False, actions=actions,
        features={f: (i + j) % 3 for j, f in enumerate(DEEP)},
    )


def model(action, confidence):
    result = np.zeros((1, 2 * N))
    result[0, action] = 1
    result[0, N + action] = confidence
    return Mock(predict=Mock(return_value=result))


class RoutingTests(unittest.TestCase):
    def test_reject_duplicate_and_inconsistent_labels(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            Cohort.from_rows([row(1), row(1)])
        bad = row(0)
        bad["actions"]["bm25_3"]["all_evidence"] = 0
        with self.assertRaisesRegex(ValueError, "Inconsistent"):
            Cohort.from_rows([bad])

    def test_fold_isolation_and_coverage(self):
        groups = np.repeat(np.arange(7), np.arange(1, 8))
        for corpus, nfolds in (("locomo", 7), ("longmemeval", 5)):
            folds = grouped_splits(groups, corpus)
            self.assertEqual(len(folds), nfolds)
            self.assertEqual(sorted(np.concatenate([te for _, te in folds])), list(range(len(groups))))
            for train, test in folds:
                self.assertFalse(set(groups[train]) & set(groups[test]))
        with self.assertRaisesRegex(ValueError, "two groups"):
            grouped_splits(["same", "same"], "locomo")

    def test_stop_is_lazy_and_cheap_model_never_sees_hybrid_signals(self):
        cascade = Cascade(model(1, 0.7), Mock())
        load = Mock(side_effect=AssertionError("unnecessary deep fetch"))
        self.assertEqual(cascade.route(row(0)["features"], load), ("bm25_5", 0.7))
        data = cascade.cheap_model.predict.call_args.args[0]
        self.assertEqual(data.shape, (1, len(CHEAP)))
        load.assert_not_called()
        cascade.deep_model.predict.assert_not_called()

    def test_uncertainty_escalates_and_prevents_free_lookahead(self):
        for action, p in [(1, 0.69), (2, 0.99)]:
            cascade = Cascade(model(action, p), model(4, 0.84))
            cascade.deep_model.predict.return_value[0, 0] = 2.0
            x = row(0)["features"]
            load = Mock(return_value={k: x[k] for k in DEEP if k not in CHEAP})
            self.assertEqual(cascade.route({k: x[k] for k in CHEAP}, load), ("hybrid_5", 0.84))
            load.assert_called_once()

    def test_only_fetch_selected_rows_in_batch(self):
        x = [row(i)["features"] for i in range(3)]
        first = model(0, 0.99)
        first.predict.return_value = np.vstack([
            first.predict.return_value, model(2, 1).predict.return_value, model(1, 0.8).predict.return_value
        ])
        cascade = Cascade(first, model(5, 0.85))
        load = Mock(return_value=[x[1]])
        actions, p = cascade.decide(x, load)
        self.assertEqual(load.call_args.args[0].tolist(), [1])
        self.assertEqual(actions.tolist(), [0, 5, 1])
        np.testing.assert_allclose(p, [0.99, 0.85, 0.8])

    def test_online_search_pays_only_for_used_stages(self):
        texts = [f"unrelated {i}" for i in range(12)] + ["meeting in Paris"]
        engine = Mock()
        cascade = Cascade(model(0, 0.98), model(5, 0.8))
        result = cascade.search(engine, "Paris", texts)
        self.assertEqual(result["indices"][0], 12)
        self.assertEqual(result["action"], "bm25_3")
        engine.rank.assert_not_called()
        engine._features.assert_not_called()
        cascade.cheap_model = model(1, 0.3)
        engine.rank.return_value = [(i, 1 / (i + 1)) for i in range(10)]
        engine._features.return_value = list(range(10, 0, -1))
        result = cascade.search(engine, "Paris", texts, shortlist=10)
        self.assertEqual(result["action"], "rerank_5")
        self.assertEqual(result["indices"], [12, 0, 1, 2, 3])
        engine.rank.assert_called_once()
        engine._features.assert_called_once()

    def test_direct_model_retrieves_without_looking_ahead(self):
        data = Cohort.from_rows([row(i) for i in range(45)])
        direct = Cascade.direct(data, np.arange(40))
        load = Mock(side_effect=AssertionError("lookahead"))
        action, probability = direct.route(row(42)["features"], load)
        self.assertIn(action, ACTIONS)
        self.assertTrue(0 <= probability <= 1)
        engine = Mock()
        engine.rank.return_value = [(i, 1.0) for i in range(5)]
        forced = Cascade(model(2, 0.1), None)
        result = forced.search(engine, "hello", ["x", "a", "y", "b", "z"])
        self.assertEqual(result["indices"], list(range(5)))
        engine.rank.assert_called_once()
        engine._features.assert_not_called()

    def test_held_out_labels_do_not_change_own_predictions(self):
        rows = [row(i) for i in range(45)]
        before = Cohort.from_rows(rows)
        for item in rows[:5]:
            for values in item["actions"].values():
                for field in ("all_evidence", "recall"):
                    values[field] = 1 - values[field]
        after = Cohort.from_rows(rows)
        first = predictions(before, "locomo", 72, primary_only=True)["two_stage"]
        second = predictions(after, "locomo", 72, primary_only=True)["two_stage"]
        for a, b in zip(first, second, strict=True):
            np.testing.assert_array_equal(a[:5], b[:5])
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            predictions(after, "locomo", 72, source=before)

    def test_cost_and_coverage_are_distinct(self):
        data = Cohort.from_rows([row(0), row(2)])
        metrics = summarize(data, np.array([0, 5]))
        self.assertAlmostEqual(metrics["cost"], (0.03 + 0.10) / 2)
        self.assertAlmostEqual(metrics["utility"], 1 - metrics["cost"])
        self.assertEqual(metrics["neural_rate"], 0.5)
        self.assertEqual(metrics["rerank_rate"], 0.5)

    def test_calibration_and_cluster_pairing(self):
        score = calibration([0, 1, 0.5, 0.5], [0, 1, 0, 1])
        self.assertAlmostEqual(score["brier"], 0.125)
        self.assertAlmostEqual(score["ece10"], 0)
        self.assertEqual(sum(score["bin_sizes"]), 4)
        with self.assertRaisesRegex(ValueError, "Invalid"):
            calibration([np.nan], [0])
        # Each group cancels internally. A question-level bootstrap would have nonzero width.
        result = paired_ci([1, 0, 1, 0], [0, 1, 0, 1], ["a", "a", "b", "b"])
        self.assertEqual(result["ci95"], [0.0, 0.0])
        self.assertEqual((result["positive"], result["negative"]), (2, 2))


ARCHIVE = Path(__file__).resolve().parents[1] / "results" / "v2"


@unittest.skipUnless((ARCHIVE / "policy.json").exists(), "Run the v2 public policy study first")
class ReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = json.loads((ARCHIVE / "policy.json").read_text())

    def test_fixed_actions_match_public_replay(self):
        replay = json.loads((ARCHIVE / "public.json").read_text())
        self.assertEqual(replay["row_sha256"], self.report["row_sha256"])
        for name, ds in self.report["datasets"].items():
            base = replay["datasets"][name]
            self.assertEqual(sum(ds["fold_sizes"]), base["n"])
            self.assertEqual(ds["groups"], base["groups"])
            self.assertEqual(ds["outside_v1"]["n"], base["n"] - 60)
            for action, metrics in base["methods"].items():
                for key, expected in metrics.items():
                    self.assertAlmostEqual(ds["methods"][action][key], expected)
            ceiling = base["hindsight"]["best_action_mean_recall"]
            self.assertAlmostEqual(ds["methods"]["oracle_recall"]["recall"], ceiling)

    def test_recover_cost_and_calibration_from_published_counts(self):
        for ds in self.report["datasets"].values():
            for method in ds["methods"].values():
                self.assertEqual(sum(method["choices"].values()), ds["n"])
                cost = (method["turns"] + method["neural_rate"] + 4 * method["rerank_rate"]) / 100
                self.assertAlmostEqual(method["recall"] - cost, method["utility"])
                if "calibration" in method:
                    cal = method["calibration"]
                    self.assertEqual(sum(cal["bin_sizes"]), ds["n"])
                    self.assertAlmostEqual(sum(cal["bin_successes"]) / ds["n"], method["all_evidence"])
                    errors = np.asarray(cal["bin_probability_sums"]) - cal["bin_successes"]
                    self.assertAlmostEqual(np.abs(errors).sum() / ds["n"], cal["ece10"])
            primary = ds["methods"]["two_stage"]
            for baseline, scores in ds["paired_two_stage_minus_fixed"].items():
                for metric, score in scores.items():
                    expected = primary[metric] - ds["methods"][baseline][metric]
                    self.assertAlmostEqual(score["mean_delta"], expected)
                    self.assertEqual(score["positive"] + score["negative"] + score["ties"], ds["n"])


if __name__ == "__main__":
    unittest.main()
