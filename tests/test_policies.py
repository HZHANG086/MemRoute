import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from memroute.corpus import generate
from memroute.diagnostics import analyze
from memroute.experiment import run
from memroute.memory import read
from memroute.metrics import aggregate, compare, measure
from memroute.policy import Archive, apply
from memroute.router import Policy, collect, learn
from memroute.search import Search
from memroute.stress import shorten

ROOT = Path(__file__).resolve().parents[1] / "results"


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


class RoutingTests(unittest.TestCase):
    def setUp(self):
        self.engine = Search(mode="lexical")
        self.cases = {e["scenario"]: e for e in generate("test", 12)}

    def test_skip_really_skips(self):
        for case in ["in_context", "ambiguous"]:
            e = self.cases[case]
            with patch.object(self.engine, "rank", side_effect=AssertionError("unexpected search")):
                decision = apply(
                    "adaptive", Archive.build(e["history"]), e["question"], e["context"], self.engine
                )
            self.assertFalse(decision["called"])
            self.assertTrue(measure(e, decision, "regex_proxy")["success"])

    def test_counts_are_removed(self):
        policy = Policy(json.loads((ROOT / "stress" / "query_only.json").read_text()))
        for e in self.cases.values():
            cut, dropped = shorten(e)
            self.assertFalse(set(dropped) & set(e["gold"]["evidence"]))
            self.assertEqual(read(cut["question"], cut["history"] + cut["context"]), e["gold"])
            routes = [
                policy.choose(Archive.build(t["history"]).signals(t["question"], t["context"]))
                for t in (e, cut)
            ]
            self.assertEqual(*routes)

    def test_learn_and_roundtrip(self):
        train = collect(generate("train", 72), self.engine, "regex_proxy")
        dev = collect(generate("dev", 24), self.engine, "regex_proxy")
        router, bandit, info = learn(train, dev, 42)
        self.assertIn(info["selected_depth"], (2, 3, 4, 6))
        self.assertEqual(sum(bandit.spec["counts"].values()), 72)
        for p in [router, bandit]:
            saved = Policy(json.loads(json.dumps(p.spec)))
            for item in dev:
                self.assertEqual(p.choose(item["features"]), saved.choose(item["features"]))

    def test_lexical_artifacts(self):
        with TemporaryDirectory() as folder:
            stats, rows = run(
                folder, "lexical", train=48, dev=12, test=24, tokenizer="regex_proxy", repeats=1
            )
            self.assertEqual(stats["paired"]["baseline"], "bm25")
            self.assertEqual(len(rows), len(stats["overall"]) * 24)
            self.assertEqual(len(lines(Path(folder) / "traces.jsonl")), len(rows))
            self.assertNotIn("dense", stats["overall"])

    def test_strict_scoring(self):
        e = self.cases["revoke"]
        d = apply("none", Archive.build(e["history"]), e["question"], [], self.engine)
        result = measure(e, d, "regex_proxy")
        self.assertTrue(result["correct"])
        self.assertFalse(result["success"])
        self.assertEqual(result["error"], "citation")
        d["prediction"] = e["gold"]
        self.assertFalse(measure(e, d, "regex_proxy")["success"])


class SavedRunTests(unittest.TestCase):
    def test_heldout_and_replay(self):
        ref = ROOT / "reference"
        train, dev, test = (
            {r["id"] for r in lines(ref / p)}
            for p in ("train_rewards.jsonl", "dev_rewards.jsonl", "episodes.jsonl")
        )
        self.assertEqual([len(train), len(dev), len(test)], [360, 96, 180])
        self.assertFalse(train & test or dev & test or train & dev)
        saved = json.loads((ref / "summary.json").read_text())
        rows = lines(ref / "traces.jsonl")
        for key, stats in saved["overall"].items():
            trials = [r for r in rows if r["strategy"] == key]
            self.assertEqual({r["id"] for r in trials}, test)
            self.assertEqual(aggregate(trials), stats)
        self.assertEqual(compare(rows, "hybrid", 42), saved["paired"])

    def test_models_use_matched_traces(self):
        reference = ROOT / "reference" / "traces.jsonl"
        digest = hashlib.sha256(reference.read_bytes()).hexdigest()
        by_id = {(r["id"], r["strategy"]): r for r in lines(reference)}
        checked = 0
        for file in sorted((ROOT / "llm").glob("*/summary.json")):
            saved = json.loads(file.read_text())
            self.assertEqual(saved["traces_sha256"], digest)
            records = lines(file.with_name("predictions.jsonl"))
            self.assertEqual(len(records), saved["n"])
            for r in records:
                self.assertEqual(r["visible"], by_id[r["id"], r["strategy"]]["visible"])
            self.assertEqual(analyze(file.parent)["methods"]["router"]["n"], saved["n_episodes"])
            checked += 1
        self.assertGreater(checked, 0)


if __name__ == "__main__":
    unittest.main()
