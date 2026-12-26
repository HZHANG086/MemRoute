"""Regression checks for the published measurements. No model weights needed."""

import hashlib
import json
import unittest
from pathlib import Path

from memroute.judge import run_judge
from memroute.judge_replay import audit, replay
from memroute.lab import RULES, aggregate, grade, parse
from memroute.matched import load_rows
from tests.test_judge import pair

ROOT = Path(__file__).resolve().parents[1] / "results"


def read(file):
    return json.loads(file.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ReplayTests(unittest.TestCase):
    def test_published_readers_are_paired_and_regradable(self):
        ref = ROOT / "reference/traces.jsonl"
        traces = {(r["id"], r["strategy"]): r for r in load_rows(ref)}
        matched = read(ROOT / "stress/matched.json")
        self.assertEqual(matched["traces_sha256"], sha(ref))
        self.assertEqual(matched["policy_sha256"], sha(ROOT / "stress/query_only.json"))
        self.assertEqual(matched["n"], matched["matching_prompt_counts"]["adaptive"])
        ids = None
        for tag in ["qwen06", "qwen4"]:
            folder = ROOT / "llm" / tag
            summary = read(folder / "summary.json")
            self.assertEqual(summary["traces_sha256"], sha(ref))
            self.assertEqual(summary["prompt_rules"], RULES)
            file = folder / "predictions.jsonl"
            rows = load_rows(file)
            self.assertEqual(len(rows), summary["n"])
            m = matched["models"][summary["model"]]
            self.assertEqual(m["predictions_sha256"], sha(file))
            for name, metrics in summary["methods"].items():
                cohort = [r for r in rows if r["strategy"] == name]
                keys = {r["id"] for r in cohort}
                if ids is None:
                    ids = keys
                self.assertEqual(ids, keys)
                self.assertEqual(len(keys), len(cohort))
                self.assertEqual(metrics, aggregate(cohort))
                for r in cohort:
                    original = traces[r["id"], name]
                    for field in ("visible", "gold", "question", "scenario"):
                        self.assertEqual(r[field], original[field])
                    pred = parse(r["raw"])
                    self.assertEqual(r["prediction"], pred)
                    for k, v in grade(pred, r["gold"], r["visible"]).items():
                        self.assertEqual(r[k], v)
            self.assertEqual(m["original_passed"], summary["methods"]["router"]["passed"])
            self.assertEqual(m["reused_passed"], summary["methods"]["adaptive"]["passed"])

    def test_same_cards_for_both_judges(self):
        small, large = [ROOT / "llm" / tag for tag in ("qwen06", "qwen4")]
        self.assertEqual(sha(small / "pairs.json"), sha(large / "pairs.json"))
        for folder in (small, large):
            stats = audit(folder)
            self.assertEqual(stats["n_calls"], 48)
            self.assertLessEqual(stats["stable_pairs"], stats["valid_pairs"])

    def test_first_line_is_separate_and_rejects_embedded_answer(self):
        cards = [pair()]
        raw = ["A\n\nExplanation", "B\n\nReason"]
        it = iter(raw)
        saved = run_judge(cards, lambda _: next(it))
        saved["completions"] = [{"raw": text} for text in raw]
        self.assertEqual(replay(cards, saved)["stable_pairs"], 1)
        self.assertEqual(saved["valid_pairs"], 0)
        saved["completions"][0]["raw"] = "Vote A"
        self.assertEqual(replay(cards, saved)["valid_pairs"], 0)
        with self.assertRaises(ValueError):
            replay([pair("different")], saved)
        saved["completions"].pop()
        with self.assertRaises(ValueError):
            replay(cards, saved)
