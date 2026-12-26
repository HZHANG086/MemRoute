"""Model and API responses are mocked. These tests never upload data or load weights."""

import json
import os
import sys
import unittest
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from memroute import lab


def answer(value, ids):
    return dict(answer=value, clarify=value == "CLARIFY", evidence=ids)


def traces(n):
    rows = []
    for i in range(n):
        gold = answer("Amy", ["e001"])
        for strategy in ("bm25", "adaptive", "router"):
            good = strategy != "bm25"
            rows.append(
                dict(
                    id=str(i),
                    scenario="recall",
                    strategy=strategy,
                    gold=gold,
                    question="Who?",
                    success=good,
                    prediction=gold if good else answer("UNKNOWN", []),
                    visible=[dict(id="e001", text="Amy leads.")] if good else [],
                )
            )
            if strategy == "router":
                rows[-1]["visible"].append(dict(id="e002", text="Another record."))
    return rows


class TestLab(unittest.TestCase):
    def test_visible_only(self):
        row = traces(1)[0]

        def complete(prompt, limit):
            self.assertNotIn("Amy", prompt)
            self.assertNotIn("bm25", prompt)
            self.assertNotIn("recall", prompt)
            return '{"answer":"Amy","evidence":["e001"]}', None

        result = lab.infer(row, complete)
        self.assertTrue(result["correct"])
        self.assertFalse(result["success"])
        self.assertIsNone(lab.aggregate([result])["avg_tokens"])

    def test_clarify_and_unknown(self):
        self.assertEqual(lab.parse('{"answer":"CLARIFY","evidence":[]}'), answer("CLARIFY", []))
        self.assertIsNone(lab.parse('{"answer":"A","evidence":["e1","e1"]}'))
        self.assertIsNone(lab.parse('{"answer":"A"}'))
        self.assertTrue(lab.grade(None, answer("UNKNOWN", []), [])["invalid"])
        self.assertFalse(lab.grade(answer("UNKNOWN", []), answer("UNKNOWN", ["e001"]), [])["success"])
        gold = answer("Dana | Oak Hall", ["e1", "e2"])
        self.assertTrue(lab.grade(gold, gold, [{"id": "e1"}, {"id": "e2"}])["success"])

    def test_balanced_comparisons(self):
        rows = traces(12)
        pairs = lab.sample_pairs(rows, 12)
        self.assertEqual(len({p["id"] for p in pairs}), 12)
        self.assertEqual(lab.sample_pairs(rows, 12), pairs)
        self.assertEqual(
            Counter((x["a"]["success"], x["b"]["success"]) for x in pairs),
            {(True, False): 4, (False, True): 4, (True, True): 4},
        )
        self.assertEqual(len(lab.sample_rows(rows, ["bm25", "router"], 1)), 2)
        with self.assertRaises(ValueError):
            lab.sample_rows(rows, ["absent"], 1)

    def test_stubbed_mlx(self):
        def template(msg, **kwargs):
            self.assertIs(kwargs["enable_thinking"], False)
            return [4, 5, 6]

        module = SimpleNamespace(
            load=lambda _: ("model", SimpleNamespace(apply_chat_template=template)),
            stream_generate=lambda *a, **kw: [SimpleNamespace(text="A", generation_tokens=1)],
        )
        with (
            patch.dict(sys.modules, mlx_lm=module),
            patch.dict(os.environ, {}),
            TemporaryDirectory() as path,
        ):
            self.assertEqual(
                lab.local_model(path)("sample", 10), ("A", dict(input_tokens=3, output_tokens=1))
            )

    def test_end_to_end(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            source = path / "traces.jsonl"
            source.write_text("".join(json.dumps(row) + "\n" for row in traces(9)))
            args = [
                "lab",
                "--model",
                "mock",
                "--out",
                tmp,
                "--traces",
                str(source),
                "--judge-pairs",
                "6",
            ]

            def mock(text, limit):
                raw = '{"answer":"Amy","evidence":["e001"]}' if limit == 72 else "A"
                return raw, dict(input_tokens=5, output_tokens=3)

            with (
                patch.object(sys, "argv", args),
                patch.object(lab, "local_model", return_value=mock),
                redirect_stdout(StringIO()),
            ):
                lab.main()
            report = json.loads((path / "summary.json").read_text())
            self.assertEqual(report["methods"]["adaptive"]["task_success"], 1)
            self.assertEqual(report["methods"]["bm25"]["task_success"], 0)
            self.assertEqual(report["methods"]["bm25"]["avg_tokens"], 8)
            judge = json.loads((path / "judge.json").read_text())
            self.assertEqual(judge["n_calls"], 12)
            self.assertEqual(judge["coverage"], 0)
            self.assertEqual(len(json.loads((path / "pairs.json").read_text())), 6)
            args += ["--base-url", "https://invalid.example/v1", "--max-requests", "14"]
            with (
                patch.object(sys, "argv", args),
                patch.object(lab, "api_model") as api,
                redirect_stderr(StringIO()),
            ):
                with self.assertRaises(SystemExit):
                    lab.main()
                api.assert_not_called()


if __name__ == "__main__":
    unittest.main()
