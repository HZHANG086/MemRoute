"""Ensure the offline quick start and the packaged results agree."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from tools import fetch_llm
from v2 import verify, window_audit
from v2.__main__ import main


class ReleaseChecks(unittest.TestCase):
    def test_quick_start(self):
        output = io.StringIO()
        with redirect_stdout(output):
            main(["--json"])
        late, adaptive = json.loads(output.getvalue())
        self.assertEqual(late["events"], adaptive["events"])
        self.assertEqual(late["after"]["budget"], 1740)
        self.assertEqual(late["violations"], ["overspend"])
        self.assertEqual(adaptive["after"]["budget"], 440)
        self.assertTrue(adaptive["success"])

    def test_archive(self):
        with redirect_stdout(io.StringIO()):
            verify.main()

    def test_mismatched_cohort_fails(self):
        policy = verify.read("policy")
        policy["row_sha256"] = "different"
        with self.assertRaisesRegex(ValueError, "mismatch"):
            verify.verify_public(verify.read("public"), policy)

    def test_mismatched_window_comparison_fails(self):
        row = dict(id="q1", group="g", relevant=1, stratum="s", bm25_at20={},
                   actions={"bm25_5": {}})
        with self.assertRaisesRegex(ValueError, "Mismatched question"):
            window_audit.compare([row] * 470, [dict(row, id="q2")] * 470)
        with self.assertRaisesRegex(ValueError, "sparse baseline"):
            window_audit.compare([row] * 470, [dict(row, actions={"bm25_5": {"recall": 1}})] * 470)

    def test_large_checkpoint_tried_at_fixed_revision(self):
        name = "Qwen3-0.6B-4bit"
        file = "model.safetensors"
        seen = []

        def fail(url, size, part):
            seen.append((url, part))
            raise ValueError("offline")

        tree = [{"path": file, "size": 100_000_001}]
        with tempfile.TemporaryDirectory() as tmp, patch.object(fetch_llm, "FILES", [file]), \
                patch.object(fetch_llm.subprocess, "check_output", return_value=json.dumps(tree)), \
                patch.object(fetch_llm, "ranged", new=fail), \
                patch.object(fetch_llm, "Path", return_value=Path(tmp)):
            with self.assertRaisesRegex(ValueError, "validate"):
                fetch_llm.fetch(name)
        self.assertEqual(len(seen), 2)
        self.assertIn(fetch_llm.MODELS[name], seen[0][0])
        self.assertIn("/main/", seen[1][0])
        self.assertNotEqual(seen[0][1], seen[1][1])
