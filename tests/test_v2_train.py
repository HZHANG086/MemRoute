"""Synthetic encoder experiment contracts, including a local-only training smoke check."""

import importlib.util
import re
import tempfile
import unittest
from pathlib import Path

from v2.train_data import dated_rule, examples, fingerprint, training_indices


class CorpusTests(unittest.TestCase):
    def test_project_isolation_and_paired_questions(self):
        projects, documents = set(), set()
        for split, n in [("train", 1536), ("dev", 384), ("test", 576)]:
            rows = examples(split)
            self.assertEqual(n, len(rows))
            entities = {r.project for r in rows}
            texts = {d for r in rows for d in r.documents}
            self.assertEqual(len(entities), n // 2)
            self.assertTrue(entities.isdisjoint(projects))
            self.assertTrue(texts.isdisjoint(documents))
            projects.update(entities)
            documents.update(texts)
            for a, b in zip(rows[::2], rows[1::2], strict=True):
                self.assertEqual(a.documents, b.documents)
                self.assertEqual(a.project, b.project)
                self.assertNotEqual(a.gold, b.gold)
                self.assertIn(b.gold, a.hard)
                self.assertIn(a.gold, b.hard)
                self.assertEqual(len(set(a.documents)), 8)

    def test_rule_can_recover_gold_without_labels(self):
        for split in ("train", "dev", "test"):
            for row in examples(split):
                self.assertEqual(row.gold, dated_rule(row.query, row.documents)[0])

    def test_temporal_shift_changes_only_years(self):
        rows = examples("test")
        self.assertEqual(fingerprint(rows), fingerprint(examples("test")))
        shifted = examples("test", year_offset=-40)
        for a, b in zip(rows, shifted, strict=True):
            self.assertEqual((a.query, a.gold, a.hard), (b.query, b.gold, b.hard))
            for d, e in zip(a.documents, b.documents, strict=True):
                self.assertEqual(
                    re.sub(r"\b\d{4}\b", lambda m: str(int(m[0]) - 40), d), e
                )
            self.assertEqual(b.gold, dated_rule(b.query, b.documents)[0])

    def test_negative_sampler_contracts(self):
        rows = examples("train")
        for arm in ("random", "hard"):
            indices = training_indices(rows, arm, seed=19)
            self.assertEqual(indices, training_indices(rows, arm, seed=19))
            for row, selected in zip(rows, indices, strict=True):
                self.assertEqual(selected[0], row.gold)
                self.assertEqual(len(set(selected)), 4)
                if arm == "hard":
                    self.assertEqual(tuple(selected[1:]), row.hard)
        with self.assertRaises(ValueError):
            training_indices(rows, "invalid", 1)


@unittest.skipUnless(
    all(importlib.util.find_spec(m) for m in ("torch", "transformers", "safetensors")),
    "optional encoder training packages unavailable",
)
class RankerTests(unittest.TestCase):
    def test_shortlist_and_score_validation(self):
        import numpy as np

        from v2.train import cascade, paired, positions

        result = cascade(np.array([[3, 1, 2, 0]]), np.array([[2, 1, 0, 3]]), k=2)
        self.assertEqual(result.tolist(), [[1, 3, 2, 0]])
        self.assertEqual(positions(result, [2]).tolist(), [3])
        with self.assertRaises(ValueError):
            positions(result, [5])
        with self.assertRaises(ValueError):
            cascade(result, result, k=5)
        self.assertEqual(
            paired(np.array([[1, 1]]), np.array([[2, 1]]))["delta_recall_at_1"], 0.5
        )

    @unittest.skipUnless(
        Path(".cache/v2train-bert/model.safetensors").is_file(), "no base weights"
    )
    def test_fine_tuning_updates_both_encoders(self):
        import torch
        from transformers import BertTokenizerFast

        from v2.train import CACHE, Ranker, encode, fit, rank, verify_base

        torch.set_num_threads(2)
        verify_base()
        tok = BertTokenizerFast(vocab_file=str(CACHE / "vocab.txt"))
        rows = examples("train")[:8]
        dev = examples("dev")[:4]
        with tempfile.TemporaryDirectory() as tmp:
            for cross, label in ((False, "bi_hard"), (True, "cross_hard")):
                before = Ranker(cross)
                inputs = encode(
                    tok, rows, cross, training_indices(rows, "hard", seed=1)
                )
                check = encode(tok, dev, cross)
                model, meta = fit(
                    label,
                    1,
                    1,
                    inputs,
                    check,
                    [r.gold for r in dev],
                    Path(tmp) / "trial.safetensors",
                )
                self.assertEqual(meta["epoch"], 1)
                self.assertEqual(rank(model, check).shape, (4, 8))
                self.assertTrue(
                    torch.equal(
                        before.bert.embeddings.word_embeddings.weight,
                        model.bert.embeddings.word_embeddings.weight,
                    )
                )
                self.assertFalse(
                    torch.equal(
                        before.bert.encoder.layer[0].attention.self.query.weight,
                        model.bert.encoder.layer[0].attention.self.query.weight,
                    )
                )


class AuditTests(unittest.TestCase):
    def test_rejects_invalid_archive_digits(self):
        from v2.train_audit import decode

        for encoded in (["00"], ["19"], ["123"], ["12", "34"]):
            with self.assertRaises(ValueError):
                decode(encoded, 1, 2)
        self.assertEqual(decode(["18"], 1, 2).tolist(), [[1, 8]])

    @unittest.skipUnless(
        Path("results/v2/training.json").exists(), "requires benchmark archive"
    )
    def test_saved_rank_metrics_and_uncertainty(self):
        import json

        from v2.train_audit import audit

        root = Path("results/v2")
        summary = json.loads((root / "training.json").read_text())
        ranks = json.loads((root / "train_ranks.json").read_text())
        audit(summary, ranks)
        bad = ranks["test"]["bi_hard"][0]
        ranks["test"]["bi_hard"][0] = ("1" if bad[0] != "1" else "8") + bad[1:]
        with self.assertRaisesRegex(ValueError, "Inconsistent metric"):
            audit(summary, ranks)
