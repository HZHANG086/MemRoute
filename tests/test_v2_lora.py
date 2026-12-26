"""Check the controlled action corpus and re-score archived decodes without MLX."""
import hashlib
import json
import re
import unittest
from collections import defaultdict
from dataclasses import asdict, replace
from pathlib import Path

from v2 import lora


RESULTS = Path(__file__).resolve().parents[1] / "results" / "v2"


class ActionCorpusTests(unittest.TestCase):
    def test_separate_tables_names_and_templates(self):
        templates, seen = set(), set()
        for split, n in lora.COUNTS.items():
            cases = lora.build(split)
            self.assertEqual(len(cases), 4 * n)
            self.assertEqual(cases, lora.build(split))
            self.assertFalse(templates.intersection(lora.TEMPLATES[split]))
            templates.update(lora.TEMPLATES[split])
            entities = set(re.findall(r"\b[EP]\d{4}\b", "\n".join(map(lora.message, cases))))
            self.assertFalse(seen.intersection(entities))
            seen.update(entities)
            tables = defaultdict(list)
            for row in cases:
                tables[row.records].append(row.gold)
                self.assertEqual(row.gold, lora.rule(row))
                self.assertEqual(lora.message(row), lora.message(replace(row, gold="unseen")))
            self.assertEqual(len(tables), n)
            for labels in tables.values():
                self.assertEqual(sorted(labels), list(lora.ACTIONS))

    def test_intervention_swaps_only_current_values(self):
        test = lora.build("test")
        swap = lora.build("test", paired=True)
        for x, y in zip(test, swap, strict=True):
            self.assertEqual((x.group, x.question), (y.group, y.question))
            self.assertEqual(sorted(v for _, _, v in x.records), sorted(v for _, _, v in y.records))
            self.assertEqual(x.gold.translate(str.maketrans("AC", "CA")), y.gold)
            self.assertEqual(lora.rule(y), y.gold)
            for (d, p, v), (day, project, value) in zip(x.records, y.records, strict=True):
                self.assertEqual((day, project), (d, p))
                self.assertEqual(v != value, d == max(t for t, name, _ in x.records if name == p))
        with self.assertRaises(ValueError):
            lora.intervention(test, swap[::-1], "A" * len(test), "C" * len(test))

    def test_metric_sanity(self):
        examples = lora.build("dev")
        correct = [c.gold for c in examples]
        baseline = ["A"] * len(examples)
        self.assertEqual(lora.score(examples, correct)["macro_f1"], 1.0)
        self.assertEqual(lora.score(examples, baseline)["accuracy"], .25)
        delta = lora.differences(examples, baseline, correct, draws=200)
        self.assertEqual(delta["groups"], 20)
        self.assertEqual(delta["paired_group_ci95"], [.75, .75])
        with self.assertRaises(ValueError):
            lora.score(examples, correct[:-1])


class RecordedActionsTests(unittest.TestCase):
    def test_replay_matches_archive(self):
        stats = json.loads((RESULTS / "lora.json").read_text(encoding="utf-8"))
        path = RESULTS / "lora-predictions.json"
        self.assertEqual(lora.digest(path), stats["predictions_sha256"])
        records = json.loads(path.read_text(encoding="utf-8"))
        data = {split: lora.build(split) for split in lora.COUNTS}
        data["swapped"] = lora.build("test", paired=True)
        for split, cases in data.items():
            rows = json.dumps([asdict(c) for c in cases], sort_keys=True)
            self.assertEqual(hashlib.sha256(rows.encode()).hexdigest(), stats["split_hashes"][split])
        self.assertEqual(stats["selected_step"],
                         min(stats["dev_checkpoints"], key=lambda d: d["full_vocab_nll"])["step"])
        for model in ["base", "lora"]:
            for split in ["test", "swapped"]:
                row = records[model][split]
                metrics = stats[model][split]
                for k, v in lora.score(data[split], row["constrained"]).items():
                    self.assertEqual(v, metrics[k])
                self.assertEqual(row["greedy"].count("?"), metrics["greedy_outside_actions"])
                self.assertEqual(sum(a == c.gold for a, c in zip(row["greedy"], data[split], strict=True)),
                                 metrics["greedy_correct"])
            pairs = lora.intervention(data["test"], data["swapped"],
                                      records[model]["test"]["constrained"],
                                      records[model]["swapped"]["constrained"])
            self.assertEqual(pairs, stats[model]["paired"])
        delta = lora.differences(data["test"], records["base"]["test"]["constrained"],
                                 records["lora"]["test"]["constrained"])
        self.assertEqual(delta, stats["test_comparison"])


if __name__ == "__main__":
    unittest.main()
