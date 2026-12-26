"""Audit compact gold ranks against the published encoder results. No neural stack required."""

import argparse
import json
import re
from pathlib import Path

import numpy as np

from .train_data import examples, fingerprint

BASELINES = ("bi_frozen", "bm25", "dated_rule")
TRAINED = ("bi_random", "bi_hard", "cross_random", "cross_hard")
CONTRASTS = (
    ("bi_hard", "bi_random"),
    ("cross_hard", "cross_random"),
    ("bi_hard", "bi_frozen"),
    ("cascade", "bi_hard"),
)


def decode(strings, count, n):
    if len(strings) != count or any(
        len(row) != n or set(row) - set("12345678") for row in strings
    ):
        raise ValueError("Expected one digit from 1 through 8 per question and seed")
    return np.array([list(row) for row in strings], dtype=int)


def check(value, expected, label):
    if np.shape(value) != np.shape(expected) or not np.allclose(
        value, expected, rtol=0, atol=1e-12
    ):
        raise ValueError(f"Inconsistent metric {label}")


def audit(summary, ranks):
    seeds = summary["seeds"]
    if not seeds or len(set(seeds)) != len(seeds) or seeds != ranks["seeds"]:
        raise ValueError("Mismatched seeds")
    for seed in seeds:
        for arm in TRAINED:
            trial = summary["checkpoints"][str(seed)][arm]
            history = trial["history"]
            if (
                len(history) != summary["epochs"]
                or trial["epoch"] != max(history, key=lambda h: h["dev_mrr"])["epoch"]
            ):
                raise ValueError("Inconsistent dev selection")
    for split in ("train", "dev", "test", "shift"):
        rows = (
            examples("test", year_offset=-40) if split == "shift" else examples(split)
        )
        if summary["splits"][split] != {
            "questions": len(rows),
            "sha256": fingerprint(rows),
        }:
            raise ValueError(f"Unexpected {split} cohort")
    n = len(rows)
    for split in ("test", "shift"):
        hits = {}
        for method in (*BASELINES, *TRAINED, "cascade"):
            digits = ranks[split][method]
            pos = decode(digits, 1 if method in BASELINES else len(seeds), n)
            scores = summary[split]["metrics"][method]
            correct = pos == 1
            hits[method] = correct.astype(float)
            check(correct.mean(), scores["recall_at_1"], method)
            check(correct.mean(axis=1), scores["per_seed_recall_at_1"], method)
            check((pos <= 3).mean(), scores["recall_at_3"], method)
            check(
                correct.reshape(-1, 2).all(axis=1).mean(),
                scores["both_editions_at_1"],
                method,
            )
            check(np.reciprocal(pos.astype(float)).mean(), scores["mrr_at_8"], method)
        for a, b in CONTRASTS:
            name = f"{a}_minus_{b}"
            contrast = summary[split]["contrasts"][name]
            delta = (hits[a] - hits[b]).mean(axis=0).reshape(-1, 2).mean(axis=1)
            check(delta.mean(), contrast["delta_recall_at_1"], name)
            draws = (
                np.random.default_rng(741)
                .choice(delta, size=(5000, len(delta)))
                .mean(axis=1)
            )
            check(
                np.percentile(draws, [2.5, 97.5]),
                contrast["paired_history_percentile_95"],
                name,
            )


def gap_breakdown(ranks):
    """Exploratory diagnostic. Condition on the gap between both relevant dates."""
    rows = examples("test")
    years = [int(re.search(r"\b\d{4}\b", r.documents[r.gold])[0]) for r in rows]
    gaps = np.diff(np.asarray(years).reshape(-1, 2), axis=1).ravel()
    report = {}
    for name, group in [("1–4 years", gaps < 5), ("5–29 years", gaps >= 5)]:
        scores = {}
        for method in TRAINED:
            digits = ranks["test"][method]
            hits = decode(digits, len(ranks["seeds"]), len(rows)) == 1
            both = hits.reshape(len(digits), -1, 2).all(axis=2)
            scores[method] = float(both[:, group].mean())
        report[name] = {"histories": int(group.sum()), "both_editions_at_1": scores}
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/v2"))
    p.add_argument(
        "--gaps", action="store_true", help="Show paired accuracy by date separation"
    )
    args = p.parse_args()
    root = args.root
    summary = json.loads((root / "training.json").read_text())
    ranks = json.loads((root / "train_ranks.json").read_text())
    audit(summary, ranks)
    if args.gaps:
        print(json.dumps(gap_breakdown(ranks), ensure_ascii=False, indent=2))
    print(
        "Verified cohorts, checkpoint selection, rank metrics and all paired intervals."
    )


if __name__ == "__main__":
    main()
