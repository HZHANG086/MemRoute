"""A separate turn-retrieval policy for grouped LoCoMo cross-validation."""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from statistics import mean

from .public_eval import PUBLIC, locomo, read_rows, sample
from .search import Search

# Method, turn budget, assumed encoder penalty. A selected turn costs 0.01 more.
ACTIONS = {
    "bm25_3": ("bm25", 3, 0.00),
    "hybrid_3": ("hybrid", 3, 0.01),
    "hybrid_5": ("hybrid", 5, 0.01),
    "rerank_5": ("rerank", 5, 0.05),
}


def features(query, turns):
    words = re.findall(r"\w+", query.casefold())
    temporal = {"when", "year", "before", "after", "date", "month", "day"}
    return [len(words), len(set(words)), int(bool(temporal.intersection(words))), turns]


def rewards(engine, case):
    """Compute counterfactual outcomes for evaluation and training labels."""
    ranks = {}
    outcomes = {}
    for action, (method, k, encoder_cost) in ACTIONS.items():
        if method not in ranks:
            ranks[method] = [i for i, _ in engine.rank(case.query, list(case.texts), method, 10)]
        selected = ranks[method][:k]
        hits = len(case.relevant.intersection(selected))
        recall = hits / len(case.relevant)
        cost = 0.01 * len(selected) + encoder_cost
        outcomes[action] = dict(
            recall=recall,
            all_evidence=int(hits == len(case.relevant)),
            cost=cost,
            utility=recall - cost,
            turns=len(selected),
        )
    return outcomes


def choose(cases, outcomes):
    """Predict each question once using only labels from the other dialogues."""
    from sklearn.model_selection import LeaveOneGroupOut
    from sklearn.tree import DecisionTreeRegressor

    x = [features(c.query, len(c.texts)) for c in cases]
    groups = [case.uid.split("/")[0] for case in cases]
    chosen = [None] * len(cases)
    sizes = []
    for train, test in LeaveOneGroupOut().split(x, groups=groups):
        model = DecisionTreeRegressor(max_depth=2, min_samples_leaf=8, random_state=72)
        y = [[outcomes[i][a]["utility"] for a in ACTIONS] for i in train]
        model.fit([x[i] for i in train], y)
        for i, scores in zip(test, model.predict([x[i] for i in test]), strict=True):
            chosen[i] = tuple(ACTIONS)[scores.argmax()]
        sizes.append(len(test))
    if None in chosen:
        raise ValueError("Incomplete conversation split")
    return chosen, sizes


def evaluate(cases, engine):
    if len(set(c.uid for c in cases)) != len(cases):
        raise ValueError("Duplicate question")
    outcomes = [rewards(engine, c) for c in cases]
    chosen, sizes = choose(cases, outcomes)

    def summary(actions):
        selected = [record[a] for record, a in zip(outcomes, actions, strict=True)]
        return {k: mean(item[k] for item in selected) for k in selected[0]}

    return {
        "n": len(cases),
        "n_folds": len(sizes),
        "fold_sizes": sorted(sizes),
        "sample_sha256": hashlib.sha256("\n".join(c.uid for c in cases).encode()).hexdigest(),
        "action_counts": {a: chosen.count(a) for a in ACTIONS},
        "methods": {**{a: summary([a] * len(cases)) for a in ACTIONS}, "grouped_tree": summary(chosen)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/public/route.json"))
    args = parser.parse_args()
    cases, _ = sample(locomo(read_rows(Path(".cache/data") / PUBLIC["locomo"]), Counter()), 60, 72)
    engine = Search()
    try:
        data = evaluate(cases, engine)
    finally:
        engine.close()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"seed": 72, **data}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
