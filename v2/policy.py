"""Cost-aware retrieval, with an optional second decision after neural search.

Only the trainer sees counterfactual outcomes. Calls to route() require one cheap
feature record and a callback for features that require a neural search.
"""
import argparse
import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from memroute.search import bm25

from .public import ACTIONS, ROWS, cheap_features, hybrid_features, neural_rankings, reranking

QUERY = ("words", "unique", "temporal")
CHEAP = QUERY + ("turns", "bm25_top", "bm25_gap", "bm25_ratio", "bm25_hits", "bm25_overlap")
DEEP = CHEAP + ("hybrid_top", "hybrid_gap", "hybrid_overlap")
SPLIT = 2
N = len(ACTIONS)
THRESHOLD = 0.70
SEEDS = (72, 73, 74, 75, 76)
COUNTS = {"locomo": 1527, "longmemeval": 470}
METRICS = ("recall", "all_evidence", "tokens", "turns", "ndcg", "rr")
if ACTIONS != ("bm25_3", "bm25_5", "dense_5", "hybrid_3", "hybrid_5", "rerank_5"):
    raise RuntimeError("Inconsistent public retrieval action order")
NEURAL = np.array([0, 0, 1, 1, 1, 1])
RERANK = np.array([0, 0, 0, 0, 0, 1])


def matrix(features, fields):
    x = np.asarray([[item[k] for k in fields] for item in features], dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite feature")
    return x


@dataclass
class Cohort:
    features: list
    groups: np.ndarray
    previously_sampled: np.ndarray
    outcomes: dict

    @classmethod
    def from_rows(cls, rows):
        if not rows or len({r["id"] for r in rows}) != len(rows):
            raise ValueError("Empty cohort or duplicate question")
        values = {
            k: np.asarray([[r["actions"][a][k] for a in ACTIONS] for r in rows], dtype=float)
            for k in METRICS
        }
        for k, v in values.items():
            if not np.isfinite(v).all() or (v < 0).any() or (k not in ("turns", "tokens") and (v > 1).any()):
                raise ValueError(f"Invalid {k}")
        if not np.array_equal(values["all_evidence"], values["recall"] == 1):
            raise ValueError("Inconsistent evidence label")
        budgets = np.asarray([int(a[-1]) for a in ACTIONS])
        if not np.all(values["turns"] == budgets):
            raise ValueError("Unexpected number of returned turns")
        cost = 0.01 * values["turns"] + 0.01 * NEURAL + 0.04 * RERANK
        values.update(cost=cost, utility=values["recall"] - cost)
        return cls(
            [r["features"] for r in rows], np.array([r["group"] for r in rows]),
            np.array([r["seen_v1"] for r in rows], dtype=bool), values,
        )

    @property
    def targets(self):
        return np.column_stack((self.outcomes["utility"], self.outcomes["all_evidence"]))


def estimator(name, seed):
    if name == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=10))
    if name == "cart":
        return DecisionTreeRegressor(max_depth=4, min_samples_leaf=16, random_state=seed)
    if name == "mlp":
        model = MLPRegressor(
            hidden_layer_sizes=(24, 12), activation="tanh", random_state=seed,
            alpha=1.0, max_iter=1000, batch_size="auto", learning_rate_init=0.005,
        )
        return make_pipeline(StandardScaler(), model)
    if name == "extra":
        return ExtraTreesRegressor(
            n_estimators=48, max_depth=8, min_samples_leaf=10, random_state=seed, n_jobs=1,
        )
    raise ValueError(name)


def pick(predictions, first=0):
    """Return action and predicted complete evidence probability for each row."""
    actions = first + predictions[:, first:N].argmax(axis=1)
    p = predictions[np.arange(len(actions)), actions + N]
    return actions, p.clip(0, 1)


@dataclass
class Cascade:
    cheap_model: object
    deep_model: object
    first_fields: tuple = CHEAP

    @classmethod
    def direct(cls, data, train, model="ridge", seed=72):
        """Select an action in one step using only BM25 and question features."""
        x = matrix([data.features[i] for i in train], CHEAP)
        return cls(estimator(model, seed).fit(x, data.targets[train]), None)

    @classmethod
    def fit(cls, data, train, seed=72, first_fields=CHEAP):
        if first_fields not in (QUERY, CHEAP):
            raise ValueError("Stage one must use cheap features only")
        y = data.targets[train]
        examples = [data.features[i] for i in train]
        first = estimator("extra", seed).fit(matrix(examples, first_fields), y)
        second = estimator("extra", seed).fit(matrix(examples, DEEP), y)
        return cls(first, second, first_fields)

    def decide(self, cheap, load_deep, threshold=THRESHOLD):
        """Pass only unresolved row indices to the next stage. No test labels."""
        if not 0 <= threshold <= 1:
            raise ValueError("Invalid confidence threshold")
        chosen, confidence = pick(self.cheap_model.predict(matrix(cheap, self.first_fields)))
        if self.deep_model is None:
            return chosen, confidence
        need = np.flatnonzero((chosen >= SPLIT) | (confidence < threshold))
        if len(need):
            rich = matrix(load_deep(need), DEEP)
            if len(rich) != len(need):
                raise ValueError("Expected one enriched record per escalation")
            chosen[need], confidence[need] = pick(self.deep_model.predict(rich), first=SPLIT)
        return chosen, confidence

    def route(self, cheap_features, load_deep):
        """Route one request. The callback returns the three hybrid features."""
        def fetch(_):
            return [{**cheap_features, **load_deep()}]

        actions, confidence = self.decide([cheap_features], fetch)
        return ACTIONS[actions[0]], float(confidence[0])

    def search(self, engine, query, texts, shortlist=0):
        """Execute one route. Return original, zero-based turn indices."""
        if len(texts) < 5 or (shortlist != 0 and shortlist < 10):
            raise ValueError("Require >=5 turns and a shortlist of zero or >=10")
        sparse = bm25(query, texts)
        ranks = {"bm25": sparse}

        def enrich():
            dense, hybrid = neural_rankings(engine, query, texts, sparse, shortlist)
            ranks.update(dense=dense, hybrid=hybrid)
            return hybrid_features(sparse, hybrid)

        action, confidence = self.route(cheap_features(query, texts, sparse), enrich)
        method, k = action.rsplit("_", 1)
        if method != "bm25" and "hybrid" not in ranks:
            enrich()
        if method == "rerank":
            ranks[method] = reranking(engine, query, texts, ranks["hybrid"], shortlist)
        return {
            "action": action, "p_all_evidence": confidence,
            "indices": [i for i, _ in ranks[method][:int(k)]],
        }


def grouped_splits(groups, dataset):
    """No peeking at labels, question category or per-group model scores."""
    n = len(set(groups))
    if n < 2:
        raise ValueError("At least two groups required")
    splitter = LeaveOneGroupOut() if dataset == "locomo" else GroupKFold(n_splits=min(5, n))
    return list(splitter.split(groups, groups=groups))


def predictions(data, dataset, seed, *, source=None, primary_only=False):
    """Each index in data is evaluated exactly once, including in transfer mode."""
    if source is None:
        source = data
        folds = grouped_splits(data.groups, dataset)
    else:
        if set(source.groups) & set(data.groups):
            raise ValueError("Overlapping source and target groups")
        folds = [(np.arange(len(source.groups)), np.arange(len(data.groups)))]
    n = len(data.groups)
    out = {}
    covered = np.zeros(n, dtype=int)

    def store(name, test, pair):
        if name not in out:
            out[name] = (np.full(n, -1, int), np.full(n, np.nan))
        out[name][0][test], out[name][1][test] = pair

    for train, test in folds:
        covered[test] += 1
        if set(source.groups[train]) & set(data.groups[test]):
            raise ValueError("Group leaked across a fold boundary")
        examples = [data.features[i] for i in test]

        def rich(rows):
            return [examples[i] for i in rows]

        cascade = Cascade.fit(source, train, seed)
        store("two_stage", test, cascade.decide(examples, rich))
        if primary_only:
            continue
        store("no_confidence_gate", test, cascade.decide(examples, rich, threshold=0.0))
        cheap = matrix(examples, CHEAP)
        store("one_stage", test, pick(cascade.cheap_model.predict(cheap)))
        x = matrix([source.features[i] for i in train], CHEAP)
        y = source.targets[train]
        for name in ("ridge", "cart", "mlp"):
            direct = Cascade.direct(source, train, model=name, seed=seed)
            store(name, test, direct.decide(examples, rich))
        # Query alone at the first gate. The second model and rankers do not change.
        q = estimator("extra", seed).fit(x[:, :len(QUERY)], y)
        query_gate = Cascade(q, cascade.deep_model, QUERY)
        store("query_gate", test, query_gate.decide(examples, rich))
        # Training-only reference estimate of evidence completeness for a fixed action.
        constant = np.broadcast_to(y.mean(axis=0), (len(test), 2 * N))
        store("train_best_fixed", test, pick(constant))
    if not np.all(covered == 1):
        raise ValueError("Incomplete evaluation")
    return out


def calibration(confidence, label):
    """Brier and fixed-width ECE, including confidence 1 in the last bin."""
    p, y = np.asarray(confidence), np.asarray(label)
    bins = 10
    if (p.shape != y.shape or p.ndim != 1 or not len(p)
            or not np.all((p >= 0) & (p <= 1)) or not np.all(np.isin(y, [0, 1]))):
        raise ValueError("Invalid calibration inputs")
    bucket = np.minimum((p * bins).astype(int), bins - 1)
    sizes = np.bincount(bucket, minlength=bins)
    residuals = np.bincount(bucket, weights=p - y, minlength=bins)
    return {
        "brier": float(np.mean((p - y) ** 2)), "ece10": float(np.abs(residuals).sum() / len(y)),
        "mean_confidence": float(p.mean()), "bin_sizes": sizes.tolist(),
        "bin_probability_sums": np.bincount(bucket, weights=p, minlength=bins).tolist(),
        "bin_successes": np.bincount(bucket, weights=y, minlength=bins).astype(int).tolist(),
    }


def paired_ci(values, reference, groups, draws=5000):
    """Percentile CI of the query-weighted difference, resampling intact groups."""
    delta = np.asarray(values) - np.asarray(reference)
    _, ids = np.unique(groups, return_inverse=True)
    if len(ids) != len(delta) or len(set(ids)) < 2 or draws < 1:
        raise ValueError("Need aligned values, at least two groups and positive draws")
    size, total = np.bincount(ids), np.bincount(ids, weights=delta)
    rng = np.random.default_rng(72)
    batched = []
    for start in range(0, draws, 256):
        pick_idx = rng.integers(len(size), size=(min(draws - start, 256), len(size)))
        batched.extend(total[pick_idx].sum(axis=1) / size[pick_idx].sum(axis=1))
    return {
        "mean_delta": float(delta.mean()), "ci95": np.quantile(batched, [0.025, 0.975]).tolist(),
        "positive": int((delta > 0).sum()), "ties": int((delta == 0).sum()),
        "negative": int((delta < 0).sum()), "draws": draws, "seed": 72,
    }


def selected(data, actions):
    ix = np.arange(len(actions)), actions
    return {k: v[ix] for k, v in data.outcomes.items()}


def summarize(data, actions, confidence=None):
    values = selected(data, actions)
    report = {k: float(v.mean()) for k, v in values.items()}
    report.update(
        neural_rate=float(NEURAL[actions].mean()), rerank_rate=float(RERANK[actions].mean()),
        choices=dict(Counter(ACTIONS[i] for i in actions)),
    )
    if confidence is not None:
        report["calibration"] = calibration(confidence, values["all_evidence"])
    return report


def evaluate(data, dataset, other=None):
    n = len(data.groups)
    methods = {name: summarize(data, np.full(n, i)) for i, name in enumerate(ACTIONS)}
    # These two ceilings use target labels and cannot be deployed.
    for metric in ("recall", "utility"):
        methods["oracle_" + metric] = summarize(data, data.outcomes[metric].argmax(axis=1))
    predictions_oof = predictions(data, dataset, SEEDS[0])
    for name, pair in predictions_oof.items():
        methods[name] = summarize(data, *pair)
    if other is not None:
        transfer = predictions(data, dataset, SEEDS[0], source=other, primary_only=True)
        methods["transfer"] = summarize(data, *transfer["two_stage"])
    chosen, confidence = predictions_oof["two_stage"]
    primary = selected(data, chosen)
    paired = {}
    by_penalty = {}
    for baseline in ("hybrid_5", "rerank_5"):
        fixed = selected(data, np.full(n, ACTIONS.index(baseline)))
        paired[baseline] = {
            k: paired_ci(primary[k], fixed[k], data.groups)
            for k in ("utility", "recall", "all_evidence", "tokens")
        }
        by_penalty[baseline] = {
            str(scale): float(np.mean(
                (primary["recall"] - fixed["recall"]) - scale * (primary["cost"] - fixed["cost"])
            )) for scale in (0, 0.5, 1, 2)
        }
    sensitivity = []
    for seed in SEEDS:
        pair = predictions_oof["two_stage"] if seed == SEEDS[0] else predictions(
            data, dataset, seed, primary_only=True
        )["two_stage"]
        result = summarize(data, *pair)
        sensitivity.append({"seed": seed, **{k: result[k] for k in ("recall", "utility", "tokens")}})
    def subset(mask):
        extra = {}
        if mask.any():
            for name in ("two_stage", "hybrid_5", "rerank_5"):
                metrics = primary if name == "two_stage" else selected(data, np.full(n, ACTIONS.index(name)))
                extra[name] = {k: float(values[mask].mean()) for k, values in metrics.items()}
        return {"n": int(mask.sum()), "methods": extra}

    stopped = chosen < SPLIT
    stop_report = subset(stopped)
    if stopped.any():
        stop_report["mean_confidence"] = float(confidence[stopped].mean())
    return {
        "n": n, "groups": len(set(data.groups)),
        "fold_sizes": [len(te) for _, te in grouped_splits(data.groups, dataset)],
        "methods": methods, "paired_two_stage_minus_fixed": paired,
        "utility_delta_at_cost_multiplier": by_penalty, "seed_sensitivity": sensitivity,
        "outside_v1": subset(~data.previously_sampled),
        "outside_v1_groups": subset(~np.isin(data.groups, data.groups[data.previously_sampled])),
        "sparse_stops": stop_report,
    }


def load_cohorts(path=ROWS):
    groups = {key: [] for key in COUNTS}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        groups[row["dataset"]].append(row)
    if {k: len(v) for k, v in groups.items()} != COUNTS:
        raise ValueError("Expected the complete public replay. Run python -m v2.public first.")
    cohorts = {k: Cohort.from_rows(v) for k, v in groups.items()}
    for cohort in cohorts.values():
        if cohort.previously_sampled.sum() != 60:
            raise ValueError("Expected 60 previously sampled questions per corpus")
    return cohorts


def run(path):
    cohorts = load_cohorts(path)
    return {
        "schema_version": 2, "row_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "seeds": list(SEEDS), "primary": "two_stage vs hybrid_5, seed 72, utility",
        "min_stop_confidence": THRESHOLD,
        "inputs": {"first_stage": CHEAP, "second_stage": DEEP},
        "datasets": {
            k: evaluate(cohorts[k], k, cohorts["longmemeval" if k == "locomo" else "locomo"])
            for k in COUNTS
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, default=ROWS)
    parser.add_argument("--out", type=Path, default=Path("runs/v2/policy.json"))
    args = parser.parse_args()
    report = run(args.rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for name, dataset in report["datasets"].items():
        print(name, dataset["n"], dataset["paired_two_stage_minus_fixed"]["hybrid_5"]["utility"])


if __name__ == "__main__":
    main()
