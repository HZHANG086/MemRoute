"""Learn a policy from train-only counterfactual rewards. No model pickle needed."""

from collections import Counter
from statistics import mean

from .metrics import measure
from .policy import ACTIONS, Archive, apply


def collect(episodes, engine, token_mode):
    actions = ACTIONS if engine.mode == "neural" else ACTIONS[:-1]
    data = []
    for e in episodes:
        a = Archive.build(e["history"])
        q, ctx = e["question"], e["context"]
        values = {}
        for action in actions:
            decision = apply(action, a, q, ctx, engine)
            values[action] = measure(e, decision, token_mode)["utility"]
        data.append(
            dict(
                id=e["id"], features=a.signals(q, ctx), rewards=values, label=max(values, key=values.get)
            )
        )
    return data


class Policy:
    """JSON-only inference for a reward tree or a linear contextual bandit."""

    def __init__(self, spec):
        self.spec = spec

    def scores(self, features):
        spec = self.spec
        x = [features[k] for k in spec["features"]]
        if spec["type"] == "linucb":
            z = [1] + [(v - m) / s for v, m, s in zip(x, spec["center"], spec["scale"])]
            return [sum(a * b for a, b in zip(z, w)) for w in spec["weights"]]
        node = spec["tree"]
        while "scores" not in node:
            node = node["left" if x[node["column"]] <= node["cut"] else "right"]
        return node["scores"]

    def choose(self, features):
        values = self.scores(features)
        return self.spec["actions"][max(range(len(values)), key=values.__getitem__)]


def fit_tree(data, depth, seed):
    from sklearn.tree import DecisionTreeRegressor

    keys = sorted(data[0]["features"])
    actions = list(data[0]["rewards"])
    x = [[row["features"][k] for k in keys] for row in data]
    rewards = [[row["rewards"][key] for key in actions] for row in data]
    reg = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=5, random_state=seed)
    tree = reg.fit(x, rewards).tree_

    def encode(i):
        if tree.children_left[i] == -1:
            return {"scores": tree.value[i, :, 0].tolist(), "n": int(tree.n_node_samples[i])}
        return {
            "column": int(tree.feature[i]),
            "cut": float(tree.threshold[i]),
            "left": encode(tree.children_left[i]),
            "right": encode(tree.children_right[i]),
        }

    return Policy(
        {"type": "tree", "features": keys, "actions": actions, "depth": depth, "tree": encode(0)}
    )


def fit_bandit(train):
    """One pass of disjoint LinUCB. Observe only the chosen action's simulated reward."""
    import numpy as np

    keys = sorted(train[0]["features"])
    actions = list(train[0]["rewards"])
    X = np.array([[r["features"][k] for k in keys] for r in train], dtype=float)
    mu, scale = X.mean(0), X.std(0)
    scale[scale < 1.0e-6] = 1.0
    X = np.column_stack((np.ones(len(train)), (X - mu) / scale))
    d = X.shape[1]
    inv = [np.eye(d) for _ in actions]
    b = [np.zeros(d) for _ in actions]
    counts = Counter()
    for row, x in zip(train, X):
        scores = [x @ a @ y + 0.45 * np.sqrt(max(0.0, x @ a @ x)) for a, y in zip(inv, b)]
        i = int(np.argmax(scores))
        reward = row["rewards"][actions[i]]
        counts[actions[i]] += 1
        v = inv[i] @ x
        inv[i] -= np.outer(v, v) / (1.0 + x @ v)
        b[i] += reward * x
    return Policy(
        dict(
            type="linucb",
            features=keys,
            actions=actions,
            exploration=0.45,
            weights=[(a @ y).tolist() for a, y in zip(inv, b)],
            counts=dict(counts),
            center=mu.tolist(),
            scale=scale.tolist(),
        )
    )


def learn(train, dev, seed):
    candidates = [fit_tree(train, depth, seed) for depth in (2, 3, 4, 6)]

    def quality(p):
        return mean(r["rewards"][p.choose(r["features"])] for r in dev)

    scores = {p.spec["depth"]: quality(p) for p in candidates}
    router = max(candidates, key=quality)
    accuracy = mean(router.choose(r["features"]) == r["label"] for r in dev)
    return (
        router,
        fit_bandit(train),
        dict(
            features=router.spec["features"],
            dev_accuracy=accuracy,
            labels=dict(Counter(r["label"] for r in train)),
            dev_utilities=scores,
            selected_depth=router.spec["depth"],
            dev_utility=quality(router),
        ),
    )
