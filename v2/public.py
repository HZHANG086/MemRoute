"""Paired public retrieval replay. No conversation content in the result files."""
import argparse
import hashlib
import json
import math
import os
import tempfile
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

from membench.reader import tokenizer
from memroute.public_eval import PUBLIC, locomo, longmemeval, read_rows, sample
from memroute.search import Search, _terms, bm25, fuse
from tools.fetch_data import SOURCES, digest
from tools.fetch_models import ASSETS

ACTIONS = ("bm25_3", "bm25_5", "dense_5", "hybrid_3", "hybrid_5", "rerank_5")
ROWS = Path(".cache/v2-public-rows.jsonl")
DEFAULT_REPORT = Path("runs/v2/public.json")


def identifier(dataset, uid):
    return hashlib.sha256(f"{dataset}/{uid}".encode()).hexdigest()[:24]


def connected_groups(records):
    """Group overlapping answer sessions transitively, ignoring distractors."""
    parent = {}
    owners = {}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for case in records:
        uid = case["question_id"]
        if uid.endswith("_abs"):
            continue
        if uid in parent:
            raise ValueError("Duplicate question id")
        parent[uid] = uid
        for sid in case["answer_session_ids"]:
            prior = owners.setdefault(sid, uid)
            parent[find(uid)] = find(prior)
    return {uid: find(uid) for uid in parent}


def cheap_features(query, texts, sparse):
    """Observable after the corresponding ranker. Scores are sorted high to low."""
    terms = _terms(query)
    words = set(terms)
    top = sparse[0][1]
    gap = top - (sparse[1][1] if len(sparse) > 1 else 0)
    common = words.intersection(_terms(texts[sparse[0][0]]))
    temporal = {"when", "year", "before", "after", "date", "month", "day"}
    return dict(
        words=len(terms), unique=len(words), temporal=int(bool(temporal & words)),
        turns=len(texts), bm25_top=top, bm25_gap=gap,
        bm25_ratio=gap / top if top > 0 else 0.0,
        bm25_hits=sum(s > 0 for _, s in sparse),
        bm25_overlap=len(common) / max(1, len(words)),
    )


def hybrid_features(sparse, hybrid):
    overlap = {i for i, _ in sparse[:5]}.intersection(i for i, _ in hybrid[:5])
    return dict(
        hybrid_top=hybrid[0][1],
        hybrid_gap=hybrid[0][1] - (hybrid[1][1] if len(hybrid) > 1 else 0),
        hybrid_overlap=len(overlap) / 5,
    )


def features(query, texts, sparse, hybrid):
    return {**cheap_features(query, texts, sparse), **hybrid_features(sparse, hybrid)}


def metrics(gold, ranked, k):
    """Binary nDCG at the action budget. Missed gold turns still count."""
    if not gold or k < 1 or len(set(ranked)) != len(ranked):
        raise ValueError("Bad gold labels, budget or ranking")
    hits = [r for r, i in enumerate(ranked[:k], 1) if i in gold]
    ideal = sum(1 / math.log2(r + 1) for r in range(1, min(len(gold), k) + 1))
    return dict(
        recall=len(hits) / len(gold), all_evidence=int(len(hits) == len(gold)),
        ndcg=sum(1 / math.log2(r + 1) for r in hits) / ideal,
        rr=1 / hits[0] if hits else 0.0,
    )


def window(query, text, width=24):
    """Maximize distinct query terms in a contiguous window, breaking ties by position."""
    if width < 0:
        raise ValueError("Negative word budget")
    if width == 0:
        return text
    role, separator, content = text.partition(": ")
    if not separator or role not in {"user", "assistant", "system", "tool"}:
        role, separator, content = "", "", text
    words = content.split()
    if len(words) <= width:
        return text
    terms = {t for t in _terms(query) if len(t) >= 3}
    matches = [terms.intersection(_terms(word)) for word in words]
    counts = Counter(t for keys in matches[:width] for t in keys)
    best, pos = len(counts), 0
    for end in range(width, len(words)):
        for term in matches[end - width]:
            counts[term] -= 1
            if not counts[term]:
                del counts[term]
        for term in matches[end]:
            counts[term] += 1
        if len(counts) > best:
            best, pos = len(counts), end - width + 1
    return role + separator + " ".join(words[pos : pos + width])


def neural_rankings(engine, query, texts, sparse, shortlist, window_words=24):
    """Map all rank indices back to the original turn positions."""
    pool = [i for i, _ in sparse[:shortlist]] if shortlist else list(range(len(texts)))
    candidates = [texts[i] for i in pool]
    views = [window(query, t, window_words) for t in candidates] if shortlist else candidates
    dense = engine.rank(query, views, "dense", len(pool))
    combined = fuse(bm25(query, candidates) if shortlist else sparse, dense)
    dense = [(pool[i], s) for i, s in dense]
    hybrid = [(pool[i], s) for i, s in combined]
    return dense, hybrid


def reranking(engine, query, texts, hybrid, shortlist=0, window_words=24):
    ids = [i for i, _ in hybrid[:10]]
    width = window_words if shortlist else 0
    scores = engine._features([(query, window(query, texts[i], width)) for i in ids], pair=True)
    return sorted(zip(ids, map(float, scores), strict=True), key=lambda x: (-x[1], x[0]))


def rankings(engine, query, texts, shortlist, window_words=24):
    """Use the same neural pools and top-ten rerank as the v1 study."""
    sparse = bm25(query, texts)
    dense, hybrid = neural_rankings(engine, query, texts, sparse, shortlist, window_words)
    rerank = reranking(engine, query, texts, hybrid, shortlist, window_words)
    return dict(bm25=sparse, dense=dense, hybrid=hybrid, rerank=rerank)


def score(case, engine, dataset, seen, group, count, window_words=24):
    ranks = rankings(engine, case.query, case.texts, 20 if dataset == "longmemeval" else 0, window_words)
    x = features(case.query, case.texts, ranks["bm25"], ranks["hybrid"])
    ids = {method: [i for i, _ in rows[:20]] for method, rows in ranks.items()}
    tokens = {i: count(case.texts[i]) for ranking in ids.values() for i in ranking[:5]}
    actions = {}
    for action in ACTIONS:
        method, budget = action.rsplit("_", 1)
        selected = ids[method][:int(budget)]
        actions[action] = dict(**metrics(case.relevant, selected, int(budget)),
                               turns=len(selected), tokens=sum(tokens[i] for i in selected))
    return dict(
        id=identifier(dataset, case.uid), dataset=dataset, stratum=case.group,
        group=identifier(dataset + "-cluster", group), seen_v1=case.uid in seen, features=x,
        relevant=len(case.relevant), actions=actions,
        at10={m: metrics(case.relevant, r, 10) for m, r in ids.items()},
        bm25_at20=metrics(case.relevant, ids["bm25"], 20),
    )


def model_manifest(verify):
    manifest = {}
    for role, (name, revision, graph, codec) in ASSETS.items():
        files = {"model.onnx": graph, "tokenizer.json": codec}
        if verify:
            for fname, expected in files.items():
                if digest(Path(".cache/models") / role / fname) != expected:
                    raise ValueError(f"Unexpected weights for {role}. Run tools/fetch_models.py.")
        manifest[role] = dict(name=name, revision=revision, sha256=files)
    return manifest


def v1_cohort(cases):
    # Sampling consumes only the stratum and position. Avoid retaining 360 archives.
    lean = (replace(row, query="", texts=(), relevant=frozenset()) for row in cases)
    old, _ = sample(lean, 60, 72)
    seen = {case.uid for case in old}
    old_hash = hashlib.sha256("\n".join(c.uid for c in old).encode()).hexdigest()
    return seen, old_hash


class ReplaySearch(Search):
    """Bound padding and peak activations in large LongMemEval-S archives."""

    small_batches = False

    def _features(self, items, pair=False):
        if not self.small_batches or len(items) <= 3:
            return super()._features(items, pair)
        order = sorted(range(len(items)), key=lambda i: len(items[i][-1] if pair else items[i]))
        output = [None] * len(items)
        for start in range(0, len(order), 3):
            ids = order[start : start + 3]
            scores = super()._features([items[i] for i in ids], pair)
            for idx, value in zip(ids, scores, strict=True):
                output[idx] = value
        return output


def replay(data_dir, path, window_words=24):
    if window_words < 0:
        raise ValueError("Negative window size")
    start = time.perf_counter()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    model_manifest(verify=True)
    count = tokenizer("cl100k_base")
    engine = ReplaySearch(persistent=False)
    engine._faiss.omp_set_num_threads(2)
    path.parent.mkdir(exist_ok=True, parents=True)
    meta = {}
    try:
        with path.open("w", encoding="utf-8") as f:
            for dataset, adapter in [("locomo", locomo), ("longmemeval", longmemeval)]:
                source = data_dir / PUBLIC[dataset]
                if digest(source) != SOURCES[dataset][2]:
                    raise ValueError(f"Wrong source for {dataset}")
                seen, old_hash = v1_cohort(adapter(read_rows(source), Counter()))
                groups = connected_groups(read_rows(source)) if dataset == "longmemeval" else {}
                excluded = Counter()
                engine.small_batches = dataset == "longmemeval"
                engine._cache.clear()
                for n, case in enumerate(adapter(read_rows(source), excluded), 1):
                    group = groups[case.uid] if groups else case.uid.split("/")[0]
                    row = score(case, engine, dataset, seen, group, count, window_words)
                    f.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
                    if n == 1 or n % (10 if engine.small_batches else 50) == 0:
                        f.flush()
                        print(dataset, n, round(time.perf_counter() - start, 1), "s", flush=True)
                meta[dataset] = dict(input_sha256=SOURCES[dataset][2], excluded=dict(excluded),
                                     v1_sample_sha256=old_hash,
                                     neural_window_words=window_words if dataset == "longmemeval" else 0)
                f.flush()
    finally:
        engine.close()
    path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def paired(rows, baseline, seed, draws=5000):
    """Resample complete clusters and preserve the mean per question estimand."""
    totals, sizes = Counter(), Counter()
    deltas = []
    for row in rows:
        actions = row["actions"]
        diff = actions["rerank_5"]["recall"] - actions[baseline]["recall"]
        group = row["group"]
        totals[group] += diff
        sizes[group] += 1
        deltas.append(diff)
    groups = sorted(sizes, key=lambda g: (sizes[g], totals[g]))
    if len(groups) < 2:
        raise ValueError("At least two independent clusters required")
    frequency = Counter((sizes[g], totals[g]) for g in groups)
    counts = [[n, value, repeats] for (n, value), repeats in frequency.items()]
    return dict(
        **cluster_stats(counts, seed, draws), cluster_counts=counts,
        wins=sum(x > 0 for x in deltas), ties=deltas.count(0), losses=sum(x < 0 for x in deltas),
    )


def cluster_stats(counts, seed, draws=5000):
    """Repeat all uncertainty calculations directly from archived cluster counts."""
    import numpy as np

    groups = [(n, d) for n, d, k in counts for _ in range(k)]
    ns = np.array([n for n, _ in groups], dtype=int)
    sums = np.array([d for _, d in groups], dtype=float)
    if len(groups) < 2 or min(ns) < 1 or draws < 1:
        raise ValueError("Invalid cluster counts or bootstrap size")
    rng = np.random.default_rng(seed)
    samples = []
    for start in range(0, draws, 256):
        picks = rng.integers(len(groups), size=(min(256, draws - start), len(groups)))
        samples.extend(sums[picks].sum(1) / ns[picks].sum(1))

    # Exchange methods over an entire cluster. This tests swap symmetry.
    target = abs(sums.sum()) - 1e-10
    exact = len(groups) <= 16
    trials = 2 ** len(groups) if exact else 20000
    extreme = 0
    for start in range(0, trials, 256):
        stop = min(start + 256, trials)
        if exact:
            bits = (np.arange(start, stop)[:, None] >> np.arange(len(groups))) & 1
        else:
            bits = rng.integers(2, size=(stop - start, len(groups)))
        simulated = ((2 * bits - 1) * sums).sum(1)
        extreme += int((np.abs(simulated) >= target).sum())
    return dict(
        delta_recall=float(sums.sum() / ns.sum()),
        bootstrap95=np.quantile(samples, [0.025, 0.975]).tolist(),
        bootstrap_draws=draws, seed=seed,
        group_sign_flip_p=extreme / trials if exact else (1 + extreme) / (1 + trials),
        sign_flips=trials, exact=exact,
    )


def adjust_holm(tests):
    ordered = sorted(tests, key=lambda row: row["group_sign_flip_p"])
    high = 0
    for i, test in enumerate(ordered):
        high = max(high, (len(ordered) - i) * test["group_sign_flip_p"])
        test["holm_p"] = min(1.0, high)


def averages(items):
    items = list(items)
    if not items:
        raise ValueError("Empty cohort")
    return {k: math.fsum(r[k] for r in items) / len(items) for k in items[0]}


def summarize(rows):
    groups = Counter(r["group"] for r in rows)
    return dict(
        n=len(rows), groups=len(groups), min_group_n=min(groups.values()),
        max_group_n=max(groups.values()),
        candidate_occurrences=sum(r["features"]["turns"] for r in rows),
        relevant_occurrences=sum(r["relevant"] for r in rows),
        methods={a: averages(r["actions"][a] for r in rows) for a in ACTIONS},
        at10={m: averages(r["at10"][m] for r in rows) for m in rows[0]["at10"]},
        bm25_at20=averages(r["bm25_at20"] for r in rows),
    )


def split_summary(rows):
    return dict(n=len(rows), groups=len({r["group"] for r in rows}),
                recall_at_5={a: math.fsum(r["actions"][a]["recall"] for r in rows) / len(rows)
                             for a in ACTIONS if a.endswith("_5")})


def stage_losses(row):
    """Decompose missing Recall@5 using nested candidate pools and gold labels."""
    budget = min(1.0, 5 / row["relevant"])
    pool = row["bm25_at20"]["recall"] if row["dataset"] == "longmemeval" else 1.0
    shortlist = min(budget, pool)
    rerank_pool = min(budget, row["at10"]["hybrid"]["recall"])
    observed = row["actions"]["rerank_5"]["recall"]
    if not 0 <= observed <= rerank_pool <= shortlist <= budget <= 1:
        raise ValueError("Inconsistent candidate pools")
    return dict(
        budget_limit=1.0 - budget,
        shortlist_loss=budget - shortlist,
        fusion_cutoff_loss=shortlist - rerank_pool,
        reranking_loss=rerank_pool - observed,
    )


def dataset_summary(dataset, rows, metadata):
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate question id")
    if len(rows) != {"locomo": 1527, "longmemeval": 470}[dataset]:
        raise ValueError("Unexpected eligible count")
    if sum(row["seen_v1"] for row in rows) != 60:
        raise ValueError("Missing v1 cohort")
    if metadata["input_sha256"] != SOURCES[dataset][2]:
        raise ValueError("Input hash mismatch")
    old_groups = {r["group"] for r in rows if r["seen_v1"]}
    strata = sorted({r["stratum"] for r in rows})
    oracle = [max(act["recall"] for act in row["actions"].values()) for row in rows]
    return dict(
        **summarize(rows), **metadata,
        bm25_shortlist=20 if dataset == "longmemeval" else None,
        grouping="dialogue" if dataset == "locomo" else "connected_answer_sessions",
        encoder_batch_cap=32 if dataset == "locomo" else 3,
        encoder_max_length=256,
        rerank_recall_loss=averages(stage_losses(r) for r in rows),
        more_than_five_gold=sum(r["relevant"] > 5 for r in rows),
        strata={s: split_summary([r for r in rows if r["stratum"] == s]) for s in strata},
        overlap={
            "seen_v1": split_summary([r for r in rows if r["seen_v1"]]),
            "other_questions": split_summary([r for r in rows if not r["seen_v1"]]),
            "questions_in_groups_absent_from_v1": sum(r["group"] not in old_groups for r in rows),
        },
        hindsight=dict(best_action_mean_recall=math.fsum(oracle) / len(rows),
                       none_retrieved_any=oracle.count(0),
                       none_retrieved_all=sum(r < 1 for r in oracle)),
        contrasts={"rerank_5_minus_" + base: paired(rows, base, seed=72)
                   for base in ["hybrid_5", "bm25_5"]},
    )


def report(path):
    data = json.loads(path.with_suffix(".meta.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if any(row["dataset"] not in PUBLIC for row in rows):
        raise ValueError("Invalid dataset name")
    datasets = {
        d: dataset_summary(d, [r for r in rows if r["dataset"] == d], data[d])
        for d in PUBLIC
    }
    adjust_holm([t for case in datasets.values() for t in case["contrasts"].values()])
    return dict(
        schema_version=2, task="turn_retrieval", row_count=len(rows),
        scoring_unit="question", evidence_tokenizer="cl100k_base",
        row_sha256=digest(path), model_manifest=model_manifest(verify=False), datasets=datasets,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(".cache/data"))
    parser.add_argument("--rows", type=Path, default=ROWS)
    parser.add_argument("--out", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--lme-window-words", type=int, default=24,
                        help="Neural view per LME turn, 0 for the full text up to encoder truncation")
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    metadata = args.rows.with_suffix(".meta.json")
    paths = [args.rows, metadata, args.out, *(args.data_dir / f for f in PUBLIC.values())]
    if len({p.resolve() for p in paths}) != len(paths):
        parser.error("Use separate paths for inputs, local rows, metadata and output.")
    if args.summarize_only:
        results = report(args.rows)
    else:
        # Do not replace a good replay with an interrupted run.
        args.rows.parent.mkdir(exist_ok=True, parents=True)
        with tempfile.TemporaryDirectory(dir=args.rows.parent) as scratch:
            staging = Path(scratch) / "rows.jsonl"
            replay(args.data_dir, staging, args.lme_window_words)
            results = report(staging)
            staging.replace(args.rows)
            staging.with_suffix(".meta.json").replace(metadata)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for name, ds in results["datasets"].items():
        print(name, ds["n"], "questions", ds["groups"], "groups")
        for a, values in ds["methods"].items():
            print(f"  {a:<10} Recall {values['recall']:.4f}   nDCG {values['ndcg']:.4f}")
    print("Saved", args.out)


if __name__ == "__main__":
    main()
