"""Offline text benchmark. Fit on train, select depth on dev, freeze for test."""

import csv
import hashlib
import json
import random
import time
from collections import Counter
from pathlib import Path
from statistics import median

from .corpus import generate
from .memory import consolidate
from .metrics import aggregate, compare, measure
from .policy import BASES, Archive, apply
from .router import collect, learn
from .search import Search


def save_json(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )


def save_rows(path, data):
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in data),
        encoding="utf-8",
    )


def prepare(engine, data, test=False):
    # A fixed batch schedule keeps dynamic quantization reproducible on fresh caches.
    if engine.mode == "lexical":
        return
    engine.warm([r["text"] for e in data for r in e["history"]])
    engine.warm([e["question"] for e in data])
    for e in data:
        q, history = e["question"], e["history"]
        engine.rank(q, [r["text"] for r in consolidate(history, q)[0]], "rerank", 3)
        if test:
            engine.rank(q, [r["text"] for r in history], "rerank", 3)


def evaluate(episodes, engine, cfg, tree, bandit):
    methods = [s for s in BASES if engine.mode == "neural" or s not in ("dense", "hybrid", "rerank")]
    methods.insert(methods.index("router") + 1, "bandit")
    rows = []
    rng = random.Random(cfg["seed"])
    for episode in episodes:
        archive = Archive.build(episode["history"])
        q, ctx = episode["question"], episode["context"]
        order, outputs = methods.copy(), {}
        rng.shuffle(order)
        for strategy in order:
            name, router = ("router", bandit) if strategy == "bandit" else (strategy, tree)
            times = []
            for _ in range(cfg["repeats"]):
                start = time.perf_counter_ns()
                decision = apply(name, archive, q, ctx, engine, router)
                times.append((time.perf_counter_ns() - start) / 1.0e6)
            score = measure(episode, decision, cfg["tokenizer"])
            outputs[strategy] = dict(
                id=episode["id"],
                scenario=episode["scenario"],
                question=q,
                strategy=strategy,
                gold=episode["gold"],
                latency_ms=median(times),
                **decision,
                **score,
            )
        rows.extend(outputs[s] for s in methods)
    return rows, methods


def run(
    out,
    mode="neural",
    seed=42,
    train=360,
    dev=96,
    test=180,
    tokenizer="cl100k_base",
    repeats=3,
    cache_dir=Path(".cache/models"),
):
    from membench.reader import tokenizer as load_tokenizer

    if min(train, dev, test) < 12 or repeats < 1:
        raise ValueError("Use at least one episode per scenario (12 per split) and repeats >= 1")
    load_tokenizer(tokenizer)
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    engine = Search(mode=mode, cache_dir=cache_dir)
    config = dict(
        seed=seed, mode=mode, train=train, dev=dev, test=test, k=3, tokenizer=tokenizer, repeats=repeats
    )
    splits = {s: generate(s, n, seed) for s, n in (("train", train), ("dev", dev), ("test", test))}
    train_sets = []
    try:
        for split in ("train", "dev"):
            print(f"Collecting {split} rewards", flush=True)
            prepare(engine, splits[split])
            data = collect(splits[split], engine, tokenizer)
            save_rows(out / (split + "_rewards.jsonl"), data)
            train_sets.append(data)
        tree, bandit, info = learn(*train_sets, seed)
        save_json(out / "router.json", tree.spec)
        save_json(out / "bandit.json", bandit.spec)
        print("Frozen policies. Scoring held-out text", flush=True)
        prepare(engine, splits["test"], test=True)
        rows, methods = evaluate(splits["test"], engine, config, tree, bandit)
    finally:
        engine.close()
    save_rows(out / "episodes.jsonl", splits["test"])
    config["sha256"] = hashlib.sha256((out / "episodes.jsonl").read_bytes()).hexdigest()
    save_rows(out / "traces.jsonl", rows)

    def stats(part):
        return {name: aggregate([r for r in part if r["strategy"] == name]) for name in methods}

    info["actions"] = dict(Counter(r["action"] for r in rows if r["strategy"] == "router"))
    info["bandit_actions"] = dict(Counter(r["action"] for r in rows if r["strategy"] == "bandit"))
    groups = sorted({r["scenario"] for r in rows})
    summary = dict(
        config=config,
        overall=stats(rows),
        router=info,
        scenarios={s: stats([r for r in rows if r["scenario"] == s]) for s in groups},
        paired=compare(rows, "hybrid" if mode == "neural" else "bm25", seed),
    )
    save_json(out / "summary.json", summary)
    with (out / "scores.csv").open("w", encoding="utf-8", newline="") as f:
        keys = [k for k, v in summary["overall"]["router"].items() if not isinstance(v, dict)]
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["scenario", "method", *keys])
        for s, methods in {"all": summary["overall"], **summary["scenarios"]}.items():
            for name, metrics in methods.items():
                writer.writerow([s, name] + [metrics[k] for k in keys])
    return summary, rows
