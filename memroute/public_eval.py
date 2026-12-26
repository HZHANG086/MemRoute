"""Matched retrieval-only evaluation on public dialogue histories."""

import argparse
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

PUBLIC = {"locomo": "locomo10.json", "longmemeval": "longmemeval_s_cleaned.json"}
METHODS = ("bm25", "dense", "hybrid", "rerank")


@dataclass(frozen=True)
class Case:
    uid: str
    group: str
    query: str
    texts: tuple[str, ...]
    relevant: frozenset[int]


def read_rows(path):
    """Stream JSON arrays or JSONL without loading the entire archive."""
    with Path(path).open(encoding="utf-8-sig") as stream:
        start = stream.read(1)
        while start and start.isspace():
            start = stream.read(1)
        if start != "[":
            if start:
                yield json.loads(start + stream.readline())
            for line in stream:
                if line.strip():
                    yield json.loads(line)
            return
        parser = json.JSONDecoder()
        pending = ""
        while True:
            chunk = stream.read(2**20)
            pending += chunk
            pos = 0
            while True:
                while pos < len(pending) and pending[pos] in " \t\n\r,":
                    pos += 1
                if pos == len(pending):
                    break
                if pending[pos] == "]":
                    return
                try:
                    item, pos = parser.raw_decode(pending, pos)
                except json.JSONDecodeError:
                    if not chunk:
                        raise
                    break
                yield item
            if not chunk:
                raise ValueError("Unterminated JSON array")
            pending = pending[pos:]


def locomo(records, excluded):
    for i, row in enumerate(records):
        conversation = row["conversation"]
        turns = [
            t
            for key, entries in conversation.items()
            if key.startswith("session_") and key[8:].isdigit()
            for t in entries
        ]
        ids = {t["dia_id"]: n for n, t in enumerate(turns)}
        if len(ids) != len(turns):
            raise ValueError("Ambiguous LoCoMo dialogue ID")
        texts = tuple(f"{t['speaker']}: {t['text']}" for t in turns)
        for j, qa in enumerate(row["qa"]):
            if int(qa["category"]) == 5:
                excluded["adversarial"] += 1
                continue
            evidence = qa.get("evidence") or ()
            if not evidence or any(e not in ids for e in evidence):
                excluded["unresolved_or_empty"] += 1
                continue
            yield Case(
                f"{i}/{j}",
                f"category-{qa['category']}",
                qa["question"],
                texts,
                frozenset(ids[e] for e in evidence),
            )


def longmemeval(records, excluded):
    for row in records:
        if row["question_id"].endswith("_abs"):
            excluded["abstention"] += 1
            continue
        turns = [turn for session in row["haystack_sessions"] for turn in session]
        refs = frozenset(i for i, t in enumerate(turns) if t.get("has_answer") is True)
        if not refs:
            excluded["no_turn_labels"] += 1
            continue
        yield Case(
            row["question_id"],
            row["question_type"],
            row["question"],
            tuple(f"{t['role']}: {t['content']}" for t in turns),
            refs,
        )


def external_prompts(path, dataset, words=120):
    """Local QA/next-response inputs only. These rows lack common turn relevance IDs."""
    if words < 1:
        raise ValueError("words must be positive")
    for row in read_rows(path):
        if dataset == "memoryagentbench":
            chunks = row["context"].split()
            segments = tuple(" ".join(chunks[i : i + words]) for i in range(0, len(chunks), words))
            for q, a in zip(row["questions"], row["answers"], strict=True):
                yield {"history": segments, "question": q, "target": a}
        elif dataset == "msc":
            prior = tuple(t["text"] for session in row["previous_dialogs"] for t in session["dialog"])
            current = [t["text"] for t in row["dialog"]]
            for i in range(0, len(current) - 1, 2):
                yield {
                    "history": prior + tuple(current[:i]),
                    "question": current[i],
                    "target": current[i + 1],
                }
        else:
            raise ValueError("Unknown dataset")


def sample(stream, count, seed):
    """Per-stratum reservoir sampling with deterministic sorted round robin."""
    if count <= 0:
        raise ValueError("count must be positive")
    rng, buckets, counts = random.Random(seed), defaultdict(list), Counter()
    for case in stream:
        group = case.group
        counts[group] += 1
        reservoir = buckets[group]
        if len(reservoir) < count:
            reservoir.append(case)
        else:
            idx = rng.randrange(counts[group])
            if idx < count:
                reservoir[idx] = case
    groups = sorted(buckets)
    for group in groups:
        rng.shuffle(buckets[group])
    selected = []
    while len(selected) < count and any(buckets.values()):
        for key in groups:
            if buckets[key] and len(selected) < count:
                selected.append(buckets[key].pop())
    if len(selected) < count:
        raise ValueError(f"Only {len(selected)} eligible items for n={count}")
    return selected, counts


def quality(relevant, ranked):
    if not relevant or len(set(ranked)) != len(ranked):
        raise ValueError("Empty relevance set or duplicated ranking")
    result = {
        f"recall_at_{k}": len(relevant.intersection(ranked[:k])) / len(relevant) for k in (1, 3, 5)
    }
    result["mrr_at_10"] = next(
        (1 / rank for rank, doc in enumerate(ranked[:10], 1) if doc in relevant), 0.0
    )
    result["all_at_5"] = float(relevant.issubset(ranked[:5]))
    return result


def averages(rows):
    return {metric: mean(r[metric] for r in rows) for metric in rows[0]}


def evaluate(engine, cases, methods, shortlist=0):
    if shortlist and shortlist < 10:
        raise ValueError("Shortlist must accommodate MRR@10")
    ceilings = []
    values = defaultdict(list)
    grouped = defaultdict(lambda: defaultdict(list))
    for i, case in enumerate(cases):
        texts = list(case.texts)
        if shortlist:
            pool = [j for j, _ in engine.rank(case.query, texts, "bm25", shortlist)]
            candidates = [texts[j] for j in pool]
            ceilings.append(len(case.relevant.intersection(pool)) / len(case.relevant))
        else:
            pool = list(range(len(texts)))
            candidates = texts
        for method in methods:
            if shortlist and method == "bm25":
                ids = pool[:10]
            else:
                matches = engine.rank(case.query, candidates, method, 10)
                ids = [pool[j] for j, _ in matches]
            if any(j < 0 or j >= len(texts) for j in ids):
                raise ValueError("Unknown result index")
            metrics = quality(case.relevant, ids)
            values[method].append(metrics)
            grouped[case.group][method].append(metrics)
        if (i + 1) % 10 == 0:
            print(f"  completed {i + 1}/{len(cases)}", flush=True)
    return {
        "n": len(cases),
        "avg_candidates": mean(len(c.texts) for c in cases),
        "avg_relevant": mean(len(c.relevant) for c in cases),
        "unit": "turn",
        "bm25_shortlist": shortlist or None,
        "shortlist_recall": mean(ceilings) if shortlist else 1.0,
        "methods": {m: averages(items) for m, items in values.items()},
        "by_group": {
            g: {
                "n": len(records[methods[0]]),
                "methods": {m: averages(items) for m, items in records.items()},
            }
            for g, records in grouped.items()
        },
    }


def main():
    from .search import Search

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path(".cache/data"))
    p.add_argument("--out", type=Path, default=Path("runs/public"))
    p.add_argument("--dataset", choices=(*PUBLIC, "both"), default="both")
    p.add_argument("--seed", type=int, default=72)
    p.add_argument("--n", type=int, default=60, help="Questions per dataset")
    p.add_argument("--lexical", action="store_true", help="Run BM25 only")
    p.add_argument(
        "--lme-shortlist",
        type=int,
        default=0,
        help="BM25 shortlist size for LongMemEval-S, 0 for the entire archive",
    )
    args = p.parse_args()
    methods = ("bm25",) if args.lexical else METHODS
    engine = Search(mode="lexical" if args.lexical else "neural", cache_dir=Path(".cache/models"))
    report = {"seed": args.seed, "datasets": {}}
    args.out.mkdir(parents=True, exist_ok=True)
    for key in PUBLIC if args.dataset == "both" else [args.dataset]:
        path = args.data_dir / PUBLIC[key]
        excluded = Counter()
        adapter = locomo if key == "locomo" else longmemeval
        cases, eligible = sample(adapter(read_rows(path), excluded), args.n, args.seed)
        print(
            f"{key} — {len(cases)} questions, {sum(len(c.texts) for c in cases)} candidate turns",
            flush=True,
        )
        result = evaluate(engine, cases, methods, args.lme_shortlist if key == "longmemeval" else 0)
        with path.open("rb") as f:
            result.update(
                input_sha256=hashlib.file_digest(f, "sha256").hexdigest(),
                source=path.name,
                eligible=dict(eligible),
                excluded=dict(excluded),
                sample_sha256=hashlib.sha256("\n".join(c.uid for c in cases).encode()).hexdigest(),
            )
        report["datasets"][key] = result
        (args.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(result["methods"], flush=True)
    engine.close()
    with (args.out / "scores.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        header = tuple(quality(frozenset([1]), [1]))
        w.writerow(["dataset", "method", "n", "bm25_shortlist", *header])
        for key, data in report["datasets"].items():
            for method, scores in data["methods"].items():
                w.writerow(
                    [key, method, data["n"], data["bm25_shortlist"], *(scores[m] for m in header)]
                )


if __name__ == "__main__":
    main()
