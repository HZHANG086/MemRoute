"""Query-time measurements with no encoder cache and a primed encoder cache."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from .experiment import save_json
from .policy import Archive, apply
from .router import Policy
from .search import Search


def timed(root, n):
    data = [json.loads(s) for s in (root / "episodes.jsonl").read_text().splitlines()][:n]
    policy = Policy(json.loads((root / "router.json").read_text()))
    engine = Search("neural", persistent=False)
    methods = ("bm25", "dense", "hybrid", "rerank", "router")
    elapsed = {name: {"uncached": [], "cached": []} for name in methods}
    try:
        for i, e in enumerate(data):
            archive = Archive.build(e["history"])
            for name in methods[i % len(methods) :] + methods[: i % len(methods)]:
                engine._cache.clear()
                for tag in ("uncached", "cached"):
                    t = perf_counter_ns()
                    apply(name, archive, e["question"], e["context"], engine, policy)
                    elapsed[name][tag].append((perf_counter_ns() - t) / 1e6)
    finally:
        engine.close()
    return {
        "n": len(data),
        "model_load_included": False,
        "reader": "rules",
        "median_ms": {
            m: {tag: median(times) for tag, times in vals.items()} for m, vals in elapsed.items()
        },
        "samples_ms": elapsed,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=Path("results/reference"))
    parser.add_argument("--n", type=int, default=24)
    parser.add_argument("--out", type=Path, default=Path("runs/timing.json"))
    args = parser.parse_args()
    if args.n < 1:
        parser.error("Use at least one query.")
    args.out.parent.mkdir(exist_ok=True, parents=True)
    result = timed(args.reference, args.n)
    save_json(args.out, result)
    print(json.dumps(result["median_ms"], indent=2))
