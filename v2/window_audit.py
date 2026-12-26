"""Hold LongMemEval-S membership and candidate sets fixed. Change encoder input."""
import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path

from . import public as bench


def compare(rows, baseline):
    if len(rows) != 470 or len(baseline) != 470:
        raise ValueError("Expected the 470 eligible questions")
    for a, b in zip(rows, baseline, strict=True):
        if any(a[k] != b[k] for k in ("id", "group", "relevant", "stratum", "bm25_at20")):
            raise ValueError("Mismatched question, annotation or BM25 pool statistics")
        if a["actions"]["bm25_5"] != b["actions"]["bm25_5"]:
            raise ValueError("The sparse baseline changed")
    contrasts = {}
    for method in ("dense_5", "hybrid_5", "rerank_5"):
        paired_rows = [dict(group=a["group"], actions=dict(
            rerank_5=a["actions"][method], windowed=b["actions"][method]))
            for a, b in zip(rows, baseline, strict=True)]
        contrasts[method] = bench.paired(paired_rows, "windowed", seed=72)
    bench.adjust_holm(list(contrasts.values()))
    return {
        "corpus": "longmemeval", "direction": "no word window minus 24-word window",
        "encoder_max_wordpieces": 256, "bm25_shortlist": 20,
        "without_window": bench.summarize(rows), "with_window": bench.summarize(baseline),
        "recall_paired": contrasts,
    }


def run():
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    bench.model_manifest(verify=True)
    data = "longmemeval"
    source = Path(".cache/data") / bench.PUBLIC[data]
    if bench.digest(source) != bench.SOURCES[data][2]:
        raise ValueError("Unexpected benchmark version")
    base = [json.loads(x) for x in bench.ROWS.read_text().splitlines()]
    base = [r for r in base if r["dataset"] == data]
    meta = json.loads(bench.ROWS.with_suffix(".meta.json").read_text())
    if meta[data]["neural_window_words"] != 24:
        raise ValueError("Run v2.public with default options first")
    groups = bench.connected_groups(bench.read_rows(source))
    engine = bench.ReplaySearch(persistent=False)
    engine.small_batches = True
    engine._faiss.omp_set_num_threads(2)
    count = bench.tokenizer("cl100k_base")
    rows = []
    start = time.monotonic()
    try:
        for c in bench.longmemeval(bench.read_rows(source), Counter()):
            rows.append(bench.score(c, engine, data, set(), groups[c.uid], count, 0))
            if len(rows) % 25 == 0 or len(rows) == 1:
                print(len(rows), round(time.monotonic()-start, 1), "s", flush=True)
    finally:
        engine.close()
    return compare(rows, base)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/v2/windows.json"))
    dest = parser.parse_args().out
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(run(), indent=2, allow_nan=False) + "\n")
