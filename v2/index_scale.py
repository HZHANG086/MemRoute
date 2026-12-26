"""Single-core exact retrieval benchmark. Run python -m v2.index_scale."""
import argparse
from array import array
from bisect import bisect_left
from collections import defaultdict
from functools import partial
import hashlib
import heapq
import json
import math
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import tempfile
from time import perf_counter_ns

SOURCE = Path(__file__).with_name("index_bench.cpp")
WEIGHTS = (8, 5, 3, 2, 1)
LIMITS = (2048, 128, 16, 16, 8)
WIDTH = len(WEIGHTS) + 1
LAYOUT = ("item",) * 6 + ("campaign",) * 5 + ("market",) * 4 + ("mixed",) * 4 + ("miss",)
FLAGS = ["-std=c++17", "-O3", "-Wall", "-Wextra", "-pedantic-errors"]


def workload(size, count, seed):
    """Append-ordered numeric event fields. Query cutoff excludes all newer events."""
    rng = random.Random(seed)
    rows = array("I")
    if rows.itemsize != 4:
        raise RuntimeError("The native fixture uses unsigned 32-bit integers")
    for _ in range(size):
        # One hot merchant receives 20% plus its share of the uniform traffic.
        rows.append(rng.randrange(64) if rng.randrange(5) else 0)
        rows.extend(rng.randrange(1, upper + 1) for upper in LIMITS)

    rng = random.Random(seed + 1)
    queries = []
    for i in range(count):
        cutoff = rng.randint(max(1, size // 2), size)
        pos = rng.randrange(cutoff) * WIDTH
        shop, item, campaign, action, market, channel = rows[pos:pos + WIDTH]
        fields = {
            "item": (item, 0, action, 0, 0),
            "campaign": (0, campaign, action, market, 0),
            "market": (0, 0, 0, market, channel),
            "mixed": (item, campaign, action % LIMITS[2] + 1, market, channel),
            "miss": (LIMITS[0] + 1, 0, 0, 0, 0),
        }
        queries.append((shop, cutoff, *fields[LAYOUT[i % len(LAYOUT)]]))
    return rows, queries


def python_index(rows):
    postings = defaultdict(partial(array, "I"))
    for i in range(len(rows) // WIDTH):
        pos = i * WIDTH
        shop = rows[pos]
        for j in range(len(WEIGHTS)):
            postings[shop, j, rows[pos + j + 1]].append(i)
    return postings


def lookup(postings, query, k):
    shop, cutoff, *terms = query
    scores = {}
    for j, term in enumerate(terms):
        if term:
            ids = postings.get((shop, j, term), ())
            for i in range(bisect_left(ids, cutoff)):
                row = ids[i]
                scores[row] = scores.get(row, 0) + WEIGHTS[j]
    return heapq.nlargest(k, ((s, row) for row, s in scores.items()))


def exhaustive(rows, query, k):
    """Independent brute-force reference, used on a subset and in the tests."""
    shop, cutoff, *terms = query
    scores = []
    for i in range(cutoff):
        pos = i * WIDTH
        if rows[pos] != shop:
            continue
        score = sum(w for j, w in enumerate(WEIGHTS) if terms[j] and terms[j] == rows[pos + j + 1])
        if score:
            scores.append((score, i))
    return sorted(scores, reverse=True)[:k]


def python_worker():
    """Run in a fresh process with the same binary input as the C++ program."""
    import resource
    size, count, _, k = read_uints(4)
    rows = read_uints(size * WIDTH)
    queries = [read_uints(WIDTH + 1) for _ in range(count)]
    start = perf_counter_ns()
    postings = python_index(rows)
    print(perf_counter_ns() - start)
    for q in queries:
        start = perf_counter_ns()
        hits = lookup(postings, q, k)
        elapsed = perf_counter_ns() - start
        print(elapsed, *(value for hit in hits for value in hit))
    print(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def read_uints(n):
    a = array("I")
    a.fromfile(sys.stdin.buffer, n)
    return a


def rss_mib(value):
    return round(int(value) / (1024**2 if sys.platform == "darwin" else 1024), 2)


def latency(times):
    """Nearest rank. QPS excludes parsing, result serialization and cross-checks."""
    ordered = sorted(times)
    return {
        **{f"p{q}_us": ordered[math.ceil(len(times) * q / 100) - 1] / 1000 for q in (50, 95, 99)},
        "qps": round(len(times) * 1e9 / sum(times), 1),
    }


def compile_index(binary):
    cxx = os.environ.get("CXX", "c++")
    subprocess.run([cxx, *FLAGS, str(SOURCE), "-o", str(binary)], check=True)
    return subprocess.check_output([cxx, "--version"], text=True).splitlines()[0]


def run_kernel(cmd, datafile):
    with datafile.open("rb") as stream:
        result = subprocess.run(cmd, stdin=stream, text=True, stdout=subprocess.PIPE, check=True)
    return [list(map(int, line.split())) for line in result.stdout.splitlines()]


def measure(rows, queries, warmup, k, binary, datafile):
    n = len(rows) // WIDTH
    with datafile.open("wb") as stream:
        array("I", [n, len(queries), warmup, k]).tofile(stream)
        rows.tofile(stream)
        array("I", (v for query in queries for v in query)).tofile(stream)

    native = run_kernel([str(binary)], datafile)
    python = run_kernel([sys.executable, "-I", str(Path(__file__).resolve()), "--worker"], datafile)
    if not len(native) == len(python) == len(queries) + 2:
        raise RuntimeError("Unexpected number of kernel responses")

    # All queries get both C++ checks and an independent Python posting check.
    # Each of the five templates also gets an unindexed Python scan at each size.
    scanned = set()
    scan_times, index_times, python_times = [], [], []
    hits_hash = hashlib.sha256()
    for i, q in enumerate(queries):
        t_scan, t_index, *a = native[i + 1]
        t_py, *b = python[i + 1]
        if a != b or len(a) % 2 or len(a) > 2 * k:
            raise RuntimeError(f"Python and C++ disagree at query {i}")
        if i < warmup:
            continue
        template = LAYOUT[i % len(LAYOUT)]
        if template not in scanned:
            if list(zip(a[::2], a[1::2])) != exhaustive(rows, q, k):
                raise RuntimeError(f"Exhaustive reference mismatch at query {i}")
            scanned.add(template)
        hits_hash.update((json.dumps(a) + "\n").encode())
        scan_times.append(t_scan)
        index_times.append(t_index)
        python_times.append(t_py)

    return {
        "records": n,
        "queries": len(index_times),
        "fixture_sha256": digest(datafile),
        "output_sha256": hits_hash.hexdigest(),
        "exact_matches": len(index_times),
        "python_scan_checks": len(scanned),
        "peak_rss_mib": {"cpp_combined": rss_mib(native[-1][0]), "python": rss_mib(python[-1][0])},
        "build_ms": {
            "cpp_partitions": native[0][0] / 1e6,
            "cpp_postings": native[0][1] / 1e6,
            "python_postings": python[0][0] / 1e6,
        },
        "cpp_scan": latency(scan_times),
        "cpp_index": latency(index_times),
        "python_index": latency(python_times),
    }


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", default=[10_000, 100_000, 1_000_000])
    parser.add_argument("--queries", type=int, default=2048)
    parser.add_argument("--warmup", type=int, default=64)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--seed", type=int, default=72)
    parser.add_argument("--out", type=Path, default=Path("runs/v2/index.json"))
    args = parser.parse_args()
    if not all(1 <= size <= 1_000_000 for size in args.sizes):
        parser.error("Each size must be between 1 and 1000000")
    count = args.queries + args.warmup
    if not (1 <= args.k <= 32 and 0 <= args.warmup < count <= 20_000):
        parser.error("Expected 1 <= k <= 32, positive queries and at most 20000 including warmup")
    with tempfile.TemporaryDirectory() as temp:
        binary = Path(temp) / "index_bench"
        report = {
            "scope": "Synthetic merchant-filtered weighted lookup. Single-thread warm kernel only.",
            "os": platform.system(), "arch": platform.machine(), "python": platform.python_version(),
            "compiler": compile_index(binary), "flags": FLAGS,
            "native_sha256": digest(SOURCE), "driver_sha256": digest(Path(__file__)),
            "warmup": args.warmup, "k": args.k, "seed": args.seed, "rows": [],
        }
        for n in args.sizes:
            events, queries = workload(n, count, args.seed)
            row = measure(events, queries, args.warmup, args.k, binary, Path(temp) / "fixture.bin")
            report["rows"].append(row)
            print(f"{n} records, {row['exact_matches']} matches, index {row['cpp_index']}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        python_worker()
    else:
        main()
