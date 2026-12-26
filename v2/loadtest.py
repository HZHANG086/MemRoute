"""Bounded local HTTP benchmark. It cannot be pointed at another host or process."""

import argparse
import asyncio
import json
import math
import os
import platform
import socket
import sqlite3
import tempfile
import time
from collections import Counter
from contextlib import AsyncExitStack
from pathlib import Path

import fastapi
import httpx
import uvicorn

from .serve import create_app

LEVELS = (1, 10, 50, 100)


def events():
    for version in range(4):
        for product in range(32):
            yield {
                "id": f"e{version}-{product}",
                "key": f"item{product}",
                "day": version * 10 + 1,
                "value": None if version == 3 else f"offer {version}",
            }


def search_requests():
    for product in range(32):
        for version in range(4):
            yield (
                {
                    "scope": "bench",
                    "query": f"item{product}",
                    "k": 1,
                    "as_of_day": version * 10 + 5,
                },
                f"e{version}-{product}",
            )


def simulation_requests():
    from .merchant import replay

    for i, scenario in enumerate(("late", "paused", "revoked", "correction", "clutter", "resume")):
        params = {"seed": i + 42, "policy": "adaptive", "scenario": scenario}
        # Transport parity with the in-process agent. Task quality has a separate benchmark.
        yield params, replay(**params)


def summarize(records, elapsed):
    ordered = sorted(ms for ms, status in records)

    def percentile(percent):
        return round(ordered[math.ceil(percent * len(ordered) / 100) - 1], 3)

    counts = Counter(status for _, status in records)
    return {
        "requests": len(ordered),
        "ok": counts.pop("ok", 0),
        "errors": dict(counts),
        "elapsed_s": round(elapsed, 4),
        "qps": round(len(ordered) / elapsed, 2),
        "p50_ms": percentile(50),
        "p95_ms": percentile(95),
        "p99_ms": percentile(99),
    }


async def measure(base, path, examples, concurrency, n):
    async with AsyncExitStack() as clients:
        pool = [
            await clients.enter_async_context(
                httpx.AsyncClient(base_url=base, trust_env=False, timeout=10)
            )
            for _ in range(concurrency)
        ]

        async def once(client, index):
            payload, expected = examples[index % len(examples)]
            start = time.perf_counter()
            try:
                response = await client.post(path, json=payload)
                elapsed_ms = 1000 * (time.perf_counter() - start)
                if response.status_code != 200:
                    return elapsed_ms, f"http_{response.status_code}"
                data = response.json()
                if path == "/v2/search":
                    data = data["hits"][0]["id"]
                return elapsed_ms, "ok" if data == expected else "wrong_body"
            except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as exc:
                return 1000 * (time.perf_counter() - start), type(exc).__name__

        async def worker(i):
            return [await once(pool[i], j) for j in range(i, n, concurrency)]

        warm = await asyncio.gather(*(once(client, i) for i, client in enumerate(pool)))
        if any(status != "ok" for _, status in warm):
            raise RuntimeError(f"{path} warmup failed: {Counter(s for _, s in warm)}")
        start = time.perf_counter()
        groups = await asyncio.gather(*(worker(i) for i in range(concurrency)))
        elapsed = time.perf_counter() - start
        return summarize([record for group in groups for record in group], elapsed)


async def run(n):
    if n not in range(100, 2001, 100):
        raise ValueError("Choose 100 through 2000 requests in steps of 100")
    report = {
        "host": {
            "os": platform.system(),
            "machine": platform.machine(),
            "logical_cpus": os.cpu_count(),
            "python": platform.python_version(),
            "uvicorn": uvicorn.__version__,
            "fastapi": fastapi.__version__,
            "httpx": httpx.__version__,
            "sqlite": sqlite3.sqlite_version,
        },
        "protocol": {
            "network": "127.0.0.1 HTTP/1.1 keep-alive, one uvicorn server sharing the client event loop",
            "schedule": "closed loop, one warmup per client and level, each client has one outstanding request",
            "latency": "nearest rank, client POST through body download, failures retained",
            "throughput": "all attempts divided by elapsed wall seconds including client validation",
            "storage": "temporary SQLite, 128 events across 32 keys, no Redis or traces",
            "search": "BM25 across effective records, k=1, expected event ID checked",
            "simulate": "six rotating merchant replays, checked against in-process output",
        },
        "workloads": {},
    }
    with tempfile.TemporaryDirectory() as temp, socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        base = f"http://127.0.0.1:{listener.getsockname()[1]}"
        app = create_app(Path(temp) / "test.sqlite", postgres=False, redis_url="", trace=False)
        config = uvicorn.Config(
            app,
            access_log=False,
            log_level="warning",
            lifespan="on",
            proxy_headers=False,
            http="h11",
            timeout_keep_alive=20,
        )
        server = uvicorn.Server(config)
        job = asyncio.create_task(server.serve(sockets=[listener]))
        try:
            async with asyncio.timeout(10):
                while not server.started:
                    if job.done():
                        await job
                        raise RuntimeError("HTTP startup failed")
                    await asyncio.sleep(0.01)
            async with httpx.AsyncClient(base_url=base, trust_env=False) as client:
                (await client.get("/health")).raise_for_status()
                rows = list(events())
                for start in range(0, len(rows), 32):
                    result = await client.post(
                        "/v2/memories", json={"scope": "bench", "events": rows[start : start + 32]}
                    )
                    if result.raise_for_status().json()["added"] != 32:
                        raise RuntimeError("Incomplete test fixture")
            for path, fixtures in (
                ("/v2/search", search_requests),
                ("/v2/simulate", simulation_requests),
            ):
                samples = list(fixtures())
                summary = {}
                for workers in LEVELS:
                    summary[str(workers)] = await measure(base, path, samples, workers, n)
                report["workloads"][path] = summary
        finally:
            server.should_exit = True
            await job
    if platform.system() in {"Darwin", "Linux"}:
        import resource

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        scale = 1024**2 if platform.system() == "Darwin" else 1024
        report["combined_peak_rss_mib"] = round(rss / scale, 2)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--requests", type=int, default=1000, help="Requests per workload per concurrency"
    )
    parser.add_argument("--out", type=Path, default=Path("runs/service.json"))
    args = parser.parse_args()
    report = asyncio.run(run(args.requests))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.out}")
    if any(row["errors"] for table in report["workloads"].values() for row in table.values()):
        raise SystemExit("At least one request failed, see the error counts")


if __name__ == "__main__":
    main()
