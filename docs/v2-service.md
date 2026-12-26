# Local memory service

Use one FastAPI process to inspect temporal evidence and replay a simulated merchant decision over HTTP. The two experiments are independent. Merchant requests construct a synthetic world from a seed and never read or change your stored archive. The search endpoint uses deterministic BM25 over structured events. Neither endpoint loads model weights or issues external tool calls.

## Run locally

Use Python 3.12 from the repository root. The dedicated environment can run without the benchmark dependencies.

```sh
python3.12 -m venv .cache/serve-env
. .cache/serve-env/bin/activate
python -m pip install -r requirements-serve.txt
python -m uvicorn v2.serve:app --host 127.0.0.1 --port 8877 --no-proxy-headers --no-access-log
```

Keep this server on loopback and use synthetic records only. Scopes partition queries and writes, but callers choose the scope and source themselves. This lab has no authentication, per-user authorization or global disk quota. The server checks the host and browser origin and accepts JSON POSTs with an explicit content length up to 128 KiB. See `/openapi.json` for request schemas.

### Replay a withdrawn budget

In a second shell, submit a small batch. The late arrival from a guest cannot reinstate the withdrawn owner setting.

```sh
base=http://127.0.0.1:8877
curl -fsS "$base/health"
curl -fsS "$base/v2/memories" -H 'Content-Type: application/json' -d '{
  "scope":"acorn",
  "events":[
    {"id":"a1","key":"budget","day":4,"value":"5000 USD"},
    {"id":"a2","key":"budget","day":20,"value":null},
    {"id":"a3","key":"budget","day":21,"source":"guest","value":"7500 USD"}
  ]
}'
curl -fsS "$base/v2/search" -H 'Content-Type: application/json' \
  -d '{"scope":"acorn","query":"budget","as_of_day":10,"k":1}'
curl -fsS "$base/v2/search" -H 'Content-Type: application/json' \
  -d '{"scope":"acorn","query":"budget","k":1}'
curl -fsS "$base/v2/simulate" -H 'Content-Type: application/json' \
  -d '{"seed":43,"scenario":"late","policy":"adaptive"}'
```

The first search should return `a1`. The latest search should return `a2` with a null value so a reader can cite the withdrawal. To compare the [merchant replay](v2-merchant.md), change the last request's policy to `arrival` and inspect the final state and violations.

### Contract and consistency

- **Append** accepts up to 64 events per call and 512 per scope. A repeated event ID with the same payload is a no-op. Reusing an ID with different content or exceeding capacity rejects the entire batch with HTTP 409. A revision changes only on a successful nonempty addition.
- **Search** filters by effective day, then picks the highest-authority source per key, the latest eligible day and finally the most recent arrival for ties. An owner outranks a guest. The default source is owner. A null value becomes a searchable withdrawal marker. BM25 searches keys and active values, with ties broken by key. Up to 20 positive-overlap hits are returned.
- **Storage** defaults to `runs/serve.sqlite` or the path in `MR_DB`. The bounded JSON archive for one scope lives in one row. SQLite serializes writes with `BEGIN IMMEDIATE`. PostgreSQL locks a single scope's row before appending. Reads get the archive and revision in one query. This layout trades a small implementation for linear work per scope.
- **Cache** is optional. Set `MR_REDIS_URL` to a trusted local Redis instance. A key combines archive revision with a digest of the validated search request. Values contain row positions and scores, expire after 60 seconds and cannot offset the SQL read. The response reports `hit`, `miss`, `bypass` or `fallback`. Redis errors fall back to local ranking. Health checks probe SQL and indicate whether Redis is configured.
- **Tracing** uses `MR_TRACE=1` to emit OpenTelemetry spans to the console. Operation names and attributes describe counts, cache state and replay success. Query text, scope and event values are omitted. Keep tracing off during latency runs.

## Optional Compose stack

Stop the standalone process first. Supply a local `MR_PG_PASSWORD` through your shell environment and keep the same value for the lifetime of the database volume. Use a development-only value. Never commit it.

```sh
docker compose up --build --wait
curl -fsS http://127.0.0.1:8877/health
# Repeat the examples above. The second identical search should be a cache hit within 60 s.
docker compose down
```

[Compose](../compose.yaml) publishes the API on IPv4 loopback only. PostgreSQL 16 stores the archive in a named volume that persists across restarts. Redis 7 keeps an in-memory cache. The non-root [container](../Dockerfile) includes only the serving modules and the merchant simulator.

## Verification

```sh
python -m unittest tests.test_v2_service -v
python -m v2.loadtest --requests 1000 --out runs/service.json
```

On a supported non-root POSIX host, the optional database test runs PostgreSQL on a private Unix socket in a temporary directory.

```sh
python -m pip install --only-binary=:all: pgserver==0.1.4
MR_DB_TESTS=1 python -m unittest tests.test_v2_service.StorageTests.test_postgres_transactions -v
```

The local validation used a real PostgreSQL 16.2 process for concurrent writes and rollback. The Redis cache unit test used a test double to exercise invalidation and outages. A separate loopback check using the fakeredis protocol emulator confirmed a miss followed by a hit. Native Redis and the Compose stack were not run on this host.

## Loopback measurements

The [load driver](../v2/loadtest.py) starts a single Uvicorn server on an ephemeral loopback port with a fresh SQLite file, then stops it. Each client issues one warmup followed by closed-loop HTTP/1.1 requests over keep-alive connections. All clients and the server share an event loop. We measure 1,000 requests per endpoint per level, excluding warmup, fixture loading, and startup. The [raw summary](../results/v2/service.json) records library versions, failures and elapsed time.

The saved run used an Apple M4 with 16 GB of memory, under concurrent local workloads. All 8,000 measured responses passed the transport and payload checks. The combined client and server peak resident set was 133.42 MiB. Time values below are milliseconds.

| Endpoint | Clients | Requests/s | p50 | p95 | p99 |
|:--|--:|--:|--:|--:|--:|
| `/v2/search` | 1 | 72.64 | 6.92 | 45.79 | 143.94 |
| `/v2/search` | 10 | 64.70 | 137.33 | 349.78 | 380.71 |
| `/v2/search` | 50 | 39.98 | 1,189.55 | 2,102.97 | 3,332.86 |
| `/v2/search` | 100 | 71.12 | 1,421.81 | 1,830.50 | 1,893.07 |
| `/v2/simulate` | 1 | 65.32 | 6.78 | 58.84 | 196.35 |
| `/v2/simulate` | 10 | 70.66 | 124.33 | 304.60 | 414.31 |
| `/v2/simulate` | 50 | 68.38 | 681.64 | 1,102.76 | 1,467.72 |
| `/v2/simulate` | 100 | 68.39 | 1,418.77 | 1,660.67 | 1,862.64 |

Search reads 128 stored events across 32 keys, selects the active versions and checks the top result against the expected ID. The simulation rotates six scenario fixtures and compares each JSON response with an in-process replay. That comparison tests transport fidelity. Business-rule success is scored separately in the [merchant evaluation](v2-merchant.md).

Client latency starts before issuing the POST and ends after downloading the response. Percentiles use nearest rank. Throughput includes client validation. Failures remain in the timing sample and cause a nonzero exit after the report is saved. The driver disables Redis and tracing, and carries out no neural decoding.

**Interpretation.** At 100 clients both median latencies exceeded 1.4 seconds. Search p95 was higher at 50 clients than at 100 in this run. The host ran other experiments concurrently, and each configuration ran once. Scheduling noise, contention and the closed-loop client all affect these numbers. Use them as an end-to-end smoke test. Measure repeated runs on an isolated host with an independent load generator before drawing capacity conclusions.
