# Exact lookup in a million-event merchant ledger

Can an inverted index preserve a merchant filter, historical cutoff and exact ranking as the ledger grows? We compared three implementations across **6,144 timed queries**. All returned identical ordered event IDs and integer scores, including ties, empty results and short result lists.

The experiment measures structured retrieval in memory. It uses synthetic product and campaign events. It does not measure model inference, text relevance, database round trips or HTTP capacity. The agent and service experiments run separately.

[Measured results](../results/v2/index.json) · [C++17 kernels](../v2/index_bench.cpp) · [Python driver](../v2/index_scale.py) · [Regression tests](../tests/test_v2_index.py)

## What ran

Every event belongs to one of 64 merchants. Merchant 0 receives 20% of the draws plus its share of the remaining uniform traffic. Each row stores a merchant ID, SKU, campaign, action, market and channel as six 32-bit integers. Arrival order gives the event ID. The benchmark holds the merchant count fixed as the ledger grows.

Each query selects a cutoff uniformly from the second half of the stream, samples a historical event before that cutoff, and uses its merchant and selected fields. This weights requests toward high-volume merchants. A repeating 20-query mix includes six SKU/action lookups, five campaign/action/market lookups, four market/channel lookups, four mixed lookups with a changed action, and one unseen SKU. The different sizes use the same seed and procedure. Their historical queries need not coincide.

A candidate must belong to the merchant and precede the cutoff. Matching SKU, campaign, action, market and channel contribute 8, 5, 3, 2 and 1 points. Unspecified fields contribute zero. Discard zero-score events and return at most five, with newer events winning ties. The fixed weights define an exact scoring task. The workload makes no assumption that these weights maximize business value.

- **C++ scoped scan** starts from a merchant-specific partition, binary searches for the cutoff and scores every eligible event. Both native methods use the same bounded heap.
- **C++ postings** partitions each field value by merchant. It seeks to the cutoff in the requested lists, then merges them newest first. The sum of the active list weights bounds every unseen score. Once a full heap's weakest score reaches that bound, every unseen event is older and incapable of winning even a tie. Search can stop exactly.
- **Python postings** independently accumulates scores by event ID across all eligible postings and uses `heapq.nlargest`. It uses the same score and ordering with a different implementation. An additional Python brute-force scan checks the first measured query of each template at each size.

## Single-thread measurements

The table reports microseconds per query and kernel queries per second. Each size used 64 warm-up and 2,048 timed requests. Both native paths saw identical requests in alternating execution order. Python ran separately in a fresh process. Results were checked before writing the report.

| Events | Kernel | P50 µs | P95 µs | P99 µs | Queries/s |
|---:|---|---:|---:|---:|---:|
| 10,000 | C++ scoped scan | 1.71 | 20.29 | 26.88 | 198,744.0 |
| 10,000 | C++ postings | 1.08 | 6.96 | 14.54 | 497,398.7 |
| 10,000 | Python postings | 12.83 | 128.58 | 619.00 | 17,194.3 |
| 100,000 | C++ scoped scan | 22.54 | 342.42 | 719.96 | 9,357.9 |
| 100,000 | C++ postings | 3.71 | 61.25 | 128.00 | 81,474.2 |
| 100,000 | Python postings | 54.96 | 1,037.42 | 2,823.67 | 3,647.7 |
| 1,000,000 | C++ scoped scan | 480.33 | 16,468.38 | 43,082.04 | 335.5 |
| 1,000,000 | C++ postings | 25.25 | 938.54 | 7,858.08 | 2,784.7 |
| 1,000,000 | Python postings | 653.63 | 40,320.75 | 103,369.29 | 134.6 |

| Events | C++ partition build (ms) | C++ postings build (ms) | Python postings build (ms) | Native process peak (MiB) | Python process peak (MiB) |
|---:|---:|---:|---:|---:|---:|
| 10,000 | 0.11 | 4.10 | 38.75 | 5.80 | 26.95 |
| 100,000 | 0.51 | 18.75 | 511.65 | 13.55 | 48.06 |
| 1,000,000 | 15.30 | 583.97 | 12,635.90 | 80.83 | 111.66 |

At one million events the C++ index took about 584 ms to build, versus 15 ms to partition for scanning. Its median lookup took 25.25 µs, yet the 99th percentile reached 7.86 ms. The long tail matters when deciding whether a request can afford another retrieval pass. Profiling by merchant volume and query shape on an isolated host would help separate skew from scheduling effects.

### Measurement limits

- One run on a shared 16 GB Apple M4 Mac running other experiments, with Python 3.12.14 and Apple Clang 21.0.0, seed 72. The host was under heavy load. Use the archived latencies as observations. Repeated, isolated runs are needed for portable speed comparisons.
- Monotonic wall-clock timers cover the search call, including result construction. Nearest-rank percentiles and measured queries divided by summed search time exclude fixture creation, I/O, validation, and index construction. No request concurrency or result memoization was used.
- Peak resident set size comes from `getrusage`. The native process holds the corpus, queries, partitions **and** postings simultaneously. The Python measurement includes its interpreter, rows, queries and postings. Parent process and compiler memory are excluded.
- Integer lookup agreement validates the data structure and ranking logic. It says nothing about whether memories are factually correct, which documents should be retrieved from natural conversations, or how the merchant agent performs.

## Reproduce

Use Python 3.11+ and a C++17 compiler on macOS or Linux. The driver uses the Python standard library, a temporary binary and transient synthetic fixtures. It makes no network calls.

```sh
python -m unittest tests.test_v2_index -v
python -m v2.index_scale --sizes 10000 100000 1000000 --queries 2048 --warmup 64 --k 5 --seed 72 --out runs/v2/index.json
```

Set `CXX` to a compiler executable if needed. The default test suite skips the compiled check when a compiler is unavailable. Compare `fixture_sha256` and `output_sha256` against the archived run on a matching platform. The fixture includes native-endian 32-bit values. The output hash covers all measured ordered score-ID pairs. A ranking mismatch aborts the run. Timing has no pass threshold.
