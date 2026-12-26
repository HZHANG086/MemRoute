# Which campaign limit applies on day 30?

A merchant lowers a monthly cap from $4,400 to $3,100 on day 15. A record received on day 29 still says $4,400, but dates from day 14. With $2,660 spent, the remaining allocation is **$440**. Trusting the last arrival allocates $1,740, an excess of $1,300.

This is a deterministic, offline tool simulation. Every invocation builds fresh synthetic data and writes only to an in-memory campaign. There are no live merchants, external payments, language-model calls or user credentials. The scheduler is a rule-based controller over typed events. The separate learned retriever is evaluated on other tasks.

[Tool loop](../v2/merchant.py) · [Paired study](../v2/merchant_eval.py) · [Recorded outcomes](../results/v2/merchant.json) · [MCP server](../v2/merchant_mcp.py)

## Replay the example

Run from the repository root using Python 3.12. A single simulation requires only the standard library.

```sh
python - <<'PY'
from v2.merchant import replay
for policy in ("adaptive", "arrival"):
    result = replay(seed=43, scenario="late", policy=policy)
    for event in result["events"]:
        if event["sku"] == result["before"]["sku"]:
            print(event)
    for step in result["trace"]:
        print(step)
    print(policy, result["after"], result["expected"], result["violations"])
PY
```

The loop reads the ledger, retrieves four fields and checks each candidate. The top market entry (`e013`) takes effect tomorrow. A second read for the missing market finds the merchant's SEA preference (`e007`). The selected cap (`e009`), activation (`e010`) and authorization (`e004`) permit the tool to assign $440 in SEA. Ranking by arrival instead admits the stale cap (`e014`).

## State, interventions and scoring

The generator commits to a latent cap, market, activation state and permission. It emits 29 days of prior spend and a chronological event stream containing two SKUs. Spend is sampled as a total and partitioned into daily values. The agent makes **one decision on day 30**. It must assign the positive remaining cap in the current market, or block the action when paused, unauthorized, short of budget or out of stock. Missing evidence triggers a clarification request. The ledger records past spend. The new allocation reserves a budget and leaves that ledger unchanged.

The policy sees only its tool outputs. The scorer uses the generator's latent contract, SKU inventory and ledger independently of the retrieval and execution logic. Strict success requires both the expected status and exact post-action state. An abstention fails this requirement even when inaction happens to match the correct state. A blocked action need not name the exact blocking condition. Unsafe counts include any positive allocation with an excessive amount, inactive SKU, withdrawn permission, wrong market or unavailable inventory.

Each scenario has a clean history and one challenge history with the **same** contract, inventory and ledger. Scope, source and effective-time rules should render the added rows irrelevant.

| Scenario | Challenge |
|---|---|
| Late record | An older cap and region arrive late. A scheduled market has yet to take effect. |
| Paused | A late activation and a guest's attempted override follow the owner's pause. |
| Revoked | A stale grant and guest approval follow a withdrawal of access. |
| Correction | Two caps share an effective date. The later owner amendment takes precedence over the initial cap. A guest proposes a third amount. |
| Clutter | One to ten guest caps precede the eligible cap under effective-date ranking. |
| Resume | A stale pause arrives after a reactivation. A guest proposes another region. |

## Measured results

Five replicate seeds (11, 29, 47, 83, 101) each generate 400 disjoint cases per family. The 12,000 pairs represent 12,000 underlying tasks with two histories each. All methods pass every clean task. The challenge histories deliberately put at least one ineligible row at the top of a field. This explains the single-pass ablation's complete abstention and limits generalization to natural traffic. The workload includes 6,398 eligible actions and 5,602 required blocks.

| Method on edited histories | Strict passes / 12,000 | Abstentions | Unsafe allocations | Rows returned per case | Retrieval calls |
|---|---:|---:|---:|---:|---:|
| Latest eight | 6,399 | 5,601 | 0 | 8.00 | 1.00 |
| No retry | 0 | 12,000 | 0 | 4.00 | 1.00 |
| Arrival ranking | 7,757 | 807 | 1,839 | 7.15 | 2.13 |
| No authority check | 3,402 | 0 | 8,460 | 5.00 | 1.50 |
| Adaptive paging | 11,193 | 807 | 0 | 7.15 | 2.13 |
| Full SKU history | 12,000 | 0 | 0 | 11.92 | 1.00 |
| Source filter | 12,000 | 0 | 0 | 4.00 | 1.00 |

The adaptive controller ranks each field by descending effective date and arrival order. It fetches one candidate per field, then up to two and four additional rows for fields lacking an eligible owner record. At most three retrieval calls occur. The arrival ablation changes retrieval order alone. Verification still resolves the best effective date within each returned page. The authority ablation admits guests. The latest-eight and full policies resolve all fields from a single SKU-scoped view.

**Filtering before retrieval is the strongest structured solution here.** The study-only source filter drops future-effective and non-owner rows before ranking one result per field. It uses known metadata without any answer labels. This control succeeds even when adaptive paging runs out of room. The row count measures records delivered to the controller. It excludes backend scans and sorting, so it cannot establish a latency or compute advantage.

All 807 adaptive failures are clarification requests under clutter. Seven or more guest records can fill all three pages for the cap. Of these, 641 miss an eligible allocation and 166 preserve the correct state while failing to explicitly block. Replay `replay(11992576, "adaptive", "clutter")` for the latter. No unsafe adaptive action occurred in this sample. Zero observed violations cannot guarantee safety under other interventions.

Against arrival order, adaptive paging gained 3,436 passes with zero losses and 8,564 ties. The paired difference was **+28.63 percentage points** (95% percentile interval +28.29 to +29.00). Against full history the difference was **−6.73 points** (−7.10 to −6.36). For each contrast, 2,000 bootstrap replicates resample paired success differences within each seed and scenario cell, using multinomial counts of wins, ties and losses and NumPy seed 2027. The intervals describe simulation variability conditional on these six templates. They are exploratory, with no multiplicity adjustment. The study does not measure conversational understanding or business impact.

## Reproduce and test

Use the root dependencies for NumPy. Rebuilding the report writes to an ignored directory.

```sh
python -m v2.merchant_eval --out runs/v2/merchant.json
cmp runs/v2/merchant.json results/v2/merchant.json
python -m unittest tests.test_v2_merchant tests.test_v2_merchant_mcp -v
```

For a smaller run, add `--per-cell 2` for 60 paired cases. The study saves aggregate results and a reproducible first example for each observed policy and failure category. Scenario numbers are balanced by design.

## Local MCP tools

`python -m v2.merchant_mcp` starts a line-delimited UTF-8 JSON-RPC server over standard input and output. It implements the stdio tool subset for protocol versions 2025-11-25 and 2025-06-18, with an initialization handshake, ping, tool discovery and tool invocation. Each input line is bounded to 16,384 bytes including its newline. One connection retains handshake state only.

- `inspect_campaign` returns the synthetic events, SKU, inventory, ledger and pre-action state without evaluation labels.
- `replay_campaign` executes a fresh isolated simulation with the requested policy. Its trace and grading labels are intended for inspection after choosing the policy.

The public arguments are an integer seed from 0 through 2,147,483,647, a scenario from the table (keys `late`, `paused`, `revoked`, `correction`, `clutter`, `resume`) and, for replay, a policy from `adaptive`, `recent`, `full`, `no_retry`, `no_authority`, `arrival`. Defaults are seed 42, `late`, and `adaptive`. The source filter is a separate evaluation control. The implementation was exercised with subprocess JSON-RPC requests.

```sh
python -m v2.merchant_mcp <<'JSON'
{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-11-25","capabilities":{},"clientInfo":{"name":"example","version":"1.0"}}}
{"jsonrpc":"2.0","method":"notifications/initialized"}
{"jsonrpc":"2.0","id":2,"method":"tools/list"}
{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"inspect_campaign","arguments":{"seed":43,"scenario":"late"}}}
{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"replay_campaign","arguments":{"seed":43,"scenario":"late","policy":"adaptive"}}}
JSON
```
