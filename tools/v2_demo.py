"""Bundle public aggregates and deterministic simulator traces for GitHub Pages.

Run python -m tools.v2_demo from the repository root. No model or download is needed.
"""

import json
from pathlib import Path

from v2.merchant import replay

ROOT = Path(__file__).resolve().parents[1]
ASSET = ROOT / "docs" / "v2-demo.data.js"
METHODS = ("bm25_3", "bm25_5", "dense_5", "hybrid_3", "hybrid_5", "rerank_5")
FIELDS = ("recall", "all_evidence", "ndcg", "rr", "tokens")
CASES = ("late", "paused", "revoked", "correction", "resume", "clutter")
POLICIES = ("adaptive", "arrival", "no_authority", "recent", "no_retry", "full")


def traces():
    result = {}
    for case in CASES:
        seed = 11992576 if case == "clutter" else 43
        runs = {p: replay(seed=seed, policy=p, scenario=case) for p in POLICIES}
        base = runs["adaptive"]
        packet = {name: base[name] for name in ("seed", "day", "events", "before", "expected")}
        packet["policies"] = {}
        for name, run in runs.items():
            if any(run[key] != packet[key] for key in ("seed", "day", "events", "before", "expected")):
                raise ValueError("Unpaired histories")
            packet["policies"][name] = {
                key: run[key] for key in ("trace", "after", "status", "success", "reason", "violations")
            }
        result[case] = packet
    return result


def leaderboard(source):
    aggregate = {}
    for name in ("locomo", "longmemeval"):
        ds = source["datasets"][name]
        aggregate[name] = {
            "n": ds["n"],
            "groups": ds["groups"],
            "methods": {
                key: {field: ds["methods"][key][field] for field in FIELDS}
                for key in METHODS
            },
            "contrast": {
                field: ds["contrasts"]["rerank_5_minus_hybrid_5"][field]
                for field in ("delta_recall", "bootstrap95", "wins", "ties", "losses")
            },
        }
    return aggregate


def campaign_totals():
    path = ROOT / "results/v2/merchant.json"
    batches = json.loads(path.read_text(encoding="utf-8"))["by_scenario"]
    return {name: {p: batches[name][p] for p in POLICIES} for name in CASES}


def asset_text():
    source = json.loads((ROOT / "results/v2/public.json").read_text(encoding="utf-8"))
    obj = {"cases": traces(), "batches": campaign_totals(), "datasets": leaderboard(source)}
    payload = json.dumps(obj, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    return f"window.memrouteData={payload};\n"


if __name__ == "__main__":
    ASSET.write_text(asset_text(), encoding="utf-8")
    print(f"Saved {ASSET.relative_to(ROOT)}")
