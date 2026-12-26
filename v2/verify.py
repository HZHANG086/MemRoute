"""Check the release evidence using the Python standard library, offline."""
import hashlib
import json
import math
from pathlib import Path

from .checkpoints import REVISIONS
from .merchant import replay

RESULTS = Path(__file__).resolve().parents[1] / "results/v2"


def require(ok, what):
    if not ok:
        raise ValueError(f"Inconsistent release evidence: {what}")


def read(name):
    return json.loads((RESULTS / (name + ".json")).read_text(encoding="utf-8"))


def verify_public(public, policy):
    require(public["row_sha256"] == policy["row_sha256"], "retrieval and policy mismatch")
    require(public["row_count"] == 1997, "eligible questions")
    for key, n in [("locomo", 1527), ("longmemeval", 470)]:
        a, b = public["datasets"][key], policy["datasets"][key]
        require(a["n"] == b["n"] == sum(b["fold_sizes"]) == n, key)
        require(a["groups"] == b["groups"], "group counts")
        require(a["overlap"]["seen_v1"]["n"] == 60, "v1 overlap")
        for method, scores in a["methods"].items():
            for field, value in scores.items():
                require(math.isclose(value, b["methods"][method][field], abs_tol=1e-9),
                        f"{key}/{method}/{field}")
        for name in ("two_stage", "ridge", "mlp", "cart"):
            row = b["methods"][name]
            require(sum(row["choices"].values()) == n, name)
            rate = row["choices"].get("rerank_5", 0) / n
            require(math.isclose(row["rerank_rate"], rate), name + " usage")
            require(row["all_evidence"] <= row["recall"] <= 1, name + " recall")


def verify_merchant(data):
    for name, stats in data["edited"].items():
        require(data["pairs"] == stats["n"] == 12000, name + " pairs")
        for k in ("success", "n", "abstained", "unsafe"):
            require(sum(x[name][k] for x in data["by_scenario"].values()) == stats[k],
                    f"{name}/{k}")
    late = replay(43, "arrival", "late")
    correct = replay(43, "adaptive", "late")
    require(late["events"] == correct["events"] and correct["success"], "demo inputs")
    require(late["after"]["budget"] - correct["after"]["budget"] == 1300, "demo difference")
    require(late["violations"] == ["overspend"], "demo violation")


def main():
    # Detect stale files. The manifest is not a digital signature.
    manifest = read("manifest")
    actual = {f.name for f in RESULTS.glob("*.json") if f.name != "manifest.json"}
    require(set(manifest["sha256"]) == actual, "manifest membership")
    for filename, expected in manifest["sha256"].items():
        require(hashlib.sha256((RESULTS / filename).read_bytes()).hexdigest() == expected, filename)
    verify_public(read("public"), read("policy"))
    verify_merchant(read("merchant"))
    reader_hashes = set()
    for name, rev in REVISIONS.items():
        r = read("reader-" + name)
        require(r["model"] == name and r["revision"] == rev, name)
        require(len(r["constrained_labels"]) == len(r["greedy_labels"]) == r["n_prompts"] == 2000, name)
        reader_hashes.add(r["prompt_sha256"])
    require(len(reader_hashes) == 1, "reader prompt alignment")
    require(read("review")["human_labels"] == 0, "release annotation status")
    for row in read("index")["rows"]:
        require(row["queries"] == row["exact_matches"], "native parity")
    for levels in read("service")["workloads"].values():
        for row in levels.values():
            require(row["ok"] == row["requests"] and not row["errors"], "HTTP observations")
    print(f"Verified {len(actual)} result files, matched cohorts, policy counts and demo outcomes.")


if __name__ == "__main__":
    main()
