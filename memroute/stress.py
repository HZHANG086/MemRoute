"""Test whether deleting unrelated records changes a learned routing decision."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean

from .corpus import generate
from .experiment import save_json, save_rows
from .memory import _ask, _parse, read
from .metrics import measure
from .policy import Archive, apply
from .router import Policy, fit_tree
from .search import Search


def shorten(e):
    """Remove up to two same-project writes about unrelated attributes, preserving IDs."""
    query = e["question"]
    project, fields, _, _ = _ask(query)
    removed, keep = [], []
    for row in e["history"]:
        record = _parse(row["text"])
        if record and record[0] == project and record[1] not in fields and len(removed) < 2:
            removed.append(row["id"])
        else:
            keep.append(row)
    return dict(e, history=keep), removed


def without_counts(records, depth, seed):
    exclude = {"length", "mentions", "guest_mentions", "change_mentions"}
    masked = [
        dict(r, features={k: v for k, v in r["features"].items() if k not in exclude}) for r in records
    ]
    return fit_tree(masked, depth, seed)


def challenge(reference, out, n=120, seed=91):
    out.mkdir(exist_ok=True, parents=True)
    summary = json.loads((reference / "summary.json").read_text())
    cfg = summary["config"]
    trained = Policy(json.loads((reference / "router.json").read_text()))
    train = [json.loads(x) for x in (reference / "train_rewards.jsonl").read_text().splitlines()]
    robust = without_counts(train, trained.spec["depth"], cfg["seed"])
    save_json(out / "query_only.json", robust.spec)
    engine = Search(mode=cfg["mode"])
    rows = []
    try:
        data = generate("test", n, seed)
        engine.warm([r["text"] for e in data for r in e["history"]])
        engine.warm([e["question"] for e in data])
        for episode in data:
            changed, dropped = shorten(episode)
            if not dropped:
                continue
            if read(changed["question"], changed["history"] + changed["context"]) != episode["gold"]:
                raise RuntimeError("Perturbation changed the required answer")
            for name, policy in (("original", trained), ("query_only", robust)):
                row = {
                    "id": episode["id"],
                    "scenario": episode["scenario"],
                    "method": name,
                    "removed": dropped,
                }
                for key, e in (("before", episode), ("after", changed)):
                    decision = apply(
                        "router",
                        Archive.build(e["history"]),
                        e["question"],
                        e["context"],
                        engine,
                        policy,
                    )
                    score = measure(e, decision, cfg["tokenizer"])
                    row[key] = dict(
                        success=score["success"],
                        action=decision["action"],
                        tokens=score["tokens"],
                        error=score["error"],
                    )
                rows.append(row)
    finally:
        engine.close()
    stats = {}
    for name in ("original", "query_only"):
        part = [r for r in rows if r["method"] == name]
        by_stage = {
            k: {
                "success": mean(int(r[k]["success"]) for r in part),
                "passed": sum(r[k]["success"] for r in part),
                "tokens": mean(r[k]["tokens"] for r in part),
                "actions": dict(Counter(r[k]["action"] for r in part)),
            }
            for k in ("before", "after")
        }
        stats[name] = dict(
            n=len(part),
            **by_stage,
            flips=sum(r["before"]["action"] != r["after"]["action"] for r in part),
            losses=sum(r["before"]["success"] and not r["after"]["success"] for r in part),
        )
    result = {"n_generated": n, "seed": seed, "methods": stats}
    save_json(out / "summary.json", result)
    save_rows(out / "pairs.jsonl", rows)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=Path("results/reference"))
    parser.add_argument("--out", type=Path, default=Path("runs/stress"))
    args = parser.parse_args()
    print(json.dumps(challenge(args.reference, args.out), indent=2))
