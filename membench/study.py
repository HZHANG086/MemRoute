"""Sensitivity to k and random seed, with a typed-key lookup control."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

from .dataset import generate
from .metrics import score
from .reader import read
from .retrieval import Memory, within

SEEDS = (43, 44, 45, 46, 47)
DEPTHS = (1, 2, 3, 5)
METHODS = ("vector", "adaptive", "key_lookup")


def lookup(memory, query, context, k):
    """How far can exact keys alone go if the input schema is already clean?"""
    present = {r["field"] for r in context
               if r["project"] == query["project"] and within(r, query["as_of"])}
    found = []
    for field in query["fields"]:
        if field in present:
            continue
        for i in memory.versions.get((query["project"], field), ()):
            event = memory.events[i]
            if within(event, query["as_of"]):
                found.append(event)
                break
        if len(found) == k:
            break
    return found


def evaluate(seed, per_scenario=24):
    counts = defaultdict(int)
    episodes = generate(seed, per_scenario)
    for episode in episodes:
        query, context = episode["query"], episode["context"]
        memory = Memory(episode["history"])
        order = {e["id"]: i for i, e in enumerate(episode["history"])}
        for method in METHODS:
            for k in DEPTHS:
                if method == "key_lookup":
                    items = lookup(memory, query, context, k)
                else:
                    items, _ = memory.retrieve(method, query, context, k)
                visible = sorted(items, key=lambda r: order[r["id"]]) + context
                prediction = read(query, visible)
                ok = score(episode["gold"], prediction, items, context, query)["success"]
                counts[k, method] += int(ok)
    return [{"seed": seed, "k": k, "method": method, "successes": counts[k, method],
             "episodes": len(episodes), "task_success": counts[k, method] / len(episodes)}
            for k in DEPTHS for method in METHODS]


def sweep(path):
    rows = [r for seed in SEEDS for r in evaluate(seed)]
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/study.csv"))
    rows = sweep(parser.parse_args().out)
    print("k   " + "".join(f"{method:>12}" for method in METHODS))
    for k in DEPTHS:
        values = []
        for method in METHODS:
            group = [r for r in rows if r["k"] == k and r["method"] == method]
            values.append(sum(r["successes"] for r in group) / sum(r["episodes"] for r in group))
        print(f"{k:<4}" + "".join(f"{v:>12.2%}" for v in values))


if __name__ == "__main__":
    main()
