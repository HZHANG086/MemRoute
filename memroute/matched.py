"""Check when a fixed reader trace can be reused for the revised routing policy."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from .experiment import save_json
from .lab import RULES, grade, parse, prompt
from .policy import Archive, apply
from .router import Policy
from .search import Search


def load_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def verify(root):
    ref = root / "reference"
    episodes = load_rows(ref / "episodes.jsonl")
    data = load_rows(ref / "traces.jsonl")
    by_id = {(row["id"], row["strategy"]): row for row in data}
    digest = hashlib.sha256((ref / "traces.jsonl").read_bytes()).hexdigest()
    policy = Policy(json.loads((root / "stress" / "query_only.json").read_text()))
    engine = Search("neural")
    new = {}
    try:
        for e in episodes:
            q = e["question"]
            d = apply("router", Archive.build(e["history"]), q, e["context"], engine, policy)
            new[e["id"]] = dict(action=d["action"], prompt=prompt(q, d["visible"]))
    finally:
        engine.close()
    matches = Counter()
    for method in ("router", "adaptive"):
        for episode_id, trial in new.items():
            peer = by_id[episode_id, method]
            if trial["prompt"] == prompt(peer["question"], peer["visible"]):
                matches[method] += 1
    models = {}
    for file in sorted((root / "llm").glob("*/summary.json")):
        folder = file.parent
        summary = json.loads((folder / "summary.json").read_text())
        if summary["traces_sha256"] != digest:
            raise ValueError("Reader run used different source traces.")
        if summary["prompt_rules"] != RULES:
            raise ValueError("Archived prompt rules differ")
        predictions = load_rows(folder / "predictions.jsonl")
        for r in predictions:
            t = by_id[r["id"], r["strategy"]]
            if any(r[k] != t[k] for k in ("question", "visible", "gold", "scenario")):
                raise ValueError("Reader data does not match the archived evidence.")
            checks = grade(parse(r["raw"]), r["gold"], r["visible"])
            if any(r[k] != v for k, v in checks.items()):
                raise ValueError("Unable to reproduce the reader labels.")
        original = {r["id"]: r for r in predictions if r["strategy"] == "router"}
        fixed = {r["id"]: r for r in predictions if r["strategy"] == "adaptive"}
        if (
            fixed.keys() != original.keys()
            or len(fixed) != summary["n_episodes"]
            or sum(r["strategy"] in ("adaptive", "router") for r in predictions) != 2 * len(fixed)
        ):
            raise ValueError("Reader pair mismatch")
        counts = Counter()
        for i, r in fixed.items():
            if prompt(r["question"], r["visible"]) != new[i]["prompt"]:
                raise ValueError(
                    "Cannot reuse a different reader input. Run the revised policy separately."
                )
            if original[i]["success"] != r["success"]:
                counts[r["scenario"]] += 1
        models[summary["model"]] = dict(
            n=len(fixed),
            identical_inputs=len(fixed),
            predictions_sha256=hashlib.sha256((folder / "predictions.jsonl").read_bytes()).hexdigest(),
            original_passed=sum(r["success"] for r in original.values()),
            reused_passed=sum(r["success"] for r in fixed.values()),
            outcome_changes_by_scenario=dict(counts),
        )
    return {
        "n": len(episodes),
        "traces_sha256": digest,
        "policy_sha256": hashlib.sha256((root / "stress" / "query_only.json").read_bytes()).hexdigest(),
        "matching_prompt_counts": dict(matches),
        "models": models,
        "source": "Exact prompt matches to archived adaptive generations. No new model calls.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("runs/matched.json"))
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result = verify(args.root)
    save_json(args.out, result)
    print(json.dumps(result, indent=2))
