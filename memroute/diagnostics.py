"""Report evidence availability separately from answer generation failures."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from .experiment import save_json


def classify(row):
    required = set(row["gold"]["evidence"])
    visible = {e["id"] for e in row["visible"]}
    if row["success"]:
        return "passed"
    if required - visible:
        return "evidence_unavailable"
    if row["invalid"]:
        return "invalid_output"
    if not row["correct"]:
        return "wrong_answer"
    return "wrong_citation"


def analyze(folder):
    rows = [json.loads(x) for x in (folder / "predictions.jsonl").read_text().splitlines()]
    counts = defaultdict(Counter)
    cases = {}
    for row in rows:
        name = row["strategy"]
        error = classify(row)
        counts[name][error] += 1
        cases.setdefault(row["id"], {})[name] = row["success"]
    methods = {}
    for name, group in counts.items():
        n = sum(group.values())
        seen = n - group["evidence_unavailable"]
        methods[name] = dict(
            n=n,
            counts=dict(group),
            sufficient=seen,
            success_if_sufficient=group["passed"] / seen if seen else None,
        )
    matched = {}
    if "router" in methods:
        for method in methods:
            if method == "router":
                continue
            diffs = [int(case["router"]) - int(case[method]) for case in cases.values()]
            matched[method] = dict(wins=diffs.count(1), losses=diffs.count(-1), ties=diffs.count(0))
    return dict(methods=methods, router_vs=matched)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    report = analyze(args.folder)
    save_json(args.folder / "errors.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
