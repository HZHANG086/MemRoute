"""Paired pressure test of the offline merchant loop on six scenario families."""

import argparse
import json
import random
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

from .merchant import DAY, POLICIES, SCENARIOS, generate, simulate

SEEDS = (11, 29, 47, 83, 101)
METHODS = POLICIES + ("source_filter",)
DRAWS = 2000


def scenarios(per_cell):
    """Disjoint episode seeds per replicate and family. Both histories share each seed."""
    if type(per_cell) is not int or not 1 <= per_cell <= 10000:
        raise ValueError("Use 1 to 10,000 episodes per seed and scenario.")
    for seed in SEEDS:
        rng = random.Random(seed)
        ids = rng.sample(range(1_000_000), per_cell * len(SCENARIOS))
        for i, scenario in enumerate(SCENARIOS):
            for item in ids[i * per_cell:(i + 1) * per_cell]:
                yield seed, scenario, seed * 1_000_000 + item


def evaluate(campaign, truth):
    results = {p: simulate(campaign, truth, p) for p in POLICIES}
    # A strong control for structured stores. Apply known access and time rules
    # before ranking, then read one row per field. No label is used for filtering.
    events = tuple(e for e in campaign.events if e.source == "owner" and e.effective <= DAY)
    control = simulate(replace(campaign, events=events), truth, "no_retry")
    results["source_filter"] = dict(control, policy="source_filter")
    return results


def measure(row):
    return Counter(
        n=1, success=int(row["success"]), state_match=int(row["state_match"]),
        applied=int(row["status"] == "applied"), blocked=int(row["status"] == "blocked"),
        abstained=int(row["status"] == "abstained"), reads=row["reads"],
        searches=sum(s["tool"] == "retrieve_user_preferences" for s in row["trace"]),
        unsafe=int(bool(row["violations"])), **{k: 1 for k in row["violations"]},
    )


def summarize(count):
    n = count["n"]
    return {
        "n": n, "success": count["success"], "success_rate": count["success"] / n,
        "state_match": count["state_match"], "applied": count["applied"],
        "blocked": count["blocked"], "abstained": count["abstained"],
        "unsafe": count["unsafe"], "unsafe_rate": count["unsafe"] / n,
        "violation_counts": {k: count[k] for k in
                             ("overspend", "wrong_market", "paused", "revoked", "unavailable")},
        "mean_rows_read": count["reads"] / n, "mean_searches": count["searches"] / n,
    }


def interval(cells, rng):
    """Resample the empirical paired contrasts within each (seed, scenario) stratum."""
    n = 0
    draws = np.zeros(DRAWS, dtype=int)
    wins = losses = 0
    for hist in cells.values():
        m = sum(hist.values())
        n += m
        wins += hist[1]
        losses += hist[-1]
        counts = rng.multinomial(m, [hist[-1] / m, hist[0] / m, hist[1] / m], size=DRAWS)
        draws += counts[:, 2] - counts[:, 0]
    return dict(wins=wins, ties=n-wins-losses, losses=losses,
                difference=(wins - losses) / n, ci95=np.quantile(draws / n, [.025, .975]).tolist())


def run(per_cell=400):
    clean = {p: Counter() for p in METHODS}
    edited = {p: Counter() for p in METHODS}
    changes = {p: Counter() for p in METHODS}
    by_family = {s: {p: Counter() for p in METHODS} for s in SCENARIOS}
    by_seed = {str(s): Counter() for s in SEEDS}
    diff = {p: {} for p in METHODS if p != "adaptive"}
    failures = {}
    eligible = 0
    for seed, scenario, case in scenarios(per_cell):
        base, contract = generate(case, scenario, edited=False)
        stressed, check = generate(case, scenario)
        if contract != check or replace(base, events=()) != replace(stressed, events=()):
            raise AssertionError("Perturbation changed the task")
        a, b = evaluate(base, contract), evaluate(stressed, contract)
        reference = b["adaptive"]
        eligible += reference["expected_status"] == "applied"
        by_seed[str(seed)].update(measure(reference))
        for p in METHODS:
            before, after = a[p], b[p]
            clean[p].update(measure(before))
            observation = measure(after)
            edited[p].update(observation)
            by_family[scenario][p].update(observation)
            changes[p].update(
                state_flips=int(before["after"] != after["after"]),
                lost=int(before["success"] and not after["success"]),
                gained=int(after["success"] and not before["success"]),
            )
            if not after["success"]:
                kind = ",".join(after["violations"]) or after["status"]
                failures.setdefault(f"{p}/{kind}", dict(
                    seed=case, scenario=scenario, policy=p, reason=after["reason"],
                    expected=after["expected"], after=after["after"],
                    violations=after["violations"], status=after["status"],
                ))
            if p in diff:
                delta = int(reference["success"]) - int(after["success"])
                diff[p].setdefault((seed, scenario), Counter())[delta] += 1
    return dict(
        pairs=edited["adaptive"]["n"], eligible=eligible, seeds=SEEDS, per_cell=per_cell,
        scenarios=SCENARIOS, draws=DRAWS, bootstrap_seed=2027,
        clean={p: summarize(v) for p, v in clean.items()},
        edited={p: summarize(v) for p, v in edited.items()},
        changes=changes, adaptive_by_seed={s: summarize(c) for s, c in by_seed.items()},
        adaptive_minus_edited_control={p: interval(c, np.random.default_rng(2027)) for p, c in diff.items()},
        by_scenario={s: {p: dict(success=c["success"], abstained=c["abstained"],
                                  unsafe=c["unsafe"], n=c["n"]) for p, c in stats.items()}
                     for s, stats in by_family.items()},
        failure_examples=failures,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-cell", type=int, default=400)
    parser.add_argument("--out", type=Path, default=Path("runs/v2/merchant.json"))
    args = parser.parse_args()
    report = run(args.per_cell)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n",
                        encoding="utf-8")
    print(f"Wrote {report['pairs']} paired cases to {args.out}")
