"""Offline, counterbalanced human review of archived synthetic responses."""

import argparse
import csv
import hashlib
import itertools
import json
import random
import secrets
from collections import Counter, defaultdict
from pathlib import Path

from memroute.judge import COLUMNS, DEFAULT_RUBRIC, SWAP, _card, agreement, run_judge
from memroute.judge_replay import replay
from memroute.lab import grade, parse

from .review_ui import page

ROOT = Path(__file__).resolve().parents[1] / "results"
MODELS = ("qwen06", "qwen4")
SEED = 2027
DRAWS = 2000


def encode(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(x):
    return hashlib.sha256(encode(x).encode()).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_rows(path):
    with path.open(encoding="utf-8") as file:
        yield from map(json.loads, file)


def check(candidate, episode):
    pred, visible = candidate["prediction"], candidate["visible"]
    records = episode["history"] + episode["context"]
    if any(r not in records for r in visible) or len({r["id"] for r in visible}) != len(visible):
        raise ValueError("Visible records do not match the synthetic episode")
    if grade(pred, episode["gold"], visible)["success"] is not candidate["success"]:
        raise ValueError("Recomputed success differs from the archive")


def signature(candidate):
    """Treat citations and visible IDs as sets. Never deduplicate across questions."""
    pred = candidate["prediction"]
    response = encode({**pred, "evidence": sorted(set(pred["evidence"]))})
    return response, tuple(sorted(r["id"] for r in candidate["visible"]))


def reference(pair):
    a, b = (pair[side]["success"] for side in ("a", "b"))
    return "TIE" if a == b else "A" if a else "B"


def make_panel(root=ROOT, limit=300):
    """Keep distinct predictions first, then balance alternative evidence by scenario."""
    episodes = {e["id"]: e for e in read_rows(root / "reference/episodes.jsonl")}
    pool = defaultdict(dict)
    seen, invalid = set(), 0
    for model in MODELS:
        for row in read_rows(root / "llm" / model / "predictions.jsonl"):
            uid = row["id"]
            episode = episodes[uid]
            entry = (model, uid, row["strategy"])
            if entry in seen or any(episode[k] != row[k] for k in ("question", "scenario", "gold")):
                raise ValueError("Duplicate prediction or mismatched episode")
            seen.add(entry)
            check(row, episode)
            if row["prediction"] != parse(row["raw"]) or row["invalid"] != (row["prediction"] is None):
                raise ValueError("Invalid archived prediction")
            if row["invalid"]:
                invalid += 1
                continue
            pool[uid].setdefault(signature(row), row)

    # Both readers must cover every action on the same complete set of episodes.
    cohort = {uid for _, uid, _ in seen}
    for model in MODELS:
        summary = load(root / "llm" / model / "summary.json")
        expected = {(model, uid, method) for uid in cohort for method in summary["methods"]}
        if (len(expected) != summary["n"] or len(cohort) != summary["n_episodes"]
                or expected != {k for k in seen if k[0] == model}):
            raise ValueError("Incomplete episode × strategy matrix")

    rng = random.Random(SEED)
    primary, extras = [], defaultdict(list)
    for uid, responses in sorted(pool.items()):
        episode = episodes[uid]
        variants = defaultdict(list)
        for a, b in itertools.combinations(sorted(responses), 2):
            if a[0] == b[0]:
                continue
            pid = digest([uid, a, b])
            # Avoid deriving the nominal A/B identity from lexicographic answer order.
            if rng.getrandbits(1):
                a, b = b, a
            variants[tuple(sorted((a[0], b[0])))].append(
                dict(id=pid, episode=uid, scenario=episode["scenario"], panel="generated",
                     question=episode["question"], gold=episode["gold"], a=responses[a], b=responses[b])
            )
        for choices in variants.values():
            rng.shuffle(choices)
            primary.append(choices.pop())
            extras[episode["scenario"]].extend(choices)

    available = len(primary) + sum(map(len, extras.values()))
    if not len(primary) <= limit <= available:
        raise ValueError(f"Choose a generated panel size between {len(primary)} and {available}")
    panel = list(primary)
    for choices in extras.values():
        rng.shuffle(choices)
    while len(panel) < limit:
        scenarios = sorted(extras)
        rng.shuffle(scenarios)
        for scenario in scenarios:
            if extras[scenario] and len(panel) < limit:
                panel.append(extras[scenario].pop())

    controls = load(root / "llm" / MODELS[0] / "pairs.json")
    for pair in controls:
        episode = episodes[pair["id"]]
        if any(episode[k] != pair[k] for k in ("question", "gold")):
            raise ValueError("Mismatched control")
        for side in ("a", "b"):
            check(pair[side], episode)
        panel.append(dict(pair, episode=pair["id"], scenario=episode["scenario"], panel="control"))

    unique = {
        (p["episode"], *sorted((signature(p["a"]), signature(p["b"])))) for p in panel
        if signature(p["a"]) != signature(p["b"])
    }
    if len(unique) != len(panel):
        raise ValueError("Repeated or identical pair")
    design = {
        "sampler_seed": SEED, "source_completions": len(seen), "invalid_excluded": invalid,
        "source_episodes": len({s[1] for s in seen}), "eligible_generated_pairs": available,
        "distinct_generated_response_pairs_ignoring_seen": len(primary),
        "generated_pairs": limit, "additional_evidence_variants": limit - len(primary),
        "control_pairs": len(controls),
        "controls_differing_only_in_seen": sum(
            signature(p["a"])[0] == signature(p["b"])[0] for p in controls
        ),
        "cards_per_reviewer": len(panel),
        "unique_episodes": len({p["episode"] for p in panel}),
        "fingerprint": digest([(p["id"], p["panel"], p["episode"], _card(p)) for p in panel]),
    }
    for source in ("generated", "control"):
        selected = [p for p in panel if p["panel"] == source]
        design[source] = {
            "episodes": len({p["episode"] for p in selected}),
            "max_cards_per_episode": max(Counter(p["episode"] for p in selected).values()),
            "scenarios": dict(sorted(Counter(p["scenario"] for p in selected).items())),
            "reference_ties": sum(reference(p) == "TIE" for p in selected),
        }
    return panel, design


def judges(root=ROOT):
    """Revalidate logged responses. Never assign control judgments to generated answers."""
    controls = load(root / "llm" / MODELS[0] / "pairs.json")
    tables = {}
    for model in MODELS:
        directory = root / "llm" / model
        saved = load(directory / "judge.json")
        if load(directory / "pairs.json") != controls or saved["rubric"] != DEFAULT_RUBRIC:
            raise ValueError("Judge panel or rubric mismatch")
        replay(controls, saved)
        lines = iter(item["raw"].strip().partition("\n")[0] for item in saved["completions"])
        sensitivity = run_judge(controls, lambda _: next(lines))
        for mode, result in (("strict", saved), ("first_line_exploratory", sensitivity)):
            tables[f"{model}_{mode}"] = {r["id"]: r for r in result["rows"]}
    return tables


def fraction(a, b):
    return a / b if b else None


def estimate(triples, draws=DRAWS):
    """Bootstrap whole episodes. Single-cluster comparisons have no interval."""
    groups = defaultdict(list)
    for episode, left, right in triples:
        groups[episode].append((left, right))

    def metric(cluster_ids):
        pairs = [pair for key in cluster_ids for pair in groups[key]]
        return agreement([a for a, _ in pairs], [b for _, b in pairs])

    keys = sorted(groups)
    stats = metric(keys)
    stats["episodes"] = len(keys)
    rng = random.Random(SEED)
    trials = []
    if len(keys) >= 2:
        trials = [metric(rng.choices(keys, k=len(keys))) for _ in range(draws)]
    for name in ("agreement", "cohen_kappa"):
        samples = sorted(t[name] for t in trials if t[name] is not None)
        n = len(samples)
        stats[name + "_valid_draws"] = n
        # Suppress unstable intervals when most replicates are undefined.
        stats[name + "_ci95"] = (
            [samples[int(.025 * n)], samples[int(.975 * n)]] if n and n >= .9 * draws else None
        )
    return stats


def first_rate(displayed):
    counts = Counter(displayed)
    return {"first": counts["A"], "second": counts["B"], "ties": counts["TIE"],
            "first_rate_among_decisive": fraction(counts["A"], counts["A"] + counts["B"])}


def audit(design, tables):
    report = {
        "panel": design, "human_status": "uncollected", "human_labels": 0,
        "interval": {"unit": "episode", "draws": DRAWS, "seed": SEED, "method": "percentile"},
        "judge_scope": "Archived deterministic controls only", "judges": {},
    }
    for key, table in tables.items():
        complete = [r for r in table.values() if r["forward"] and r["reverse_displayed"]]
        stable = [(r["id"], r["reference"], r["consensus"]) for r in complete if r["consensus"]]
        report["judges"][key] = {
            "valid_both_orders": len(complete), "stable": len(stable),
            "unparsed_replies": sum(
                row[order] is None for row in table.values() for order in ("forward", "reverse_displayed")
            ),
            "unresolved": len(table) - len(stable),
            "coverage": fraction(len(stable), len(table)),
            "order_consistency": fraction(len(stable), len(complete)),
            "displayed": first_rate(r[k] for r in complete for k in ("forward", "reverse_displayed")),
            "stable_correct_over_all": fraction(sum(a == b for _, a, b in stable), len(table)),
            "stable_vs_programmatic_reference": estimate(stable),
        }
    return report


def tasks(panel, nonce, side):
    """Opposite presentations per pair, independently shuffled and pseudonymized."""
    rng = random.Random(nonce)
    strata = defaultdict(list)
    for pair in panel:
        strata[pair["panel"], pair["scenario"]].append(pair)
    assignments = []
    for group in strata.values():
        group = list(group)
        rng.shuffle(group)
        offset = rng.getrandbits(1)
        for i, pair in enumerate(group):
            assignments.append((pair, bool((i + offset + side) % 2)))
    random.Random(f"{nonce}/{side}").shuffle(assignments)
    for pair, swap in assignments:
        card = _card(pair)
        if swap:
            card["A"], card["B"] = card["B"], card["A"]
        item = "item-" + digest([nonce, side, pair["id"]])[:16]
        yield pair["id"], swap, {"item": item, "label": "", **{k: encode(v) for k, v in card.items()}}


def export(out, panel, design):
    # Only write a fresh private packet directory under the ignored runs/ tree.
    if not out.resolve().is_relative_to((ROOT.parent / "runs").resolve()):
        raise ValueError("Keep review packets in the repository's ignored runs/ directory")
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    nonce = secrets.token_hex(32)
    key = {"nonce": nonce, "fingerprint": design["fingerprint"]}
    with (out / "private.json").open("x", encoding="utf-8") as file:
        json.dump(key, file)
    for side in range(2):
        cards = [card for _, _, card in tasks(panel, nonce, side)]
        (out / f"reviewer-{side+1}.html").write_text(page(cards), encoding="utf-8")
        with (out / f"reviewer-{side+1}.csv").open("x", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(cards)


def labels(path, expected):
    """Require untouched card columns and all item IDs. Blanks are missing labels."""
    lookup = {card["item"]: (uid, swap, card) for uid, swap, card in expected}
    answers, displayed = {}, {}
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file, strict=True)
        if reader.fieldnames != list(COLUMNS):
            raise ValueError("Keep the original CSV header")
        for row in reader:
            item = row["item"]
            if item not in lookup:
                raise ValueError("Unexpected or duplicate review item")
            uid, swap, original = lookup.pop(item)
            if not isinstance(row["label"], str) or {**row, "label": ""} != original:
                raise ValueError(f"Modified card {item}")
            label = row["label"].strip().upper()
            if not label:
                continue
            if label not in ("A", "B", "TIE"):
                raise ValueError(f"Invalid label at {item}")
            answers[uid] = SWAP[label] if swap else label
            displayed[uid] = label
    if lookup or not answers:
        raise ValueError("Require all original rows and at least one label from each reviewer")
    return answers, displayed


def compare(panel, design, tables, private, sheets):
    if private["fingerprint"] != design["fingerprint"]:
        raise ValueError("The mapping does not belong to these cards")
    reviewers = [labels(path, tasks(panel, private["nonce"], i)) for i, path in enumerate(sheets)]
    (left, shown1), (right, shown2) = reviewers
    joined = left.keys() & right.keys()
    if not joined:
        raise ValueError("Reviewers have no jointly labeled cards")
    result = {"fingerprint": design["fingerprint"], "overlap": len(joined),
              "missing_either": len(panel) - len(joined), "bootstrap_draws": DRAWS}
    for source in ("generated", "control"):
        selected = {p["id"]: p for p in panel if p["panel"] == source}
        common = sorted(joined & selected.keys())
        report = {
            "available": len(selected), "overlap": len(common),
            "reviewers": [
                {"labeled": len(shown.keys() & selected.keys()),
                 "displayed_on_overlap": first_rate(shown[i] for i in common)}
                for shown in (shown1, shown2)
            ],
            "inter_rater": estimate([(selected[i]["episode"], left[i], right[i]) for i in common]),
        }
        consensus = {i: left[i] for i in common if left[i] == right[i]}
        report["human_consensus"] = len(consensus)
        report["consensus_vs_reference"] = estimate([
            (selected[i]["episode"], label, reference(selected[i])) for i, label in consensus.items()
        ])
        if source == "control":
            report["human_vs_judge"] = {}
            for key, table in tables.items():
                aligned = [(i, label, table[i]["consensus"]) for i, label in consensus.items()
                           if table[i]["consensus"]]
                report["human_vs_judge"][key] = {
                    "both_stable_over_jointly_reviewed": fraction(len(aligned), len(common)),
                    "stable_agree_over_jointly_reviewed": fraction(
                        sum(h == j for _, h, j in aligned), len(common)
                    ),
                    "consensus_vs_stable": estimate(aligned),
                    "reviewers_vs_stable_on_overlap": [
                        estimate([(i, answers[i], table[i]["consensus"]) for i in common
                                  if table[i]["consensus"]])
                        for answers in (left, right)
                    ],
                }
        result[source] = report
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("audit")
    create = commands.add_parser("export")
    create.add_argument("out", type=Path)
    score = commands.add_parser("compare")
    score.add_argument("private", type=Path)
    score.add_argument("sheets", type=Path, nargs=2)
    args = parser.parse_args()
    panel, design = make_panel()
    tables = judges()
    if args.command == "audit":
        data = audit(design, tables)
    elif args.command == "export":
        export(args.out, panel, design)
        data = {"cards_per_reviewer": len(panel), "folder": str(args.out)}
    else:
        data = compare(panel, design, tables, load(args.private), args.sheets)
    print(json.dumps(data, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
