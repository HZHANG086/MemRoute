"""Ten-way reply identification on complete pairs from MSC session five."""

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

from memroute.search import bm25
from tools.smoke_extra import ARCHIVES, MEMBER, archive, msc_source

SEEDS = (11, 37, 72, 113, 157)
SIZE = 10
METHODS = ("last_turn", "session", "session_top3", "session_other_top3", "session_all")
METRICS = ("top1", "mrr")


@dataclass(frozen=True)
class Dialogue:
    prior: tuple[str, ...]
    current: tuple[str, ...]


def terms(text):
    return tuple(re.findall(r"[^\W_]+", text.casefold()))


def prepare(records):
    result = []
    seen_ids, seen_histories = set(), set()
    for record in records:
        prior = tuple(
            t["text"] for s in record["previous_dialogs"] for t in s["dialog"]
        )
        current = tuple(t["text"] for t in record["dialog"])
        uid = record["metadata"]["initial_data_id"]
        if uid is None or uid in seen_ids or prior in seen_histories:
            raise ValueError("Expected distinct source dialogues")
        if not prior or len(current) < 2 or not all(terms(t) for t in prior + current):
            raise ValueError("Missing dialogue or empty utterance")
        result.append(Dialogue(prior, current))
        seen_ids.add(uid)
        seen_histories.add(prior)
    return result


def pools(rows, position, rng):
    """Balanced cyclic windows of ten replies and one disjoint control history."""
    if position < 1 or position % 2 != 1:
        raise ValueError("Expected an odd reply index")
    ids = [i for i, row in enumerate(rows) if position < len(row.current)]
    if len(ids) <= SIZE:
        raise ValueError("Insufficient distinct dialogues for candidates and control")
    if len({terms(rows[i].current[position]) for i in ids}) != len(ids):
        raise ValueError("Ambiguous normalized reply at this position")
    rng.shuffle(ids)
    ring = ids + ids[:SIZE]
    for start, source in enumerate(ids):
        candidates = ring[start : start + SIZE]
        rng.shuffle(candidates)
        yield source, candidates, ring[start + SIZE]


def append_memory(prefix, archive_turns):
    texts = [archive_turns[j] for j, _ in bm25(prefix, archive_turns)[:3]]
    return " ".join([prefix, *texts])


def queries(row, position, other_prior):
    """Only the prefix, earlier sessions and the disjoint control enter retrieval."""
    prefix = " ".join(row.current[:position])
    return {
        "last_turn": row.current[position - 1],
        "session": prefix,
        "session_top3": append_memory(prefix, row.prior),
        "session_other_top3": append_memory(prefix, other_prior),
        "session_all": " ".join([prefix, *row.prior]),
    }


def tie_scores(scores, correct):
    """Expected top-one hit and reciprocal rank under uniform ordering within a tie."""
    scores = [round(s, 12) for s in scores]
    value = scores[correct]
    better = sum(s > value for s in scores)
    tied = scores.count(value)
    return (
        0.0 if better else 1.0 / tied,
        mean(1.0 / rank for rank in range(better + 1, better + tied + 1)),
    )


def score_pool(query, candidates, correct):
    ranked = bm25(query, candidates)
    scores = [0.0] * len(candidates)
    for i, score in ranked:
        scores[i] = score
    return tie_scores(scores, correct)


def run_seed(rows, seed):
    rng = random.Random(seed)
    by_dialogue = defaultdict(lambda: defaultdict(list))
    by_position = defaultdict(lambda: defaultdict(list))
    digest = hashlib.sha256()
    for pos in range(1, max(len(row.current) for row in rows), 2):
        for i, candidates, control in pools(rows, pos, rng):
            options = [rows[j].current[pos] for j in candidates]
            correct = candidates.index(i)
            query_set = queries(rows[i], pos, rows[control].prior)
            digest.update(f"{pos},{i},{candidates},{control}\n".encode())
            for method, query in query_set.items():
                values = score_pool(query, options, correct)
                by_dialogue[i][method].append(values)
                by_position[pos][method].append(values[0])

    macro = {}
    for method in METHODS:
        macro[method] = {
            metric: mean(
                mean(values[j] for values in methods[method])
                for methods in by_dialogue.values()
            )
            for j, metric in enumerate(METRICS)
        }
    return {
        "seed": seed,
        "candidate_plan_sha256": digest.hexdigest(),
        "dialogue_macro": macro,
        "top1_by_pair": {
            str((pos + 1) // 2): {
                method: mean(values) for method, values in methods.items()
            }
            for pos, methods in by_position.items()
        },
    }


def evaluate(rows, seeds=SEEDS):
    if not rows or not seeds:
        raise ValueError("Requires at least one dialogue and seed")
    sizes = Counter(i + 1 for row in rows for i in range(len(row.current) // 2))
    runs = [run_seed(rows, seed) for seed in seeds]

    def summary(values):
        return {"mean": mean(values), "minimum": min(values), "maximum": max(values)}

    return {
        "scope": "MSC session five, ten-way observed reply identification, custom lexical proxy",
        "dialogues": len(rows),
        "distinct_paired_positions": sum(sizes.values()),
        "dialogues_by_pair": dict(sorted(sizes.items())),
        "unpaired_final_turns": sum(len(r.current) % 2 for r in rows),
        "candidates_per_position": SIZE,
        "uniform_top1": 1 / SIZE,
        "uniform_mrr": mean(1 / k for k in range(1, SIZE + 1)),
        "dialogue_macro_across_seeds": {
            method: {
                metric: summary([r["dialogue_macro"][method][metric] for r in runs])
                for metric in METRICS
            }
            for method in METHODS
        },
        "paired_top1_delta_across_seeds": {
            other: summary(
                [
                    r["dialogue_macro"]["session_top3"]["top1"]
                    - r["dialogue_macro"][other]["top1"]
                    for r in runs
                ]
            )
            for other in ("session", "session_other_top3")
        },
        "runs": runs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(".cache/extras"))
    parser.add_argument("--out", type=Path, default=Path("runs/v2/external-msc.json"))
    args = parser.parse_args()
    if not (args.cache / "msc.tar.gz").is_file():
        parser.error("Missing local MSC archive. See docs/v2-external-msc.md.")
    source = archive(args.cache, "msc.tar.gz")
    rows = prepare(msc_source(source, count=None))
    result = evaluate(rows)
    result.update(member=MEMBER, archive_sha256=ARCHIVES["msc.tar.gz"][1])
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["dialogue_macro_across_seeds"], indent=2))


if __name__ == "__main__":
    main()
