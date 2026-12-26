"""Episode-level exact scoring. Multi-answer strings are scored jointly."""

import math
import random
from collections import Counter, defaultdict
from statistics import mean

from membench.reader import compact, tokenizer

from .lab import grade, prompt


def measure(episode, decision, token_mode):
    gold = episode["gold"]
    pred = decision["prediction"]
    visible = decision["visible"]
    verdict = grade(pred, gold, visible)
    required = set(gold["evidence"]) - {r["id"] for r in episode["context"]}
    found = required & {r["id"] for r in visible}
    claim = pred["answer"] not in ("UNKNOWN", "CLARIFY")
    unsupported = claim and not verdict["success"]
    if verdict["success"]:
        error = "ok"
    elif gold["clarify"] != pred["clarify"]:
        error = "clarification"
    elif verdict["correct"]:
        error = "citation"
    elif pred["answer"] == "UNKNOWN":
        error = "missing_answer"
    elif gold["answer"] == "UNKNOWN":
        error = "revoked_or_unknown"
    elif len(found) < len(required):
        error = "missing_evidence"
    else:
        error = "reader_error"
    count = tokenizer(token_mode)
    n_in = count(prompt(episode["question"], visible))
    n_out = count(compact({k: pred[k] for k in ("answer", "evidence")}))
    action = decision["action"]
    # Predeclared resource penalties avoid optimizing noisy microbenchmarks.
    penalty = (
        0.0004 * (n_in + n_out) + 0.01 * decision["called"] + 0.035 * (action in ("cross3", "rerank"))
    )
    utility = float(verdict["success"]) - 0.25 * unsupported - penalty
    return dict(
        hits=len(found),
        needed=len(required),
        correct=verdict["correct"],
        success=verdict["success"],
        error=error,
        claim=claim,
        unsupported=unsupported,
        input_tokens=n_in,
        output_tokens=n_out,
        tokens=n_in + n_out,
        utility=utility,
    )


def aggregate(rows):
    def total(key):
        return sum(r[key] for r in rows)

    n = len(rows)
    claims, needed = total("claim"), total("needed")
    return dict(
        n=n,
        task_success=total("success") / n,
        factual_accuracy=total("correct") / n,
        recall=total("hits") / needed if needed else None,
        hallucination_rate=total("unsupported") / claims if claims else None,
        retrieval_rate=total("called") / n,
        avg_tokens=total("tokens") / n,
        avg_input_tokens=total("input_tokens") / n,
        avg_output_tokens=total("output_tokens") / n,
        p95_ms=sorted(r["latency_ms"] for r in rows)[math.ceil(0.95 * n) - 1],
        utility=mean(r["utility"] for r in rows),
        errors=dict(Counter(r["error"] for r in rows if not r["success"])),
        counts={k: total(k) for k in ("hits", "needed", "claim", "unsupported", "correct", "success")},
    )


def compare(rows, baseline, seed):
    reference = {r["id"]: r["success"] for r in rows if r["strategy"] == baseline}
    by_scenario = defaultdict(list)
    for row in rows:
        if row["strategy"] == "router":
            by_scenario[row["scenario"]].append(int(row["success"]) - int(reference[row["id"]]))
    differences = [i for values in by_scenario.values() for i in values]
    rng = random.Random(seed)
    trials = sorted(
        sum(sum(rng.choices(group, k=len(group))) for group in by_scenario.values()) / len(differences)
        for _ in range(2000)
    )
    return dict(
        baseline=baseline,
        delta=mean(differences),
        interval=[trials[49], trials[1949]],
        wins=differences.count(1),
        losses=differences.count(-1),
        replicates=len(trials),
    )
