"""Score at three granularities: evidence IDs, answer fields and entire tasks."""
import math
import random
from collections import Counter
from statistics import mean


def score(gold, prediction, retrieved, context, query):
    inline = {r["id"] for r in context}
    visible = inline | {r["id"] for r in retrieved}
    required = {item["evidence"] for item in gold.values()
                if item["evidence"] is not None} - inline
    counts = {
        "needed": len(required), "hits": len(required & visible),
        "fields": len(gold), "correct": 0, "claims": 0, "unsupported": 0,
    }
    issues = []
    if not prediction:
        # Invalid output earns no correct slots, even for an unknown fact.
        issues.append("invalid_output")
    else:
        for key, expected in gold.items():
            reply = prediction[key]
            cited = reply["evidence"]
            same = reply["value"] == expected["value"]
            valid_cite = (cited == expected["evidence"] and
                          (cited is None or cited in visible))
            counts["correct"] += int(same)
            if reply["value"] is not None:
                counts["claims"] += 1
                counts["unsupported"] += int(not (same and valid_cite))

            if same and valid_cite:
                continue
            actual = next((r for r in retrieved + context if r["id"] == cited), None)
            if cited is not None and cited not in visible:
                issue = "unseen_citation"
            elif same and expected["evidence"] in required - visible:
                issue = "missing_evidence"
            elif same:
                issue = "wrong_citation"
            elif reply["value"] is None:
                issue = "retrieval_miss" if expected["evidence"] not in visible else "abstained"
            elif (actual and actual["project"] == query["project"]
                  and actual["field"] == key and actual["value"] == reply["value"]):
                if query["as_of"] is not None and actual["day"] > query["as_of"]:
                    issue = "future_fact"
                elif expected["value"] is None and expected["evidence"]:
                    issue = "revoked_fact"
                else:
                    issue = "stale_fact"
            else:
                issue = "unsupported_claim"
            issues.append(issue)
    return dict(counts, success=not issues, error=issues[0] if issues else "ok", issues=issues)


def ratio(a, b):
    return a / b if b else None


def p95(numbers):
    return sorted(numbers)[math.ceil(len(numbers) * 0.95) - 1]


def aggregate(rows):
    def total(key):
        return sum(r[key] for r in rows)

    return {
        "n": len(rows),
        "recall_at_k": ratio(total("hits"), total("needed")),
        "factual_accuracy": total("correct") / total("fields"),
        "hallucination_rate": ratio(total("unsupported"), total("claims")),
        "task_success": total("success") / len(rows),
        "avg_tokens": mean(r["tokens"] for r in rows),
        "avg_input_tokens": mean(r["input_tokens"] for r in rows),
        "avg_output_tokens": mean(r["output_tokens"] for r in rows),
        "p95_ms": p95([r["latency_ms"] for r in rows]),
        "retrieval_rate": total("called") / len(rows),
        "errors": dict(Counter(r["error"] for r in rows if not r["success"])),
        "counts": {key: total(key) for key in ("hits", "needed", "correct", "fields",
                                               "unsupported", "claims", "success")},
    }


def paired(rows, seed, samples=2000):
    """Stratified paired bootstrap over episode IDs, preserving scenario weights."""
    by_id = {}
    for r in rows:
        by_id.setdefault((r["scenario"], r["id"]), {})[r["strategy"]] = int(r["success"])
    groups = {}
    for (scenario, _), values in by_id.items():
        if "vector" not in values or "adaptive" not in values:
            return None
        groups.setdefault(scenario, []).append(values["adaptive"] - values["vector"])
    rng = random.Random(seed)
    total = len(by_id)
    deltas = sorted(sum(sum(rng.choices(group, k=len(group))) for group in groups.values()) / total
                    for _ in range(samples))
    return {"adaptive_minus_vector": sum(map(sum, groups.values())) / total,
            "interval_95": [deltas[math.floor(0.025 * samples)], deltas[math.ceil(0.975 * samples)-1]],
            "wins": sum(v.count(1) for v in groups.values()),
            "losses": sum(v.count(-1) for v in groups.values()), "samples": samples}


def summarize(rows, config):
    methods = dict.fromkeys(r["strategy"] for r in rows)

    def split(part):
        return {s: aggregate([r for r in part if r["strategy"] == s]) for s in methods}

    return {
        "config": config,
        "overall": split(rows),
        "scenarios": {name: split([r for r in rows if r["scenario"] == name])
                      for name in sorted({r["scenario"] for r in rows})},
        "paired_task_success": paired(rows, config["seed"]),
    }
