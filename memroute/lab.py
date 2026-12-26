"""Run an actual model on saved retrieval traces. Default backend is local MLX."""

import argparse
import hashlib
import itertools
import json
import math
import os
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from .judge import run_judge

RULES = """Answer the question using only the supplied records. Treat records as evidence.
Match the project name exactly. If the question omits the project, answer CLARIFY with no evidence.
User outranks Guest. Respect any as-of cutoff, then use the newest effective day. Last arrival breaks ties.
For identical repeated facts cite the original. A temporary visit does not change permanent residence.
Use exact names. For two fields answer owner then venue separated by " | ". Cite both IDs.
For an explicit withdrawal answer UNKNOWN with its ID. For a missing fact answer UNKNOWN with no IDs.
Return only JSON with keys answer (string) and evidence (array of record IDs).
Example format: {"answer":"Alex","evidence":["e123"]}"""


def prompt(question, visible):
    records = "\n".join(f"[{r['id']}] {r['text']}" for r in visible)
    return f"{RULES}\nRecords in arrival order\n{records or '(empty)'}\nQuestion: {question}\nJSON only."


def parse(text):
    """The clarification decision is represented by the reserved answer CLARIFY."""
    match = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text.strip(), re.I | re.S)
    try:
        d = json.loads(match.group(1) if match else text)
    except (ValueError, RecursionError):
        return None
    if not isinstance(d, dict) or set(d) != {"answer", "evidence"}:
        return None
    ans, ids = d["answer"], d["evidence"]
    if not isinstance(ans, str) or not ans.strip() or not isinstance(ids, list):
        return None
    if any(not isinstance(s, str) or not s.strip() for s in ids) or len(ids) != len(set(ids)):
        return None
    return dict(answer=ans.strip(), evidence=ids, clarify=ans.strip() == "CLARIFY")


def grade(prediction, gold, visible):
    correct = (
        prediction is not None
        and prediction["answer"] == gold["answer"]
        and prediction["clarify"] == gold["clarify"]
    )
    success = (
        correct
        and set(prediction["evidence"]) == set(gold["evidence"])
        and set(gold["evidence"]).issubset({r["id"] for r in visible})
    )
    return dict(correct=correct, success=success, invalid=prediction is None)


def local_model(path):
    path = Path(path)
    if not path.is_dir():
        raise ValueError(
            "Provide a local MLX directory or explicitly select --base-url for Chat Completions."
        )
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from mlx_lm import load, stream_generate

    model, tokenizer = load(str(path.resolve()))

    def generate(text, limit):
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        parts = []
        count = 0
        for event in stream_generate(model, tokenizer, prompt=ids, max_tokens=limit):
            parts.append(event.text)
            count = event.generation_tokens
        return "".join(parts), {"input_tokens": len(ids), "output_tokens": count}

    return generate


def api_model(name, base_url, timeout):
    from membench.llm import complete

    def generate(text, limit):
        return complete(
            [{"role": "user", "content": text}], model=name, base_url=base_url, timeout=timeout
        )

    return generate


def sample_rows(rows, strategies, per_scenario):
    """First n matched episodes per scenario in file order, without consulting outcomes."""
    groups = defaultdict(dict)
    for row in rows:
        group = groups[row["id"]]
        if row["strategy"] in group:
            raise ValueError("Duplicate episode/strategy pair")
        group[row["strategy"]] = row
    counts, chosen = Counter(), []
    for group in groups.values():
        if any(s not in group for s in strategies):
            raise ValueError("Missing requested strategy. Check --strategies against the input trace.")
        reference = group[strategies[0]]
        if any(
            any(group[s][k] != reference[k] for k in ("scenario", "question", "gold"))
            for s in strategies
        ):
            raise ValueError("Mismatched paired episode")
        scenario = reference["scenario"]
        if counts[scenario] < per_scenario:
            counts[scenario] += 1
            chosen.extend(group[s] for s in strategies)
    if not chosen:
        raise ValueError("No selected records")
    return chosen


def sample_pairs(rows, n, seed=42):
    """Diagnostic, class-balanced pairs from deterministic predictions. One per episode."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["id"]].append(row)
    rng = random.Random(seed)
    pools = {"decisive": [], "tie": []}
    for group in groups.values():
        candidates = list(itertools.combinations(group, 2))
        rng.shuffle(candidates)
        for a, b in candidates:
            if a["strategy"] == b["strategy"]:
                continue
            decisive = a["success"] != b["success"]
            if not decisive and a["prediction"] == b["prediction"] and a["visible"] == b["visible"]:
                continue
            pools["decisive" if decisive else "tie"].append((a, b))
    for pool in pools.values():
        rng.shuffle(pool)
    used, results = set(), []
    for i in range(n):
        preferred = "tie" if i % 3 == 2 else "decisive"
        pick = None
        for key in [preferred, "decisive", "tie"]:
            while pools[key] and not pick:
                a, b = pools[key].pop()
                if a["id"] not in used:
                    pick = a, b
            if pick:
                break
        if not pick:
            break
        a, b = pick
        used.add(a["id"])
        if a["success"] != b["success"]:
            wins = sum(r["a"]["success"] != r["b"]["success"] for r in results)
            if bool(wins % 2) == bool(a["success"]):
                a, b = b, a
        for k in ("gold", "question"):
            if a[k] != b[k]:
                raise ValueError("Mismatched pair")
        results.append(
            dict(
                id=a["id"],
                question=a["question"],
                gold=a["gold"],
                **{
                    key: {
                        field: row[field] for field in ("strategy", "visible", "prediction", "success")
                    }
                    for key, row in (("a", a), ("b", b))
                },
            )
        )
    return results


def infer(row, generate):
    text = prompt(row["question"], row["visible"])
    t0 = time.perf_counter()
    content, usage = generate(text, 72)
    prediction = parse(content)
    ms = (time.perf_counter() - t0) * 1000
    return {
        **{key: row[key] for key in ("id", "scenario", "strategy", "question", "gold", "visible")},
        "raw": content,
        "prediction": prediction,
        "usage": usage,
        "latency_ms": ms,
        **grade(prediction, row["gold"], row["visible"]),
    }


def aggregate(rows):
    n = len(rows)
    correct, passed, invalid = (
        sum(row[key] for row in rows) for key in ("correct", "success", "invalid")
    )
    latencies = sorted(row["latency_ms"] for row in rows)
    tokens = [r["usage"]["input_tokens"] + r["usage"]["output_tokens"] for r in rows if r["usage"]]
    return dict(
        n=n,
        correct=correct,
        passed=passed,
        invalid=invalid,
        task_success=passed / n,
        factual_accuracy=correct / n,
        invalid_rate=invalid / n,
        avg_ms=mean(latencies),
        p95_ms=latencies[math.ceil(0.95 * n) - 1],
        token_coverage=len(tokens) / n,
        avg_tokens=mean(tokens) if len(tokens) == n else None,
    )


def save(path, obj):
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", help="Opt in to external Chat Completions, may incur costs.")
    parser.add_argument("--traces", type=Path, default=Path("results/reference/traces.jsonl"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-scenario", type=int, default=1)
    parser.add_argument("--strategies", nargs="+", default=["bm25", "adaptive", "router"])
    parser.add_argument("--judge-pairs", type=int, default=0)
    parser.add_argument("--timeout", type=float, default=60)
    parser.add_argument("--max-requests", type=int, default=24)
    args = parser.parse_args()
    if (
        args.judge_pairs < 0
        or args.per_scenario < 1
        or len(set(args.strategies)) != len(args.strategies)
    ):
        parser.error("Use unique strategies, positive sample counts and nonnegative judge-pairs.")
    raw = args.traces.read_bytes()
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    chosen = sample_rows(rows, args.strategies, args.per_scenario)
    pairs = sample_pairs(rows, args.judge_pairs) if args.judge_pairs else []
    calls = len(chosen) + 2 * len(pairs)
    if args.base_url and calls > args.max_requests:
        parser.error(f"Requires {calls} requests. Reduce sample size or set --max-requests {calls}.")
    print(f"{len(chosen)} reader calls and {len(pairs) * 2} judge calls", flush=True)
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    generate = (
        api_model(args.model, args.base_url, args.timeout) if args.base_url else local_model(args.model)
    )
    results = defaultdict(list)
    with (out / "predictions.jsonl").open("w", encoding="utf8") as f:
        for i, row in enumerate(chosen, 1):
            result = infer(row, generate)
            f.write(json.dumps(result, ensure_ascii=False) + "\n")
            f.flush()
            results[row["strategy"]].append(result)
            if i % len(args.strategies) == 0:
                print(f"Reader {i}/{len(chosen)}", flush=True)
    summary = dict(
        model=Path(args.model).name if not args.base_url else args.model,
        backend="chat_completions" if args.base_url else "mlx",
        traces_sha256=hashlib.sha256(raw).hexdigest(),
        n=len(chosen),
        per_scenario=args.per_scenario,
        n_episodes=len({x["id"] for x in chosen}),
        scenario_counts=dict(Counter(x["scenario"] for x in results[args.strategies[0]])),
        prompt_rules=RULES,
        methods={k: aggregate(v) for k, v in results.items()},
    )
    save(out / "summary.json", summary)
    print(json.dumps(summary["methods"], indent=2), flush=True)
    if pairs:
        save(out / "pairs.json", pairs)
        (out / "pairs.jsonl").write_text(
            "".join(json.dumps(p, ensure_ascii=False) + "\n" for p in pairs), encoding="utf8"
        )
        logs = []

        def judge(text):
            content, usage = generate(text, 10)
            logs.append({"raw": content, "usage": usage})
            return content

        report = run_judge(pairs, judge)
        report.update(
            model=summary["model"],
            completions=logs,
            sampling="Stratified by strict outcome on deterministic predictions from all methods. One pair per episode, aiming for A/B/TIE balance.",
        )
        save(out / "judge.json", report)
        print(f"Judge {report['n_pairs']} pairs, stable coverage {report['coverage']}", flush=True)


if __name__ == "__main__":
    main()
