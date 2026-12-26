"""Crossed temporal reading test with local MLX checkpoints."""

import argparse
import hashlib
import json
import random
import re
import time
from importlib.metadata import version
from pathlib import Path
from statistics import mean

from .checkpoints import REVISIONS

SEEDS = (31, 47, 71, 113, 139)


def cases(per_seed=50):
    """Pair status edits, history views and answer mappings within each campaign."""
    for seed in SEEDS:
        rng = random.Random(seed)
        for i in range(per_seed):
            item = f"{seed}-{i:03d}"
            noise = f"{seed}-{i + per_seed:03d}"
            early, late = rng.randrange(1, 10), rng.randrange(12, 25)
            stale = rng.choice(["paused", "active"])
            other = rng.choice(["paused", "active"])
            order = rng.sample(range(3), 3)
            for truth in ("paused", "active"):
                events = [
                    (item, early, stale),
                    (item, late, truth),
                    (noise, late + 1, other),
                ]
                for mode in ("raw", "versioned"):
                    if mode == "raw":
                        history = [events[j] for j in order]
                    else:
                        history = [
                            max((e for e in events if e[0] == item), key=lambda e: e[1])
                        ]
                    context = "\n".join(
                        f"{n} day {day} {state}" for n, day, state in history
                    )
                    for first in ("paused", "active"):
                        second = "active" if first == "paused" else "paused"
                        prompt = (
                            f"Campaign log:\n{context}\nLatest status of {item} by day number?"
                            f" A={first}, B={second}. Reply A or B.\nAnswer:"
                        )
                        yield {
                            "seed": seed,
                            "item": item,
                            "truth": truth,
                            "mode": mode,
                            "first": first,
                            "gold": "A" if truth == first else "B",
                            "prompt": prompt,
                        }


def by_day(prompt):
    """Exact-grammar control. Only consumes the rendered user prompt."""
    rows, question = prompt.split("\nLatest status of ")
    target = question.split()[0]
    mapping = {
        state: letter
        for letter, state in re.findall(r"([AB])=(active|paused)", question)
    }
    events = [line.split() for line in rows.splitlines()[1:]]
    _, state = max(
        (int(day), value) for name, _, day, value in events if name == target
    )
    return mapping[state]


def summarize(records, predictions):
    if len(records) != len(predictions) or not records:
        raise ValueError("Expected one prediction per prompt")
    result = {}
    for mode in ("raw", "versioned"):
        group = [
            (x, p)
            for x, p in zip(records, predictions, strict=True)
            if x["mode"] == mode
        ]
        by_item = {}
        by_truth = {}
        for x, p in group:
            if p not in ("A", "B", "-"):
                raise ValueError("Invalid prediction")
            by_item.setdefault(x["item"], []).append(x["gold"] == p)
            by_truth.setdefault((x["item"], x["truth"]), []).append(p)
        if (
            not group
            or any(len(v) != 2 for v in by_truth.values())
            or any(len(v) != 4 for v in by_item.values())
        ):
            raise ValueError("Incomplete crossed design")
        result[mode] = {
            "n": len(group),
            "valid": sum(p != "-" for _, p in group),
            "accuracy": mean(x["gold"] == p for x, p in group),
            "stable": mean(set(pair) == {"A", "B"} for pair in by_truth.values()),
            "all_four": mean(all(v) for v in by_item.values()),
            "by_seed": {
                str(s): mean(x["gold"] == p for x, p in group if x["seed"] == s)
                for s in sorted({x["seed"] for x, _ in group})
            },
        }
    return result


def fingerprint(records):
    return hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()


def infer(name, records, batch):
    import mlx.core as mx
    from mlx_lm import load

    mx.set_memory_limit(2_300_000_000)
    mx.set_cache_limit(240_000_000)
    model_path = Path(".cache/llms") / name
    with (model_path / "model.safetensors").open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    model, tok = load(str(model_path))
    model.eval()
    label_ids = [tok.encode(c, add_special_tokens=False) for c in ("A", "B")]
    if not all(len(x) == 1 for x in label_ids):
        raise ValueError("Expected single-token labels")
    choices = mx.array([x[0] for x in label_ids])
    ids = [
        tok.apply_chat_template(
            [{"role": "user", "content": c["prompt"]}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for c in records
    ]
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
    restricted, greedy = [""] * len(ids), [""] * len(ids)
    start = time.monotonic()
    for offset in range(0, len(ids), batch):
        indices = order[offset : offset + batch]
        rows = [ids[j] for j in indices]
        size = max(map(len, rows))
        x = mx.array([row + [0] * (size - len(row)) for row in rows])
        # A causal decoder cannot attend to right padding beyond the last real token.
        hidden = model.model(x)[
            mx.arange(len(rows)), mx.array([len(r) - 1 for r in rows])
        ]
        logits = (
            model.model.embed_tokens.as_linear(hidden)
            if model.args.tie_word_embeddings
            else model.lm_head(hidden)
        )
        raw = mx.argmax(logits, axis=-1).tolist()
        chosen = mx.argmax(logits[:, choices], axis=-1).tolist()
        if offset == 0:
            check = model(mx.array([rows[0]]))[0, -1]
            if mx.argmax(check[choices]).item() != chosen[0]:
                raise ValueError("Batch and full forward pass disagree")
        for j, c, r in zip(indices, chosen, raw, strict=True):
            restricted[j] = "AB"[c]
            decoded = tok.decode([r]).strip()
            greedy[j] = decoded if decoded in ("A", "B") else "-"
        if offset % (batch * 12) == 0:
            print(
                name,
                offset,
                "of",
                len(ids),
                round(time.monotonic() - start, 1),
                "s",
                flush=True,
            )
    return {
        "model": name,
        "revision": REVISIONS[name],
        "batch": batch,
        "model_sha256": digest,
        "environment": {k: version(k) for k in ("mlx", "mlx-lm", "transformers")},
        "n_prompts": len(ids),
        "input_tokens": sum(map(len, ids)),
        "peak_bytes": mx.get_peak_memory(),
        "prompt_sha256": fingerprint(records),
        "constrained": summarize(records, restricted),
        "greedy": summarize(records, greedy),
        "constrained_labels": "".join(restricted),
        "greedy_labels": "".join(greedy),
    }


def compare(records, labels, draws=5000):
    """Stratified paired bootstrap over whole campaigns, never individual renders."""
    import numpy as np

    correct = {}
    for row, pred in zip(records, labels, strict=True):
        key = (row["seed"], row["item"])
        cell = correct.setdefault(key, {"raw": [], "versioned": []})
        cell[row["mode"]].append(int(row["gold"] == pred))
    if not correct or any(len(v) != 4 for c in correct.values() for v in c.values()):
        raise ValueError("Expected four crossed decisions per condition")
    values = {}
    for (seed, _), group in correct.items():
        left, right = group["raw"], group["versioned"]
        values.setdefault(seed, []).append(
            [
                mean(right) - mean(left),
                int(all(right)) - int(all(left)),
            ]
        )
    rng = np.random.default_rng(20261227)
    sample = np.zeros((draws, 2))
    for group in values.values():
        batch = np.asarray(group)
        sampled = rng.integers(0, len(batch), size=(draws, len(batch)))
        sample += batch[sampled].sum(axis=1)
    endpoints = np.quantile(sample / len(correct), [0.025, 0.975], axis=0)
    deltas = np.concatenate([np.asarray(group) for group in values.values()])
    return {
        metric: {
            "delta": float(deltas[:, i].mean()),
            "ci95": endpoints[:, i].tolist(),
            "win": int(sum(deltas[:, i] > 0)),
            "tie": int(sum(deltas[:, i] == 0)),
            "loss": int(sum(deltas[:, i] < 0)),
        }
        for i, metric in enumerate(["accuracy", "all_four"])
    }


def audit(folder):
    """Check that each checkpoint saw the release cohort and replay every label."""
    records = list(cases())
    prompt_id = fingerprint(records)
    summary = {
        "prompt_sha256": prompt_id,
        "campaigns": len({c["item"] for c in records}),
        "prompts_per_model": len(records),
        "seeds": list(SEEDS),
        "bootstrap_draws": 5000,
        "delta": "versioned minus raw, paired by campaign, stratified by seed",
        "controls": {
            "always_a": summarize(records, "A" * len(records)),
            "always_paused": summarize(
                records, ["A" if x["first"] == "paused" else "B" for x in records]
            ),
            "max_day": summarize(records, [by_day(x["prompt"]) for x in records]),
        },
        "models": {},
    }
    for model, revision in REVISIONS.items():
        record = json.loads(
            (folder / f"reader-{model}.json").read_text(encoding="utf-8")
        )
        if (
            record["prompt_sha256"] != prompt_id
            or record["model"] != model
            or record["revision"] != revision
            or record["n_prompts"] != len(records)
        ):
            raise ValueError(f"Unexpected model revision or test cohort for {model}")
        entry = {}
        for scoring in ("constrained", "greedy"):
            labels = record[scoring + "_labels"]
            if scoring == "constrained" and "-" in labels:
                raise ValueError("Missing constrained decision")
            if summarize(records, labels) != record[scoring]:
                raise ValueError(f"Recomputed {scoring} scores disagree for {model}")
            entry[scoring] = {
                **record[scoring],
                "paired": compare(records, labels),
                "count_A": {
                    mode: sum(
                        label == "A"
                        for row, label in zip(records, labels, strict=True)
                        if row["mode"] == mode
                    )
                    for mode in ("raw", "versioned")
                },
            }
        summary["models"][model] = entry
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument("--model", choices=REVISIONS)
    operation.add_argument(
        "--audit", action="store_true", help="Recompute release summaries under --out"
    )
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--per-seed", type=int, default=50)
    parser.add_argument("--out", type=Path, default=Path("runs/readers"))
    opts = parser.parse_args()
    if opts.audit:
        report = audit(opts.out)
        (opts.out / "reader-summary.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        return
    if not (1 <= opts.per_seed <= 500 and 1 <= opts.batch <= 64):
        parser.error("Use 1-500 items per seed and a batch of 1-64")
    data = infer(opts.model, list(cases(opts.per_seed)), opts.batch)
    opts.out.mkdir(parents=True, exist_ok=True)
    path = opts.out / ("reader-" + opts.model + ".json")
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(path, data["constrained"])


if __name__ == "__main__":
    main()
