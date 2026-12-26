"""A one-token, four-action Qwen3 LoRA experiment with paired memory interventions.

Dataset construction, controls and reporting use the standard library. MLX is
imported only by run(), so offline CI exercises the rest on any platform.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean

SEED = 197
MODEL = "Qwen3-0.6B-4bit"
ACTIONS = "ABCD"
NAMES = {"A": "answer", "B": "retrieve", "C": "abstain", "D": "clarify"}
TEMPLATES = {
    "train": (
        "Who currently owns {name}?",
        "Give the latest owner of {name}.",
        "Who is responsible for {name} today?",
        "Show me the current owner of {name}.",
    ),
    "dev": ("Who owns {name} now?", "Find the present owner for {name}."),
    "test": (
        "Whose project is {name} at present?",
        "I need to know who owns {name} as of today.",
        "Tell me who is in charge of {name} now.",
    ),
}
COUNTS = {"train": 100, "dev": 20, "test": 48}
LORA = {"rank": 8, "scale": 8.0, "dropout": 0.0, "keys": ["self_attn.q_proj", "self_attn.v_proj"]}
LAYERS = 8
BATCH = 4
LR = 0.0002
TASK = """Choose the next action for an ownership question. Use the highest day per project.
A: Answer if a current owner is recorded.
B: Retrieve if the named project has no record.
C: Abstain if ownership was withdrawn and not restored.
D: Clarify if the question omits the project's name.
Reply with one letter only."""
UNNAMED = ("the project", "this project", "that project")


@dataclass(frozen=True)
class Case:
    group: int
    question: str
    records: tuple[tuple[int, str, str], ...]
    gold: str


def build(split: str, paired: bool = False) -> list[Case]:
    """Counterbalance labels within the same four-row table.

    In the paired intervention the two latest outcomes swap places. Questions,
    event dates, early records, row order and the multiset of values stay fixed.
    """
    offset = list(TEMPLATES).index(split)
    rng = random.Random(SEED + offset)
    # Splits draw from disjoint ranges, with all labels using the same ID format.
    ids = iter(rng.sample(range(1000 + offset * 3000, 4000 + offset * 3000), 3 * COUNTS[split]))
    examples = []
    for group in range(COUNTS[split]):
        active, revoked, absent = [f"P{next(ids)}" for _ in range(3)]
        old1, old2 = rng.sample(range(1, 14), 2)
        new1, new2 = rng.sample(range(15, 31), 2)
        staff = rng.sample(range(1000 + offset * 3000, 4000 + offset * 3000), 3)
        previous = [f"E{staff[0]}", "withdrawn"]
        rng.shuffle(previous)
        current = [f"E{staff[1]}", "withdrawn"]
        if paired:
            current.reverse()
        table = [
            (old1, active, previous[0]),
            (new1, active, current[0]),
            (old2, revoked, previous[1]),
            (new2, revoked, current[1]),
        ]
        rng.shuffle(table)
        template = rng.choice(TEMPLATES[split])
        prompts = [active, absent, revoked, UNNAMED[offset]]
        for name, gold in zip(prompts, "CBAD" if paired else ACTIONS, strict=True):
            examples.append(Case(group, template.format(name=name), tuple(table), gold))
    rng.shuffle(examples)
    return examples


def message(case: Case) -> str:
    rows = "\n".join(f"Day {day} | {project} | {owner}" for day, project, owner in case.records)
    return f"{TASK}\n{rows}\n{case.question}"


def rule(case: Case) -> str:
    """Known-schema control that interprets raw project IDs and maximum dates."""
    import re

    match = re.search(r"\bP[0-9]{4}\b", case.question)
    if not match:
        return "D"
    hits = [(day, value) for day, key, value in case.records if key == match.group()]
    if not hits:
        return "B"
    return "C" if max(hits)[1] == "withdrawn" else "A"


def score(cases, predictions):
    matrix = {a: {b: 0 for b in ACTIONS} for a in ACTIONS}
    for case, pred in zip(cases, predictions, strict=True):
        matrix[case.gold][pred] += 1
    correct = sum(matrix[a][a] for a in ACTIONS)
    f1 = []
    for a in ACTIONS:
        denominator = sum(matrix[a].values()) + sum(matrix[b][a] for b in ACTIONS)
        f1.append(2 * matrix[a][a] / denominator if denominator else 0)
    return dict(n=len(cases), correct=correct, accuracy=correct / len(cases),
                macro_f1=mean(f1), confusion_gold_by_prediction=matrix)


def differences(cases, before, after, draws=5000):
    """Resample whole tables to preserve the four correlated questions."""
    by_table = {}
    for c, a, b in zip(cases, before, after, strict=True):
        by_table.setdefault(c.group, []).append(int(b == c.gold) - int(a == c.gold))
    changes = [mean(items) for items in by_table.values()]
    rng = random.Random(SEED)
    replicates = sorted(sum(rng.choices(changes, k=len(changes))) / len(changes) for _ in range(draws))
    return dict(accuracy_delta=mean(changes), groups=len(changes), bootstrap_draws=draws,
                paired_group_ci95=[replicates[int(draws * .025)], replicates[int(draws * .975) - 1]])


def intervention(cases, paired, preds, edits):
    counts = Counter()
    for x, y, a, b in zip(cases, paired, preds, edits, strict=True):
        if (x.group, x.question) != (y.group, y.question):
            raise ValueError("Mismatched interventions")
        subset = "flipped" if x.gold != y.gold else "unchanged"
        counts[subset] += 1
        counts[subset + "_both_correct"] += int(a == x.gold and b == y.gold)
        counts[subset + "_changed_prediction"] += int(a != b)
    return dict(counts)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run(model_path, out):
    if not (model_path / "model.safetensors").is_file():
        raise SystemExit("Fetch Qwen3-0.6B-4bit locally using tools.fetch_llm first.")
    config = json.loads((model_path / "config.json").read_text())
    if (config.get("model_type"), config.get("num_hidden_layers"), config.get("hidden_size"),
            config.get("quantization", {}).get("bits"), config.get("tie_word_embeddings")) != (
            "qwen3", 28, 1024, 4, True):
        raise ValueError("Expected the local, tied 4-bit Qwen3-0.6B model.")
    out.mkdir(exist_ok=False, parents=True)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    from importlib.metadata import version

    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten
    from mlx_lm import load
    from mlx_lm.tuner.utils import linear_to_lora_layers

    mx.set_memory_limit(1550 * 1024**2)
    mx.set_cache_limit(96 * 1024**2)
    mx.random.seed(SEED)
    started = time.perf_counter()
    net, tokenizer = load(str(model_path.resolve()))
    net.freeze()
    options = {"fine_tune_type": "lora", "num_layers": LAYERS, "lora_parameters": LORA}
    write(out / "adapter_config.json", options)
    labels = [tokenizer.encode(k, add_special_tokens=False) for k in ACTIONS]
    if any(len(ids) != 1 for ids in labels):
        raise ValueError("Each action must be a single token")
    alphabet = [ids[0] for ids in labels]

    sets = {split: build(split) for split in COUNTS}
    sets["swapped"] = build("test", paired=True)
    encoded = {}
    for split, cases in sets.items():
        if any(rule(c) != c.gold for c in cases):
            raise ValueError("Dataset disagrees with the independent rule control")
        encoded[split] = [tokenizer.apply_chat_template(
            [{"role": "user", "content": message(c)}],
            tokenize=True, add_generation_prompt=True, enable_thinking=False) for c in cases]

    def batch(split, offset):
        ids = encoded[split][offset:offset + BATCH]
        size = max(map(len, ids))
        # Right padding is invisible to causal states up to each last real token.
        x = mx.array([row + [0] * (size - len(row)) for row in ids])
        ends = mx.array([len(row) - 1 for row in ids])
        target = mx.array([alphabet[ACTIONS.index(c.gold)] for c in sets[split][offset:offset + BATCH]])
        return x, ends, target

    def logits(model, x, ends):
        h = model.model(x)[mx.arange(x.shape[0]), ends]
        return model.model.embed_tokens.as_linear(h).astype(mx.float32)

    def loss(model, x, ends, target):
        # Full-vocabulary next-token SFT, with prompt and padding excluded.
        return nn.losses.cross_entropy(logits(model, x, ends), target, reduction="mean")

    def evaluate(split):
        net.eval()
        pred, free, nll = [], [], []
        for i in range(0, len(sets[split]), BATCH):
            x, ends, target = batch(split, i)
            z = logits(net, x, ends)
            constrained = mx.argmax(z[:, mx.array(alphabet)], axis=-1)
            greedy = mx.argmax(z, axis=-1)
            ce = nn.losses.cross_entropy(z, target, reduction="none")
            mx.eval(constrained, greedy, ce)
            pred.extend(ACTIONS[j] for j in constrained.tolist())
            free.extend(ACTIONS[alphabet.index(j)] if j in alphabet else "?" for j in greedy.tolist())
            nll.extend(ce.tolist())
        metrics = score(sets[split], pred)
        metrics.update(full_vocab_nll=mean(nll), greedy_outside_actions=free.count("?"),
                       greedy_correct=sum(c.gold == a for c, a in zip(sets[split], free, strict=True)))
        print(split, metrics["correct"], "/", len(pred), "mean NLL", round(mean(nll), 4), flush=True)
        return pred, free, metrics

    details = dict(
        model=MODEL, base_sha256=digest(model_path / "model.safetensors"),
        environment={k: version(k) for k in ("mlx", "mlx-lm", "transformers", "numpy")},
        adapter=options, batch_size=BATCH, learning_rate=LR, seed=SEED, actions=NAMES,
        scoring="Greedy next token restricted to A/B/C/D. Unrestricted first-token counts separate.",
        split_sizes={k: len(v) for k, v in sets.items()},
        split_hashes={k: hashlib.sha256(json.dumps([asdict(c) for c in v],
                      sort_keys=True).encode()).hexdigest() for k, v in sets.items()},
        dev_checkpoints=[], checkpoints_at=[50, 100], selection="lowest development full-vocabulary NLL",
    )
    # Evaluate the actual base before adding adapters. Never feed any test metrics
    # into optimization or selection. No prompt KV states cross examples.
    def final_eval(label):
        table = {}
        records = {}
        for k in ("test", "swapped"):
            p, raw, stats = evaluate(k)
            table[k] = stats
            records[k] = {"constrained": p, "greedy": raw}
        table["paired"] = intervention(sets["test"], sets["swapped"],
                                       records["test"]["constrained"], records["swapped"]["constrained"])
        details[label] = table
        return records

    before = final_eval("base")
    linear_to_lora_layers(net, LAYERS, LORA)
    params = tree_flatten(net.trainable_parameters())
    if not params or any(not key.endswith((".lora_a", ".lora_b")) for key, _ in params):
        raise RuntimeError("Expected training to affect only low-rank weights")
    details["trainable_parameters"] = sum(x.size for _, x in params)
    opt = optim.Adam(learning_rate=LR)
    gradient = nn.value_and_grad(net, loss)
    best, losses = math.inf, []
    steps = len(sets["train"]) // BATCH
    if steps != details["checkpoints_at"][-1]:
        raise ValueError("Checkpoint schedule does not match the training split")
    net.train()
    for step in range(1, steps + 1):
        value, grads = gradient(net, *batch("train", BATCH * (step - 1)))
        opt.update(net, grads)
        mx.eval(net.trainable_parameters(), opt.state, value)
        losses.append(value.item())
        if not math.isfinite(losses[-1]):
            raise FloatingPointError("Nonfinite training loss")
        if not step % 10:
            print("step", step, "NLL", round(mean(losses[-10:]), 4),
                  "elapsed", round(time.perf_counter() - started, 1),
                  "peak MB", round(mx.get_peak_memory() / 1e6), flush=True)
        if step in details["checkpoints_at"]:
            _, _, dev = evaluate("dev")
            details["dev_checkpoints"].append({"step": step, **dev})
            if dev["full_vocab_nll"] < best:
                best = dev["full_vocab_nll"]
                details["selected_step"] = step
                mx.save_safetensors(str(out / "adapters.safetensors"), dict(tree_flatten(net.trainable_parameters())))
            net.train()
    details["mean_train_nll_per_10_steps"] = [mean(losses[i:i+10]) for i in range(0, steps, 10)]
    net.load_weights(str(out / "adapters.safetensors"), strict=False)
    details["adapter_sha256"] = digest(out / "adapters.safetensors")
    after = final_eval("lora")
    details["test_comparison"] = differences(sets["test"], before["test"]["constrained"],
                                             after["test"]["constrained"])
    details["rule_control"] = score(sets["test"], [rule(c) for c in sets["test"]])
    details["mlx_peak_bytes"] = mx.get_peak_memory()
    details["elapsed_seconds"] = time.perf_counter() - started
    write(out / "predictions.json", {"base": before, "lora": after})
    details["predictions_sha256"] = digest(out / "predictions.json")
    write(out / "lora.json", details)
    print("Saved", out / "lora.json", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path(".cache/llms") / MODEL)
    parser.add_argument("--out", type=Path, default=Path("runs/v2-lora"))
    args = parser.parse_args()
    run(args.model, args.out)


if __name__ == "__main__":
    main()
