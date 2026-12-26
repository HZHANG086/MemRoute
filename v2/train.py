"""Fine-tune a two-layer BERT twice, as a contrastive retriever and as a pairwise scorer.

Use the optional CPU environment in requirements-train.txt. No hub code is executed.
"""

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F
from transformers import BertModel, BertTokenizerFast

from memroute.search import bm25

from .train_data import dated_rule, examples, fingerprint, training_indices

MODEL = "google/bert_uncased_L-2_H-128_A-2"
REVISION = "30b0a37ccaaa32f332884b96992754e246e48c5f"
FILES = {
    "model.safetensors": "7fb69ad9f6866d8983183c930e33828f326470bf6ad8bbb2ad4ed957a92e9414",
    "config.json": "508e1f01aae55d73355cbdd82609be2f43ba5a0d3428837adbe56cf8391f8b39",
    "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
}
CACHE = Path(".cache/v2train-bert")
LABELS = ("bi_random", "bi_hard", "cross_random", "cross_hard")
FOLDS = ("test", "shift")
BATCH = 32
TEMPERATURE = 0.06


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_base(fetch=False):
    for name, sha256 in FILES.items():
        path = CACHE / name
        if not path.exists() and fetch:
            CACHE.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=CACHE) as work:
                temp = Path(work) / name
                url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}"
                subprocess.run(
                    [
                        "curl",
                        "-fsSL",
                        "--retry",
                        "3",
                        "--max-time",
                        "180",
                        "--proto",
                        "=https",
                        "-o",
                        str(temp),
                        url,
                    ],
                    check=True,
                )
                if digest(temp) != sha256:
                    raise ValueError(f"Download checksum failed for {name}")
                temp.replace(path)
        if not path.is_file() or digest(path) != sha256:
            raise RuntimeError(
                f"Missing or changed {path}. Check the model card and use --fetch."
            )


class Ranker(nn.Module):
    def __init__(self, cross):
        super().__init__()
        self.cross = cross
        self.bert, info = BertModel.from_pretrained(
            CACHE,
            use_safetensors=True,
            local_files_only=True,
            add_pooling_layer=False,
            output_loading_info=True,
            attn_implementation="eager",
        )
        if info["missing_keys"] or info["mismatched_keys"] or info["error_msgs"]:
            raise RuntimeError("Incomplete pretrained encoder")
        self.bert.embeddings.requires_grad_(False)
        if cross:
            self.head = nn.Linear(self.bert.config.hidden_size, 1, bias=False)

    def forward(self, tokens):
        # Tokens are grouped by question with a variable number of candidate documents.
        n, width, _ = tokens["input_ids"].shape
        batch = {k: v.flatten(0, 1) for k, v in tokens.items()}
        x = self.bert(**batch).last_hidden_state
        if self.cross:
            return self.head(x[:, 0]).reshape(n, width)
        mask = batch["attention_mask"].unsqueeze(-1)
        vectors = F.normalize((x * mask).sum(1) / mask.sum(1), dim=-1)
        pooled = vectors.reshape(n, width, -1)
        return (pooled[:, :1] * pooled[:, 1:]).sum(-1) / TEMPERATURE


def encode(tokenizer, rows, cross, selected=None):
    if selected is None:
        selected = [range(len(row.documents)) for row in rows]
    texts = []
    for row, indices in zip(rows, selected, strict=True):
        docs = [row.documents[i] for i in indices]
        if cross:
            texts.extend((row.query, doc) for doc in docs)
        else:
            texts.extend([row.query, *docs])
    inputs = tokenizer(texts, padding=True, return_tensors="pt", truncation=False)
    if inputs["input_ids"].shape[1] > 512:
        raise ValueError("Sequence exceeds encoder context")
    return {k: v.view(len(rows), -1, v.shape[-1]) for k, v in inputs.items()}


@torch.inference_mode()
def rank(model, inputs):
    model.eval()
    n = len(inputs["input_ids"])
    scores = torch.cat(
        [
            model({k: v[i : i + BATCH] for k, v in inputs.items()})
            for i in range(0, n, BATCH)
        ]
    )
    if not torch.isfinite(scores).all():
        raise ValueError("Non-finite scores")
    return torch.argsort(scores, descending=True, stable=True).numpy()


def positions(order, gold):
    matches = np.asarray(order) == np.asarray(gold)[:, None]
    if not (matches.sum(axis=1) == 1).all():
        raise ValueError("Each ranking must contain the target once")
    return matches.argmax(axis=1) + 1


def fit(label, seed, epochs, inputs, dev, gold, path):
    torch.manual_seed(seed)
    model = Ranker(label.startswith("cross"))
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=0.0002, weight_decay=0.01)
    order = torch.Generator().manual_seed(seed)
    history = []
    best = -1
    n = len(inputs["input_ids"])
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for ids in torch.randperm(n, generator=order).split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            scores = model({k: v[ids] for k, v in inputs.items()})
            # Column zero is the positive. Candidates never attend across columns.
            loss = F.cross_entropy(scores, torch.zeros(len(ids), dtype=torch.long))
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            total += loss.item() * len(ids)
        mrr = np.mean(1.0 / positions(rank(model, dev), gold)).item()
        history.append({"epoch": epoch, "loss": total / n, "dev_mrr": mrr})
        if mrr > best:
            best = mrr
            save_file(model.state_dict(), str(path))
        print(
            f"{seed} {label} epoch {epoch} loss {total / n:.4f} dev MRR {mrr:.4f}",
            flush=True,
        )
    model.load_state_dict(load_file(str(path)), strict=True)
    return model, {
        "history": history,
        "epoch": max(history, key=lambda row: row["dev_mrr"])["epoch"],
        "parameters": sum(p.numel() for p in model.parameters()),
        "trainable": sum(p.numel() for p in params),
        "sha256": digest(path),
    }


def cascade(bi, cross, k=3):
    """Apply precomputed cross scores only to the retriever's shortlist."""
    if not 0 < k <= bi.shape[1]:
        raise ValueError("Bad shortlist")
    rows = []
    for retriever, reranker in zip(bi, cross, strict=True):
        selected = set(retriever[:k])
        rows.append([i for i in reranker if i in selected] + list(retriever[k:]))
    return np.asarray(rows)


def run_seed(seed, args, tokenizer, data, eval_inputs, targets):
    block = args.out / str(seed)
    block.mkdir(parents=True, exist_ok=True)
    metadata = {}
    orders = {s: {} for s in FOLDS}
    for label in LABELS:
        architecture, negatives = label.split("_")
        cross = architecture == "cross"
        indices = training_indices(data["train"], negatives, seed)
        training = encode(tokenizer, data["train"], cross, indices)
        model, metadata[label] = fit(
            label,
            seed,
            args.epochs,
            training,
            eval_inputs[cross]["dev"],
            targets["dev"],
            block / f"{label}.safetensors",
        )
        for split in FOLDS:
            orders[split][label] = rank(model, eval_inputs[cross][split])
    (block / "history.json").write_text(json.dumps(metadata, indent=2) + "\n")
    for split in FOLDS:
        np.savez(block / f"{split}.npz", **orders[split])
    return metadata, orders


def stats(pos):
    return {
        "recall_at_1": float((pos == 1).mean()),
        "recall_at_3": float((pos <= 3).mean()),
        "mrr_at_8": float((1.0 / pos).mean()),
        "both_editions_at_1": float((pos.reshape(-1, 2) == 1).all(axis=1).mean()),
        "per_seed_recall_at_1": [float((p == 1).mean()) for p in pos],
    }


def paired(a, b):
    # Preserve the two questions over each history, then average over matched training seeds.
    delta = ((a == 1).astype(float) - (b == 1)).mean(axis=0).reshape(-1, 2).mean(axis=1)
    draws = np.random.default_rng(741).choice(delta, (5000, len(delta))).mean(axis=1)
    return {
        "delta_recall_at_1": float(delta.mean()),
        "paired_history_percentile_95": np.quantile(draws, [0.025, 0.975]).tolist(),
    }


def summarize(split, data, gold, frozen, trials):
    rows = data[split]
    bm = [[i for i, _ in bm25(r.query, r.documents)] for r in rows]
    rules = [dated_rule(r.query, r.documents) for r in rows]
    baseline = {"bm25": bm, "dated_rule": rules, "bi_frozen": frozen}
    pos = {k: positions(r, gold)[None, :] for k, r in baseline.items()}
    for label in (*LABELS, "cascade"):
        positions_by_seed = []
        for trial in trials:
            order = trial[split]
            result = (
                cascade(order["bi_hard"], order["cross_hard"])
                if label == "cascade"
                else order[label]
            )
            positions_by_seed.append(positions(result, gold))
        pos[label] = np.array(positions_by_seed)
    rank_rows = {
        label: ["".join(map(str, row)) for row in p] for label, p in pos.items()
    }
    return rank_rows, {
        "metrics": {label: stats(p) for label, p in pos.items()},
        "contrasts": {
            f"{a}_minus_{b}": paired(pos[a], pos[b])
            for a, b in [
                ("bi_hard", "bi_random"),
                ("cross_hard", "cross_random"),
                ("bi_hard", "bi_frozen"),
                ("cascade", "bi_hard"),
            ]
        },
    }


def verified_checkpoints(block):
    metadata = json.loads((block / "history.json").read_text())
    for label in LABELS:
        if digest(block / f"{label}.safetensors") != metadata[label]["sha256"]:
            raise ValueError(f"Invalid checkpoint for {block}/{label}")
    return metadata


def load_trial(block, epochs, data):
    """Recreate scores from a full seed of locally saved rankings."""
    metadata = verified_checkpoints(block)
    if any(len(m["history"]) != epochs for m in metadata.values()):
        raise ValueError("Training budgets do not match")
    orders = {}
    for split in FOLDS:
        with np.load(block / f"{split}.npz", allow_pickle=False) as archive:
            orders[split] = {key: archive[key] for key in LABELS}
        for value in orders[split].values():
            if (
                value.shape != (len(data[split]), 8)
                or not (np.sort(value) == np.arange(8)).all()
            ):
                raise ValueError("Invalid saved rankings")
    return metadata, orders


def inspect(block, tokenizer, index):
    """Run the retriever then actually score just its top three pairs."""
    verified_checkpoints(block)
    rows = examples("test")
    if not 0 <= index < len(rows):
        raise ValueError("Example out of range")
    row = rows[index]
    ids = list(range(len(row.documents)))
    ranked = {}
    for label in ("bi_hard", "cross_hard"):
        model = Ranker(label.startswith("cross"))
        model.load_state_dict(load_file(str(block / f"{label}.safetensors")))
        order = rank(model, encode(tokenizer, [row], model.cross, [ids]))[0]
        ranked[label] = [ids[i] for i in order]
        ids = ranked[label][:3]
    return {
        "query": row.query,
        "documents": row.documents,
        "gold_index": row.gold,
        "order": ranked,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fetch",
        action="store_true",
        help="Download pinned pretrained assets if missing",
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[13, 29, 41, 59, 83])
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--out", type=Path, default=Path("runs/encoder"))
    replay = parser.add_mutually_exclusive_group()
    replay.add_argument(
        "--replay", action="store_true", help="Rescore saved trial files"
    )
    replay.add_argument(
        "--example", type=int, help="Inspect a test example with a single seed"
    )
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or args.epochs < 1:
        parser.error("Use distinct seeds and at least one epoch")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    verify_base(args.fetch)
    tokenizer = BertTokenizerFast(vocab_file=str(CACHE / "vocab.txt"))
    if args.example is not None:
        if len(args.seeds) != 1:
            parser.error("Use --seeds with one seed to inspect an example")
        print(
            json.dumps(
                inspect(args.out / str(args.seeds[0]), tokenizer, args.example),
                indent=2,
            )
        )
        return
    data = {s: examples(s) for s in ("train", "dev", "test")}
    data["shift"] = examples("test", year_offset=-40)
    targets = {s: [r.gold for r in rows] for s, rows in data.items()}
    inputs = {
        c: {s: encode(tokenizer, data[s], c) for s in ("dev", *FOLDS)}
        for c in [False, True]
    }
    frozen = Ranker(False)
    summary = {
        "model": MODEL,
        "revision": REVISION,
        "seeds": args.seeds,
        "epochs": args.epochs,
        "batch_size": BATCH,
        "temperature": TEMPERATURE,
        "splits": {
            s: {"questions": len(rows), "sha256": fingerprint(rows)}
            for s, rows in data.items()
        },
        "checkpoints": {},
    }
    trials = []
    for seed in args.seeds:
        if args.replay:
            metadata, orders = load_trial(args.out / str(seed), args.epochs, data)
        else:
            metadata, orders = run_seed(seed, args, tokenizer, data, inputs, targets)
        summary["checkpoints"][seed] = metadata
        trials.append(orders)
    ranks = {"seeds": args.seeds}
    for s in FOLDS:
        ranks[s], summary[s] = summarize(
            s, data, targets[s], rank(frozen, inputs[False][s]), trials
        )
    target = args.out / ("replay.json" if args.replay else "training.json")
    target.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    archive = args.out / ("replay_ranks.json" if args.replay else "train_ranks.json")
    archive.write_text(json.dumps(ranks, indent=2) + "\n")
    print(f"Saved {target} and {archive}")


if __name__ == "__main__":
    main()
