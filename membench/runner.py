"""Paired runs: all systems see the same episode, field schema and reader."""
import csv
import hashlib
import json
import platform
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from . import llm
from .dataset import generate
from .metrics import score, summarize
from .reader import compact, count_tokens, messages, read, tokenizer
from .report import render
from .retrieval import Memory, POLICIES


@dataclass(frozen=True)
class Config:
    seed: int = 42
    per_scenario: int = 24
    k: int = 3
    strategies: tuple = tuple(POLICIES)
    backend: str = "python"
    repeats: int = 3
    tokenizer: str = "regex_proxy"
    model: Optional[str] = None
    base_url: Optional[str] = None
    timeout: float = 60.0
    study: bool = False
    max_requests: int = 24

    def validate(self):
        if min(self.repeats, self.k, self.per_scenario) < 1:
            raise ValueError("k, repeats and per_scenario must all be positive")
        if not self.strategies or len(set(self.strategies)) != len(self.strategies):
            raise ValueError("Specify at least one strategy and no duplicates")
        if set(self.strategies).difference(POLICIES):
            raise ValueError("Unknown strategy")
        if bool(self.model) != bool(self.base_url):
            raise ValueError("Use --model together with --base-url")
        if self.model and (self.study or self.model == "rules"):
            raise ValueError("Use --study and the reserved reader name rules only offline")
        if self.model and self.repeats != 1:
            raise ValueError("Use one timing repeat for an LLM run")
        if self.tokenizer == "api_usage":
            if not self.model:
                raise ValueError("api_usage requires a model")
        else:
            tokenizer(self.tokenizer)


def serialized(items):
    return "".join(compact(item) + "\n" for item in items)


def trial(memory, strategy, query, context, order, cfg):
    start = time.perf_counter_ns()
    ranked, called = memory.retrieve(strategy, query, context, cfg.k)
    # Ranking matters for selection. Arrival order breaks same-day ties for the reader.
    retrieved = sorted(ranked, key=lambda event: order[event["id"]])
    records = retrieved + context
    prompt = messages(query, records)
    usage = None
    if cfg.model:
        content, usage = llm.complete(prompt, base_url=cfg.base_url, model=cfg.model, timeout=cfg.timeout)
        try:
            prediction = llm.parse_prediction(content, query["fields"])
        except ValueError:
            prediction = {}
    else:
        prediction = read(query, records)
        content = compact(prediction)
    elapsed = (time.perf_counter_ns() - start) / 1e6
    return retrieved, called, prediction, prompt, content, usage, elapsed, [r["id"] for r in ranked]


def benchmark(cfg, episodes, progress=None):
    cfg.validate()
    total = len(episodes) * len(cfg.strategies)
    if cfg.model and total > cfg.max_requests:
        raise ValueError(f"Run needs {total} requests. Reduce --per-scenario or explicitly set --max-requests {total}")
    rows = []
    for i, episode in enumerate(episodes):
        history, context, query = episode["history"], episode["context"], episode["query"]
        memory = Memory(history, backend=cfg.backend)
        order = {event["id"]: j for j, event in enumerate(history)}
        # Rotate to distribute first-call effects, then restore reporting order.
        n = len(cfg.strategies)
        pending = {}
        for j in range(n):
            strategy = cfg.strategies[(i+j) % n]
            times = []
            for _ in range(cfg.repeats):
                retrieved, called, prediction, prompt, content, usage, ms, ranked_ids = trial(
                    memory, strategy, query, context, order, cfg)
                times.append(ms)
            if cfg.tokenizer == "api_usage":
                if usage is None:
                    raise RuntimeError("Server omitted token usage. Select --tokenizer regex_proxy or cl100k_base.")
            else:
                usage = count_tokens(prompt, content, cfg.tokenizer)
            details = score(episode["gold"], prediction, retrieved, context, query)
            row = dict(id=episode["id"], scenario=episode["scenario"], strategy=strategy,
                       question=query["text"], query=query, context=context, retrieved=retrieved,
                       called=called, ranked_ids=ranked_ids, prediction=prediction, gold=episode["gold"],
                       tokens=sum(usage.values()), latency_ms=statistics.median(times), **usage, **details)
            if cfg.model and not prediction:
                row["unparsed_response"] = content
            pending[strategy] = row
        rows.extend(pending[s] for s in cfg.strategies)
        if progress:
            progress(i+1, len(episodes))
    return rows


def run(cfg, out, progress=None):
    cfg.validate()
    episodes = generate(cfg.seed, cfg.per_scenario)
    payload = serialized(episodes).encode("utf-8")
    config = dict(seed=cfg.seed, per_scenario=cfg.per_scenario, k=cfg.k, repeats=cfg.repeats,
                  reader=cfg.model or "rules", backend=cfg.backend, tokenizer=cfg.tokenizer,
                  episodes=len(episodes), dataset_sha256=hashlib.sha256(payload).hexdigest(),
                  python=platform.python_version(), system=platform.system(), machine=platform.machine())
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows = benchmark(cfg, episodes, progress)
    summary = summarize(rows, config)
    if cfg.study:
        from .study import sweep
        summary["sensitivity"] = sweep(out/"sensitivity.csv")
    html = render(summary, rows)
    (out/"episodes.jsonl").write_bytes(payload)
    (out/"traces.jsonl").write_bytes(serialized(rows).encode("utf-8"))
    (out/"summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    (out/"report.html").write_text(html, encoding="utf-8")
    keys = ["n", "task_success", "recall_at_k", "factual_accuracy", "hallucination_rate",
            "avg_tokens", "avg_input_tokens", "avg_output_tokens", "p95_ms", "retrieval_rate"]
    with (out/"scores.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["scenario", "strategy"] + keys)
        for group, stats in {"all": summary["overall"], **summary["scenarios"]}.items():
            for name, values in stats.items():
                w.writerow([group, name] + [values[k] for k in keys])
    return summary
