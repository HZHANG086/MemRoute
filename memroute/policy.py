"""Routing, version-aware retrieval, and label-free inference."""

import re
from collections import defaultdict
from dataclasses import dataclass
from math import exp

from .memory import consolidate, features, read

ACTIONS = ("skip", "clarify", "top3", "top5", "cross3")
BASES = (
    "none",
    "full",
    "bm25",
    "dense",
    "hybrid",
    "rerank",
    "adaptive",
    "router",
    "no_versions",
    "no_weighting",
    "no_gate",
)
PROJECT = re.compile(r"\bproject\s+([\w'-]+\s+[\w'-]+)", re.I)
DAY = re.compile(r"\bday (\d+)\b", re.I)
CHANGE = re.compile(r"correct|withdrawn|no longer|remove|moved|permanent", re.I)


def scope(text):
    match = PROJECT.search(text)
    return match.group(1).casefold() if match else ""


@dataclass
class Archive:
    records: list
    stats: dict

    @classmethod
    def build(cls, history):
        # Write-time counts. Routing does not have to run retrieval to predict its cost.
        stats = defaultdict(lambda: [0, 0, 0])
        for record in history:
            text = record["text"]
            agg = stats[scope(text)]
            agg[0] += 1
            agg[1] += int("Guest:" in text)
            agg[2] += int(bool(CHANGE.search(text)))
        return cls(history, dict(stats))

    def signals(self, question, context):
        result = features(question, context)
        result.pop("correction_cue", None)
        count, guests, changes = self.stats.get(scope(question), [0, 0, 0])
        result.update(
            length=len(self.records), mentions=count, guest_mentions=guests, change_mentions=changes
        )
        return result


def blend(ranked, pool, question):
    """Use timestamp, change cues and source authority as secondary signals."""
    dates = [DAY.search(r["text"]) for r in pool]
    days = [int(m.group(1)) if m else 0 for m in dates]
    cutoff = DAY.search(question)
    now = int(cutoff.group(1)) if cutoff else max(days, default=0)
    values = []
    for pos, (i, _) in enumerate(ranked):
        text = pool[i]["text"]
        relevance = 1 / (1 + 0.32 * pos)
        freshness = exp(-abs(now - days[i]) / 25)
        priority = float(bool(CHANGE.search(text)))
        trusted = float("User:" in text)
        values.append((i, 0.68 * relevance + 0.10 * freshness + 0.12 * priority + 0.10 * trusted))
    return sorted(values, key=lambda x: (-x[1], x[0]))


def apply(strategy, archive, question, context, search, router=None):
    """Run only the selected action. Never pass an episode or gold labels here."""
    action = strategy
    weighted = strategy != "no_weighting"
    log = []
    if strategy == "router":
        action = router.choose(archive.signals(question, context))
    elif strategy in ("adaptive", "no_gate", "no_versions", "no_weighting"):
        f = features(question, context)
        if strategy != "no_gate" and f["ambiguous"]:
            action = "clarify"
        elif strategy != "no_gate" and f["inline_coverage"] == 1:
            action = "skip"
        else:
            action = "top3"

    history = archive.records
    if action in ("skip", "clarify", "none"):
        selected = []
    elif action == "full":
        selected = history
    else:
        if action in ACTIONS:
            if strategy == "no_versions":
                pool = history
            else:
                pool, log = consolidate(history, question)
            method = "rerank" if action == "cross3" else "hybrid"
            if search.mode == "lexical":
                method = "bm25"
            k = 5 if action == "top5" else 3
        else:
            pool, method, k = history, action, 3
        items = search.rank(question, [r["text"] for r in pool], method, max(10, k))
        if action in ACTIONS and weighted:
            items = blend(items, pool, question)
        selected = [pool[i] for i, _ in items[:k]]

    ids = {r["id"] for r in selected}
    visible = [r for r in history if r["id"] in ids] + context
    if action == "clarify":
        prediction = {"answer": "CLARIFY", "evidence": [], "clarify": True}
    elif action == "skip" and not context:
        prediction = {"answer": "UNKNOWN", "evidence": [], "clarify": False}
    else:
        prediction = read(question, visible)
    return dict(
        action=action,
        visible=visible,
        ranked_ids=[r["id"] for r in selected],
        called=action not in ("skip", "clarify", "none", "full"),
        prediction=prediction,
        updates=log,
    )
