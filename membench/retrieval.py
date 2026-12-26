"""Exact sparse retrieval and controlled variants of a versioned memory store.

The store receives events only. Neither the query planner nor the reader has an
episode label, gold answer or access to the generator's internal state.
"""
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class Policy:
    use_memory: bool = True
    gate: bool = True
    scope: bool = True
    versioned: bool = True


POLICIES = {
    "none": Policy(use_memory=False),
    "vector": Policy(gate=False, scope=False, versioned=False),
    "adaptive": Policy(),
    "no_updates": Policy(versioned=False),
    "no_gate": Policy(gate=False),
    "no_scope": Policy(scope=False),
}


def terms(text):
    return re.findall(r"[^\W_]+", text.casefold())


def document(event):
    return " ".join((event["project"], event["field"], event["text"]))


def query_text(query):
    return " ".join([query["project"], *query["fields"], query["text"]])


class Tfidf:
    """Sublinear term frequency, smoothed IDF, unit-length sparse vectors."""

    def __init__(self, documents, backend="python"):
        docs = [terms(doc) for doc in documents]
        freq = Counter(token for doc in docs for token in set(doc))
        self.idf = {t: 1 + math.log((1 + len(docs)) / (1 + n)) for t, n in freq.items()}
        self.vectors = [self._encode(doc) for doc in docs]

        self.native = None
        if backend == "cpp":
            from .native import NativeRanker
            self.native = NativeRanker(self.vectors)
        elif backend != "python":
            raise ValueError("Unknown ranking backend")

    def _encode(self, words):
        counts = Counter(words)
        raw = {t: (1 + math.log(n)) * self.idf[t] for t, n in counts.items() if t in self.idf}
        norm = math.sqrt(math.fsum(x*x for x in raw.values()))
        return {t: x/norm for t, x in raw.items()}

    def top(self, text, candidates, k):
        q = self._encode(terms(text))

        if self.native is not None:
            return self.native.top(q, candidates, k)

        def score(i):
            d = self.vectors[i]
            similarity = math.fsum(x * d.get(t, 0.0) for t, x in q.items())
            return (similarity, i)  # later arrival wins a tie

        return sorted(candidates, key=score, reverse=True)[:k]


def within(event, cutoff: Optional[int]):
    return cutoff is None or event["day"] <= cutoff


class Memory:
    """Event-sourced index. Preserve old versions for retrospective questions."""

    def __init__(self, history, backend="python"):
        self.events = tuple(history)
        self.index = Tfidf(map(document, self.events), backend)
        self.versions = defaultdict(list)
        self.scope = defaultdict(list)
        for i, event in enumerate(self.events):
            key = (event["project"], event["field"])
            self.versions[key].append(i)
            self.scope[key[0]].append(i)
        for ids in self.versions.values():
            ids.sort(key=lambda i: (self.events[i]["day"], i), reverse=True)

    def snapshot(self, project, cutoff):
        for (name, _), ids in self.versions.items():
            if project is not None and name != project:
                continue
            for i in ids:
                if within(self.events[i], cutoff):
                    # Retain clears. Dropping a tombstone resurrects a stale value.
                    yield i
                    break

    def retrieve(self, strategy, query, context, k):
        if k < 1:
            raise ValueError("k must be positive")
        policy = POLICIES[strategy]
        if not policy.use_memory:
            return [], False
        project = query["project"]
        cutoff = query["as_of"]
        present = {e["field"] for e in context
                   if e["project"] == project and within(e, cutoff)}
        if policy.gate and present.issuperset(query["fields"]):
            # The inline facts in this task are authoritative for their slots.
            return [], False
        if policy.versioned:
            candidates = self.snapshot(project if policy.scope else None, cutoff)
        else:
            if policy.scope:
                # Ablate version collapse alone. Keep the same date cutoff.
                candidates = (i for i in self.scope.get(project, ())
                              if within(self.events[i], cutoff))
            else:
                # Flat baseline ranks the complete archive. All readers still
                # honor as_of, so future versions can waste retrieval slots.
                candidates = range(len(self.events))
        best = self.index.top(query_text(query), candidates, k)
        return [self.events[i] for i in best], True
