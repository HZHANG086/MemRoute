"""Answer audit for the MemoryAgentBench conflict split.

Only context and question enter prediction. Run with DuckDB 1.3.2.
"""

import argparse
import hashlib
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from memroute.search import _terms
from tools.smoke_extra import ARCHIVES, archive

# Controlled language in the shortest context includes several spelling variants.
# @ is the subject and # is the object. No entity names or answer constants.
SCHEMA = {
    "birth": ("@ was born in the city of #", r"born|birth(?:place)?"),
    "death": (
        "@ died in the city of #",
        r"died?|death|pass(?:ed)? away|last breath|last",
    ),
    "work": ("@ worked in the city of #", r"work|worked|workplace"),
    "citizen": ("@ is a citizen of #", r"citizen(?:ship)?|nationality"),
    "religion": (
        "@ is affiliated with the religion of #",
        r"faith|religio(?:n|us)|belief",
    ),
    "spouse": ("@ is married to #", r"partner|spouse|husband|wife|marr(?:y|ied|iage)"),
    "child": ("@'s child is #", r"child|daughter|son|offspring"),
    "education": (
        "The univer(?:ist|sit)y where @ was educated is #",
        r"university|college|educat\w*|studied|attended",
    ),
    "position": ("@ plays the position of #", r"position|specialty"),
    "sport": ("@ is associated with the sport of #", r"sports?"),
    "origin": (
        "@ was created in the country of #",
        r"country|origin\w*|come from|hails? from",
    ),
    "continent": ("@ is located in the continent of #", r"continent"),
    "chair": ("The chairperson of @ is #", r"chair(?:man|person|woman)?"),
    "director": ("The director of @ is #", r"director|manager"),
    "ceo": ("The chief executive officer of @ is #", r"ceo|chief executive"),
    "minister": ("The Prime Minister of @ is #", r"prime minister"),
    "head": (
        "The name of the current head of state in @ is #",
        r"head of state|president",
    ),
    "government": (
        "The name of the current head of the @ government is #",
        r"government|mayor",
    ),
    "language": ("The official language of @ is #", r"official|languages?"),
    "spoken": ("@ speaks the language of #", r"speak\w*|spoken|languages?"),
    "written": ("@ was written in the language of #", r"written|languages?"),
    "capital": ("The capital of @ is #", r"capital"),
    "hq": ("The headquarters of @ is located in the city of #", r"headquarters?|based"),
    "employer": (
        "@ is employed by #",
        r"employ\w*|organization|company|work(?:s|ed)? for",
    ),
    "occupation": (
        "@ works in the field of #",
        r"profession\w*|job|career|occupation|kind of work|field",
    ),
    "founded_at": ("@ was founded in the city of #", r"founded|established|existence"),
    "founder": ("@ was founded by #", r"founder|founded|established"),
    "known": ("@ is famous for #", r"famous|creation|known|notable"),
    "author": ("The author of @ is #", r"author|wrote|writer"),
    "developer": ("@ was developed by #", r"develop\w*"),
    "producer": ("The company that produced @ is #", r"produc\w*"),
    "genre": ("The type of music that @ plays is #", r"music\w*|genre"),
    "broadcast": ("The orig(?:ian|ina)l broadcaster of @ is #", r"broadcast\w*"),
    "creator": ("@ was created by #", r"creator|created"),
    "performer": ("@ was performed by #", r"perform\w*|portray\w*|played"),
}

PATTERNS = [
    (name, re.compile(pattern.replace("@", "(.+?)").replace("#", "(.+)") + r"\."))
    for name, (pattern, _) in SCHEMA.items()
]
CUES = {name: re.compile(r"\b(?:" + cue + r")\b") for name, (_, cue) in SCHEMA.items()}
GRAPH_POLICIES = ("first_1", "latest_1", "first_4", "latest_4")
POLICIES = (*GRAPH_POLICIES, "bm25_20_latest_4")


def normalize(text):
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def words(text):
    return tuple(re.findall(r"\w+", normalize(text)))


class Graph:
    """Index statements in source order and search outgoing paths of up to four edges."""

    def __init__(self, context, *, allow_empty=False):
        self.edges = defaultdict(lambda: defaultdict(list))
        self.lines = self.parsed = 0
        self.statements = []
        for line in context.splitlines():
            statement = re.fullmatch(r"(\d+)\. (.+)", line)
            if not statement:
                continue
            if int(statement[1]) != self.lines:
                raise ValueError("Unexpected ordering of numbered statements")
            self.lines += 1
            self.statements.append(statement[2])
            for relation, pattern in PATTERNS:
                match = pattern.fullmatch(statement[2])
                if match:
                    self.edges[words(match[1])][relation].append(match[2])
                    self.parsed += 1
                    break
        if not self.parsed and not allow_empty:
            raise ValueError("No supported statements")
        self.max_words = max(map(len, self.edges), default=0)

    def versions(self):
        return {
            "numbered_statements": self.lines,
            "parsed": self.parsed,
            "conflicting_keys": sum(
                len(set(map(normalize, values))) > 1
                for rel in self.edges.values()
                for values in rel.values()
            ),
        }

    def anchor(self, question):
        """Prefer a longer contiguous subject, then a later occurrence."""
        tokens = words(question)
        for length in range(min(len(tokens), self.max_words), 0, -1):
            for i in reversed(range(len(tokens) - length + 1)):
                key = tokens[i : i + length]
                if key in self.edges:
                    return key, " ".join(tokens[:i] + ("_",) + tokens[i + length :])
        return None, ""

    def paths(self, subject, cues, bound, idx, visited, depth=1):
        """Yield all reachable edges that have cues in reverse query order."""
        for relation, values in self.edges.get(subject, {}).items():
            answer = values[idx]
            positions = [start for start, end in cues[relation] if end <= bound]
            if not positions and depth > 1:
                continue
            start = max(positions) if positions else -1
            # Uncued first edges are fallbacks only. Break exact ties by name.
            rank = (depth if positions else 0, -start, relation)
            yield rank, depth, answer
            next_key = words(answer)
            if depth < 4 and next_key not in visited and positions:
                yield from self.paths(
                    next_key, cues, start, idx, visited | {next_key}, depth + 1
                )

    def predict(self, question):
        """The same policy set runs on every question, independent of its type."""
        key, masked = self.anchor(question)
        pred = dict.fromkeys(GRAPH_POLICIES)
        if key is None:
            return pred
        cues = {
            r: [(m.start(), m.end()) for m in rx.finditer(masked)]
            for r, rx in CUES.items()
        }
        # Questions often specify the requested attribute first and then its owner.
        # Traverse in reverse textual order. Score distinct, non-overlapping cues.
        for choice, idx in (("first", 0), ("latest", -1)):
            candidates = list(self.paths(key, cues, len(masked), idx, {key}))
            for limit in (1, 4):
                allowed = (c for c in candidates if c[1] <= limit)
                pred[f"{choice}_{limit}"] = max(allowed, key=lambda c: c[0])[2]
        return pred


class FactSearch:
    """Pre-index BM25 document counts for repeated queries on one context."""

    def __init__(self, statements):
        self.texts = statements
        self.postings = defaultdict(list)
        lengths = []
        for i, fact in enumerate(statements):
            doc = Counter(_terms(fact))
            lengths.append(sum(doc.values()))
            for term, count in doc.items():
                self.postings[term].append((i, count))
        if not lengths:
            raise ValueError("Expected at least one statement")
        mean_length = sum(lengths) / len(lengths) or 1.0
        self.norm = [1.2 * (1 - 0.75 + 0.75 * n / mean_length) for n in lengths]

    def rank(self, query, limit=20):
        """Same BM25 tie order and zero-score padding as memroute.search.bm25."""
        scores = defaultdict(float)
        n = len(self.texts)
        for term in dict.fromkeys(_terms(query)):
            posts = self.postings.get(term, ())
            weight = math.log1p((n - len(posts) + 0.5) / (len(posts) + 0.5))
            for i, count in posts:
                scores[i] += weight * count * 2.2 / (count + self.norm[i])
        indices = sorted(scores, key=lambda i: (-scores[i], i))[:limit]
        if len(indices) < limit:
            for i in range(n):
                if i not in scores:
                    indices.append(i)
                if len(indices) == limit:
                    break
        return indices

    def predict(self, query):
        # Replay selected statements in their original relative order.
        selected = sorted(self.rank(query))
        context = "\n".join(f"{i}. {self.texts[j]}" for i, j in enumerate(selected))
        return Graph(context, allow_empty=True).predict(query)["latest_4"]


def matches(value, references):
    if (
        not isinstance(references, (list, tuple))
        or not references
        or not all(isinstance(r, str) and normalize(r) for r in references)
    ):
        raise ValueError("No valid reference")
    return value is not None and any(
        normalize(value) == normalize(r) for r in references
    )


def summarize(outcomes):
    if not outcomes:
        raise ValueError("Empty cohort")
    result = {"questions": len(outcomes), "methods": {}}
    for policy in POLICIES:
        hits = sum(row[policy] for row in outcomes)
        result["methods"][policy] = {"correct": hits, "em": hits / len(outcomes)}
    for better, base in [
        ("latest_4", "first_4"),
        ("latest_4", "latest_1"),
        ("latest_4", "bm25_20_latest_4"),
    ]:
        delta = [r[better] - r[base] for r in outcomes]
        result[f"{better}_vs_{base}"] = {
            "wins": delta.count(1),
            "ties": delta.count(0),
            "losses": delta.count(-1),
            "delta": sum(delta) / len(delta),
        }
    result["unanchored"] = sum(row["unanchored"] for row in outcomes)
    return result


def load_rows(path):
    import duckdb

    with duckdb.connect(config={"threads": 1, "memory_limit": "256MB"}) as conn:
        return conn.execute(
            "SELECT context, questions, answers, metadata.source FROM read_parquet(?)",
            [str(path)],
        ).fetchall()


def evaluate(rows):
    groups = defaultdict(list)
    for context, questions, answers, source in rows:
        groups[context].append((questions, answers, source))
    ordered = sorted(
        groups, key=lambda c: (len(c), hashlib.sha256(c.encode()).hexdigest())
    )
    if len(ordered) < 2:
        raise ValueError("Need at least two contexts")
    output = {"contexts": []}
    cohorts = defaultdict(list)
    questions_seen = Counter()
    dev_queries = set()
    dev_subjects = set()
    for i, context in enumerate(ordered):
        graph = Graph(context)
        index = FactSearch(graph.statements)
        if i == 0:
            dev_subjects.update(graph.edges)
        report = {
            "source_role": "development" if i == 0 else "transfer",
            **graph.versions(),
        }
        context_cases = []
        for questions, answers, source in sorted(groups[context], key=lambda r: r[2]):
            label = (
                "single" if "_sh_" in source else "multi" if "_mh_" in source else None
            )
            if not label or label in report:
                raise ValueError("Unknown or duplicated question type")
            # Predict before looking at reference values. No metadata enters the graph.
            predictions = [
                dict(graph.predict(q), bm25_20_latest_4=index.predict(q))
                for q in questions
            ]
            cases = []
            for question, pred, gold in zip(
                questions, predictions, answers, strict=True
            ):
                case = {k: matches(v, gold) for k, v in pred.items()}
                case["unanchored"] = pred["latest_4"] is None
                cases.append(case)
                questions_seen[normalize(question)] += 1
                if i == 0:
                    dev_queries.add(normalize(question))
                elif normalize(question) not in dev_queries:
                    cohorts["transfer_excluding_dev_questions"].append(case)
                    anchor, _ = graph.anchor(question)
                    # Preserve unanswered cases in the denominator.
                    if anchor not in dev_subjects:
                        cohorts[
                            "transfer_excluding_dev_questions_and_linked_subjects"
                        ].append(case)
            report[label] = {"source": source, **summarize(cases)}
            context_cases.extend(cases)
            cohorts[label].extend(cases)
            if i:
                cohorts["transfer_" + label].extend(cases)
        cohorts["all"].extend(context_cases)
        if i:
            cohorts["transfer"].extend(context_cases)
        report["combined"] = summarize(context_cases)
        output["contexts"].append(report)
    output["source_rows"] = len(rows)
    output["unique_questions_normalized"] = len(questions_seen)
    output["cohorts"] = {
        name: summarize(cases) for name, cases in sorted(cohorts.items())
    }
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(".cache/extras"))
    parser.add_argument("--out", type=Path, default=Path("runs/external.json"))
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    rows = load_rows(archive(args.cache, "mab.parquet"))
    result = evaluate(rows)
    result.update(
        dataset="MemoryAgentBench Conflict_Resolution",
        input_sha256=ARCHIVES["mab.parquet"][1],
        metric="Answer exact match after NFC, casefold and whitespace normalization",
        scope="Task-specific rule reader. Four contexts. No gold turn labels. Descriptive only.",
    )
    if [len(rows), len(result["contexts"]), result["cohorts"]["all"]["questions"]] != [
        8,
        4,
        800,
    ]:
        raise ValueError("Unexpected release shape")
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    for name, cohort in result["cohorts"].items():
        print(
            name,
            cohort["questions"],
            {p: cohort["methods"][p]["correct"] for p in POLICIES},
        )


if __name__ == "__main__":
    main()
