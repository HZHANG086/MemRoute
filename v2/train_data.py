"""Paired queries over two editions of the same field. No model dependencies."""

import hashlib
import itertools
import json
import random
import re
from dataclasses import asdict, dataclass

_PREFIX = {
    "train": "Silver Black White Yellow Red Blue Green Brown Gray Gold Steel Pink Orange Purple "
    "Iron Royal Crystal Wild Winter Summer Spring Rain Deep North East West High Little "
    "Dark South Great Long",
    "dev": "Quiet Oak Stone Short Star River Low Bird",
    "test": "Cold Bright New Old Storm Light Silent Clear Water Forest Sunny Mountain",
}
_SUFFIX = [
    "Lake",
    "River",
    "Park",
    "Valley",
    "Road",
    "Town",
    "Hill",
    "Point",
    "Bridge",
    "Creek",
    "Bay",
    "Field",
    "Beach",
    "Garden",
    "Shore",
    "Bank",
    "Ridge",
    "Rock",
    "Center",
    "Island",
    "Tower",
    "Hall",
    "Gate",
    "Square",
]
_VALUES = {
    "owner": [
        "Alex",
        "David",
        "Emma",
        "Anna",
        "Julia",
        "Lisa",
        "Jack",
        "Rose",
        "Sarah",
        "John",
        "Paul",
        "Adam",
    ],
    "site": [
        "Paris",
        "London",
        "Rome",
        "Boston",
        "Miami",
        "Moscow",
        "Berlin",
        "Delhi",
        "Tokyo",
        "Madrid",
        "Chicago",
        "Sydney",
    ],
}
# Distinct surface forms and disjoint project namespaces across folds.
_TEMPLATES = {
    "train": (
        (
            "What is the {time} {field} for {project}?",
            "Identify the {time} {field} of {project}.",
        ),
        (
            "In {year} the {field} of {project} was {value}.",
            "{project} had {value} as {field} in {year}.",
        ),
    ),
    "dev": (
        ("Give the {time} {field} for {project}.",),
        ("During {year}, {project} listed {value} as {field}.",),
    ),
    "test": (
        ("For {project}, find the {time} {field}.",),
        ("The {field} for {project} in {year} was {value}.",),
    ),
}


@dataclass(frozen=True)
class Example:
    project: str
    query: str
    documents: tuple[str, ...]
    gold: int
    hard: tuple[int, ...]


def examples(split, year_offset=0, seed=741):
    """Generate two queries per history. The document shuffle is shared by each pair."""
    rng = random.Random(f"memroute-encoder-1/{seed}/{split}")
    prefixes = _PREFIX[split].split()
    projects = list(itertools.product(prefixes, _SUFFIX))
    rng.shuffle(projects)
    questions, documents = _TEMPLATES[split]
    rows = []
    for prefix, suffix in projects:
        other_p = rng.choice([p for p in prefixes if p != prefix])
        other_s = rng.choice([s for s in _SUFFIX if s != suffix])
        project = f"{prefix} {suffix}"
        field, other = rng.sample(list(_VALUES), 2)
        # The correct edition depends on the question. Neither year nor position alone suffices.
        previous, latest = sorted(rng.sample(range(1990, 2020), 2))
        entities = (
            project,
            project,
            project,
            project,
            f"{prefix} {other_s}",
            f"{other_p} {suffix}",
            f"{other_p} {other_s}",
            f"{other_p} {other_s}",
        )
        years = [previous, latest] + [rng.randrange(1990, 2020) for _ in range(6)]
        # Keep editions unique for each project and slot.
        years[2], years[3] = rng.sample(range(1990, 2020), 2)
        slots = [field, field, other, other, field, field, field, other]
        choices = {k: rng.sample(v, len(v)) for k, v in _VALUES.items()}
        texts = [
            rng.choice(documents).format(
                year=y + year_offset, field=f, project=e, value=choices[f].pop()
            )
            for e, y, f in zip(entities, years, slots, strict=True)
        ]
        order = rng.sample(range(8), 8)
        ordered = tuple(texts[i] for i in order)
        for side, time in enumerate(("original", "latest")):
            query = rng.choice(questions).format(
                project=project, field=field, time=time
            )
            # Opposite edition, right project/wrong slot, right slot/partially matching name.
            hard = (1 - side, rng.choice((2, 3)), rng.choice((4, 5)))
            rows.append(
                Example(
                    project,
                    query,
                    ordered,
                    order.index(side),
                    tuple(order.index(i) for i in hard),
                )
            )
    return rows


def training_indices(rows, kind, seed):
    """Both arms have one positive and three negatives with matched row order."""
    if kind not in {"random", "hard"}:
        raise ValueError("unknown negative sampler")
    rng = random.Random(seed)
    return [
        [
            row.gold,
            *(
                row.hard
                if kind == "hard"
                else rng.sample(
                    [i for i in range(len(row.documents)) if i != row.gold], 3
                )
            ),
        ]
        for row in rows
    ]


def fingerprint(rows):
    return hashlib.sha256(
        json.dumps([asdict(r) for r in rows], sort_keys=True).encode()
    ).hexdigest()


def dated_rule(query, documents):
    """Transparent strong control using only the text and the known controlled grammar."""
    slot = re.search(r"\b(owner|site)\b", query)[0]
    entity = re.search(r"(?:[Ff]or|of) ([A-Z][a-z]+ [A-Z][a-z]+)\b", query)[1]
    sign = 1 if "latest" in query else -1

    def score(i):
        text = documents[i]
        return (
            int(entity in text and slot in text),
            sign * int(re.search(r"\b\d{4}\b", text)[0]),
        )

    return sorted(range(len(documents)), key=score, reverse=True)
