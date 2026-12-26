"""English memory episodes. Labels are assigned at authoring time, before rendering."""

import random

SCENARIOS = (
    "recall",
    "correction",
    "revoke",
    "historical",
    "multi_fact",
    "temporary",
    "source_conflict",
    "duplicate",
    "ambiguous",
    "in_context",
    "unknown",
    "out_of_order",
)
_SPLITS = ("train", "dev", "test")
_FIRST = (
    "Copper Indigo Cobalt Ivory Umber Silver",
    "Fern Violet Pine Hazel Bronze Garnet",
    "Amber Jade Azure Coral Rose Pearl",
)
_LAST = "Ridge Point Lake Bay Peak Creek Delta Valley".split()
_VALUES = {
    "owner": "Milo Amira Noor Adrian Lena Ravi Iris Liam Dana Tess Hiro Irene".split(),
    "venue": "Maple Alder Cedar Willow Olive Oak Birch Elm Ash Beech Spruce Cherry".split(),
    "residence": "Quito Kyoto Prague Taipei Paris Dublin Berlin Manila Doha Lima Osaka Hanoi".split(),
    "visit": "Zurich Madrid Lisbon Cairo London Austin Boston Miami Vienna Nairobi Delhi Oslo".split(),
}
# In each tuple the utterance and question templates rotate by split.
_CLAIMS = {
    "owner": ("the owner is {}", "put {} in charge", "{} now leads the team"),
    "venue": ("the venue is {}", "we'll meet at {}", "the workshop will take place in {}"),
    "residence": ("I moved to {}", "I now live in {}", "my permanent home is in {}"),
    "visit": (
        "I am visiting {} for a conference",
        "I'm on a business trip to {}",
        "I am temporarily staying in {} for a workshop",
    ),
    "clear": (
        "the {label} has been withdrawn",
        "remove the {label} from our notes",
        "we no longer have a confirmed {label}",
    ),
}
_CUES = {
    "owner": ("Who is the owner", "Who is in charge", "Who leads the team"),
    "venue": ("What is the venue", "Where do we meet", "Where is the workshop being held"),
    "residence": ("Where do I live", "What is my home city", "Where is my permanent residence"),
    "visit": ("Which city am I visiting", "Where is my business trip", "Where am I temporarily staying"),
    "multi": (
        "What are the owner and venue",
        "Who is in charge and where do we meet",
        "Who leads the team and where is the workshop being held",
    ),
}


def _episode(split, seed, index, scenario):
    rng = random.Random(f"mr-text-v1/{seed}/{split}/{scenario}/{index}")
    slot = _SPLITS.index(split)
    a, b, c, d = rng.sample(_FIRST[slot].split(), 4)
    x, y, z = rng.sample(_LAST, 3)
    project = f"{a} {x}"
    neighbors = [f"{a} {y}", f"{b} {x}", f"{b} {z}", f"{c} {y}", f"{d} {x}"]
    field = rng.choice(("owner", "venue"))
    if scenario == "temporary":
        field = rng.choice(("residence", "visit"))
    if scenario == "multi_fact":
        field = "owner"
    asked = [field, "venue"] if scenario == "multi_fact" else [field]
    values = {key: rng.sample(pool, len(pool)) for key, pool in _VALUES.items()}
    rows = []
    answers = {}
    inline = []
    delayed = []

    def add(
        name, key, day, *, correct=False, source="User", clear=False, repeat=None, dest=None, note=""
    ):
        value = "UNKNOWN" if clear else (repeat or values[key].pop())
        if key == "venue" and not clear and not repeat:
            value += " Hall"
        if clear:
            fact = _CLAIMS["clear"][slot].format(label=key)
        else:
            fact = _CLAIMS[key][slot].format(value)
        line = {"text": f"Day {day} · {source}: {note}For project {name}, {fact}."}
        (dest if dest is not None else rows).append((day, line))
        if correct:
            # References to authored records let us assign IDs after interleaving.
            answers[key] = (value, line)
        return value

    start = rng.randint(3, 11)
    change = rng.randint(35, 47)
    cutoff = rng.randint(25, 32)
    if scenario == "recall":
        add(project, field, start, correct=True)
    elif scenario == "correction":
        add(project, field, start)
        add(project, field, rng.choice((start, change, change)), correct=True, note="Correction. ")
    elif scenario == "revoke":
        add(project, field, start)
        add(project, field, change, correct=True, clear=True)
    elif scenario == "historical":
        add(project, field, start)
        add(project, field, rng.randint(16, cutoff), correct=True)
        add(project, field, change)
    elif scenario == "multi_fact":
        add(project, field, start)
        add(project, "venue", rng.randint(15, 30), correct=True)
        add(project, field, change, correct=True)
    elif scenario == "temporary":
        add(project, "residence", start)
        add(project, "residence", 23, correct=field == "residence")
        add(project, "visit", change, correct=field == "visit")
    elif scenario == "source_conflict":
        add(project, field, start, correct=True)
        add(project, field, change, source="Guest")
    elif scenario == "duplicate":
        original = add(project, field, start, correct=True)
        add(project, field, change, repeat=original, note="Just repeating this. ")
    elif scenario == "ambiguous":
        add(project, field, start)
    elif scenario == "in_context":
        add(project, field, start)
        add(project, field, 60, correct=True, dest=inline)
    elif scenario == "out_of_order":
        add(project, field, start)
        add(project, field, change, correct=True)
        add(project, field, 21, dest=delayed, note="A delayed note. ")
    # Unknown deliberately has no write for the requested attribute.
    unavailable = set(asked) if scenario != "temporary" else {"residence", "visit"}
    required = [(p, k) for p in neighbors[:2] for k in asked]
    required += [(project, key) for key in _VALUES if key not in unavailable]
    candidates = [(p, key) for p in neighbors for key in _VALUES if (p, key) not in required]
    n = min(rng.randint(12, 24), len(required) + len(rows) + len(delayed) + len(candidates))
    extras = rng.sample(candidates, n - len(required) - len(rows) - len(delayed))
    for name, key in required + extras:
        add(name, key, rng.randint(1, 57), source=rng.choice(("User", "User", "Guest")))
    ordered = sorted(rows, key=lambda t: t[0]) + delayed
    for pos, (_, item) in enumerate(ordered + inline, 1):
        item["id"] = f"e{pos:03d}"
    question = _CUES["multi" if len(asked) > 1 else field][slot]
    if scenario != "ambiguous":
        question += f" for project {project}"
    if scenario == "historical":
        question = f"As of day {cutoff}, " + question[0].lower() + question[1:]
    question += "?"
    clarify = scenario == "ambiguous"
    answer = (
        "CLARIFY" if clarify else " | ".join(answers[k][0] if k in answers else "UNKNOWN" for k in asked)
    )
    return {
        "id": f"{split}-{rng.getrandbits(64):016x}",
        "scenario": scenario,
        "history": [item for _, item in ordered],
        "context": [item for _, item in inline],
        "question": question,
        "gold": {
            "answer": answer,
            "evidence": [answers[k][1]["id"] for k in asked if k in answers],
            "clarify": clarify,
        },
    }


def generate(split: str, n: int, seed: int = 42) -> list[dict]:
    """Return n examples, balanced to within one episode per scenario."""
    if split not in _SPLITS:
        raise ValueError("split must be train, dev or test")
    if type(n) is not int or n < 0 or type(seed) is not int:
        raise ValueError("n must be a nonnegative integer and seed an integer")
    rng = random.Random(f"mr-order/{split}/{seed}")
    names = list(SCENARIOS)
    episodes = []
    for cycle in range((n + len(names) - 1) // len(names)):
        rng.shuffle(names)
        episodes.extend(_episode(split, seed, cycle, s) for s in names[: n - len(episodes)])
    return episodes
