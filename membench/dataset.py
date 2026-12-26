"""Synthetic event streams for a fictional team coordinating project workshops.

An event represents the output of a structured memory write. Its day is the
effective date, while its position in the stream is its arrival order. The
question and events are generated before computing any reference answers.
"""

import random


SCENARIOS = (
    "recall", "update", "revoke", "unknown", "temporal", "multi_fact",
    "out_of_order", "in_context",
)

_PREFIXES = ("Cobalt", "Amber", "Indigo", "Ivory", "Silver", "Copper", "Jade", "Coral")
_SUFFIXES = ("Ridge", "Reach", "Bay", "Park", "Lake", "Bridge", "Peak", "Point", "Falls")

# Event phrasings need not contain the same keyword as the question.
_LABELS = {
    "owner": ("owner", "team lead", "project coordinator"),
    "venue": ("venue", "meeting location", "workshop room"),
    "start_time": ("start time", "kickoff time", "opening time"),
    "channel": ("channel", "group chat", "discussion channel"),
    "budget": ("budget", "spending cap", "funding limit"),
    "deadline": ("deadline", "due date", "submission cutoff"),
}
_VALUES = {
    "owner": ("Nora", "Milo", "Imani", "Ravi", "Lena", "Kai", "Dana", "Elio", "Sana", "Felix"),
    "venue": tuple(name + " Hall" for name in (
        "Pear", "Alder", "Juniper", "Birch", "Oak", "Ash", "Willow", "Maple", "Beech", "Pine"
    )),
    "start_time": tuple(f"{hour:02d}:{minute}" for hour in range(8, 18) for minute in ("00", "30")),
    "channel": tuple(f"#team-{n}" for n in range(10, 90)),
    "budget": tuple(f"USD {n}" for n in range(600, 3200, 100)),
    "deadline": tuple(f"day {n}" for n in range(64, 96)),
}
_FIELDS = tuple(_LABELS)


def _event(rng, project, field, day, value):
    label = rng.choice(_LABELS[field])
    if value is None:
        text = rng.choice((
            f"Please clear the {label} for {project}.",
            f"{project} no longer has a confirmed {label}.",
            f"We've withdrawn the {label} for {project}. Leave it open for now.",
        ))
    else:
        text = rng.choice((
            f"The {label} for {project} is {value}.",
            f"For {project}, put {value} down as the {label}.",
            f"Use {value} as the {label} for {project}.",
            f"We've confirmed {value} as the {project} {label}.",
        ))
    return {
        "day": day, "project": project, "field": field,
        "op": "clear" if value is None else "set", "value": value, "text": text,
    }


def _query(rng, project, fields, as_of):
    labels = " and ".join(rng.choice(_LABELS[field]) for field in fields)
    if as_of is not None:
        text = f"As of day {as_of}, what was the {labels} for {project}?"
    else:
        text = rng.choice((
            f"Can you confirm the {labels} for {project}?",
            f"What do we have on file for the {project} {labels}?",
            f"For {project}, please check the current {labels}.",
        ))
    return {"project": project, "fields": fields, "as_of": as_of, "text": text}


def _reference(events: list[dict], query: dict) -> dict:
    """Take the latest eligible write per key, including explicit removals."""
    cutoff = query["as_of"]
    result = {}
    for field in query["fields"]:
        candidates = (
            (event["day"], pos, event)
            for pos, event in enumerate(events)
            if event["project"] == query["project"] and event["field"] == field
            and (cutoff is None or event["day"] <= cutoff)
        )
        winner = max(candidates, default=(None, None, None))[2]
        result[field] = {
            "value": winner["value"] if winner else None,
            "evidence": winner["id"] if winner else None,
        }
    return result


def _episode(rng: random.Random, scenario: str) -> dict:
    episode_id = f"ep-{rng.getrandbits(64):016x}"
    a, b, c, d = rng.sample(_PREFIXES, 4)
    x, y, z = rng.sample(_SUFFIXES, 3)
    project = f"{a} {x}"
    # Two near matches share part of the name. Each project has its own facts.
    neighbors = [f"{a} {y}", f"{b} {x}", f"{c} {z}", f"{d} {y}", f"{b} {z}"]
    fields = rng.sample(_FIELDS, 2 if scenario == "multi_fact" else 1)
    as_of = rng.randint(32, 38) if scenario == "temporal" else None
    query = _query(rng, project, fields, as_of)
    # No accidental correct guess by copying another project's same-field value.
    values = {key: list(pool) for key, pool in _VALUES.items()}
    for pool in values.values():
        rng.shuffle(pool)

    def write(name, key, day):
        return _event(rng, name, key, day, values[key].pop())

    history, context, delayed = [], [], []
    field = fields[0]
    initial = rng.randint(3, 15)
    current = rng.randint(40, 53)
    if scenario != "unknown":
        history.append(write(project, field, initial))
    if scenario == "update":
        # Some changes take effect on the same day. Arrival breaks ties.
        history.append(write(project, field, rng.choice((initial, current, current))))
    elif scenario == "revoke":
        history.append(_event(rng, project, field, current, None))
    elif scenario == "temporal":
        # The historical answer is neither the first nor the latest entry.
        history.append(write(project, field, rng.randint(20, as_of)))
        history.append(write(project, field, current))
    elif scenario == "multi_fact":
        history.append(write(project, fields[1], rng.randint(16, 28)))
        history.append(write(project, field, current))
    elif scenario == "out_of_order":
        history.append(write(project, field, current))
        delayed.append(write(project, field, rng.randint(19, 30)))
    elif scenario == "in_context":
        context.append(write(project, field, rng.randint(59, 62)))

    # Distractors cannot overwrite a queried key, even in the unknown condition.
    # Always include near-name collisions and other fields on the target project.
    other_fields = [key for key in _FIELDS if key not in fields]
    required = [(name, key) for name in neighbors[:2] for key in fields]
    required += [(project, key) for key in rng.sample(other_fields, 2)]
    extras = [
        (name, key) for name in [project] + neighbors for key in _FIELDS
        if (name != project or key not in fields) and (name, key) not in required
    ]
    n = min(rng.randint(14, 36), len(history) + len(delayed) + len(required) + len(extras))
    pairs = required + rng.sample(extras, n - len(history) - len(delayed) - len(required))
    for name, key in pairs:
        history.append(write(name, key, rng.randint(1, 58)))
    history.sort(key=lambda event: event["day"])  # Stable for same-day changes.
    history.extend(delayed)
    events = history + context
    for pos, event in enumerate(events, 1):
        event["id"] = f"e{pos:03d}"

    return {
        "id": episode_id, "scenario": scenario, "history": history, "context": context,
        "query": query, "gold": _reference(events, query),
    }


def generate(seed: int = 42, per_scenario: int = 24) -> list[dict]:
    """Return a balanced, shuffled corpus with locally seeded random streams.

    Each (seed, scenario, index) has a dedicated stream. Increasing per_scenario
    retains the original episodes and their IDs, so use distinct seeds for
    disjoint experiments. All splits share the same templates and vocabulary.
    """
    if type(seed) is not int or type(per_scenario) is not int:
        raise TypeError("seed and per_scenario must be integers")
    if per_scenario < 1:
        raise ValueError("per_scenario must be positive")
    episodes = [
        _episode(random.Random(f"membench-v1/{seed}/{scenario}/{index}"), scenario)
        for scenario in SCENARIOS for index in range(per_scenario)
    ]
    random.Random(f"membench-v1/{seed}/order").shuffle(episodes)
    return episodes
