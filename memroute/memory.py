"""A transparent English grammar and event-sourced state for the synthetic tasks."""

import re
from functools import lru_cache

_PROJECT = re.compile(r"\bproject\s+([\w'-]+\s+[\w'-]+)", re.I)
_DAY = re.compile(r"\bDay\s+(\d+)\b", re.I)
_CUTOFF = re.compile(r"\bas of day\s+(\d+)\b", re.I)
_GUEST = re.compile(r"\bGuest\s*:", re.I)
_CLEAR = re.compile(
    r"(?:the (owner|venue) has been withdrawn|remove the (owner|venue)\b|"
    r"no longer have a confirmed (owner|venue)\b)",
    re.I,
)
# Project scope and the event timestamp are parsed from the utterance itself.
_PATTERNS = {
    "owner": (r"owner is ([\w'-]+)", r"put ([\w'-]+) in charge", r"([\w'-]+) now leads the team"),
    "venue": (r"(?:venue is|meet at|take place in) ([\w' -]+)",),
    "residence": (r"(?:moved to|live in|permanent home is in) ([\w' -]+)",),
    "visit": (r"(?:visiting|business trip to|temporarily staying in) ([\w' -]+?)(?: for |[.!?]|$)",),
}
_RULES = [(key, re.compile(pattern, re.I)) for key, forms in _PATTERNS.items() for pattern in forms]
_INTENT = {
    "owner": re.compile(r"\b(owner|in charge|leads the team)\b", re.I),
    "venue": re.compile(r"\b(venue|meet|workshop)\b", re.I),
    "residence": re.compile(r"\b(live|home city|residence)\b", re.I),
    "visit": re.compile(r"\b(visiting|business trip|temporarily staying)\b", re.I),
}


def _project(text):
    name = _PROJECT.search(text)
    return name.group(1).casefold() if name else ""


@lru_cache(maxsize=16384)
def _parse(text):
    stamp = _DAY.search(text)
    day = int(stamp.group(1)) if stamp else 0
    authority = 0 if _GUEST.search(text) else 1
    project = _project(text)
    removed = _CLEAR.search(text)
    if removed:
        field = next(x for x in removed.groups() if x).casefold()
        return project, field, None, authority, day
    for key, pattern in _RULES:
        match = pattern.search(text)
        if match:
            return project, key, match.group(1).strip(), authority, day
    return None


def _ask(question):
    project = _project(question)
    fields = [key for key, rx in _INTENT.items() if rx.search(question)]
    cutoff = _CUTOFF.search(question)
    ambiguous = not project and any(f in ("owner", "venue") for f in fields)
    return project, fields, int(cutoff.group(1)) if cutoff else None, ambiguous


def consolidate(history: list[dict], question: str) -> tuple[list[dict], list[dict]]:
    """Replay a complete archive up to the requested day. Keep all project scopes."""
    cutoff = _ask(question)[2]
    winners, keep, log = {}, set(), []
    for pos, item in enumerate(history):
        parsed = _parse(item["text"])
        if parsed is None:
            # A record outside our grammar may still help a downstream reader.
            keep.add(pos)
            log.append({"id": item["id"], "op": "NOOP", "reason": "unparsed_kept"})
            continue
        project, field, value, trust, day = parsed
        key = (project, field)
        prior = winners.get(key)
        op = "NOOP"
        if cutoff is not None and day > cutoff:
            reason = "after_cutoff"
        elif prior and trust < prior[0]:
            reason = "lower_authority"
        elif prior and trust == prior[0] and day < prior[1]:
            reason = "older_effective_day"
        elif prior and trust == prior[0] and value == prior[2]:
            # Advance the watermark, retaining the original supporting citation.
            reason = "duplicate"
            winners[key] = (trust, day, value, prior[3])
        else:
            op = "DELETE" if value is None else ("UPDATE" if prior else "ADD")
            reason = "withdrawn" if value is None else ("supersedes" if prior else "new")
            winners[key] = (trust, day, value, pos)
        log.append({"id": item["id"], "op": op, "reason": reason})
    keep.update(row[3] for row in winners.values())
    return [item for pos, item in enumerate(history) if pos in keep], log


def read(question: str, visible: list[dict]) -> dict:
    """Resolve only the records delivered to the reader, in arrival order."""
    project, fields, _, ambiguous = _ask(question)
    if ambiguous:
        return {"answer": "CLARIFY", "evidence": [], "clarify": True}
    active, _ = consolidate(visible, question)
    result = {}
    for item in active:
        parsed = _parse(item["text"])
        if parsed and parsed[0] == project and parsed[1] in fields:
            result[parsed[1]] = (parsed[2] or "UNKNOWN", item["id"])
    values = [result[k][0] if k in result else "UNKNOWN" for k in fields]
    answer = " | ".join(values) if result else "UNKNOWN"
    return {
        "answer": answer,
        "evidence": [result[k][1] for k in fields if k in result],
        "clarify": False,
    }


def features(question: str, context: list[dict]) -> dict[str, float]:
    """Query-time signals only. Never inspect history, labels or the scenario name."""
    project, fields, cutoff, ambiguous = _ask(question)
    covered = set()
    for item in context:
        parsed = _parse(item["text"])
        if parsed and parsed[0] == project and (cutoff is None or parsed[4] <= cutoff):
            covered.add(parsed[1])
    return {
        "ambiguous": float(ambiguous),
        "historical": float(cutoff is not None),
        "field_count": float(len(fields)),
        "inline_coverage": len(covered.intersection(fields)) / max(1, len(fields)),
        "question_words": float(len(question.split())),
        "correction_cue": float(bool(re.search(r"\b(corrected|updated|revised)\b", question, re.I))),
        **{f"asks_{key}": float(key in fields) for key in _INTENT},
    }
