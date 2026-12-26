"""Audit strict vs first-line label parsing using archived model replies only."""

import argparse
import json
from pathlib import Path

from .judge import run_judge


def replay(pairs, saved):
    raw = [item["raw"] for item in saved["completions"]]
    if len(raw) != 2 * len(pairs):
        raise ValueError("Expected exactly two recorded completions per pair")

    def score(replies):
        it = iter(replies)
        return run_judge(pairs, lambda _: next(it), rubric=saved["rubric"])

    strict = score(raw)
    if any(saved[k] != value for k, value in strict.items()):
        raise ValueError("Strict replay does not match the recorded cards, labels or metrics")
    # Do not search prose for a label, and never replace the strict outcome.
    alternate = score(text.strip().partition("\n")[0] for text in raw)
    return {
        key: value
        for key, value in alternate.items()
        if isinstance(value, (float, int)) or value is None
    }


def audit(folder):
    def read(name):
        return json.loads((folder / name).read_text(encoding="utf-8"))

    return replay(read("pairs.json"), read("judge.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    print(json.dumps({"first_line_only": audit(args.folder)}, indent=2))
