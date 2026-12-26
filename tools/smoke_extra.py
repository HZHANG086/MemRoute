"""Exercise optional real-data adapters locally. This produces no quality scores."""

import argparse
import hashlib
import json
import subprocess
import tarfile
import tempfile
from itertools import islice
from pathlib import Path

from memroute.public_eval import external_prompts
from memroute.search import bm25

ARCHIVES = {
    "mab.parquet": (
        "https://huggingface.co/datasets/ai-hyz/MemoryAgentBench/resolve/main/data/"
        "Conflict_Resolution-00000-of-00001.parquet",
        "24d5c3f09ce0ce15625cb9f8a98f44f0d864ca6c94d7b4ad04eb697ca3a5ff45",
    ),
    "msc.tar.gz": (
        "https://dl.fbaipublicfiles.com/parlai/msc/msc_v0.1.tar.gz",
        "e640e37cf4317cd09fc02a4cd57ef130a185f23635f4003b0cee341ffcb45e60",
    ),
}
MEMBER = "msc/msc_dialogue/session_5/test.txt"


def archive(cache, filename):
    url, expected = ARCHIVES[filename]
    target = cache / filename
    path = target if target.exists() else target.with_suffix(".part")
    if path != target:
        subprocess.run(
            [
                "curl",
                "--proto",
                "=https",
                "--proto-redir",
                "=https",
                "--retry",
                "2",
                "-fsSL",
                "--max-time",
                "300",
                "-o",
                str(path),
                url,
            ],
            check=True,
        )
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"Checksum mismatch for {filename}")
    if path != target:
        path.replace(target)
    return target


def mab_source(path):
    import duckdb

    with duckdb.connect() as conn:
        for context, questions, answers in conn.execute(
            "SELECT context, questions, answers FROM read_parquet(?)", [str(path)]
        ).fetchall():
            yield {"context": context, "questions": questions, "answers": answers}


def msc_source(path, count=12):
    with tarfile.open(path) as f:
        info = f.getmember(MEMBER)
        if not info.isfile():
            raise ValueError("Unexpected archive member type")
        with f.extractfile(info) as stream:
            for line in islice(stream, count):
                yield json.loads(line)


def diagnose(records, dataset, workdir):
    """Reparse each source record and run a BM25 shape check on its first query."""
    lengths, probes = [], 0
    path = Path(workdir) / "row.jsonl"
    for row in records:
        path.write_text(json.dumps(row) + "\n", encoding="utf-8")
        seen = 0
        for i, item in enumerate(external_prompts(path, dataset)):
            history, question, target = item["history"], item["question"], item["target"]
            if not history or not question.strip() or not target:
                raise ValueError("Expected history, question and reference")
            if dataset == "msc":
                prior = sum(len(session["dialog"]) for session in row["previous_dialogs"])
                if (
                    len(history) != prior + 2 * i
                    or target != row["dialog"][2 * i + 1]["text"]
                    or question != row["dialog"][2 * i]["text"]
                ):
                    raise ValueError("Next-response boundary mismatch")
            elif target != row["answers"][i] or question != row["questions"][i]:
                raise ValueError("QA alignment mismatch")
            if i == 0:
                hits = [idx for idx, _ in bm25(question, history)[:3]]
                if len(set(hits)) != min(3, len(history)) or any(
                    not 0 <= j < len(history) for j in hits
                ):
                    raise ValueError("Invalid candidate list")
                probes += 1
            lengths.append(len(history))
            seen += 1
        expected = len(row["questions"]) if dataset == "memoryagentbench" else len(row["dialog"]) // 2
        if not seen or seen != expected:
            raise ValueError("Unexpected prompt count")
    if not lengths:
        raise ValueError("No prompts found")
    return {
        "source_rows": probes,
        "prompts_checked": len(lengths),
        "history_unit": "120-word chunks" if dataset == "memoryagentbench" else "dialogue turns",
        "min_history_items": min(lengths),
        "max_history_items": max(lengths),
        "bm25_candidate_list_checks": probes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(".cache/extras"))
    parser.add_argument("--out", type=Path, default=Path("runs/public/adapters.json"))
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    checks = {
        "scope": "Adapter input alignment and BM25 candidate-list smoke checks only",
        "evidence_metrics": None,
    }
    with tempfile.TemporaryDirectory(dir=args.cache) as workdir:
        for key, filename, load, split in (
            ("memoryagentbench", "mab.parquet", mab_source, "Conflict_Resolution (all rows)"),
            ("msc", "msc.tar.gz", msc_source, "session_5/test (first 12 dialogues)"),
        ):
            result = diagnose(load(archive(args.cache, filename)), key, workdir)
            checks[key] = dict(result, split=split, input_sha256=ARCHIVES[filename][1])
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
