"""Run MemRoute or rebuild an offline report from recorded experiments."""

import argparse
import hashlib
import json
from pathlib import Path

from .experiment import run
from .report import render


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def report(reference, destination, studies=None):
    summary = read(reference / "summary.json")
    trace_bytes = (reference / "traces.jsonl").read_bytes()
    rows = [json.loads(line) for line in trace_bytes.splitlines()]
    models, public = [], None
    if studies:
        if (reference / "timing.json").is_file():
            summary["timing"] = read(reference / "timing.json")
        if (studies / "public" / "adapters.json").is_file():
            summary["adapters"] = read(studies / "public" / "adapters.json")
        if (studies / "public" / "route.json").is_file():
            summary["public_route"] = read(studies / "public" / "route.json")
        matched_path = studies / "stress" / "matched.json"
        if matched_path.is_file():
            match = read(matched_path)
            if (
                match["traces_sha256"] != hashlib.sha256(trace_bytes).hexdigest()
                or match["policy_sha256"]
                != hashlib.sha256(matched_path.with_name("query_only.json").read_bytes()).hexdigest()
            ):
                raise ValueError("The matched study belongs to a different policy or trace set.")
            summary["matched"] = match
        public_path = studies / "public" / "summary.json"
        if public_path.is_file():
            public = read(public_path)
        for label in ["stress", "nli"]:
            path = studies / label / "summary.json"
            if path.is_file():
                summary[label] = read(path)
        for path in sorted((studies / "llm").glob("*/summary.json")):
            data = read(path)
            if data["traces_sha256"] != hashlib.sha256(trace_bytes).hexdigest():
                raise ValueError(
                    f"{path} used different traces. Keep study results with their original run."
                )
            judge = path.with_name("judge.json")
            result = read(judge) if judge.is_file() else None
            first_line = None
            if result and "completions" in result and path.with_name("pairs.json").is_file():
                from .judge_replay import audit

                first_line = audit(path.parent)
            if result:
                result = {k: v for k, v in result.items() if not isinstance(v, (str, dict, list))}
            from .diagnostics import analyze

            diag = analyze(path.parent) if (path.parent / "predictions.jsonl").is_file() else None
            expected = summary.get("matched", {}).get("models", {}).get(data["model"])
            if (
                expected
                and expected["predictions_sha256"]
                != hashlib.sha256(path.with_name("predictions.jsonl").read_bytes()).hexdigest()
            ):
                raise ValueError("Reader predictions changed. Re-run memroute.matched.")
            models.append(
                dict(
                    name=data["model"],
                    methods=data["methods"],
                    judge=result,
                    diagnostics=diag,
                    first_line=first_line,
                )
            )
    destination.parent.mkdir(exist_ok=True, parents=True)
    destination.write_text(render(summary, rows, public, models), encoding="utf-8")
    print("Saved", destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("run", help="Train, select, and compare all available strategies")
    train.add_argument("--mode", choices=("lexical", "neural"), default="neural")
    train.add_argument("--tokenizer", choices=("regex_proxy", "cl100k_base"), default="cl100k_base")
    train.add_argument("--train", type=int, default=360)
    train.add_argument("--dev", type=int, default=96)
    train.add_argument("--test", type=int, default=180)
    train.add_argument("--repeats", type=int, default=3)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--out", type=Path, default=Path("runs/latest"))
    rebuild = sub.add_parser("report", help="Build a combined dashboard using recorded artifacts")
    rebuild.add_argument("--root", type=Path, default=Path("results"))
    rebuild.add_argument("--out", type=Path, default=Path("runs/report.html"))
    args = parser.parse_args()
    try:
        if args.command == "report":
            report(args.root / "reference", args.out, args.root)
            return
        out = args.out
        if out.resolve() == Path("results/reference").resolve():
            parser.error("Choose a fresh output directory to preserve matched model traces.")
        del args.command
        stats, _ = run(**vars(args))
        print("Method         Task success   Tokens   Warm p95 (ms)")
        for name, v in stats["overall"].items():
            print(f"{name:16}{v['task_success']:>10.1%}{v['avg_tokens']:>10.1f}{v['p95_ms']:>14.4f}")
        report(out, out / "report.html")
    except (ValueError, OSError, ImportError, RuntimeError) as err:
        parser.error(str(err))


if __name__ == "__main__":
    main()
