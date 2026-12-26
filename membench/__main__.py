import argparse
from pathlib import Path
import sys

from .retrieval import POLICIES
from .runner import Config, run


def percent(number):
    return "n/a" if number is None else f"{100*number:.1f}%"


def main():
    parser = argparse.ArgumentParser(description="Benchmark time-aware memory on synthetic episodes.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--per-scenario", type=int, default=24, help="Episodes per scenario (8 scenarios)")
    parser.add_argument("--k", type=int, default=3, help="Max number of records to retrieve")
    parser.add_argument("--strategies", nargs="+", choices=POLICIES, default=list(POLICIES))
    parser.add_argument("--backend", choices=("python", "cpp"), default="python")
    parser.add_argument("--out", type=Path, default=Path("runs/latest"))
    parser.add_argument("--repeats", type=int, help="Latency repeats, default 3 offline and 1 for API")
    parser.add_argument("--tokenizer", choices=("regex_proxy","cl100k_base","api_usage"),
                        help="Default regex_proxy offline or api_usage for LLM runs")
    parser.add_argument("--model", help="Opt in to a Chat Completions model. May incur charges.")
    parser.add_argument("--base-url", help="Explicit API root including /v1. Optional MEMBENCH_API_KEY.")
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--max-requests", type=int, default=24, help="Safety cap for an opt-in model run")
    parser.add_argument("--study", action="store_true", help="Add the separate five-seed rules study")
    args = parser.parse_args()
    out = args.out
    del args.out
    args.strategies = tuple(args.strategies)
    if args.repeats is None:
        args.repeats = 1 if args.model else 3
    if not args.tokenizer:
        args.tokenizer = "api_usage" if args.model else "regex_proxy"
    cfg = Config(**vars(args))

    def progress(i, n):
        print(f"\rCompleted {i}/{n} episodes", end="\n" if i == n else "", file=sys.stderr, flush=True)

    try:
        if cfg.model:
            cfg.validate()
            from .dataset import SCENARIOS
            print(f"Opt-in LLM run: {len(SCENARIOS)*cfg.per_scenario*len(cfg.strategies)} requests", flush=True)
        summary = run(cfg, out, progress if cfg.model else None)
    except (ValueError, RuntimeError, OSError) as err:
        parser.error(str(err))
    print(f"Reader {cfg.model or 'rules'} | Tokens {cfg.tokenizer} | k={cfg.k} | backend {cfg.backend}")
    print("Strategy        Success   Recall    Facts   Halluc.    Tokens   P95 (ms)")
    for name, m in summary["overall"].items():
        rates = [percent(m[k]) for k in ("task_success","recall_at_k","factual_accuracy","hallucination_rate")]
        print(f"{name:<15}" + "".join(f"{r:>9}" for r in rates) +
              f"{m['avg_tokens']:>10.1f}{m['p95_ms']:>11.4f}")
    print("Report:", out / "report.html")


if __name__ == "__main__":
    main()
