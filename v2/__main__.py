"""Replay a local merchant decision."""
import argparse
import json

from . import __version__
from .merchant import POLICIES, SCENARIOS, replay


def display(run):
    outcome = "PASS" if run["success"] else "FAIL"
    state = run["after"]
    print(f"\n{run['policy']} / {outcome} / {run['status']}")
    for event in run["trace"]:
        sources = " ".join(event["evidence"])
        print(f"  {event['step']:>2}  {event['detail']}" + (f"  [{sources}]" if sources else ""))
    print(f"  Allocated ${state['budget']:,}  |  expected ${run['expected']['budget']:,}"
          f"  |  {run['reads']} records read")
    if run["violations"]:
        print("  Violations: " + ", ".join(run["violations"]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", action="version", version=f"MemRoute {__version__}")
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--scenario", choices=SCENARIOS, default="late")
    parser.add_argument("--policies", choices=POLICIES, nargs="+", default=["arrival", "adaptive"])
    parser.add_argument("--json", action="store_true", help="Emit full per-step evidence.")
    args = parser.parse_args(argv)
    if not 0 <= args.seed < 2**31:
        parser.error("seed out of range")
    results = [replay(args.seed, p, args.scenario) for p in args.policies]
    if args.json:
        print(json.dumps(results, indent=2))
    else:
        print(f"MemRoute {__version__}  |  day 30  |  {args.scenario}  |  seed {args.seed}")
        print("Synthetic campaign. Each policy starts from the same ledger.")
        for result in results:
            display(result)


if __name__ == "__main__":
    main()
