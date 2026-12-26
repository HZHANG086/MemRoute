#!/bin/sh
# Run from a Python 3.12 environment with requirements.txt and the search weights.
set -eu
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-python3}"
OUT="${1:-runs/reproduction}"
"$PYTHON" -m unittest discover -q
"$PYTHON" -m memroute run --out "$OUT/reference"
"$PYTHON" -m memroute.stress --reference "$OUT/reference" --out "$OUT/stress"
"$PYTHON" -m memroute.timing --reference "$OUT/reference" --out "$OUT/reference/timing.json"
"$PYTHON" -m memroute report --root "$OUT" --out "$OUT/report.html"
"$PYTHON" - "$OUT" <<'PY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1])
def rows(folder):
    data={}
    with (folder/"reference/traces.jsonl").open() as stream:
        for line in stream:
            r=json.loads(line)
            data[r["id"],r["strategy"]]=(r["prediction"],r["ranked_ids"],r["action"],r["success"])
    return data
current=rows(root)
saved=rows(Path("results"))
if set(current)!=set(saved):
    raise SystemExit("Episode or policy set differs")
diff=sum(current[k]!=saved[k] for k in current)
print(f"Replayed {len(current)} traces. Changed prediction, policy or ranking in {diff}.")
if diff:
    print("Compare scores and check ONNX batch, cache and environment differences.")
PY
