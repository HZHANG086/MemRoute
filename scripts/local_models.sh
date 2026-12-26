#!/bin/sh
# Requires a separate MLX environment on Apple silicon. No remote inference.
set -eu
cd "$(dirname "$0")/.."
MLX="${MLX:-.mlx/bin/python}"
OUT="${1:-runs/llm}"
TRACES="${TRACES:-results/reference/traces.jsonl}"
for tag in qwen06 qwen4; do
    if [ "$tag" = qwen06 ]; then name=Qwen3-0.6B-4bit; else name=Qwen3-4B-4bit; fi
    "$MLX" -m memroute.lab --model ".cache/llms/$name" --out "$OUT/$tag" \
        --traces "$TRACES" --strategies bm25 hybrid adaptive router full --per-scenario 3 --judge-pairs 24
    "$MLX" -m memroute.diagnostics "$OUT/$tag"
done
