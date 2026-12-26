"""Resolve public MLX safetensors and tokenizers at fixed revisions."""
import argparse

from tools import fetch_llm

REVISIONS = {
    "SmolLM2-135M-Instruct-8bit": "0f0d9b8218915bc34d401e1a340b8c049d300d5e",
    "SmolLM2-360M-Instruct-6bit": "642affd1f9e387d1b56c745894afc83795aebe1d",
    "Qwen2.5-0.5B-Instruct-4bit": "a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3",
    "Qwen3-0.6B-4bit": fetch_llm.MODELS["Qwen3-0.6B-4bit"],
    "Qwen2.5-1.5B-Instruct-4bit": "8b403126fc14f14cfc99bb4cfa72ecbc129ea677",
}


def fetch(name):
    # Reuse v1's bounded downloads and verification against the pinned tree.
    original = fetch_llm.FILES, fetch_llm.MODELS
    try:
        if name.startswith("SmolLM2"):
            fetch_llm.FILES = [f for f in original[0] if f != "added_tokens.json"]
        fetch_llm.MODELS = {name: REVISIONS[name]}
        fetch_llm.fetch(name)
    finally:
        fetch_llm.FILES, fetch_llm.MODELS = original


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", choices=REVISIONS)
    opts = parser.parse_args()
    for checkpoint in [opts.name] if opts.name else REVISIONS:
        fetch(checkpoint)
