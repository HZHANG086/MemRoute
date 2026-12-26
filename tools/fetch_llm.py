"""Fetch tokenizer/config data and SafeTensors, pinned to a model revision."""

import argparse
import concurrent.futures
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

MODELS = {
    "Qwen3-0.6B-4bit": "73e3e38d981303bc594367cd910ea6eb48349da8",
    "Qwen3-4B-4bit": "4dcb3d101c2a062e5c1d4bb173588c54ea6c4d25",
}
FILES = [
    "model.safetensors",
    "config.json",
    "model.safetensors.index.json",
    "tokenizer.json",
    "special_tokens_map.json",
    "tokenizer_config.json",
    "merges.txt",
    "added_tokens.json",
    "vocab.json",
]
CURL = [
    "curl",
    "--proto",
    "=https",
    "--proto-redir",
    "=https",
    "-fsSL",
    "--retry",
    "3",
    "--retry-all-errors",
    "--connect-timeout",
    "25",
    "--max-time",
    "1200",
]


def ranged(url, size, tmp):
    """Bounded resumable chunks for servers that cut off long transfers."""
    width = 24 * 1024 * 1024

    def chunk(start):
        last = min(start + width, size) - 1
        p = tmp.with_suffix(".chunk-" + str(start))
        for _ in range(3):
            if p.is_file() and p.stat().st_size == last - start + 1:
                return p
            result = subprocess.run(
                CURL + ["--range", f"{start}-{last}", "--max-filesize", str(width), url, "-o", str(p)]
            )
            if result.returncode == 0 and p.stat().st_size == last - start + 1:
                print("Received", start, last, flush=True)
                return p
        raise ValueError("Range download failed")

    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        chunks = list(pool.map(chunk, range(0, size, width)))
    with tmp.open("wb") as output:
        for piece in chunks:
            with piece.open("rb") as src:
                shutil.copyfileobj(src, output)
    for piece in chunks:
        piece.unlink()


def fetch(name):
    path = Path(".cache/llms") / name
    path.mkdir(parents=True, exist_ok=True)
    repo = f"mlx-community/{name}"
    commit = MODELS[name]
    details = json.loads(
        subprocess.check_output(CURL + [f"https://huggingface.co/api/models/{repo}/tree/{commit}"])
    )
    items = {x["path"]: x for x in details}

    def download(file):
        final = path / file
        info = items[file]
        tmp = final.with_suffix(final.suffix + ".part")

        def valid(p):
            if not p.is_file() or p.stat().st_size != info["size"]:
                return False
            if "lfs" in info:
                with p.open("rb") as src:
                    return hashlib.file_digest(src, "sha256").hexdigest() == info["lfs"]["oid"]
            return (
                hashlib.sha1(f"blob {info['size']}\0".encode() + p.read_bytes()).hexdigest()
                == info["oid"]
            )

        if valid(final):
            return
        if info["size"] > 100_000_000:
            for rev in (commit, "main"):
                # Never resume chunks from a different revision.
                part = tmp.with_name(tmp.name + "-" + rev + ".download")
                try:
                    ranged(f"https://huggingface.co/{repo}/resolve/{rev}/{file}", info["size"], part)
                except ValueError:
                    continue
                if valid(part):
                    part.replace(final)
                    return
                part.unlink()
            raise ValueError(f"Unable to validate {file} at {commit}")
        for rev in [commit, "main"]:
            try:
                subprocess.run(
                    CURL + [f"https://huggingface.co/{repo}/resolve/{rev}/{file}", "-o", str(tmp)],
                    check=True,
                )
                if valid(tmp):
                    tmp.replace(final)
                    print(name, file, info["size"], flush=True)
                    return
            except subprocess.CalledProcessError:
                continue
        raise ValueError(f"Unable to validate {file}")

    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        list(pool.map(download, FILES))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=MODELS)
    fetch(parser.parse_args().name)
