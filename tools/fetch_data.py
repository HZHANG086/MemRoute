"""Download version-checked benchmark inputs into an ignored local directory."""

import argparse
import hashlib
import subprocess
from pathlib import Path

SOURCES = {
    "locomo": (
        "locomo10.json",
        "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json",
        "79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4",
    ),
    "longmemeval": (
        "longmemeval_s_cleaned.json",
        "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json",
        "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442",
    ),
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(name, destination):
    filename, url, expected = SOURCES[name]
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / filename
    if not target.exists():
        partial = target.with_suffix(".json.part")
        subprocess.run(
            [
                "curl",
                "--proto",
                "=https",
                "--proto-redir",
                "=https",
                "-fsSL",
                "--retry",
                "3",
                "--retry-delay",
                "2",
                "--connect-timeout",
                "30",
                "--max-time",
                "900",
                "-C",
                "-",
                "-o",
                str(partial),
                url,
            ],
            check=True,
        )
        if digest(partial) != expected:
            raise ValueError(f"Unexpected {name} file. Review the upstream data version and {partial}.")
        partial.replace(target)
    if digest(target) != expected:
        raise ValueError(f"Checksum mismatch. Review the existing file {target}.")
    print(f"{name}  {expected}  {target}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=(*SOURCES, "both"), default="both")
    parser.add_argument("--data-dir", type=Path, default=Path(".cache/data"))
    args = parser.parse_args()
    for key in SOURCES if args.dataset == "both" else [args.dataset]:
        fetch(key, args.data_dir)
