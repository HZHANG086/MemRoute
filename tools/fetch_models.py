"""Download pinned, data-only ONNX graphs and tokenizer JSON for MemRoute."""

import argparse
import concurrent.futures
import hashlib
import subprocess
import tempfile
from pathlib import Path

ASSETS = {
    "dense": (
        "sentence-transformers/all-MiniLM-L6-v2",
        "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
        "b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21",
        "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
    ),
    "rerank": (
        "cross-encoder/ms-marco-MiniLM-L2-v2",
        "1b5cd67b15209f24824c50370e0397743aa9b787",
        "2c7f4c682cf9320acb3748c619b2e21d24ef460e2f96b98b0ab6b190c5eb2ca9",
        "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    ),
}


def fetch(task):
    path, url, expected = task
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == expected:
        print("Verified", path)
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
        tmp = Path(file.name)
    try:
        subprocess.run(
            [
                "curl",
                "--proto",
                "=https",
                "--proto-redir",
                "=https",
                "--retry",
                "3",
                "--retry-all-errors",
                "--max-time",
                "180",
                "--connect-timeout",
                "15",
                "-fsSL",
                "-o",
                str(tmp),
                url,
            ],
            check=True,
        )
        sha = hashlib.sha256(tmp.read_bytes()).hexdigest()
        if sha != expected:
            raise ValueError(f"SHA-256 mismatch for {path}")
        tmp.replace(path)
        print("Saved", path, sha)
    finally:
        tmp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/models"))
    root = parser.parse_args().cache_dir
    jobs = []
    for name, (repo, revision, model, tokenizer) in ASSETS.items():
        base = f"https://huggingface.co/{repo}/resolve/{revision}"
        jobs.append((root / name / "model.onnx", f"{base}/onnx/model_quint8_avx2.onnx", model))
        jobs.append((root / name / "tokenizer.json", f"{base}/tokenizer.json", tokenizer))
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch, jobs))


if __name__ == "__main__":
    main()
