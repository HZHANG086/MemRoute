"""Download the pinned MobileBERT NLI model and verify all assets."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

if __package__:
    from .fetch_models import fetch
else:
    from fetch_models import fetch


MODEL = "Xenova/mobilebert-uncased-mnli"
REVISION = "8b0ea66ab7b190bba77418ba03b67d69cfc9a1ee"
FILES = {
    "onnx/model_quantized.onnx": "1dc36bc1f41b1d1da9e8f28f69f8dc6fa316410b2cde057756ddfb7083a48021",
    "tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    "config.json": "93b1698798a8ff921b49c40d3afa7584342b94b06fde7851d342134eadaf61c7",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/nli"))
    path = parser.parse_args().cache_dir
    url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}"
    jobs = [(path / Path(file).name, f"{url}/{file}", sha) for file, sha in FILES.items()]
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(fetch, jobs))


if __name__ == "__main__":
    main()
