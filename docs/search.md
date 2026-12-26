# Retrieval implementation

The text search engine accepts a query, an ordered list of text strings, a method and a positive retrieval depth. Each result is a pair containing the zero-based position of a document and a score. Scores are comparable within a method and query. Ties favor earlier positions.

## Getting started

The lexical path uses only the standard library. Neural search requires NumPy, ONNX Runtime, tokenizers and FAISS CPU. With these packages installed, run from the repository root

~~~sh
python tools/fetch_models.py
python -m unittest tests.test_search -v
~~~

The fetcher uses curl over HTTPS to download approximately 40 MB of pinned assets. It checks the SHA-256 of each file before moving it into the local cache. The inference path reads local ONNX graphs and tokenizer JSON and does not load Python code from model repositories. Downloaded weights and runtime caches stay outside version control.

~~~python
from memroute.search import Search

engine = Search(mode="neural")
question = "Where did the workshop move?"
texts = ["The lecture is in Denver.", "The workshop moved to Austin."]
engine.warm(texts)
for method in ("bm25", "dense", "hybrid", "rerank"):
    print(method, engine.rank(question, texts, method, k=2))
engine.close()
~~~

For sparse search alone, use `Search(mode="lexical")` and request `bm25`.

## Methods

| Method | Retrieval details |
|---|---|
| BM25 | Case-folded Unicode word tokens, one vote per distinct query term, k1 = 1.2, b = 0.75. The IDF is log(1 + (N − df + 0.5)/(df + 0.5)). Statistics use the supplied document list. |
| Dense | A 384-dimensional MiniLM bi-encoder produces attention-mask-weighted mean embeddings. L2 normalization turns exact FAISS IndexFlatIP inner products into cosine similarities. The index is rebuilt per candidate list. |
| Hybrid | Reciprocal rank fusion adds 1/(60 + rank) from each ranked list, with ranks starting at 1. Zero-overlap sparse matches cast no vote. |
| Rerank | A second MiniLM model jointly encodes the query and each of the top max(10, k) hybrid candidates, capped at the supplied list size. Ranking uses raw relevance logits. |

Both encoders use dynamically quantized ONNX graphs on CPU, two intra-op threads and one inter-op thread. The dense model truncates each input to 256 wordpieces. The cross-encoder uses a combined 256-wordpiece limit for the pair. A document beyond this limit may lose a relevant span. The name of the dense model describes its layer count. The reranker is a separate two-layer model.

## Pinned assets

- [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41) supplies dense embeddings.
- [cross-encoder/ms-marco-MiniLM-L2-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L2-v2/tree/1b5cd67b15209f24824c50370e0397743aa9b787) supplies pair relevance scores.

Both use the repository files `onnx/model_quint8_avx2.onnx` and `tokenizer.json`. ONNX Runtime executes these graphs on the host CPU. The [download manifest](../tools/fetch_models.py) pins each revision and all four SHA-256 digests.

## Caching and repeatability

`Search(cache_dir=Path(".cache/models"), persistent=True)` caches embeddings and pair logits in memory and in a SQLite database whose name includes a fingerprint of both model and tokenizer pairs. The database stores content digests and float arrays. Keep the cache private. `persistent=False` disables disk reads and writes for features, while retaining per-engine memory reuse. `warm(texts)` batches precomputation of dense embeddings and is a no-op in lexical mode.

For replication, use the same input order, split order, warm-up calls and software versions. A fresh directory can be initialized via `python tools/fetch_models.py --cache-dir .cache/fresh`. Point a new engine at that directory to run with an empty feature cache. Misses within each call are deduplicated, stably sorted by length and batched in groups of up to 32. Dynamic quantization depends on batch composition, so changing the call order, reusing a partially populated cache or changing the warm-up collection can change nearby rankings. A warm-cache retrieval timing includes score lookups and ranking overhead. It cannot estimate cold model inference latency.

The engine never receives labels or reference evidence. If an outer evaluation first filters a large archive, the neural methods can only rerank the supplied subset. Report the shortlist policy and count missed gold items against the original archive.
