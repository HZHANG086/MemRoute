"""Sparse and neural retrieval over text only. No network calls at inference."""

import hashlib
import math
import re
import sqlite3
from collections import Counter
from pathlib import Path


def _terms(text):
    return re.findall(r"[^\W_]+", text.casefold())


def bm25(question, texts, k1=1.2, b=0.75):
    """Robertson/Sparck Jones IDF with positive smoothing, one vote per query term."""
    docs = [Counter(_terms(t)) for t in texts]
    n = len(docs)
    if not n:
        return []
    lengths = [sum(doc.values()) for doc in docs]
    avg = (sum(lengths) / n) or 1.0
    weights = {}
    for token in dict.fromkeys(_terms(question)):
        df = sum(token in doc for doc in docs)
        weights[token] = math.log1p((n - df + 0.5) / (df + 0.5))
    scores = []
    for i, (doc, length) in enumerate(zip(docs, lengths)):
        norm = k1 * (1.0 - b + b * length / avg)
        score = sum(
            idf * doc[t] * (k1 + 1.0) / (doc[t] + norm) for t, idf in weights.items() if t in doc
        )
        scores.append((i, float(score)))
    return sorted(scores, key=lambda x: (-x[1], x[0]))


def fuse(sparse, dense, offset=60):
    """Reciprocal rank fusion. Zero-overlap BM25 documents cast no vote."""
    scores = Counter()
    for ranking in ([(i, s) for i, s in sparse if s > 0], dense):
        for pos, (idx, _) in enumerate(ranking, 1):
            scores[idx] += 1 / (offset + pos)
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))


class _Encoder:
    """Load a data-only tokenizer and graph. Never execute third-party model code."""

    def __init__(self, path):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        if not all((path / p).is_file() for p in ("model.onnx", "tokenizer.json")):
            raise FileNotFoundError(f"Missing weights at {path}. Run python tools/fetch_models.py")
        self.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=256)
        self.tokenizer.enable_padding()
        settings = ort.SessionOptions()
        settings.intra_op_num_threads = 2
        settings.inter_op_num_threads = 1
        settings.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.graph = ort.InferenceSession(
            str(path / "model.onnx"), settings, providers=["CPUExecutionProvider"]
        )
        self.inputs = {arg.name for arg in self.graph.get_inputs()}
        self.output = self.graph.get_outputs()[0].name

    def run(self, batch):
        import numpy as np

        encoded = self.tokenizer.encode_batch(batch)
        data = {
            "input_ids": np.array([e.ids for e in encoded], dtype=np.int64),
            "attention_mask": np.array([e.attention_mask for e in encoded], dtype=np.int64),
            "token_type_ids": np.array([e.type_ids for e in encoded], dtype=np.int64),
        }
        raw = self.graph.run([self.output], {key: data[key] for key in self.inputs})[0]
        if raw.ndim == 2:
            return raw[:, 0].astype(np.float32)
        mask = data["attention_mask"].astype(np.float32)[:, :, None]
        vectors = (raw * mask).sum(1) / mask.sum(1)
        return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)


class Search:
    """One process-local engine, optionally sharing a SQLite cache across runs."""

    def __init__(self, mode="neural", cache_dir=Path(".cache/models"), persistent=True):
        if mode not in ("lexical", "neural"):
            raise ValueError("mode must be lexical or neural")
        self.mode = mode
        self._cache = {}
        self._db = None
        if mode == "neural":
            import faiss

            root = Path(cache_dir)
            self._dense = _Encoder(root / "dense")
            self._reranker = _Encoder(root / "rerank")
            self._faiss = faiss
            if persistent:
                fingerprint = hashlib.sha256(b"memroute-v1:mean-l2:256")
                for folder in ("dense", "rerank"):
                    for name in ("tokenizer.json", "model.onnx"):
                        fingerprint.update((root / folder / name).read_bytes())
                self._db = sqlite3.connect(root / (fingerprint.hexdigest()[:16] + ".sqlite"), timeout=30)
                self._db.execute(
                    "CREATE TABLE IF NOT EXISTS cache (k BLOB PRIMARY KEY, v BLOB NOT NULL)"
                )

    def close(self):
        if self._db is not None:
            self._db.close()
            self._db = None

    def _features(self, items, pair=False):
        import numpy as np

        # The cache contains only content digests plus floats, never input text.
        def digest(item):
            if pair:
                q, d = item
                return hashlib.sha256(f"p{len(q)}:{q}{d}".encode()).digest()
            return hashlib.sha256(("d" + item).encode()).digest()

        keys = [digest(x) for x in items]
        missing = {}
        for key, item in zip(keys, items):
            if key in self._cache or key in missing:
                continue
            if self._db is not None:
                value = self._db.execute("SELECT v FROM cache WHERE k=?", (key,)).fetchone()
                if value:
                    array = np.frombuffer(value[0], dtype="<f4")
                    self._cache[key] = array[0] if pair else array
                    continue
            missing[key] = item
        if missing:
            encoder = self._reranker if pair else self._dense
            ordered = sorted(missing, key=lambda key: len(missing[key][-1] if pair else missing[key]))
            for start in range(0, len(ordered), 32):
                subset = ordered[start : start + 32]
                values = encoder.run([missing[k] for k in subset])
                self._cache.update(zip(subset, values))
            if self._db is not None:
                with self._db:
                    self._db.executemany(
                        "INSERT OR REPLACE INTO cache VALUES (?, ?)",
                        ((key, np.asarray(self._cache[key], dtype="<f4").tobytes()) for key in missing),
                    )
        return [self._cache[key] for key in keys]

    def warm(self, texts):
        """Encode a batch of plain strings before timing retrieval."""
        if self.mode == "neural" and texts:
            self._features(texts)

    def _cosine(self, question, texts):
        import numpy as np

        self.warm(texts)
        vectors = np.stack(self._features(texts)).astype(np.float32, copy=False)
        q = np.stack(self._features([question])).astype(np.float32, copy=False)
        index = self._faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        scores, ids = index.search(q, len(texts))
        return sorted(
            [(int(i), float(s)) for i, s in zip(ids[0], scores[0])], key=lambda x: (-x[1], x[0])
        )

    def rank(self, question, texts, method, k):
        """Return up to k (input index, score) pairs, best first."""
        if type(k) is not int or k <= 0:
            raise ValueError("k must be a positive integer")
        if method not in ("bm25", "dense", "hybrid", "rerank"):
            raise ValueError(f"Unknown method {method}")
        if method != "bm25" and self.mode != "neural":
            raise ValueError(f"{method} requires the neural search engine")
        if not texts:
            return []
        if method == "bm25":
            return bm25(question, texts)[:k]
        dense = self._cosine(question, texts)
        if method == "dense":
            return dense[:k]
        hybrid = fuse(bm25(question, texts), dense)
        if method == "hybrid":
            return hybrid[:k]
        candidates = [i for i, _ in hybrid[: max(k, 10)]]
        scores = self._features([(question, texts[i]) for i in candidates], pair=True)
        return sorted(
            [(idx, float(s)) for idx, s in zip(candidates, scores)], key=lambda x: (-x[1], x[0])
        )[:k]
