"""Optional C++17 sparse top-k kernel. Build with python3 -m membench.native build."""
import argparse
import ctypes as ct
import functools
import os
from pathlib import Path
import subprocess
import sys
from typing import Iterable

_ROOT = Path(__file__).resolve().parents[1]
_MAC = sys.platform == "darwin"
_LIB = _ROOT / "build" / ("libmembench.dylib" if _MAC else "libmembench.so")
_Index = ct.c_size_t


class _Term(ct.Structure):
    _fields_ = [("id", _Index), ("weight", ct.c_double)]


def build():
    _LIB.parent.mkdir(exist_ok=True)
    flags = ["-std=c++17", "-O3", "-ffp-contract=off", "-fPIC",
             "-dynamiclib" if _MAC else "-shared"]
    subprocess.run([os.environ.get("CXX", "c++"), *flags,
                    str(_ROOT / "native" / "topk.cpp"), "-o", str(_LIB)], check=True)
    print(f"Built {_LIB.name} in build/")


def available():
    return _LIB.is_file()


@functools.lru_cache(maxsize=1)
def _load():
    if not available():
        raise RuntimeError("Build the native backend with python3 -m membench.native build")
    fn = ct.CDLL(str(_LIB)).membench_topk
    ids, terms = ct.POINTER(_Index), ct.POINTER(_Term)
    fn.argtypes = [ids, _Index, terms, _Index, terms, _Index, ids, _Index, _Index, ids]
    fn.restype = ct.c_int
    return fn


class NativeRanker:
    """Pack document vectors once and reuse them across filtered searches."""

    def __init__(self, vectors: list[dict[str, float]]):
        self._search = _load()
        self._vocab = {}
        offsets = [0]
        rows = []
        for vector in vectors:
            for token in vector:
                self._vocab.setdefault(token, len(self._vocab))
            rows.extend(self._encode(vector))
            offsets.append(len(rows))
        self._offsets = (_Index * len(offsets))(*offsets)
        self._rows = (_Term * len(rows))(*rows)

    def _encode(self, vector):
        return sorted((self._vocab[t], weight)
                      for t, weight in vector.items() if t in self._vocab)

    def top(self, q: dict[str, float], candidates: Iterable[int], k: int) -> list[int]:
        if type(k) is not int or k < 1:
            raise ValueError("k must be a positive integer")
        ids = list(candidates)
        if not ids:
            return []
        n = len(self._offsets) - 1
        if any(type(i) is not int or not 0 <= i < n for i in ids):
            raise IndexError("candidate index outside document matrix")
        k = min(k, len(ids))
        query = self._encode(q)
        result = (_Index * k)()
        status = self._search(
            self._offsets, n, self._rows, len(self._rows),
            (_Term * len(query))(*query), len(query),
            (_Index * len(ids))(*ids), len(ids), k, result)
        if status:
            raise RuntimeError(f"Native top-k failed with status {status}")
        return list(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["build"])
    parser.parse_args()
    build()
