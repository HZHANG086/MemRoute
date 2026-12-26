# Optional C++17 sparse ranking

Run from the repository root with a C++17 compiler on macOS or Linux.

```sh
python3 -m membench.native build
python3 -m unittest tests.test_native -v
```

Set `CXX` to a compiler executable if `c++` is unavailable. The build emits one
shared library under `build/`. Rebuild on each machine and after changing the
kernel. Without this library, the native tests are skipped.

## What runs in C++

Python computes the TF-IDF vectors and decides which events are eligible for
each policy. Pass `backend="cpp"` to `Memory` to pack the document vectors once
into sorted sparse rows. Python retains ownership of the row offsets and
term-weight arrays. The native call borrows these buffers for the duration
of a query.

For each candidate, C++ intersects the query and document term IDs with two
pointers. The vectors are already normalized, so their dot product gives cosine
similarity. A bounded min-heap keeps the best *k* matches, with later arrivals
winning ties. For *C* candidate rows, *D* average nonzero weights per row and
*Q* nonzero query weights, scoring and selection take
O(C × (D + Q + log(k + 1))) time and O(k) extra heap space. The Python wrapper
also packs O(C + Q) query-time input, including the candidate IDs.

## Interpreting results

The parity test compares ordered retrieval output and the retrieval gate for
192 episodes, six policies and four values of *k* (1, 2, 3, 5). The kernel uses
compensated summation and disables floating-point contraction. Very close scores
on new data may still round differently from Python's `math.fsum`.

Small histories can favor the Python implementation because a native call
copies query and candidate buffers. Measure indexing, retrieval and end-to-end
latency separately before drawing performance conclusions.
