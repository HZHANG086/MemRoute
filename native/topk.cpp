// Sparse normalized vectors arrive sorted by term id. Python owns every buffer.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <queue>
#include <utility>
#include <vector>

using std::size_t;

struct Term {
    size_t id;
    double weight;
};

static double dot(const Term* rows, size_t begin, size_t end,
                  const Term* query, size_t n) {
    size_t j = 0;
    double sum = 0, correction = 0;
    while (begin < end && j < n) {
        if (rows[begin].id < query[j].id) {
            ++begin;
        } else if (rows[begin].id > query[j].id) {
            ++j;
        } else {
            // Neumaier compensation reduces rounding error for close scores.
            const double x = rows[begin++].weight * query[j++].weight;
            const double t = sum + x;
            correction += std::abs(sum) >= std::abs(x) ? (sum - t) + x : (x - t) + sum;
            sum = t;
        }
    }
    return sum + correction;
}

// Write exactly k ids, ranked by (cosine similarity, arrival index) descending.
// The caller supplies n + 1 offsets and an output buffer with space for k ids.
extern "C" int membench_topk(const size_t* offsets, size_t n,
                             const Term* rows, size_t nnz,
                             const Term* query, size_t nq,
                             const size_t* candidates, size_t count,
                             size_t k, size_t* out) noexcept {
    if (!offsets || (!rows && nnz) || (!query && nq) || !candidates ||
        !out || !k || k > count) return 1;
    try {
        using Hit = std::pair<double, size_t>;
        std::priority_queue<Hit, std::vector<Hit>, std::greater<Hit>> best;
        for (size_t i = 0; i < count; ++i) {
            const size_t id = candidates[i];
            if (id >= n || offsets[id] > offsets[id + 1] || offsets[id + 1] > nnz)
                return 1;
            const double score = dot(rows, offsets[id], offsets[id + 1], query, nq);
            if (!std::isfinite(score)) return 1;
            Hit hit{score, id};
            if (best.size() == k) {
                if (hit <= best.top()) continue;
                best.pop();
            }
            best.push(hit);
        }
        while (!best.empty()) {
            out[best.size() - 1] = best.top().second;
            best.pop();
        }
        return 0;
    } catch (...) {
        return 2;  // Never unwind a C++ exception across the C interface.
    }
}
