// Exact top-k over an append-only, merchant-scoped event ledger.
// Build and drive this benchmark via python -m v2.index_scale.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <sys/resource.h>
#include <utility>
#include <vector>

namespace {
using Id = std::uint32_t;
using Clock = std::chrono::steady_clock;
using Hit = std::pair<unsigned, Id>;
using Hits = std::vector<Hit>;
using Posting = std::vector<Id>;
constexpr Id merchants = 64;
constexpr std::array<unsigned, 5> weights{8, 5, 3, 2, 1};
constexpr std::array<Id, 5> limits{2049, 128, 16, 16, 8};
constexpr std::array<Id, 5> offsets{0, 2049, 2177, 2193, 2209};
constexpr Id stride = offsets.back() + limits.back();
using Record = std::array<Id, 6>;  // merchant, SKU, campaign, action, market, channel
using Query = std::array<Id, 7>;   // merchant, exclusive time cutoff, five terms

template<class T>
void read_binary(T* ptr, size_t n) {
    if (!std::cin.read(reinterpret_cast<char*>(ptr), sizeof(T) * n))
        throw std::runtime_error("truncated benchmark fixture");
}

std::int64_t elapsed(Clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
}

size_t key(Id merchant, size_t field, Id code) {
    if (merchant >= merchants || !code || code > limits[field])
        throw std::runtime_error("out-of-range event or query");
    return merchant * stride + offsets[field] + code - 1;
}

// A tiny min-heap retains the largest (score, sequence number) pairs.
void offer(Hits& hits, size_t k, unsigned score, Id row) {
    if (!score) return;
    Hit h{score, row};
    if (hits.size() == k) {
        if (h <= hits.front()) return;
        std::pop_heap(hits.begin(), hits.end(), std::greater<Hit>());
        hits.pop_back();
    }
    hits.push_back(h);
    std::push_heap(hits.begin(), hits.end(), std::greater<Hit>());
}

void finish(Hits& hits) {
    std::sort_heap(hits.begin(), hits.end(), std::greater<Hit>());
}

// The scan already has a partition per merchant. It never reads other merchants.
struct ScopedScan {
    const std::vector<Record>& rows;
    std::array<Posting, merchants> partitions;

    explicit ScopedScan(const std::vector<Record>& records) : rows(records) {
        for (Id i = 0; i < rows.size(); ++i) partitions.at(rows[i][0]).push_back(i);
    }

    Hits search(const Query& q, size_t k) const {
        const auto& ids = partitions.at(q[0]);
        auto it = std::lower_bound(ids.begin(), ids.end(), q[1]);
        Hits hits;
        hits.reserve(k);
        while (it != ids.begin()) {
            Id row = *--it;
            unsigned score = 0;
            for (size_t j = 0; j < weights.size(); ++j)
                if (q[j+2] && q[j+2] == rows[row][j+1]) score += weights[j];
            offer(hits, k, score, row);
        }
        finish(hits);
        return hits;
    }
};

struct Index {
    std::vector<Posting> lists;
    explicit Index(const std::vector<Record>& records) : lists(merchants * stride) {
        for (Id i = 0; i < records.size(); ++i) {
            const auto& row = records[i];
            for (size_t j = 0; j < weights.size(); ++j)
                lists[key(row[0], j, row[j+1])].push_back(i);
        }
    }

    Hits search(const Query& q, size_t k) const {
        struct Cursor { const Posting* list; size_t end; unsigned weight; };
        std::array<Cursor, weights.size()> cursors{};
        size_t count = 0;
        for (size_t j = 0; j < weights.size(); ++j) {
            if (!q[j+2]) continue;
            const auto& list = lists[key(q[0], j, q[j+2])];
            auto it = std::lower_bound(list.begin(), list.end(), q[1]);
            auto end = static_cast<size_t>(it - list.begin());
            if (end) cursors[count++] = {&list, end, weights[j]};
        }
        Hits hits;
        hits.reserve(k);
        // Merge postings newest-first. Once an older record can at best tie
        // the weakest retained score, the tie-break makes it impossible to win.
        while (count) {
            Id newest = 0;
            unsigned bound = 0;
            for (size_t j = 0; j < count; ++j) {
                auto& c = cursors[j];
                newest = std::max(newest, (*c.list)[c.end-1]);
                bound += c.weight;
            }
            if (hits.size() == k && hits.front().first >= bound) break;
            unsigned score = 0;
            for (size_t j = 0; j < count;) {
                auto& c = cursors[j];
                if ((*c.list)[c.end-1] == newest) {
                    score += c.weight;
                    if (!--c.end) {
                        c = cursors[--count];
                        continue;
                    }
                }
                ++j;
            }
            offer(hits, k, score, newest);
        }
        finish(hits);
        return hits;
    }
};
}  // namespace

int main() try {
    std::array<Id, 4> header;
    read_binary(header.data(), header.size());
    const Id n = header[0], count = header[1], warmup = header[2], k = header[3];
    if (!n || n > 1000000 || count <= warmup || count > 20000 || !k || k > 32)
        throw std::runtime_error("invalid dimensions");
    static_assert(sizeof(Record) == 6 * sizeof(Id));
    static_assert(sizeof(Query) == 7 * sizeof(Id));
    std::vector<Record> rows(n);
    std::vector<Query> queries(count);
    read_binary(rows.data(), rows.size());
    read_binary(queries.data(), queries.size());

    auto start = Clock::now();
    ScopedScan scan(rows);
    auto scan_build = elapsed(start);
    start = Clock::now();
    Index index(rows);
    auto index_build = elapsed(start);
    std::cout << scan_build << ' ' << index_build << '\n';

    for (Id i = 0; i < count; ++i) {
        const auto& q = queries[i];
        if (q[0] >= merchants || q[1] > n) throw std::runtime_error("invalid filter");
        Hits a, b;
        std::int64_t ns_scan, ns_index;
        auto measure_scan = [&] {
            auto t = Clock::now();
            a = scan.search(q, k);
            ns_scan = elapsed(t);
        };
        auto measure_index = [&] {
            auto t = Clock::now();
            b = index.search(q, k);
            ns_index = elapsed(t);
        };
        if (i % 2) { measure_scan(); measure_index(); }
        else { measure_index(); measure_scan(); }
        if (a != b) throw std::runtime_error("scan and index disagree");
        std::cout << ns_scan << ' ' << ns_index;
        for (auto h : b) std::cout << ' ' << h.first << ' ' << h.second;
        std::cout << '\n';
    }
    rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage)) throw std::runtime_error("peak RSS unavailable");
    std::cout << usage.ru_maxrss << '\n';
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
