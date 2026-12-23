#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <numeric>
#include <optional>
#include <array>
#include <span>
#include <utility>
#include <stdexcept>
#include <vector>
#if defined(_MSC_VER) && defined(_M_X64)
#include <intrin.h>
#endif

namespace millisecond {
using Count = std::uint64_t;
using Time = std::int64_t;
using Counts = std::vector<Count>;
using Times = std::vector<Time>;
constexpr Count unit = std::numeric_limits<Count>::max();

// Nonnegative terms sum to at most UNIT^2, including all buckets.
struct Wide {
    Count lo = 0, hi = 0;

    void add_product(Count x, Count y) {
        Count high, low;
#if defined(_MSC_VER) && defined(_M_X64)
        low = _umul128(x, y, &high);
#elif defined(__SIZEOF_INT128__)
        auto product = static_cast<unsigned __int128>(x) * y;
        low = static_cast<Count>(product);
        high = static_cast<Count>(product >> 64);
#else
        constexpr Count mask = 0xffffffff;
        Count a = (x & mask) * (y & mask);
        Count b = (x >> 32) * (y & mask) + (a >> 32);
        Count c = (x & mask) * (y >> 32) + (b & mask);
        low = (c << 32) | (a & mask);
        high = (x >> 32) * (y >> 32) + (b >> 32) + (c >> 32);
#endif
        lo += low;
        hi += high + (lo < low);
    }

    std::pair<Count,Count> divide() const {
        // hi * 2^64 + lo = hi * UNIT + hi + lo. Fold the carry once.
        Count remainder = hi + lo;
        bool carry = remainder < lo || remainder == unit;
        return {hi + carry, remainder + carry};
    }
};

inline Time checked_sum(Time a, Time b) {
    if ((b > 0 && a > std::numeric_limits<Time>::max() - b) ||
        (b < 0 && a < std::numeric_limits<Time>::min() - b))
        throw std::overflow_error("millisecond time outside signed 64-bit range");
    return a + b;
}

inline Count rounded_mass(Wide mass) {
    auto [whole, fraction] = mass.divide();
    return whole + (fraction > unit / 2);
}

// The same strict order applies to every product, including the cutoff byte.
inline bool precedes(Wide a, Wide b) {
    return a.lo == b.lo ? a.hi < b.hi : a.lo > b.lo;
}

inline void award(std::span<Wide> entries, Count missing, Count *counts) {
    if (!missing) return;
    if (missing > entries.size()) throw std::logic_error("integer rounding invariant failed");
    std::nth_element(entries.begin(), entries.begin() + missing, entries.end(), precedes);
    for (std::size_t i = 0; i < missing; ++i) ++counts[entries[i].hi];
}

// Owned by one traversal. No histogram refers to this memory after rounding.
struct Workspace {
    std::vector<Wide> bins;
    std::vector<Wide> candidates;

    Counts round(Wide mass) {
        Count missing = rounded_mass(mass);
        Counts counts(bins.size());
        constexpr std::size_t radix = 256;
        constexpr std::size_t partition_threshold = 16 * radix;
        const bool partition = bins.size() >= partition_threshold;
        std::array<std::size_t, radix> frequency{};
        for (std::size_t i = 0; i < bins.size(); ++i) {
            auto [count, rem] = bins[i].divide();
            counts[i] = count;
            missing -= count;
            bins[i] = {rem, i};
            if (partition) ++frequency[rem >> 56];
        }
        if (!missing) return counts;
        if (missing > bins.size()) throw std::logic_error("integer rounding invariant failed");
        if (!partition) {
            award(bins, missing, counts.data());
            return counts;
        }
        // Whole higher buckets always win. Only the boundary needs exact
        // selection. Fall back to in-place selection for skewed inputs.
        std::size_t cut = radix - 1;
        Count needed = missing;
        while (needed > frequency[cut]) needed -= frequency[cut--];
        if (frequency[cut] > bins.size() / 4) {
            award(bins, missing, counts.data());
            return counts;
        }
        candidates.clear();
        candidates.reserve(frequency[cut]);
        for (std::size_t i = 0; i < bins.size(); ++i) {
            const auto key = bins[i].lo >> 56;
            counts[i] += key > cut;
            if (key == cut) candidates.push_back(bins[i]);
        }
        award(candidates, needed, counts.data());
        return counts;
    }
};

// Half-open occupied interval in the common grid. The input has already
// been validated and has positive mass, so both scans have a sentinel.
struct Occupied {
    const Count *data;
    std::size_t first, end;

    Occupied(std::span<const Count> input, std::size_t offset)
        : data(input.data()), first(offset), end(offset + input.size()) {
        while (!*data) { ++data; ++first; }
        while (!data[size()-1]) --end;
    }

    std::size_t size() const { return end - first; }

    Count before(std::size_t tick) const {
        return std::accumulate(data, data + (std::min(tick, end) - first), Count{0});
    }
};

// Apply a list of nonzero shifts to a contiguous block. Tile the output
// so successive shifts update the same small region of wide accumulators.
struct Shift {
    std::size_t offset;
    Count weight;
};

inline void accumulate_shifts(std::span<Wide> bins, std::span<const Shift> shifts,
                              std::span<const Count> parent) {
    constexpr std::size_t tile = 16384 / sizeof(Wide);
    for (std::size_t start = 0; start < bins.size(); start += tile) {
        const auto end = std::min(start + tile, bins.size());
        for (auto [offset, weight] : shifts) {
            if (offset >= end) break;
            const auto stop = std::min(end, offset + parent.size());
            for (auto i = std::max(start, offset); i < stop; ++i)
                bins[i].add_product(weight, parent[i - offset]);
        }
    }
}

inline Counts occupied_product(Occupied x, Occupied y, Wide mass, bool maximum, Workspace &work) {
    const auto first = maximum ? std::max(x.first, y.first) : x.first + y.first;
    const auto end = maximum ? std::max(x.end, y.end) : x.end + y.end - 1;
    auto &bins = work.bins;
    bins.assign(end - first, Wide{});
    if (maximum) {
        // Earlier ticks cannot be a maximum, but their cumulative mass
        // still multiplies the other arm, including after REMOVE.
        Count left = x.before(first), right = y.before(first);
        for (std::size_t i=first; i<end; ++i) {
            Count u = i<x.end ? x.data[i-x.first] : 0;
            Count v = i<y.end ? y.data[i-y.first] : 0;
            right += v;
            bins[i-first].add_product(u, right);
            bins[i-first].add_product(v, left);
            left += u;
        }
    } else {
        // Only collect shifts for small laws. A fully dense long operand
        // should never require another vector proportional to its length.
        constexpr std::size_t max_shifts = 64;
        std::array<Shift, max_shifts> shifts;
        std::size_t used = 0;
        for (std::size_t i = 0; i < x.size(); ++i) {
            if (!x.data[i]) continue;
            if (used < max_shifts) shifts[used++] = {i, x.data[i]};
            else {
                for (std::size_t j = 0; j < y.size(); ++j)
                    bins[i + j].add_product(x.data[i], y.data[j]);
            }
        }
        accumulate_shifts(bins, {shifts.data(), used}, {y.data, y.size()});
    }
    return work.round(mass);
}

// The two input supports are sorted. Merge their union for maximum or
// merge one shifted copy of the longer support per atom of the shorter law.
inline std::pair<Times, Counts> sparse_counts(
    const Time *u, const Count *x, std::size_t n, const Time *v, const Count *y, std::size_t m,
    Wide mass, bool maximum, bool compact, Workspace &work) {
    Times times;
    auto &bins = work.bins;
    bins.clear();
    times.reserve(n + m);
    bins.reserve(n + m);
    if (maximum) {
        Count left = 0, right = 0;
        std::size_t i = 0, j = 0;
        while (i < n || j < m) {
            Time t = j == m || (i < n && u[i] < v[j]) ? u[i] : v[j];
            Count p = i < n && u[i] == t ? x[i++] : 0;
            Count q = j < m && v[j] == t ? y[j++] : 0;
            right += q;
            Wide value;
            value.add_product(p, right);
            value.add_product(q, left);
            left += p;
            times.push_back(t);
            bins.push_back(value);
        }
    } else {
        // Check both extrema even if their counts are zero.
        checked_sum(u[0], v[0]);
        checked_sum(u[n-1], v[m-1]);
        if (n > m) {
            std::swap(n,m);
            std::swap(x,y);
            std::swap(u,v);
        }
        struct Cursor { Time time; std::size_t i, j; };
        auto later = [](const Cursor &a, const Cursor &b) { return a.time > b.time; };
        std::vector<Cursor> queue;
        queue.reserve(n);
        for (std::size_t i=0; i<n; ++i)
            if (!compact || x[i]) queue.push_back({u[i]+v[0], i, 0});
        std::make_heap(queue.begin(), queue.end(), later);
        while (!queue.empty()) {
            std::pop_heap(queue.begin(), queue.end(), later);
            Cursor c = queue.back();
            queue.pop_back();
            if (times.empty() || times.back() != c.time) {
                times.push_back(c.time);
                bins.emplace_back();
            }
            bins.back().add_product(x[c.i], y[c.j]);
            if (++c.j < m) {
                c.time = u[c.i] + v[c.j];
                queue.push_back(c);
                std::push_heap(queue.begin(), queue.end(), later);
            }
        }
    }
    Counts counts = work.round(mass);
    if (compact) {
        // Remove only exact zeros AFTER all products and largest remainders.
        auto *p = counts.data();
        std::size_t kept = 0;
        for (std::size_t i=0; i<times.size(); ++i) {
            if (!p[i]) continue;
            times[kept] = times[i];
            p[kept++] = p[i];
        }
        if (!kept) {
            times.assign(1, maximum ? std::max(u[0], v[0]) : u[0]+v[0]);
            counts.assign(1, 0);
        } else if (kept < times.size()) {
            times.resize(kept);
            counts.resize(kept);
        }
    }
    return {std::move(times), std::move(counts)};
}
}  // namespace millisecond
