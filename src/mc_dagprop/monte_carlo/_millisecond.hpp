#pragma once

#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>
#if defined(_MSC_VER) && defined(_M_X64)
#include <intrin.h>
#endif

namespace millisecond {
namespace py = pybind11;
using Count = std::uint64_t;
using Time = std::int64_t;
using Array = py::array_t<Count, py::array::c_style>;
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

inline Count total(const Array &a) {
    if (a.ndim() != 1 || !a.size() || reinterpret_cast<std::uintptr_t>(a.data()) % alignof(Count))
        throw std::invalid_argument("expected aligned nonempty count vector");
    Count sum = 0;
    for (py::ssize_t i=0; i<a.size(); ++i) {
        Count value = a.data()[i];
        if (value > unit - sum) throw std::overflow_error("mass exceeds UNIT");
        sum += value;
    }
    return sum;
}

// Zero products have zero remainder and never win an award. Translating
// all remaining indices equally preserves timestamp order for ties.
inline Array round_bins(std::vector<Wide> &bins, Wide mass,
                        std::size_t leading = 0, std::size_t trailing = 0) {
    auto [whole, fraction] = mass.divide();
    Count target = whole + (fraction > unit/2);
    std::size_t size = bins.size();
    Array output(leading + size + trailing);
    auto *counts = output.mutable_data() + leading;
    std::fill_n(output.mutable_data(), leading, Count{0});
    std::fill_n(counts + size, trailing, Count{0});
    for (std::size_t i=0; i<size; ++i) {
        auto [count, rem] = bins[i].divide();
        counts[i] = count;
        target -= count;
        bins[i] = {rem, i};
    }
    if (target > size) throw std::logic_error("integer rounding invariant failed");
    if (target) {
        std::nth_element(bins.begin(), bins.begin()+target, bins.end(), [](Wide a, Wide b) {
            return a.lo == b.lo ? a.hi < b.hi : a.lo > b.lo;
        });
        for (std::size_t i=0; i<target; ++i) ++counts[bins[i].hi];
    }
    return output;
}

// Half-open occupied interval in the common grid. The input has already
// been validated and has positive mass, so both scans have a sentinel.
struct Occupied {
    const Count *data;
    std::size_t first, end;

    Occupied(const Array &input, std::size_t offset)
        : data(input.data()), first(offset), end(offset + input.size()) {
        while (!*data) { ++data; ++first; }
        while (!data[size()-1]) --end;
    }

    std::size_t size() const { return end - first; }

    Count before(std::size_t tick) const {
        return std::accumulate(data, data + (std::min(tick, end) - first), Count{0});
    }
};

inline Array occupied_product(Occupied x, Occupied y, Wide mass, bool maximum,
                              std::size_t leading, std::size_t trailing) {
    const auto first = maximum ? std::max(x.first, y.first) : x.first + y.first;
    const auto end = maximum ? std::max(x.end, y.end) : x.end + y.end - 1;
    std::vector<Wide> bins(end - first);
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
        // Preserve the outer operand chosen by the dense dispatcher.
        // A short gapped law may be wider than the trimmed parent. Its
        // empty shifts must still skip entire passes over the parent.
        for (std::size_t i=0; i<x.size(); ++i) {
            if (!x.data[i]) continue;
            for (std::size_t j=0; j<y.size(); ++j)
                bins[i+j].add_product(x.data[i], y.data[j]);
        }
    }
    return round_bins(bins, mass, leading, trailing);
}

inline Array product(const Array &a, const Array &b, bool maximum, std::size_t offset) {
    const Count left_mass = total(a), right_mass = total(b);
    const std::size_t n = a.size(), m = b.size();
    if (offset > n || (!maximum && offset)) throw std::invalid_argument("invalid overlap");
    const std::size_t size = maximum ? std::max(n, m+offset) : n+m-1;
    if (!left_mass || !right_mass) {
        Array zeros(size);
        std::fill_n(zeros.mutable_data(), size, Count{0});
        return zeros;
    }
    Wide mass;
    mass.add_product(left_mass, right_mass);
    Occupied x(a, 0), y(b, offset);
    if (!maximum && n > m) std::swap(x,y);
    const auto first = maximum ? std::max(x.first, y.first) : x.first + y.first;
    const auto end = maximum ? std::max(x.end, y.end) : x.end + y.end - 1;
    return occupied_product(x, y, mass, maximum, first, size-end);
}

// Physical blocks can be disjoint even if their logical grids overlap.
// Offsets are relative to the earlier block. Return only immutable occupied
// counts, including interior gaps, after the shared integer rounding pass.
inline std::pair<std::size_t, py::bytes> product_block(
    const Array &a, const Array &b, bool maximum, std::size_t offset) {
    const Count left_mass = total(a), right_mass = total(b);
    if ((!maximum && offset) || offset > std::size_t(std::numeric_limits<py::ssize_t>::max() - b.size()))
        throw std::invalid_argument("invalid block offset");
    if (!left_mass || !right_mass) return {0, py::bytes("")};
    Wide mass;
    mass.add_product(left_mass, right_mass);
    Occupied x(a, 0), y(b, offset);
    const auto first = maximum ? std::max(x.first, y.first) : x.first + y.first;
    Array rounded = occupied_product(x, y, mass, maximum, 0, 0);
    const auto *counts = rounded.data();
    std::size_t begin = 0, end = rounded.size();
    while (begin < end && !counts[begin]) ++begin;
    if (begin == end) return {0, py::bytes("")};
    while (!counts[end-1]) --end;
    return {first + begin, py::bytes(reinterpret_cast<const char *>(counts + begin),
                                     (end - begin) * sizeof(Count))};
}

using Incoming = std::vector<std::vector<std::pair<std::size_t,std::size_t>>>;
using Times = std::vector<Time>;
using Sample = std::tuple<Times, Times, std::vector<int>>;

using TimeArray = py::array_t<Time, py::array::c_style>;

inline const Time* checked_times(const TimeArray &times, const Array &weights) {
    if (times.ndim() != 1 || times.size() != weights.size() ||
        reinterpret_cast<std::uintptr_t>(times.data()) % alignof(Time))
        throw std::invalid_argument("expected one time per count");
    const auto *p = times.data();
    for (py::ssize_t i = 1; i < times.size(); ++i)
        if (p[i] <= p[i-1]) throw std::invalid_argument("times must increase strictly");
    return p;
}

inline Time checked_sum(Time a, Time b) {
    if ((b > 0 && a > std::numeric_limits<Time>::max() - b) ||
        (b < 0 && a < std::numeric_limits<Time>::min() - b))
        throw std::overflow_error("millisecond time outside signed 64-bit range");
    return a + b;
}

// The two input supports are sorted. Merge their union for maximum or
// merge one shifted copy of the longer support per atom of the shorter law.
inline std::pair<TimeArray, Array> sparse_product(
    const TimeArray &tx, const Array &a, const TimeArray &ty, const Array &b,
    bool maximum, bool compact) {
    Wide mass;
    mass.add_product(total(a), total(b));
    const auto *u = checked_times(tx, a), *v = checked_times(ty, b);
    const auto *x = a.data(), *y = b.data();
    std::size_t n = a.size(), m = b.size();
    Times times;
    std::vector<Wide> bins;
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
    Array counts = round_bins(bins, mass);
    if (compact) {
        // Remove only exact zeros AFTER all products and largest remainders.
        auto *p = counts.mutable_data();
        std::size_t kept = 0;
        for (std::size_t i=0; i<times.size(); ++i) {
            if (!p[i]) continue;
            times[kept] = times[i];
            p[kept++] = p[i];
        }
        if (!kept) {
            times.assign(1, maximum ? std::max(u[0], v[0]) : u[0]+v[0]);
            counts = Array(1);
            counts.mutable_data()[0] = 0;
        } else if (kept < times.size()) {
            times.resize(kept);
            counts.resize({static_cast<py::ssize_t>(kept)});
        }
    }
    return {TimeArray(times.size(), times.data()), counts};
}

struct Law {
    Time origin, step;
    Times sparse;
    std::vector<Count> cumulative;
};

class Sampler {
    Times releases;
    std::vector<std::size_t> order, edges;
    Incoming incoming;
    std::vector<Law> laws;
public:
    using Input = std::tuple<Time,Time,Times,Array>;
    Sampler(Times release, std::vector<std::size_t> topology, Incoming predecessors,
            std::vector<std::size_t> activities, const std::vector<Input> &inputs)
        : releases(std::move(release)), order(std::move(topology)), edges(std::move(activities)),
          incoming(std::move(predecessors)) {
        for (auto &[origin, step, sparse, weights] : inputs) {
            if (origin < 0 || step <= 0 || total(weights) != unit)
                throw std::invalid_argument("invalid increment distribution");
            auto size = static_cast<std::size_t>(weights.size());
            if (sparse.empty()) {
                if (size-1 > static_cast<Count>((std::numeric_limits<Time>::max()-origin)/step))
                    throw std::overflow_error("duration overflow");
            } else if (sparse.size()!=size || *std::min_element(sparse.begin(), sparse.end()) < 0) {
                throw std::invalid_argument("invalid sparse durations");
            }
            Law law{origin,step,sparse,std::vector<Count>(size)};
            std::partial_sum(weights.data(), weights.data()+size, law.cumulative.begin());
            laws.push_back(std::move(law));
        }
    }

    Sample run(Count seed) const {
        std::mt19937_64 rng(seed);
        Times realized = releases, durations;
        std::vector<int> cause(releases.size(), -1);
        durations.reserve(edges.size());
        for (auto edge : edges) {
            const auto &law = laws.at(edge);
            Count draw = rng();
            while (draw == unit) draw = rng();
            auto it = std::upper_bound(law.cumulative.begin(), law.cumulative.end(), draw);
            auto i = it - law.cumulative.begin();
            durations.push_back(law.sparse.empty() ? law.origin + i*law.step : law.sparse.at(i));
        }
        for (auto node : order) {
            for (auto [src, edge] : incoming.at(node)) {
                Time duration = durations.at(edge);
                if (realized.at(src) > std::numeric_limits<Time>::max() - duration)
                    throw std::overflow_error("millisecond event time overflow");
                const Time completion = realized.at(src) + duration;
                // Match the seconds engine: the last predecessor wins ties.
                if (completion >= realized.at(node)) {
                    realized.at(node) = completion;
                    cause.at(node) = static_cast<int>(src);
                }
            }
        }
        return {std::move(realized), std::move(durations), std::move(cause)};
    }

    std::vector<Sample> run_many(const std::vector<Count> &seeds) const {
        std::vector<Sample> result;
        result.reserve(seeds.size());
        for (Count seed : seeds) result.push_back(run(seed));
        return result;
    }
};

inline void bind(py::module_ &m) {
    m.def("_ms_product", &product);
    m.def("_ms_product_block", &product_block);
    m.def("_ms_sparse_product", &sparse_product);
    py::class_<Sampler>(m,"_MillisecondSampler")
        .def(py::init<Times,std::vector<std::size_t>,Incoming,std::vector<std::size_t>,const std::vector<Sampler::Input>&>())
        .def("run", &Sampler::run, py::call_guard<py::gil_scoped_release>())
        .def("run_many", &Sampler::run_many, py::call_guard<py::gil_scoped_release>());
}
}  // namespace millisecond
