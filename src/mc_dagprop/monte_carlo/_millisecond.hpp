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

inline Array product(const Array &a, const Array &b, bool maximum, std::size_t offset) {
    Wide mass;
    mass.add_product(total(a), total(b));
    auto [whole, fraction] = mass.divide();
    Count target = whole + (fraction > unit/2);
    std::size_t n = a.size(), m = b.size();
    if (offset > n || (!maximum && offset)) throw std::invalid_argument("invalid overlap");
    std::size_t size = maximum ? std::max(n, m+offset) : n+m-1;
    Array output(size);
    auto *counts = output.mutable_data();
    const auto *x = a.data(), *y = b.data();
    std::vector<Wide> bins(size);
    if (maximum) {
        Count left = 0, right = 0;
        for (std::size_t i=0; i<size; ++i) {
            Count u = i<n ? x[i] : 0;
            Count v = i>=offset && i-offset<m ? y[i-offset] : 0;
            right += v;
            bins[i].add_product(u, right);
            bins[i].add_product(v, left);
            left += u;
        }
    } else {
        if (n > m) { std::swap(n,m); std::swap(x,y); }
        for (std::size_t i=0; i<n; ++i) {
            if (!x[i]) continue;
            for (std::size_t j=0; j<m; ++j)
                bins[i+j].add_product(x[i], y[j]);
        }
    }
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

using Incoming = std::vector<std::vector<std::pair<std::size_t,std::size_t>>>;
using Times = std::vector<Time>;
using Sample = std::tuple<Times, Times, std::vector<int>>;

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
    py::class_<Sampler>(m,"_MillisecondSampler")
        .def(py::init<Times,std::vector<std::size_t>,Incoming,std::vector<std::size_t>,const std::vector<Sampler::Input>&>())
        .def("run", &Sampler::run, py::call_guard<py::gil_scoped_release>())
        .def("run_many", &Sampler::run_many, py::call_guard<py::gil_scoped_release>());
}
}  // namespace millisecond
