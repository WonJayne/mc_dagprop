#pragma once

#include "_ms_plan.hpp"
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <random>

namespace millisecond {
namespace py = pybind11;
using Array = py::array_t<Count, py::array::c_style>;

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
    Occupied x({a.data(), std::size_t(a.size())}, 0), y({b.data(), std::size_t(b.size())}, offset);
    if (!maximum && n > m) std::swap(x,y);
    const auto first = maximum ? std::max(x.first, y.first) : x.first + y.first;
    const auto end = maximum ? std::max(x.end, y.end) : x.end + y.end - 1;
    Workspace work;
    auto rounded = occupied_product(x, y, mass, maximum, work);
    Array result(size);
    auto *out = result.mutable_data();
    std::fill_n(out, first, Count{0});
    std::copy(rounded.begin(), rounded.end(), out + first);
    std::fill_n(out + end, size - end, Count{0});
    return result;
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
    Occupied x({a.data(), std::size_t(a.size())}, 0), y({b.data(), std::size_t(b.size())}, offset);
    const auto first = maximum ? std::max(x.first, y.first) : x.first + y.first;
    Workspace work;
    auto rounded = occupied_product(x, y, mass, maximum, work);
    const auto *counts = rounded.data();
    std::size_t begin = 0, end = rounded.size();
    while (begin < end && !counts[begin]) ++begin;
    if (begin == end) return {0, py::bytes("")};
    while (!counts[end-1]) --end;
    return {first + begin, py::bytes(reinterpret_cast<const char *>(counts + begin),
                                     (end - begin) * sizeof(Count))};
}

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

// Unsigned offsets from the first stored tick cover the full signed time range.
// Sum of products is at most UNIT squared. Dense offsets are in grid units.
inline std::pair<Count, Count> moment(const Array &weights, const std::optional<TimeArray> &times) {
    total(weights);
    const Time *ticks = times ? checked_times(*times, weights) : nullptr;
    Wide sum;
    for (py::ssize_t i = 1; i < weights.size(); ++i) {
        Count offset = ticks ? Count(ticks[i]) - Count(ticks[0]) : Count(i);
        sum.add_product(offset, weights.data()[i]);
    }
    return {sum.hi, sum.lo};
}

inline std::pair<TimeArray, Array> sparse_product(
    const TimeArray &tx, const Array &a, const TimeArray &ty, const Array &b,
    bool maximum, bool compact) {
    Wide mass;
    mass.add_product(total(a), total(b));
    const auto *u = checked_times(tx, a), *v = checked_times(ty, b);
    Workspace work;
    auto [times, counts] = sparse_counts(u, a.data(), a.size(), v, b.data(), b.size(),
                                         mass, maximum, compact, work);
    return {TimeArray(times.size(), times.data()), Array(counts.size(), counts.data())};
}

using Increment = std::tuple<Time, Time, std::size_t, Times, Array>;

inline AnalyticPlan compile_plan(Time step, Times releases, Times latest,
                                 std::vector<std::size_t> order, Incoming incoming,
                                 std::vector<std::size_t> edges, const std::vector<Increment> &inputs,
                                 int lower, int upper, bool compact) {
    if (step <= 0) throw std::invalid_argument("invalid grid");
    std::vector<Histogram> laws;
    laws.reserve(inputs.size());
    for (const auto &[first, last, offset, sparse, weights] : inputs) {
        if (first < 0 || last < first || first % step || last % step || total(weights) != unit)
            throw std::invalid_argument("invalid increment distribution");
        Counts counts(weights.data(), weights.data() + weights.size());
        if (sparse.empty()) {
            auto span = std::size_t((last - first) / step);
            if (offset > span || counts.size() - 1 > span - offset)
                throw std::invalid_argument("invalid block extent");
            laws.push_back(Histogram::block(first, last, offset, std::move(counts), unit));
        } else {
            if (offset || sparse.size() != counts.size() || sparse.front() != first || sparse.back() != last)
                throw std::invalid_argument("inconsistent sparse support");
            for (std::size_t i = 0; i < sparse.size(); ++i)
                if (sparse[i] % step || (i && sparse[i] <= sparse[i - 1]))
                    throw std::invalid_argument("invalid sparse ticks");
            laws.push_back(Histogram::atoms(sparse, std::move(counts), unit, false));
        }
    }
    for (std::size_t i = 0; i < edges.size(); ++i)
        laws.at(edges[i]).input_edge = i;
    return AnalyticPlan(step, std::move(releases), std::move(latest), std::move(order),
                        std::move(incoming), std::move(edges), std::move(laws), lower, upper, compact);
}

template<class T>
inline py::bytes immutable_copy(const std::vector<T> &values) {
    if (values.empty()) return py::bytes("");
    return py::bytes(reinterpret_cast<const char *>(values.data()), values.size() * sizeof(T));
}

inline void visit_plan(const AnalyticPlan &plan, const std::vector<std::size_t> &selected,
                       const py::function &visitor) {
    py::gil_scoped_release release;
    plan.visit(selected, [&](std::size_t index, const EventResult &event) {
        py::gil_scoped_acquire acquire;
        const auto &h = event.pmf;
        visitor(index, h.first, h.last, immutable_copy(h.sparse), h.packed, h.offset,
                h.input_edge, h.input_edge ? py::bytes("") : immutable_copy(*h.weights),
                h.mass, event.below, event.above);
    });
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
    py::class_<AnalyticPlan>(m, "_MillisecondAnalyticPlan")
        .def(py::init(&compile_plan))
        .def("visit", &visit_plan);
    m.def("_ms_moment", &moment);
    m.def("_ms_product", &product);
    m.def("_ms_product_block", &product_block);
    m.def("_ms_sparse_product", &sparse_product);
    py::class_<Sampler>(m,"_MillisecondSampler")
        .def(py::init<Times,std::vector<std::size_t>,Incoming,std::vector<std::size_t>,const std::vector<Sampler::Input>&>())
        .def("run", &Sampler::run, py::call_guard<py::gil_scoped_release>())
        .def("run_many", &Sampler::run_many, py::call_guard<py::gil_scoped_release>());
}
}  // namespace millisecond
